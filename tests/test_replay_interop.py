"""Replay of a tabulated residual through the coronagraphoto renderer."""

from dataclasses import replace

import coronagraphoto as cp
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import d2s, s2d
from hwoutils.epoch import Epoch
from hwoutils.numerics import eps
from hwoutils.testing import ulps
from optixstuff import (
    NO_LINEAR_BOUND,
    ConstantThroughput,
    Detector,
    FocalResponse,
    Instrument,
    Observatory,
    SimplePupil,
    Telescope,
)
from optixstuff.coronagraph import AbstractTableCoronagraph
from optixstuff.grids import (
    Frame,
    Image,
    Measure,
    PixelGrid,
    SkyOrientation,
    resample,
)
from optixstuff.spectral import Band
from physicaloptix import (
    Field,
    Fraunhofer,
    ModeBasis,
    OpticalPath,
    PhaseScreen,
    PlaneKind,
    Stage,
)
from skyscapes.scene import FlatStar, Scene

from tiptilt.speckle import TabulatedSpeckleField

pytestmark = pytest.mark.float64_only(reason="replay of speckle residuals")

WL = 500.0
N_FRAMES, FRAME_S = 6, 1.0
KS = [(3, 1), (3, 0), (2, 1), (4, 1)]  # cycles per pupil of the mirror's modes
DRIFT_NM_PER_S = np.array([1.0, -0.6, 0.8, -0.4]) * 0.3

SCENE_EPOCH = Epoch(2451545.0)
HARDWARE_EPOCH = Epoch(2451552.0)  # seven days after the scene epoch
OFFSET_D = 7.0
BAND = Band(WL - 0.5, WL + 0.5)
STAR_FLUX = 1.0e6  # photons / s / nm / m^2
AREA_M2, THROUGHPUT, SURVIVAL = 0.5, 0.4, 0.9
QE_CURVE = (np.array([400.0, 600.0]), np.array([0.9, 0.7]))
DETECTOR_N = 24  # 24 lambda/D wide, wider than the 16 lambda/D speckle field
TIMES_S = np.arange(N_FRAMES) * FRAME_S


class FloorCoronagraph(AbstractTableCoronagraph):
    """A uniform calibrated stellar floor on its own native grid."""

    grid: PixelGrid = eqx.field(static=True)
    sky_trans: Image
    floor: float = eqx.field(static=True)
    bandpass: None = None
    band_averaged: bool = eqx.field(static=True, default=False)

    def __init__(self, grid, floor):
        """Hold a flux fraction per native cell and a flat sky transmission."""
        self.grid = grid
        self.floor = floor
        self.sky_trans = Image(
            jnp.full(grid.shape, 0.3), grid, (), Measure.intensive(), "transmission"
        )

    def _native_stellar_map(self, stellar_diameter_lod):
        data = jnp.full(self.grid.shape, self.floor)
        return Image(data, self.grid, (), Measure.integral(), "stellar_flux_fraction")

    def _native_source_psfs(self, x_lod, y_lod):
        raise NotImplementedError("the scenes of these tests hold no planets")

    def curves(self, rule=None, *, leakage_rule="aperture_mean"):
        """Not used: no scene here asks for aperture photometry."""
        raise NotImplementedError


def _antiphase_field(response):
    """A table whose interference term is negative on a 3 by 3 cell block.

    For each candidate cell the drive is minus the gradient of the cross term
    ``2 Re(conj(e) G eps)`` at that cell, so the cross term there is as
    negative as the modes allow. The cell whose whole 3 by 3 block is most
    negative is used, at half the largest multiple for which the squared term
    stays below the cross term on the block.
    """
    e, g = np.asarray(response.e_nom), np.asarray(response.G)
    n_y, n_x = e.shape
    best = None
    for cy in range(8, n_y - 8):
        for cx in range(8, n_x - 8):
            direction = -np.real(np.conj(e[cy, cx]) * g[:, cy, cx])
            norm = np.linalg.norm(direction)
            if norm == 0.0:
                continue
            unit = direction / norm
            drive = np.tensordot(unit, g, axes=1)
            cross = 2 * np.real(np.conj(e) * drive)
            square = np.abs(drive) ** 2
            block = (slice(cy - 1, cy + 2), slice(cx - 1, cx + 2))
            if np.all(cross[block] < 0.0):
                strength = -np.max(cross[block])
                if best is None or strength > best[0]:
                    scale = 0.5 * np.min(-cross[block] / square[block])
                    best = (strength, (cy, cx), scale * unit)
    assert best is not None, "no block with a negative interference term"
    _, cell, drive = best
    table = np.tile(drive, (TIMES_S.size, 1))
    field = TabulatedSpeckleField(
        response, TIMES_S, jnp.asarray(table), epoch=HARDWARE_EPOCH
    )
    return field, cell


def _basis(pupil, freqs):
    x, y = map(np.asarray, pupil.coordinates())
    waves = [2 * np.pi * (kx * x + ky * y) for kx, ky in freqs]
    stack = jnp.asarray(np.stack([4.0 * f(w) for w in waves for f in (np.cos, np.sin)]))
    return ModeBasis(B=stack, coeffs=jnp.zeros(stack.shape[0]))


def _residual():
    """A drift in front of a mirror at rest, replayed from a table.

    The response holds the four drifting modes and then the eight of the mirror.
    """
    pupil = PixelGrid.pupil(16)
    focal = PixelGrid.focal(32, 0.5, Frame(WL, 1.0, "circumscribed"))
    x, y = map(np.asarray, pupil.coordinates())
    aperture = (x**2 + y**2 <= 0.25).astype(complex)
    entrance = Field(data=jnp.asarray(aperture), grid=pupil, plane=PlaneKind.PUPIL)
    path = OpticalPath(
        stages=(
            Stage("wfe", PhaseScreen(_basis(pupil, KS[:2]), pupil, wavelength_nm=WL)),
            Stage("dm", PhaseScreen(_basis(pupil, KS), pupil, wavelength_nm=WL)),
            Stage("science", Fraunhofer(grid_in=pupil, grid_out=focal)),
        )
    )

    def focal_field(coefficients):
        screens = {"wfe": coefficients[:4], "dm": coefficients[4:]}
        return path.with_commands(screens).propagate(entrance)[0].data

    flat = jnp.zeros(12)
    out, _ = path.propagate(entrance)
    response = FocalResponse(
        focal_field(flat),
        jnp.moveaxis(jax.jacfwd(focal_field)(flat), -1, 0),
        out.grid,
        entrance.energy(),
        WL,
        wavelength_law="opd",
        remainder=None,
    )
    table = np.zeros((N_FRAMES, 12))
    table[:, :4] = TIMES_S[:, None] * DRIFT_NM_PER_S
    return TabulatedSpeckleField(
        response, TIMES_S, jnp.asarray(table), epoch=HARDWARE_EPOCH
    )


@pytest.fixture(scope="module")
def world():
    """The residual, an antiphase table, and an observatory around a floor."""
    residual = _residual()
    anti, cell = _antiphase_field(residual.response)
    peak = max(
        float(
            jnp.max(jnp.abs(f.realize(wavelength_nm=WL, elapsed_s=TIMES_S).image.data))
        )
        for f in (residual, anti)
    )
    frame = residual.grid.frame
    assert peak > 0.0
    # A floor well above every excess keeps the clip at zero from binding.
    floor = 8.0 * peak
    coronagraph = FloorCoronagraph(PixelGrid.focal(64, 0.5, frame), floor)
    scale = float(frame.lod_to_arcsec(WL))
    detector = Detector(
        pixel_scale_arcsec=scale,
        shape=(DETECTOR_N, DETECTOR_N),
        qe_curve=tuple(jnp.asarray(c) for c in QE_CURVE),
        survival_fraction=SURVIVAL,
    )

    def configuration(name, speckle=None):
        return Instrument(
            name,
            attenuating_elements=(ConstantThroughput(THROUGHPUT),),
            coronagraph=coronagraph,
            detector=detector,
            speckle=speckle,
        )

    pupil = SimplePupil(circumscribed_diameter_m=1.0, collecting_area_m2=AREA_M2)
    # A speckle-free configuration is listed first.
    observatory = Observatory(
        Telescope(pupil), (configuration("other"), configuration("imager"))
    )
    return dict(
        residual=residual,
        anti=anti,
        cell=cell,
        observatory=observatory,
        detector=detector,
        scale=scale,
    )


def _scene(epoch=SCENE_EPOCH):
    return Scene.from_classical(
        FlatStar(flux_phot_per_nm_m2=STAR_FLUX),
        (),
        star_mass_Msun=1.0,
        planet_mass_Msun=3.0e-6,
        dist_pc=10.0,
        epoch=epoch,
        ra_deg=100.0,
        dec_deg=-20.0,
        a_AU=jnp.zeros(0),
        e=jnp.zeros(0),
        W_rad=jnp.zeros(0),
        i_rad=jnp.zeros(0),
        w_rad=jnp.zeros(0),
        M0_rad=jnp.zeros(0),
    )


def _install(observatory, speckle):
    return eqx.tree_at(
        lambda o: o.instruments[1].speckle,
        observatory,
        speckle,
        is_leaf=lambda v: v is None,
    )


def _render(observatory, time_d, *, scene=None, epoch=None, offset_mas=None, **kw):
    """The rates and the sampling of one event of the ``imager`` configuration."""
    scene = _scene() if scene is None else scene
    exposure = cp.build_exposure(
        (BAND,),
        epoch=scene.epoch if epoch is None else epoch,
        instrument="imager",
        time_d=time_d,
        offset_mas=offset_mas,
    )
    sampling = cp.build_sampling(observatory, exposure, scene=scene, order=1)
    rates = cp.expected(scene, observatory, exposure, sampling=sampling, **kw)
    return rates, sampling


def _replay(world, field, time_d, **kw):
    """The speckle part of the rate: the render with the field minus without."""
    with_field, sampling = _render(_install(world["observatory"], field), time_d, **kw)
    without, _ = _render(world["observatory"], time_d, **kw)
    return with_field, without, sampling


def _truth(world, field, elapsed_s, sampling):
    """Electrons per second per detector pixel from the field's own realization.

    The field is realized at each node, resampled onto the detector grid,
    weighted by the node weights, multiplied by the star, the collecting
    area, the throughput and, once, the detector yield.
    """
    detector = world["detector"]
    grid = replace(detector.grid, orientation=SkyOrientation(0.0))
    nodes = np.asarray(sampling.quadrature.nodes_nm)[0]
    weights = np.asarray(sampling.quadrature.weights())[0]
    total = 0.0
    for node, weight in zip(nodes, weights, strict=True):
        image = field.realize(wavelength_nm=node, elapsed_s=elapsed_s).image
        source = replace(image.grid.to_arcsec(node), orientation=grid.orientation)
        on_detector = resample(replace(image, grid=source), grid).data
        yield_fraction = SURVIVAL * np.interp(node, *QE_CURVE)
        total = total + (
            weight * yield_fraction * AREA_M2 * THROUGHPUT * STAR_FLUX * on_detector
        )
    return np.asarray(total)


def _event_d(k):
    """Event time on the scene epoch for ``k`` seconds on the hardware clock."""
    return OFFSET_D + k * s2d


def test_a_response_without_a_record_reports_no_linear_bound(world):
    """Fails if a response with no remainder record reports a valid or curable word.

    The response is a tangent with no remainder bound, so every realization
    reports NO_LINEAR_BOUND and never OUT_OF_LINEAR_RANGE, which a smaller step
    could cure. Exact.
    """
    words = world["residual"].realize(wavelength_nm=WL, elapsed_s=TIMES_S).status
    np.testing.assert_array_equal(words, NO_LINEAR_BOUND)


def test_replay_rates_carry_the_word(world):
    """Fails if the renderer drops the speckle word or changes a pixel for it.

    ``expected`` merges the field's NO_LINEAR_BOUND into ``Rates.status``,
    in the detector frame, and the render without the field carries zero.
    Exact.
    """
    with_field, without, _ = _replay(world, world["residual"], _event_d(2))
    assert int(with_field.status) == NO_LINEAR_BOUND
    assert int(without.status) == 0
    assert with_field.frame == without.frame == "detector"


def test_replay_matches_the_realized_field_across_the_selection_boundary(world):
    """Fails if the replay changes the sign, scale, clock or yield of the residual.

    The imager is the second configuration; the first holds no speckle field.
    The rate from ``expected`` with the field minus the same render without it
    is compared with the field's own realization, in electrons per second per
    detector pixel, for the star, collecting area, throughput and yield stated
    above (the yield is neither unity nor flat). The hardware epoch is seven
    days after the scene epoch, so the clock reads the shifted event.
    Tolerance, three separate bounds. Propagation linearization: zero here,
    because the truth is the field's own linear model. Clock conditioning: the
    event time is rounded to binary64 at 7 days, which moves the field clock by
    4 eps of that time; the rate changes by at most its largest step per
    second. Floating-point subtraction: the two renders each carry 8 roundoffs
    of the pixel's total rate.
    """
    field = world["residual"]
    clock_s = 4 * eps(np.float64) * OFFSET_D * d2s
    peak = 0.0
    for k in (0, 2, 5):
        with_field, without, sampling = _replay(world, field, _event_d(k))
        truth = _truth(world, field, k * FRAME_S, sampling)
        steps = np.abs(
            _truth(world, field, (k + 1) * FRAME_S, sampling) - truth
        ) + np.abs(_truth(world, field, max(k - 1, 0) * FRAME_S, sampling) - truth)
        replay = np.asarray(with_field.star_leakage - without.star_leakage)[0]
        inside = np.asarray(with_field.supported)[0]
        subtraction = ulps(8, np.asarray(with_field.star_leakage)[0])
        bound = steps / FRAME_S * clock_s + subtraction
        np.testing.assert_allclose(
            replay[inside], truth[inside], rtol=0, atol=float(np.max(bound[inside]))
        )
        peak = max(peak, float(np.max(np.abs(truth))))
        # The no-speckle render is the floor alone, so the field is a small
        # signed excess on it, not a replacement.
        assert np.all(np.asarray(without.star_leakage)[0] > 0.0)
    assert peak > 1e6 * float(np.max(bound))


def test_clock_follows_the_field_epoch_not_the_scene(world):
    """Fails if the speckle is clocked on the scene epoch or reads ``epoch_d`` twice.

    The same field restated on an epoch three days later with ``epoch_d = -3``
    gives the same image for one event. Two scenes on epochs three days apart,
    with the same instant stated on each, give the same speckle image from one
    hardware clock. Exact algebra at each side: eight roundoffs of the
    rate. The event sits inside the table, away from its held ends.
    """
    field = world["residual"]
    k = 3
    later = TabulatedSpeckleField(
        field.response,
        TIMES_S,
        field.eps_table,
        epoch=Epoch(HARDWARE_EPOCH.jd1 + 3.0, HARDWARE_EPOCH.jd2),
        epoch_d=-3.0,
    )
    a, base, _ = _replay(world, field, _event_d(k))
    b, _, _ = _replay(world, later, _event_d(k))
    reference = np.asarray(a.star_leakage - base.star_leakage)
    assert np.max(np.abs(reference)) > 0.0
    # The table holds its last row beyond its end, so a clock that ran off the
    # table would give the last row's image at every event: this one must not.
    end, base_end, _ = _replay(world, field, _event_d(N_FRAMES - 1))
    assert not np.array_equal(
        np.asarray(end.star_leakage - base_end.star_leakage), reference
    )
    np.testing.assert_allclose(
        np.asarray(b.star_leakage - base.star_leakage),
        reference,
        rtol=0,
        atol=float(np.max(ulps(8, np.asarray(a.star_leakage)))),
    )
    other = _scene(Epoch(SCENE_EPOCH.jd1 + 3.0, SCENE_EPOCH.jd2))
    c, base_c, _ = _replay(world, field, _event_d(k) - 3.0, scene=other)
    np.testing.assert_allclose(
        np.asarray(c.star_leakage - base_c.star_leakage),
        reference,
        rtol=0,
        atol=float(np.max(ulps(8, np.asarray(a.star_leakage)))),
    )


def test_constructed_antiphase_pixel_is_below_the_floor(world):
    """Fails if the speckle term replaces the floor or is clipped at zero excess.

    The antiphase table drives the residual against the nominal field, so the
    interference term is negative on a block of cells (the fixture checks the
    block before it names a pixel). That detector pixel renders below the
    no-speckle floor, and the replay of the constructed field is negative there.
    """
    anti = world["anti"]
    cy, cx = world["cell"]
    # 2 cells per detector pixel, the field centered on the detector
    pixel = (cy // 2 + (DETECTOR_N - 16) // 2, cx // 2 + (DETECTOR_N - 16) // 2)
    with_field, without, sampling = _replay(world, anti, _event_d(1))
    excess = np.asarray(with_field.star_leakage - without.star_leakage)[0]
    truth = _truth(world, anti, 1.0, sampling)
    assert np.asarray(with_field.supported)[0][pixel]
    assert truth[pixel] < 0.0
    assert excess[pixel] < 0.0
    assert (
        np.asarray(with_field.star_leakage)[0][pixel]
        < (np.asarray(without.star_leakage)[0][pixel])
    )
    np.testing.assert_allclose(
        excess[pixel], truth[pixel], rtol=1e-12, atol=float(ulps(8, truth[pixel]))
    )


def test_strict_support_zeroes_beyond_the_field_and_static_keeps_the_floor(world):
    """Fails if the support rule ignores the speckle field's footprint.

    The detector is wider than the field. By default the product terms are
    zero outside the field's support; with ``static_beyond_speckle`` they are
    the render without a field there, and the two renders agree inside the
    support (bitwise: the same program and arrays).
    """
    field = world["residual"]
    time_d = _event_d(2)
    strict, base, _ = _replay(world, field, time_d)
    kept, _, _ = _replay(world, field, time_d, static_beyond_speckle=True)
    inside = np.asarray(strict.supported)[0]
    assert inside.any() and not inside.all()
    np.testing.assert_array_equal(np.asarray(strict.star_leakage)[0][~inside], 0.0)
    # Pixels wholly beyond the field and the read margin hold only the floor.
    scale = world["scale"]
    x, y = (np.asarray(c) / scale for c in world["detector"].grid.coordinates())
    beyond = (np.abs(x) >= 9.5) | (np.abs(y) >= 9.5)
    assert beyond.any() and not np.any(inside & beyond)
    np.testing.assert_array_equal(
        np.asarray(kept.star_leakage)[0][beyond],
        np.asarray(base.star_leakage)[0][beyond],
    )
    np.testing.assert_array_equal(
        np.asarray(kept.star_leakage)[0][inside],
        np.asarray(strict.star_leakage)[0][inside],
    )
    assert np.all(np.asarray(strict.static_supported))


def test_explicit_pointing_offset_is_refused_on_the_replay_route(world):
    """An explicit zero offset is not rendered, whether or not a field is installed."""
    observatory = _install(world["observatory"], world["residual"])
    with pytest.raises(NotImplementedError):
        _render(observatory, _event_d(1), offset_mas=(0.0, 0.0))
