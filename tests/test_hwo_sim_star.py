"""A delivered model of a dark zone as an optic, from files in its own format."""

import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from hwoutils.status import OUT_OF_LINEAR_RANGE, PIXEL_UNKNOWN, is_unknown
from optixstuff.delivered_star import DeliveredStar
from optixstuff.grids import Frame, PixelGrid
from optixstuff.history import WavefrontHistory
from optixstuff.light import Wavefront
from optixstuff.spectral import Band
from optixstuff.toy_optics import ToyCoronagraph

from tiptilt.hwo_sim import hwo_sim_star, load_hwo_sim, segment_zernike_series

pytestmark = pytest.mark.float64_only(reason="light of 1e-10 from two large terms")
NMS, SEGMENTS, TERMS = np.array([560.0, 530.0]), 3, 2
STEP, N, FACTOR = 0.3, 48, 7e-3
FRAME = Frame(530.0, 6.0, "circumscribed")
REST = ToyCoronagraph(Band(520.0, 570.0), 6.0, 0.4, order=36)
AXIS = (np.arange(N) - (N - 1) / 2) * STEP
X, Y = np.meshgrid(AXIS, AXIS)
ZONE = (np.hypot(X, Y) > 2.5) & (np.hypot(X, Y) < 6.0) & (X > 0.4)
TIMES_S = np.arange(0.0, 3601.0, 300.0)


def smooth(rng, *shape):
    """Fields that a round pupil can make, on the samples, by their waves."""
    u, v = rng.uniform(-0.35, 0.35, (2, 20))
    waves = np.exp(2j * np.pi * (u[:, None, None] * X + v[:, None, None] * Y))
    size = rng.normal(size=(*shape, 20)) + 1j * rng.normal(size=(*shape, 20))
    return np.tensordot(size, waves, 1) / 40**0.5


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """The four files, with wavelengths that fall, as nothing in them says."""
    path, rng = tmp_path_factory.mktemp("model"), np.random.default_rng(1)

    def pair(values):
        listed = values[..., ZONE]
        return np.stack((listed.real, listed.imag), axis=-1)

    e0 = pair(1e-5 * smooth(rng, 2))
    slopes = pair(1e-5 * smooth(rng, 2, SEGMENTS, TERMS))
    fits.writeto(path / "E0.fits", e0)
    fits.writeto(path / "sensitivities.fits", np.moveaxis(slopes, (3, 4), (1, 2)))
    fits.writeto(path / "dark_zone.fits", ZONE.astype(np.uint8))
    fits.writeto(path / "detector_axis.fits", AXIS)
    return path


def read(folder, factor=FACTOR):
    """The delivery as its reader gives it, and the optic."""
    model = load_hwo_sim(folder, wavelengths_nm=NMS, frame=FRAME)
    parts = dict(contrast_to_flux_fraction=factor, reach_nm=2.0, diameter_arcsec=0.0)
    return model, hwo_sim_star(model, REST, **parts)


def series(seed=2):
    """A run as people send it: one column for each segment and term, out of order."""
    turn = np.random.default_rng(seed).uniform(0.3, 1.0, SEGMENTS * TERMS)
    table = 0.5 * np.sin(2 * np.pi * TIMES_S[:, None] / 3600.0 * turn + 6 * turn)
    return TIMES_S[::-1], table[::-1]


def light_of(model, plane, nm):
    """Contrast in the dark zone for coefficients ``(segment, term)``, by hand."""
    moved = np.einsum("pst,st->p", model["G"][plane], np.reshape(nm, (SEGMENTS, TERMS)))
    return np.abs(model["E0"][plane] + moved) ** 2


def test_the_light_of_a_run_is_that_of_the_files(folder):
    """Fails if a mode, a wavelength, the factor or the mean over time is a wrong one.

    Pixels on the samples, from the first to the last time of the run, against the light
    at each time by the formula of the format, with a line between them.
    """
    model, star = read(folder)
    time_s, nm = segment_zernike_series(*series(), num_seg=SEGMENTS)
    history = WavefrontHistory(star.names, time_s, nm.reshape(len(nm), -1), "linear")
    assert star.names[:3] == ("segment 0, Noll 1", "segment 0, Noll 2", star.names[2])
    share = np.full(len(time_s), 1.0)
    share[[0, -1]] = 0.5
    for plane, wavelength_nm in enumerate(NMS):
        by_hand = np.tensordot(
            share / share.sum(), [light_of(model, plane, one) for one in nm], 1
        )
        grid = model["grid"].to_arcsec(wavelength_nm)
        seen = star.columns(
            jnp.zeros(2), 0.0, jnp.array([wavelength_nm]), grid, history.over(0.0, 3600)
        )
        known = ~np.asarray(is_unknown(seen.status[0]))
        assert 100 < known.sum() < ZONE.sum() and not np.any(known & ~ZONE)
        shares = np.asarray(seen.data[0])[known] * grid.pixel_area
        np.testing.assert_allclose(
            shares, FACTOR * by_hand[known[ZONE]], rtol=1e-5, atol=0.0
        )


def test_outside_of_the_dark_zone_nothing_is_known(folder):
    """Fails if a pixel without data is a dark one, or bends those that have some.

    Pixels between the samples, with a zone that ends here and with fields that go on.
    """
    _, star = read(folder)
    lod = FRAME.lod_to_arcsec(545.0)
    grid = PixelGrid.regular((29, 31), 0.41 * lod, "arcsec")
    seen = star.columns(jnp.zeros(2), 0.0, jnp.array([545.0]), grid)
    unknown = np.asarray(seen.status[0]) == PIXEL_UNKNOWN
    x, y = (np.asarray(one) / lod for one in grid.coordinates())
    outside = (np.hypot(x, y) < 2.5) | (np.hypot(x, y) > 6.0) | (x < 0.4)
    assert np.all(unknown[outside]) and np.sum(~unknown) > 50

    wild = np.ones((2, 1, N * N), dtype=complex)
    wild[..., ZONE.ravel()] = star.field
    whole = DeliveredStar(
        REST,
        grid=star.grid,
        wavelengths_nm=star.wavelengths_nm,
        names=("none",),
        field=wild,
        response=np.zeros((1, *wild.shape)),
        reach_nm=1.0,
        diameter_arcsec=0.0,
        known=np.ones((N, N)),
    )
    same = whole.columns(jnp.zeros(2), 0.0, jnp.array([545.0]), grid)
    np.testing.assert_allclose(
        seen.data[0][~unknown], same.data[0][~unknown], rtol=1e-10
    )


def test_a_wild_mode_and_another_run_say_so(folder):
    """Fails if the range is not the caller's, or a run of other modes is taken."""
    _, star = read(folder)
    grid = star.grid.to_arcsec(530.0)
    node = jnp.array([530.0])
    far = Wavefront(star.names[1:2], [2.1])
    words = star.columns(jnp.zeros(2), 0.0, node, grid, far).status
    assert np.all(np.asarray(words) & OUT_OF_LINEAR_RANGE)
    with pytest.raises(ValueError, match="one column per mode"):
        WavefrontHistory(star.names, TIMES_S, np.zeros((len(TIMES_S), 4)), "linear")
