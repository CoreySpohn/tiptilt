"""Tests for the dark-hole maintenance driver and the detector wrapper."""

import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from hwoutils.constants import d2s
from optixstuff import GaussianDetector
from optixstuff.grids import Frame, PixelGrid
from physicaloptix import (
    Field,
    Fraunhofer,
    ModeBasis,
    OpticalPath,
    PhaseScreen,
    PlaneKind,
    Stage,
)

from tiptilt import Plant
from tiptilt.control import DarkZoneModel, EFCController, close_dark_hole
from tiptilt.maintenance import maintain_dark_hole, make_detector
from tiptilt.sensing import OracleEstimator, PairwiseEstimator, probe_set

WL = 500.0
_KS = [(3, 1), (3, 0), (2, 1), (4, 1)]


def _fourier_basis(npix, freqs, amp_nm=4.0):
    xg, yg = map(np.asarray, PixelGrid.pupil(npix).coordinates())
    modes = []
    for kx, ky in freqs:
        arg = 2 * np.pi * (kx * xg + ky * yg)
        modes.append(amp_nm * np.cos(arg))
        modes.append(amp_nm * np.sin(arg))
    stack = jnp.asarray(np.stack(modes))
    return ModeBasis(B=stack, coeffs=jnp.zeros(stack.shape[0]))


def _setup(npix=16, aberration_nm=0.0):
    """WFE screen (drift carrier) + DM + science focal; drift lies in DM span."""
    pupil = PixelGrid.pupil(npix)
    focal = PixelGrid.focal(32, 0.5, Frame(WL, 1.0, "circumscribed"))
    xg, yg = map(np.asarray, pupil.coordinates())
    aperture = (xg**2 + yg**2 <= 0.25).astype(float)
    opd = aberration_nm * np.cos(2 * np.pi * (3 * xg + yg))
    field = Field(
        data=jnp.asarray(aperture * np.exp(1j * 2 * np.pi * opd / WL)),
        grid=pupil,
        plane=PlaneKind.PUPIL,
    )
    drift_basis = _fourier_basis(npix, _KS[:2])  # 4 modes, inside the DM span
    dm_basis = _fourier_basis(npix, _KS)  # 8 modes
    path = OpticalPath(
        stages=(
            Stage("wfe", PhaseScreen(drift_basis, pupil, wavelength_nm=WL)),
            Stage("dm", PhaseScreen(dm_basis, pupil, wavelength_nm=WL)),
            Stage("science", Fraunhofer(grid_in=pupil, grid_out=focal)),
        )
    )
    fxg, fyg = map(np.asarray, focal.coordinates())
    mask = jnp.asarray(
        ((np.abs(fxg - 3.0) < 0.6) & (np.abs(fyg - 1.0) < 0.6))
        | ((np.abs(fxg - 3.0) < 0.6) & (np.abs(fyg) < 0.6))
    )
    return path, field, mask


def _ramp_drift(n_steps, n_modes, scale_nm=0.15):
    """Deterministic monotone drift (seed-free): contrast grows as t^2."""
    directions = np.asarray([1.0, -0.7, 0.4, 0.9])[:n_modes]
    ramp = np.arange(1, n_steps + 1)[:, None] * scale_nm * directions[None, :]
    return jnp.asarray(ramp)


def _random_walk(n_steps, n_modes, scale_nm=0.15, seed=0):
    rng = np.random.default_rng(seed)
    steps = rng.normal(scale=scale_nm, size=(n_steps, n_modes))
    return jnp.asarray(np.cumsum(steps, axis=0))


def _drift_fn(table, dt_s):
    table = jnp.asarray(table)

    def drift(time_d):
        index = jnp.clip(
            jnp.asarray(time_d * d2s / dt_s, dtype=int), 0, table.shape[0] - 1
        )
        return table[index]

    return drift


def _dig(path, field, mask, *, n_steps):
    """Dig the hole cold with the oracle loop: ``(command, history)``."""
    model = DarkZoneModel.build(path, 1, mask, jacobian_field=field)
    return close_dark_hole(
        Plant.build(path, field, 1),
        model,
        EFCController.build(model, gain=0.6, regularization=1e-8),
        OracleEstimator(),
        n_steps=n_steps,
    )


def _maintain(
    path,
    field,
    mask,
    *,
    gain,
    command0,
    drift,
    drift_stage,
    linearize=True,
    probes=None,
    **loop,
):
    """The maintenance loop on an oracle, or on a pairwise sensor given probes."""
    model = DarkZoneModel.build(
        path,
        1,
        mask,
        jacobian_field=field,
        operating_point=command0 if linearize else None,
    )
    controller = EFCController.build(model, gain=gain, regularization=1e-8)
    plant = Plant.build(path, field, 1, drift=drift, drift_stage=drift_stage)
    if probes is None:
        sensor = OracleEstimator()
    else:
        sensor = PairwiseEstimator(tuple(probes), regularization=1e-8)
    return maintain_dark_hole(
        plant, model, controller, sensor, command0=command0, **loop
    )


@pytest.mark.float64_only(reason="wavefront control")
class TestMaintainDarkHole:
    @pytest.mark.slow
    def test_holds_contrast_a_static_command_loses(self):
        """Dig first, then drift: the maintenance regime. A frozen command
        loses the dug hole to the drift; the maintained loop holds it."""
        path, field, mask = _setup()
        command0, _ = _dig(path, field, mask, n_steps=15)
        n_steps, dt_s = 12, 10.0
        table = _ramp_drift(n_steps, 4, scale_nm=0.3)
        drift = _drift_fn(table, dt_s)
        common = dict(
            drift=drift,
            drift_stage=0,
            n_steps=n_steps,
            dt_s=dt_s,
        )
        kw = dict(command0=command0, **common)
        _, held = _maintain(path, field, mask, gain=0.7, **kw)
        _, static = _maintain(path, field, mask, gain=0.0, **kw)
        assert float(static[-1]) > 10.0 * float(static[0])  # drift wrecks it
        assert float(held[-1]) < 0.1 * float(static[-1])  # the loop holds it

    @pytest.mark.slow
    def test_pairwise_maintenance_holds_honestly(self):
        path, field, mask = _setup()
        command0, _ = _dig(path, field, mask, n_steps=15)
        n_steps, dt_s = 12, 10.0
        table = _ramp_drift(n_steps, 4)
        drift = _drift_fn(table, dt_s)
        dm_basis = path.stages[1].op.basis
        probes = probe_set(dm_basis, amplitude_nm=2.0, light=field.data, n_probes=3)
        common = dict(
            drift=drift,
            drift_stage=0,
            n_steps=n_steps,
            dt_s=dt_s,
        )
        kw = dict(command0=command0, **common)
        _, held = _maintain(path, field, mask, gain=0.7, probes=probes, **kw)
        _, static = _maintain(path, field, mask, gain=0.0, **kw)
        assert float(held[-1]) < 0.3 * float(static[-1])

    @pytest.mark.slow
    def test_operating_point_command0_beats_cold_jacobian(self):
        """Maintaining a DUG hole: linearizing at the dug command tracks the
        drift better than the cold (zeros) Jacobian."""
        path, field, mask = _setup(aberration_nm=12.0)
        command0, dig_hist = _dig(path, field, mask, n_steps=12)
        n_steps, dt_s = 10, 10.0
        table = _random_walk(n_steps, 4, scale_nm=0.2, seed=2)
        drift = _drift_fn(table, dt_s)
        common = dict(
            drift=drift,
            drift_stage=0,
            n_steps=n_steps,
            dt_s=dt_s,
        )
        kw = dict(gain=0.7, command0=command0, **common)
        _, warm = _maintain(path, field, mask, **kw)
        _, cold = _maintain(path, field, mask, linearize=False, **kw)
        assert float(warm[-1]) <= float(cold[-1]) * 1.05
        assert float(warm[-1]) < 0.2 * float(dig_hist[0])  # still a dark hole


class _SlopeDetector(ox.Detector):
    """Counts only the first four fifths of each frame, as a five-group ramp does."""

    effective_time_fraction = 0.8

    def mean_and_variance(self, rates, plan, **kwargs):
        """Moments of the shortened frame."""
        return super().mean_and_variance(rates, self._span(plan), **kwargs)

    def draw(self, key, rates, plan, **kwargs):
        """A draw of the shortened frame."""
        return super().draw(key, rates, self._span(plan), **kwargs)

    def _span(self, plan):
        return ox.FramePlan(0.8 * plan.frame_time_s, plan.n_frames)


class TestMakeDetector:
    @pytest.mark.parametrize("model", [GaussianDetector, _SlopeDetector])
    def test_mean_preserving(self, model):
        """The mean image is the input, whatever part of a frame is measured."""
        image = jnp.asarray([[1.0, 0.5], [0.1, 0.0]])
        detector = make_detector(
            wavelength_nm=500.0,
            flux=1e4,
            reference_peak=1.0,
            detector_model=model(pixel_scale_arcsec=0.01, shape=image.shape),
        )
        keys = jax.random.split(jax.random.PRNGKey(0), 400)
        draws = jnp.stack([detector(image, k) for k in keys])
        np.testing.assert_allclose(
            np.asarray(draws.mean(axis=0)), np.asarray(image), atol=0.02
        )

    def test_more_flux_means_less_noise_not_more_gain(self):
        image = jnp.full((4, 4), 0.5)
        dim = make_detector(
            wavelength_nm=500.0,
            flux=1e3,
            detector_model=GaussianDetector(pixel_scale_arcsec=0.01, shape=image.shape),
        )
        bright = make_detector(
            wavelength_nm=500.0,
            flux=1e6,
            detector_model=GaussianDetector(pixel_scale_arcsec=0.01, shape=image.shape),
        )
        keys = jax.random.split(jax.random.PRNGKey(1), 200)
        std_dim = float(jnp.std(jnp.stack([dim(image, k) for k in keys])))
        std_bright = float(jnp.std(jnp.stack([bright(image, k) for k in keys])))
        assert std_bright < 0.1 * std_dim

    def test_selected_instrument_frames_the_image(self):
        """Fails if the selected-instrument route changes the expected image.

        With no pixel records installed the detector frame is the identity, so
        at a flux of 1e12 the normalized noise is about 1e-6 per pixel and one
        draw equals the image to 1e-4 (100 sigma).
        """
        image = jnp.asarray([[0.0, 1.0, 0.0, 0.5]] * 3)
        detector = GaussianDetector(pixel_scale_arcsec=0.01, shape=image.shape)
        selected = ox.Observatory(
            ox.Telescope(
                ox.SimplePupil(circumscribed_diameter_m=6.0, collecting_area_m2=28.0)
            ),
            (ox.Instrument("imager", detector=detector),),
        ).select("imager")
        draw = make_detector(wavelength_nm=500.0, flux=1e12, detector_model=selected)
        got = draw(image, jax.random.PRNGKey(0))
        np.testing.assert_allclose(
            np.asarray(got), np.asarray(image), rtol=0, atol=1e-4
        )
