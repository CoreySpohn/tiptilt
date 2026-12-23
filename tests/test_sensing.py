"""Tests for focal-plane wavefront estimation (pairwise probing)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from optixstuff.grids import Frame, PixelGrid
from physicaloptix import (
    Field,
    Fraunhofer,
    ModeBasis,
    OpticalPath,
    PhaseScreen,
    PlaneKind,
    Stage,
    fourier_dm_basis,
)
from physicaloptix.stats import dark_zone_mask

from tiptilt import Plant
from tiptilt.control import DarkZoneModel
from tiptilt.sensing import (
    KalmanFieldEstimator,
    estimate_field_pairwise,
    pairwise_estimate,
    probe_set,
)

pytestmark = pytest.mark.float64_only(reason="wavefront sensing for control")


def _simple_dm_path(npix=32, nfoc=64, pscale=0.25, wl=500.0):
    """A pupil -> Fourier-DM -> focal path plus its unaberrated model field."""
    pupil = PixelGrid.pupil(npix)
    focal = PixelGrid.focal(nfoc, pscale, Frame(500.0, 1.0, "circumscribed"))
    xg, yg = map(np.asarray, pupil.coordinates())
    aperture = (xg**2 + yg**2 <= 0.25).astype(complex)
    dm_basis = fourier_dm_basis(pupil, n_actuators=16, k_min=2.0, k_max=7.0)
    path = OpticalPath(
        stages=(
            Stage("dm", PhaseScreen(dm_basis, pupil, wavelength_nm=wl)),
            Stage("science", Fraunhofer(grid_in=pupil, grid_out=focal)),
        )
    )
    model_field = Field(data=jnp.asarray(aperture), grid=pupil, plane=PlaneKind.PUPIL)
    return path, dm_basis, aperture, (xg, yg), pupil, focal, model_field, wl


def _linear_diff_images(e_true, probe_fields):
    """Noiseless pairwise difference dI_j = 4 Re{conj(E) p_j} per pixel."""
    return 4.0 * jnp.real(jnp.conj(e_true)[None, :] * probe_fields)


def test_probes_have_their_size_under_the_light():
    """Fails if a cell without light counts toward the size of a probe.

    Two maps of 1 and 3 nm under the light, and of 1e200 nm in the dark, whose square
    overflows. Without a pupil every cell counts alike.
    """
    light = jnp.array([[1.0, 1.0], [1.0, 0.0]])
    near = jnp.array([[[1.0, -1.0], [1.0, 0.0]], [[3.0, 3.0], [-3.0, 0.0]]])
    basis = ModeBasis(jnp.where(light > 0, near, 1e200), jnp.zeros(2))
    probes = jnp.stack(probe_set(basis, amplitude_nm=2.0, light=light))
    maps = np.tensordot(probes, near, axes=1)
    np.testing.assert_allclose(np.mean(maps**2, axis=(1, 2)), 3 / 4 * 4.0, rtol=1e-12)
    even = ModeBasis(jnp.ones((1, 2, 2)), jnp.zeros(1))
    (probe,) = probe_set(even, amplitude_nm=2.0, light=None, n_probes=1)
    np.testing.assert_allclose(jnp.abs(probe), [2.0], rtol=1e-12)


class TestPairwiseEstimate:
    def test_recovers_known_field_from_two_probes(self):
        key = jax.random.PRNGKey(0)
        n_pix = 6
        kr, ki = jax.random.split(key)
        e_true = 1e-4 * (
            jax.random.normal(kr, (n_pix,)) + 1j * jax.random.normal(ki, (n_pix,))
        )
        p1 = 1e-3 * (1.0 + 0.2j) * jnp.ones(n_pix)
        p2 = 1e-3 * (0.1 + 1.0j) * jnp.ones(n_pix)
        probe_fields = jnp.stack([p1, p2])
        z = _linear_diff_images(e_true, probe_fields)
        e_hat = pairwise_estimate(probe_fields, z)
        np.testing.assert_allclose(
            np.asarray(e_hat), np.asarray(e_true), rtol=1e-8, atol=1e-12
        )

    def test_one_probe_cannot_recover_both_quadratures(self):
        n_pix = 4
        e_true = jnp.full(n_pix, 1e-4 + 1e-4j)
        p_real = jnp.full(n_pix, 1e-3 + 0j)  # senses only the real quadrature
        one = p_real[None, :]
        e_one = pairwise_estimate(
            one, _linear_diff_images(e_true, one), regularization=1e-12
        )

        p_imag = jnp.full(n_pix, 0 + 1e-3j)
        two = jnp.stack([p_real, p_imag])
        e_two = pairwise_estimate(two, _linear_diff_images(e_true, two))

        err_one = float(jnp.max(jnp.abs(e_one - e_true)))
        err_two = float(jnp.max(jnp.abs(e_two - e_true)))
        assert err_two < 1e-9  # two independent quadratures recover the field
        assert err_one > 0.5 * float(jnp.abs(e_true[0]))  # one pair misses a quadrature

    def test_shape_is_one_estimate_per_pixel(self):
        n_p, n_pix = 3, 10
        probe_fields = jnp.ones((n_p, n_pix), dtype=complex)
        z = jnp.zeros((n_p, n_pix))
        e_hat = pairwise_estimate(probe_fields, z)
        assert e_hat.shape == (n_pix,)
        assert jnp.iscomplexobj(e_hat)


class TestKalmanEstimator:
    def _trace(self, est):
        return float(jnp.sum(jnp.trace(est.covariance, axis1=1, axis2=2)))

    def test_two_independent_updates_recover_the_field(self):
        n_pix = 5
        e_true = jnp.full(n_pix, 1e-4 + 0.7e-4j)
        p1 = jnp.full(n_pix, 1e-3 + 0j)
        p2 = jnp.full(n_pix, 0 + 1e-3j)
        est = KalmanFieldEstimator.init(
            n_pix, initial_variance=1.0, process_noise=0.0, measurement_noise=1e-16
        )
        est = est.update(p1, _linear_diff_images(e_true, p1[None])[0])
        est = est.update(p2, _linear_diff_images(e_true, p2[None])[0])
        np.testing.assert_allclose(
            np.asarray(est.field), np.asarray(e_true), rtol=1e-5, atol=1e-10
        )

    def test_matches_batch_after_seeing_the_same_probes(self):
        n_pix = 6
        kr, ki = jax.random.split(jax.random.PRNGKey(3))
        e_true = 1e-4 * (
            jax.random.normal(kr, (n_pix,)) + 1j * jax.random.normal(ki, (n_pix,))
        )
        p1 = 1e-3 * (1 + 0.3j) * jnp.ones(n_pix)
        p2 = 1e-3 * (0.2 + 1j) * jnp.ones(n_pix)
        probes = jnp.stack([p1, p2])
        diffs = _linear_diff_images(e_true, probes)
        batch = pairwise_estimate(probes, diffs)
        est = KalmanFieldEstimator.init(
            n_pix, initial_variance=1e3, process_noise=0.0, measurement_noise=1e-14
        )
        est = est.update(p1, diffs[0]).update(p2, diffs[1])
        np.testing.assert_allclose(
            np.asarray(est.field), np.asarray(batch), rtol=1e-4, atol=1e-10
        )

    def test_one_update_is_partial_two_is_complete(self):
        n_pix = 4
        e_true = jnp.full(n_pix, 1e-4 + 1e-4j)
        p_real = jnp.full(n_pix, 1e-3 + 0j)
        p_imag = jnp.full(n_pix, 0 + 1e-3j)
        est = KalmanFieldEstimator.init(
            n_pix, initial_variance=1.0, process_noise=0.0, measurement_noise=1e-14
        )
        est1 = est.update(p_real, _linear_diff_images(e_true, p_real[None])[0])
        err1 = float(jnp.max(jnp.abs(est1.field - e_true)))
        est2 = est1.update(p_imag, _linear_diff_images(e_true, p_imag[None])[0])
        err2 = float(jnp.max(jnp.abs(est2.field - e_true)))
        assert err2 < err1  # the second, independent probe completes the estimate
        assert err2 < 1e-8

    def test_covariance_shrinks_with_each_update(self):
        n_pix = 4
        e_true = jnp.full(n_pix, 1e-4 + 1e-4j)
        p1 = jnp.full(n_pix, 1e-3 + 0j)
        p2 = jnp.full(n_pix, 0 + 1e-3j)
        est = KalmanFieldEstimator.init(
            n_pix, initial_variance=1.0, process_noise=0.0, measurement_noise=1e-12
        )
        tr0 = self._trace(est)
        est = est.update(p1, _linear_diff_images(e_true, p1[None])[0])
        tr1 = self._trace(est)
        est = est.update(p2, _linear_diff_images(e_true, p2[None])[0])
        tr2 = self._trace(est)
        assert tr1 < tr0
        assert tr2 < tr1


def _model(path, mask, design_field):
    """The single-mirror dark-zone model whose design field is ``design_field``."""
    return DarkZoneModel.build(
        path, 0, mask, jacobian_field=design_field, materialize_jacobian=False
    )


class TestEstimateFieldThroughPath:
    def _aberrated_input(self, aperture, xg, yg, wl):
        opd = (
            3.0 * np.cos(2 * np.pi * 4 * xg)
            + 2.0 * np.cos(2 * np.pi * 3 * yg)
            + 2.0 * np.cos(2 * np.pi * 5 * (xg + yg) / np.sqrt(2))
        )
        return aperture * np.exp(1j * 2 * np.pi * opd / wl)

    def _setup(self):
        path, dm_basis, aperture, (xg, yg), pupil, focal, model_field, wl = (
            _simple_dm_path()
        )
        e_in = self._aberrated_input(aperture, xg, yg, wl)
        input_field = Field(data=jnp.asarray(e_in), grid=pupil, plane=PlaneKind.PUPIL)
        mask = dark_zone_mask(
            focal, inner_working_angle_lod=2.0, outer_working_angle_lod=7.0
        )
        out, _ = path.propagate(input_field)
        return path, dm_basis, input_field, model_field, mask, out.data

    def test_oracle_model_recovers_to_linearization_floor(self):
        # An exact model (the true field) isolates the estimator + linearization.
        path, dm_basis, input_field, _, mask, focal_data = self._setup()
        e_true = focal_data[mask]
        probes = probe_set(
            dm_basis, amplitude_nm=2.0, light=input_field.data, n_probes=4
        )
        plant = Plant.build(path, input_field, 0)
        model = _model(path, mask, input_field)
        e_hat = estimate_field_pairwise(plant, model, jnp.zeros(model.n_total), probes)
        err = float(jnp.max(jnp.abs(e_hat - e_true)))
        assert err < 0.03 * float(jnp.max(jnp.abs(e_true)))

    def test_honest_model_recovers_within_model_uncertainty(self):
        # The hardware-realistic case: the probe response is modelled on the
        # UNABERRATED pupil, so the single-shot estimate floors near the
        # aberration level (~0.09 rad here). Good enough to close the loop.
        path, dm_basis, input_field, model_field, mask, focal_data = self._setup()
        e_true = focal_data[mask]
        probes = probe_set(
            dm_basis, amplitude_nm=2.0, light=input_field.data, n_probes=4
        )
        plant = Plant.build(path, input_field, 0)
        model = _model(path, mask, model_field)
        e_hat = estimate_field_pairwise(plant, model, jnp.zeros(model.n_total), probes)
        err = float(jnp.max(jnp.abs(e_hat - e_true)))
        assert err < 0.15 * float(jnp.max(jnp.abs(e_true)))

    def test_more_flux_reduces_error(self):
        from optixstuff import Detector

        from tiptilt.maintenance import make_detector

        path, dm_basis, input_field, _, mask, focal_data = self._setup()
        e_true = focal_data[mask]
        scale = float(jnp.max(jnp.abs(e_true)))
        peak = float(jnp.max(jnp.abs(focal_data) ** 2))
        probes = probe_set(
            dm_basis, amplitude_nm=3.0, light=input_field.data, n_probes=6
        )
        model = _model(path, mask, input_field)

        def mean_error(flux):
            plant = Plant.build(
                path,
                input_field,
                0,
                detector=make_detector(
                    wavelength_nm=500.0,
                    detector_model=Detector(
                        pixel_scale_arcsec=0.01, shape=focal_data.shape
                    ),
                    flux=flux,
                    reference_peak=peak,
                ),
            )

            errs = []
            for s in range(8):
                e_hat = estimate_field_pairwise(
                    plant,
                    model,
                    jnp.zeros(model.n_total),
                    probes,
                    key=jax.random.PRNGKey(s),
                )
                errs.append(float(jnp.max(jnp.abs(e_hat - e_true))))
            return float(np.mean(errs))

        err_low = mean_error(1e5)
        err_high = mean_error(1e9)
        assert err_high < err_low  # more photons, better estimate
        assert err_high < 0.05 * scale
