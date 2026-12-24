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
from priorities import Factor, Gaussian

from tiptilt.control import DarkZoneModel
from tiptilt.sensing import (
    KalmanFieldEstimator,
    pairwise_estimate,
    probe_set,
    zwfs_reconstruct,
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


PARTS = ("re", "im")


def _learn(belief, probe, difference, sd):
    """Return what is known of the field of a pixel after one pair of frames.

    The mirror adds the field ``probe`` in one frame and its opposite in the other. The
    difference of the two is ``4 Re(conj(field) probe)`` with a noise of ``sd``.
    """
    row = 4 * jnp.stack([probe.real, probe.imag]) / sd
    seen = Factor(PARTS, jnp.zeros(2), row[None], difference[None] / sd, 0.0)
    return belief.given(seen)[0]


def _wait(belief, change, sd):
    """Return the belief after a known change of the field and an unknown one."""
    mean = belief.mean + jnp.stack([change.real, change.imag])
    root = jnp.hstack([belief.root, sd * jnp.eye(2)])
    return Gaussian(PARTS, mean, root).select(PARTS)


def _complex(key, *shape):
    real, imag = jax.random.normal(key, (2, *shape))
    return real + 1j * imag


@pytest.mark.parametrize("moves", [False, True])
def test_a_field_errs_by_what_the_belief_says(moves):
    """Fails if a stated error is not the real one, or a dark pixel stops the others.

    One pair of probes in each of 12 steps, for 40 pixels of 500 fields. The field
    rests, or it moves by a known change and by a random step of a tenth of its size.
    The first pair says nothing about one part of the field. One pixel gets no light
    from any probe and has to keep what was known before, with that error. The mean
    square of 1,000 to 460,000 errors over their stated size is 1.
    """
    scale, noise, steps, pixels = 1e-4, 3e-8, 12, 40
    keys = jax.random.split(jax.random.key(0), 3)
    probes = 1e-3 * _complex(keys[0], steps, pixels).at[:, 7].set(0.0)
    step_sd = 0.1 * scale if moves else 0.0

    def night(key):
        first, rest = jax.random.split(key)

        def step(carry, item):
            field, belief = carry
            probe, key = item
            one, two, three = jax.random.split(key, 3)
            change = scale * moves * _complex(one, pixels)
            field = field + change + step_sd * _complex(two, pixels)
            light = noise * jax.random.normal(three, (pixels,))
            difference = 4 * (field.conj() * probe).real + light
            belief = jax.vmap(_wait, (0, 0, None))(belief, change, step_sd)
            belief = jax.vmap(_learn, (0, 0, 0, None))(belief, probe, difference, noise)
            miss = belief.mean - jnp.stack([field.real, field.imag], axis=-1)
            return (field, belief), (miss, jnp.linalg.norm(belief.root, axis=-1))

        start = Gaussian(PARTS, jnp.zeros(2), scale * jnp.eye(2))
        start = jax.tree.map(lambda x: jnp.tile(x, (pixels, *[1] * x.ndim)), start)
        carry = scale * _complex(first, pixels), start
        return jax.lax.scan(step, carry, (probes, jax.random.split(rest, steps)))[1]

    miss, sd = jax.lax.map(night, jax.random.split(keys[1], 500))
    ratio, dark = (miss / sd) ** 2, jnp.arange(pixels) == 7
    np.testing.assert_allclose(jnp.sqrt(jnp.mean(ratio[:, :, ~dark])), 1, atol=0.02)
    np.testing.assert_allclose(jnp.sqrt(jnp.mean(ratio[:, :, dark])), 1, atol=0.05)
    known = scale * jnp.sqrt(1 + 0.01 * moves * jnp.arange(1, steps + 1))
    np.testing.assert_allclose(sd[0, :, 7, 0], known, rtol=1e-12)
    # Two pairs give both parts of the field, and one does not.
    assert jnp.median(sd[0, 0, ~dark].max(axis=-1)) > 0.5 * scale
    assert jnp.median(sd[0, 1, ~dark].max(axis=-1)) < 0.2 * scale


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


def test_exact_null_observation():
    """A noiseless null probe carries no information."""
    prior = KalmanFieldEstimator.init(
        1, initial_variance=1.0, process_noise=0.0, measurement_noise=0.0
    )
    after = prior.update(jnp.zeros(1, complex), jnp.zeros(1))
    np.testing.assert_array_equal(after.state, prior.state)
    np.testing.assert_array_equal(after.covariance, prior.covariance)


def test_minimum_norm_wavefront():
    """A measured sum of two equal columns splits equally."""
    got = zwfs_reconstruct(jnp.array([2.0]), jnp.zeros(1), jnp.ones((1, 2)))
    np.testing.assert_allclose(got, [1.0, 1.0], rtol=1e-12)
