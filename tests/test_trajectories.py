"""Tests for the mode-coefficient trajectory builders.

These generate the table that a ``WavefrontHistory`` plays. The statistical
assertions run a vmapped ensemble of independent trajectories, so the tolerances are
set by the ensemble size (a variance estimated from ``n`` samples scatters by
``sqrt(2/n)``), not by any discretization.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tiptilt.speckle import (
    compose_trajectories,
    creep_trajectory,
    random_walk_trajectory,
)

N_ENS = 8000


def _ensemble(builder, n_samples=N_ENS, seed=11):
    """Stack ``n_samples`` independent trajectories, shape ``(n, t, m)``."""
    keys = jax.random.split(jax.random.PRNGKey(seed), n_samples)
    return np.asarray(jax.vmap(builder)(keys))


class TestRandomWalkTrajectory:
    # Strongly correlated on purpose: the off-diagonal of a sample covariance
    # has relative standard error sqrt((s_11 s_22 + s_12^2) / n) / |s_12|, so a
    # weakly correlated pair is only testable behind a tolerance that hides a real
    # error.
    DIFFUSION = jnp.asarray([[4.0, 5.0], [5.0, 9.0]])

    def _build(self, times_s):
        return lambda key: random_walk_trajectory(
            self.DIFFUSION, key=key, times_s=times_s
        )

    def test_starts_at_the_origin(self):
        table = random_walk_trajectory(
            self.DIFFUSION,
            key=jax.random.PRNGKey(0),
            times_s=jnp.arange(0.0, 50.0, 5.0),
        )
        np.testing.assert_array_equal(np.asarray(table[0]), 0.0)

    def test_variance_grows_linearly_in_elapsed_time(self):
        times = jnp.asarray([0.0, 1.0, 4.0, 16.0])
        traj = _ensemble(self._build(times))
        for index in (1, 2, 3):
            measured = np.cov(traj[:, index, :].T)
            expected = np.asarray(self.DIFFUSION) * float(times[index])
            np.testing.assert_allclose(measured, expected, rtol=0.08)

    def test_increments_are_independent_of_the_past(self):
        """Successive increments are uncorrelated, so the walk is Markov and
        its variance accumulates rather than saturating."""
        times = jnp.asarray([0.0, 10.0, 20.0])
        traj = _ensemble(self._build(times))
        first = traj[:, 1, :] - traj[:, 0, :]
        second = traj[:, 2, :] - traj[:, 1, :]
        # Normalized to a correlation, whose standard error is 1/sqrt(n).
        scale = np.sqrt(np.outer(first.var(axis=0), second.var(axis=0)))
        cross = (first[:, :, None] * second[:, None, :]).mean(axis=0) / scale
        np.testing.assert_allclose(cross, 0.0, atol=5.0 / np.sqrt(N_ENS))

    def test_start_offset_shifts_the_whole_record(self):
        times = jnp.arange(0.0, 50.0, 5.0)
        key = jax.random.PRNGKey(2)
        base = random_walk_trajectory(self.DIFFUSION, key=key, times_s=times)
        start = jnp.asarray([3.0, -2.0])
        shifted = random_walk_trajectory(
            self.DIFFUSION, key=key, times_s=times, start_nm=start
        )
        np.testing.assert_allclose(
            np.asarray(shifted - base), np.broadcast_to(np.asarray(start), base.shape)
        )

    def test_non_uniform_spacing_scales_each_increment(self):
        times = jnp.asarray([0.0, 1.0, 101.0])
        traj = _ensemble(self._build(times))
        step = traj[:, 2, :] - traj[:, 1, :]
        np.testing.assert_allclose(
            np.cov(step.T), np.asarray(self.DIFFUSION) * 100.0, rtol=0.08
        )

    @pytest.mark.parametrize("last", [5.0, jnp.inf])
    def test_rejects_times_that_do_not_increase_to_a_finite_one(self, last):
        with pytest.raises(ValueError, match="finite and strictly increasing"):
            self._build(jnp.asarray([0.0, 10.0, last]))(jax.random.PRNGKey(0))

    def test_rejects_indefinite_diffusion(self):
        with pytest.raises(ValueError, match="semidefinite"):
            random_walk_trajectory(
                jnp.asarray([[1.0, 2.0], [2.0, 1.0]]),
                key=jax.random.PRNGKey(0),
                times_s=jnp.arange(5.0),
            )


class TestCreepTrajectory:
    RATES = jnp.asarray([0.02, -0.005])

    def test_deterministic_ramp_is_exact(self):
        times = jnp.asarray([0.0, 10.0, 250.0])
        table = creep_trajectory(self.RATES, times_s=times)
        expected = np.outer(np.asarray(times), np.asarray(self.RATES))
        np.testing.assert_allclose(np.asarray(table), expected, rtol=1e-14)

    def test_measures_elapsed_time_from_the_first_sample(self):
        times = jnp.asarray([100.0, 110.0])
        table = creep_trajectory(self.RATES, times_s=times)
        np.testing.assert_array_equal(np.asarray(table[0]), 0.0)
        np.testing.assert_allclose(
            np.asarray(table[1]), 10.0 * np.asarray(self.RATES), rtol=1e-14
        )

    def test_drawn_rates_keep_the_sign_of_the_mean(self):
        """One-sided by construction: every realization creeps the same way, so
        the composed marginal is skewed rather than symmetric."""
        times = jnp.asarray([0.0, 100.0])
        traj = _ensemble(
            lambda key: creep_trajectory(
                self.RATES, times_s=times, key=key, rate_shape=2.0
            ),
            n_samples=2000,
        )
        end = traj[:, -1, :]
        assert np.all(end[:, 0] > 0.0)
        assert np.all(end[:, 1] < 0.0)

    def test_drawn_rates_have_the_requested_mean_and_skewness(self):
        """A gamma rate of shape ``k`` has mean ``rate`` and skewness
        ``2/sqrt(k)``, so ``rate_shape`` is a direct modal-skewness knob."""
        times = jnp.asarray([0.0, 1.0])
        shape = 4.0
        traj = _ensemble(
            lambda key: creep_trajectory(
                self.RATES, times_s=times, key=key, rate_shape=shape
            ),
            n_samples=20000,
        )
        end = traj[:, -1, :]
        np.testing.assert_allclose(end.mean(axis=0), np.asarray(self.RATES), rtol=0.05)
        centered = end - end.mean(axis=0)
        skew = (centered**3).mean(axis=0) / centered.std(axis=0) ** 3
        expected = 2.0 / np.sqrt(shape)
        np.testing.assert_allclose(skew, [expected, -expected], atol=0.15)

    def test_large_shape_approaches_the_deterministic_ramp(self):
        """Fails if infinite shape leaves any spread or spoils the initial zero."""
        times = jnp.asarray([0.0, 100.0])
        table = creep_trajectory(
            self.RATES, times_s=times, key=jax.random.PRNGKey(0), rate_shape=1e8
        )
        expected = np.outer(np.asarray(times), np.asarray(self.RATES))
        np.testing.assert_allclose(np.asarray(table), expected, rtol=1e-3)

        ramp = eqx.filter_jit(creep_trajectory)
        fixed = ramp(
            self.RATES,
            times_s=times,
            key=jax.random.key(0),
            rate_shape=jnp.array(jnp.inf),
        )
        np.testing.assert_array_equal(fixed, expected)
        with pytest.raises(RuntimeError, match="rate_shape"):
            ramp(
                self.RATES,
                times_s=times,
                key=jax.random.key(0),
                rate_shape=jnp.array(jnp.nan),
            )

    def test_rate_shape_needs_a_key(self):
        with pytest.raises(ValueError, match="key"):
            creep_trajectory(self.RATES, times_s=jnp.arange(3.0), rate_shape=2.0)

    def test_rejects_non_positive_shape(self):
        with pytest.raises(ValueError, match="rate_shape"):
            creep_trajectory(
                self.RATES,
                times_s=jnp.arange(3.0),
                key=jax.random.PRNGKey(0),
                rate_shape=0.0,
            )

    def test_rejects_a_table_of_rates(self):
        """Fails if rates for two histories make one table of another shape."""
        with pytest.raises(ValueError, match="must be 1D"):
            creep_trajectory(jnp.ones((3, 2)), times_s=jnp.arange(3.0))


class TestComposeTrajectories:
    def test_sums_the_tables(self):
        times = jnp.asarray([0.0, 10.0, 20.0])
        walk = random_walk_trajectory(
            jnp.eye(2), key=jax.random.PRNGKey(0), times_s=times
        )
        creep = creep_trajectory(jnp.asarray([0.01, 0.02]), times_s=times)
        total = compose_trajectories(walk, creep)
        np.testing.assert_allclose(
            np.asarray(total), np.asarray(walk) + np.asarray(creep), rtol=1e-14
        )

    def test_rejects_mismatched_shapes(self):
        with pytest.raises(ValueError, match="shape"):
            compose_trajectories(jnp.zeros((3, 2)), jnp.zeros((3, 4)))

    def test_rejects_an_empty_call(self):
        with pytest.raises(ValueError, match="at least one"):
            compose_trajectories()
