"""Tests for the WFSC algorithm testbed (registries, scenarios, metrics)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.precision import complex_of

from tiptilt.testbed import (
    ALGORITHMS,
    Scenario,
    compute_metrics,
    dig_from_cold,
    dual_science_common_mode,
    hold_against_drift,
    one_dm_vs_two_dm,
    pointing_jitter,
    run,
    sweep,
    wfs_plus_science,
    wfs_private_aliasing,
)


class TestMetrics:
    def test_convergence_rate_and_floors(self):
        history = jnp.asarray([1.0, 0.1, 0.01, 0.001, 0.001, 0.001])
        metrics = compute_metrics(history, jnp.asarray([0.5, -0.2]))
        assert metrics.initial_contrast == 1.0
        assert metrics.final_contrast == pytest.approx(0.001)
        assert metrics.dig_factor == pytest.approx(0.001)
        assert metrics.convergence_rate < 0.0  # log10 falls per iteration
        assert metrics.stroke_rms > 0.0
        assert not metrics.saturated

    def test_stroke_cap_saturation_flag(self):
        history = jnp.asarray([1.0, 0.5])
        metrics = compute_metrics(history, jnp.asarray([2.0, 0.1]), stroke_cap_nm=1.0)
        assert metrics.saturated


@pytest.mark.float64_only(reason="wavefront control")
class TestDigScenarios:
    @pytest.mark.slow
    def test_oracle_digs_deeper_than_pairwise(self):
        scenario = dig_from_cold()
        oracle = run(scenario, "oracle-efc")
        pairwise = run(scenario, "pairwise-efc")
        assert oracle.metrics.final_contrast < pairwise.metrics.final_contrast
        assert pairwise.metrics.dig_factor < 0.5  # the honest loop still digs

    @pytest.mark.slow
    def test_two_dm_beats_one_dm_on_the_two_sided_zone(self):
        scenarios = one_dm_vs_two_dm()
        one = run(scenarios["one_dm"], "oracle-efc")
        two = run(scenarios["two_dm"], "oracle-efc")
        assert one.metrics.dig_factor > 0.3  # one DM floors
        assert two.metrics.final_contrast < 1e-3 * one.metrics.final_contrast

    @pytest.mark.slow
    def test_stroke_cap_is_enforced(self):
        scenario = dig_from_cold(stroke_cap_nm=0.05)
        result = run(scenario, "oracle-efc")
        assert float(jnp.max(jnp.abs(result.command))) <= 0.05 + 1e-12
        assert result.metrics.saturated


@pytest.mark.float64_only(reason="wavefront control")
class TestMaintainScenario:
    @pytest.mark.slow
    def test_maintenance_holds_what_open_loop_loses(self):
        scenario = hold_against_drift()
        held = run(scenario, "oracle-efc")
        lost = run(scenario, "open-loop")
        assert held.metrics.final_contrast < 0.1 * lost.metrics.final_contrast


class TestMultichannelScenarios:
    def test_wfs_plus_science_builds_in_both_precisions(self, precision):
        """Fails if splitter roundoff rejects a lossless split in either dtype."""
        scenario = wfs_plus_science(npix=16, n_steps=1)
        assert scenario.params["input_field"].data.dtype == complex_of(precision)

        other_precision = np.float32 if precision == np.float64 else np.float64
        with jax.enable_x64(other_precision == np.float64):
            other = wfs_plus_science(npix=16, n_steps=1)
        assert other.params["input_field"].data.dtype == complex_of(other_precision)

    @pytest.mark.slow
    @pytest.mark.float64_only(reason="wavefront control")
    def test_aliasing_scenario_measures_the_injection(self):
        scenario = wfs_private_aliasing()
        aliased = run(scenario, "feedforward")
        clean = run(scenario, "open-loop")
        assert float(aliased.excess["sci"][-1]) > 5.0 * float(
            clean.excess["sci"][-1] + 1e-16
        )

    @pytest.mark.slow
    @pytest.mark.float64_only(reason="wavefront control")
    def test_common_mode_rejection(self):
        scenario = dual_science_common_mode()
        held = run(scenario, "feedforward")
        lost = run(scenario, "open-loop")
        for name in held.excess:
            assert float(held.excess[name][-1]) < 0.1 * float(lost.excess[name][-1])


class TestSweep:
    @pytest.mark.slow
    @pytest.mark.float64_only(reason="wavefront control")
    def test_sweep_produces_a_metrics_table(self):
        table = sweep(
            {"dig": dig_from_cold()},
            ["oracle-efc", "oracle-strokemin", "pairwise-efc"],
        )
        assert set(table) == {
            ("dig", "oracle-efc"),
            ("dig", "oracle-strokemin"),
            ("dig", "pairwise-efc"),
        }
        for metrics in table.values():
            assert np.isfinite(metrics.final_contrast)
            assert np.isfinite(metrics.convergence_rate)

    def test_unsupported_pair_raises_by_default_and_skips_on_request(self):
        scenarios = {"maintain": Scenario("maintain")}
        with pytest.raises(ValueError, match=r"pairwise-efc.*maintain"):
            sweep(scenarios, ["pairwise-efc"])
        # skipped before any run, so the empty scenario is never touched
        assert sweep(scenarios, ["pairwise-efc"], skip_unsupported=True) == {}

    def test_unknown_algorithm_raises(self):
        with pytest.raises(KeyError, match="algorithm"):
            run(Scenario("dig"), "does-not-exist")
        assert "oracle-efc" in ALGORITHMS


_REGIME_BUILDERS = {
    "dig": lambda: dig_from_cold(n_steps=2),
    "maintain": lambda: hold_against_drift(n_steps=2),
    "multichannel": lambda: wfs_plus_science(n_steps=2),
    "pointing": lambda: pointing_jitter(n_steps=2),
}


@pytest.fixture(scope="module")
def regime_scenarios():
    with jax.enable_x64(True):
        return {name: build() for name, build in _REGIME_BUILDERS.items()}


@pytest.mark.float64_only(reason="wavefront control")
class TestRegimeSupport:
    """A run labelled with an algorithm either honors it or refuses."""

    @pytest.mark.parametrize("regime", list(_REGIME_BUILDERS))
    @pytest.mark.parametrize("algorithm", list(ALGORITHMS))
    def test_every_pair_runs_or_refuses(self, regime_scenarios, regime, algorithm):
        scenario = regime_scenarios[regime]
        supported = regime in ALGORITHMS[algorithm].get("regimes", ("dig",))
        if supported:
            assert np.isfinite(run(scenario, algorithm).metrics.final_contrast)
        else:
            with pytest.raises(ValueError, match="not supported"):
                run(scenario, algorithm)

    @pytest.mark.parametrize("regime", ["maintain", "multichannel", "pointing"])
    def test_open_loop_differs_from_the_closed_algorithm(
        self, regime_scenarios, regime
    ):
        # Pins that the runner reads the gain: a runner that ignored it would
        # give open-loop and the closed loop the same history.
        closed = {
            "maintain": "oracle-efc",
            "multichannel": "feedforward",
            "pointing": "lowfs-integrator",
        }[regime]
        scenario = regime_scenarios[regime]
        with jax.enable_x64(True):
            open_loop = np.asarray(run(scenario, "open-loop").history)
            loop = np.asarray(run(scenario, closed).history)
        assert not np.allclose(open_loop, loop, rtol=1e-3, atol=0.0)

    def test_ignored_algorithm_on_maintain_raises(self, regime_scenarios):
        with pytest.raises(ValueError, match=r"pairwise-efc.*maintain"):
            run(regime_scenarios["maintain"], "pairwise-efc")

    def test_registration_without_regimes_means_dig_only(self, regime_scenarios):
        ALGORITHMS["custom"] = {
            "estimator": ALGORITHMS["oracle-efc"]["estimator"],
            "controller": "efc",
            "gain": None,
        }
        try:
            run(regime_scenarios["dig"], "custom")
            with pytest.raises(ValueError, match="custom"):
                run(regime_scenarios["maintain"], "custom")
        finally:
            del ALGORITHMS["custom"]

    def test_every_dig_algorithm_gives_a_distinct_history(self):
        # A dig runner that ignored the estimator or the controller would make
        # two of these coincide. Three steps: the predictive law matches EFC
        # on the first two, and pairwise differs from oracle EFC by 1e-3.
        names = [
            n for n in ALGORITHMS if "dig" in ALGORITHMS[n].get("regimes", ("dig",))
        ]
        assert len(names) >= 6  # five laws plus open-loop
        with jax.enable_x64(True):
            scenario = dig_from_cold(n_steps=3)
            histories = {n: np.asarray(run(scenario, n).history) for n in names}
        for i, first in enumerate(names):
            for second in names[i + 1 :]:
                assert not np.allclose(
                    histories[first], histories[second], rtol=1e-4, atol=0.0
                ), (first, second)

    @pytest.mark.parametrize("regimes", ["dig", ["dig"], ("digg",), ("dig", "x"), None])
    def test_malformed_regimes_raise_naming_the_valid_ones(
        self, regime_scenarios, regimes
    ):
        ALGORITHMS["custom"] = {
            "estimator": ALGORITHMS["oracle-efc"]["estimator"],
            "controller": "efc",
            "gain": None,
            "regimes": regimes,
        }
        try:
            with pytest.raises(ValueError, match=r"custom.*multichannel"):
                run(regime_scenarios["dig"], "custom")
            with pytest.raises(ValueError, match="custom"):
                sweep(
                    {"dig": regime_scenarios["dig"]},
                    ["custom"],
                    skip_unsupported=True,
                )
        finally:
            del ALGORITHMS["custom"]

    def test_sweep_skip_unsupported_drops_the_pair(self, regime_scenarios):
        table = sweep(
            {"maintain": regime_scenarios["maintain"]},
            ["oracle-efc", "pairwise-efc"],
            skip_unsupported=True,
        )
        assert set(table) == {("maintain", "oracle-efc")}
        with pytest.raises(ValueError, match="pairwise-efc"):
            sweep(
                {"maintain": regime_scenarios["maintain"]},
                ["oracle-efc", "pairwise-efc"],
            )


@pytest.mark.float64_only(reason="wavefront control")
class TestUserExtension:
    @pytest.mark.slow
    def test_actuator_dm_scenario_runs_in_actuator_space(self):
        from tiptilt.dm import DeformableMirror  # noqa: F401 (the device path)

        scenario = dig_from_cold(npix=24, actuator_dm=True)
        result = run(scenario, "oracle-efc")
        # Actuator-space command vector; digs to the fitting-error floor.
        assert result.command.shape[0] > 50  # many actuators, not 8 modes
        assert result.metrics.dig_factor < 0.1

    @pytest.mark.slow
    def test_user_registered_controller_via_a_callable_builder(self):
        """The extension point: register a CUSTOM stateful control law and
        run it against the same scenarios and metrics."""
        import equinox as eqx
        import jax.numpy as jnp

        from tiptilt.control import AbstractController, EFCController

        class LeakyIntegratorEFC(AbstractController):
            """EFC with a leaky-integrator memory (a genuinely stateful law)."""

            efc: EFCController
            accumulated: jnp.ndarray
            leak: float = eqx.field(static=True)

            def command_delta(self, estimate):
                _, raw = self.efc.command_delta(estimate)
                delta = raw - self.leak * self.accumulated
                new_self = eqx.tree_at(
                    lambda c: c.accumulated, self, self.accumulated + delta
                )
                return new_self, delta

        def build_leaky(model, params, gain):
            return LeakyIntegratorEFC(
                efc=EFCController.build(
                    model, gain=gain, regularization=params["regularization"]
                ),
                accumulated=jnp.zeros(model.n_total),
                leak=0.02,
            )

        ALGORITHMS["leaky-efc"] = {
            "estimator": ALGORITHMS["oracle-efc"]["estimator"],
            "controller": build_leaky,
            "gain": None,
        }
        try:
            result = run(dig_from_cold(), "leaky-efc")
            assert result.metrics.dig_factor < 0.1  # the custom law digs
        finally:
            del ALGORITHMS["leaky-efc"]
