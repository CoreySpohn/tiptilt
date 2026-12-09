"""The plant owns the truth: measurement access, drift and the plant-model pairing."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.epoch import Epoch
from optixstuff import FocalResponse
from physicaloptix import Field

from tiptilt import Plant, testbed
from tiptilt.control import DarkZoneModel, EFCController, close_dark_hole
from tiptilt.maintenance import maintain_dark_hole, maintained_residual_field
from tiptilt.plant import _coefficients_of
from tiptilt.sensing import (
    AbstractEstimator,
    KalmanEstimator,
    OracleEstimator,
    PairwiseEstimator,
    probe_measurement,
)
from tiptilt.speckle import TabulatedSpeckleField
from tiptilt.testbed import dig_from_cold, hold_against_drift, one_dm_vs_two_dm, run

pytestmark = pytest.mark.float64_only(reason="wavefront control")


class FieldlessPlant(Plant):
    """A plant whose true field cannot be read, only measured."""

    def field(self, command):
        raise AssertionError("an honest estimator read the true field")


def _dig_objects(plant_cls=Plant):
    p = dig_from_cold(n_steps=3).params
    model = DarkZoneModel.build(
        p["path"],
        p["dm_indices"],
        p["mask"],
        jacobian_field=p["model_field"],
    )
    plant = plant_cls.build(p["path"], p["input_field"], p["dm_indices"])
    return p, model, plant


def _maintain_objects():
    q = hold_against_drift(n_steps=3).params
    model = DarkZoneModel.build(
        q["path"],
        q["dm_indices"],
        q["mask"],
        jacobian_field=q["input_field"],
        operating_point=q["command0"],
    )
    plant = Plant.build(
        q["path"],
        q["input_field"],
        q["dm_indices"],
        drift=q["drift"],
        drift_stage=q["drift_stage"],
    )
    return q, model, plant


@pytest.mark.parametrize("estimator", ["pairwise", "kalman"])
def test_a_non_oracle_estimator_measures_only_through_intensity(estimator):
    """Fails if a probing estimator reads the plant's true field.

    The plant here raises from ``field``; the estimators must still run, which
    proves they reach the truth only through ``intensity``.
    """
    p, model, plant = _dig_objects(FieldlessPlant)
    probes = tuple(p["probes"])
    if estimator == "pairwise":
        sensor = PairwiseEstimator(probes)
    else:
        sensor = KalmanEstimator.build(model, probes=probes)
    command = jnp.zeros(model.n_total)
    sensor, e_hat = sensor.estimate(model, command, plant)
    assert e_hat.shape == (int(jnp.sum(model.mask)),)
    with pytest.raises(AssertionError, match="true field"):
        OracleEstimator().estimate(model, command, plant)


def test_the_oracle_holds_nothing():
    """Fails if the oracle regains a field of its own."""
    assert jax.tree.leaves(OracleEstimator()) == []


def test_intensity_is_the_modulus_squared_of_the_field_through_the_detector():
    """Fails if the plant's measurement departs from its true field."""
    _p, model, plant = _dig_objects()
    command = 0.1 * jnp.ones(model.n_total)
    np.testing.assert_array_equal(
        np.asarray(plant.intensity(command)),
        np.asarray(jnp.abs(plant.field(command)) ** 2),
    )
    noisy = Plant.build(
        plant.path,
        plant.input_field,
        plant.indices,
        detector=lambda image, key: image + 1.0,
    )
    np.testing.assert_array_equal(
        np.asarray(noisy.intensity(command, key=jax.random.key(0))),
        np.asarray(jnp.abs(plant.field(command)) ** 2 + 1.0),
    )


def test_at_advances_only_the_plants_drift_screen():
    """Fails if advancing the drift touches the original plant or the model."""
    q, model, plant = _maintain_objects()
    later = plant.at(0.0)
    screen = later.path.stages[q["drift_stage"]].op.command
    assert float(jnp.max(jnp.abs(screen))) > 0.0
    assert (
        float(jnp.max(jnp.abs(plant.path.stages[q["drift_stage"]].op.command))) == 0.0
    )
    assert (
        float(jnp.max(jnp.abs(model.path.stages[q["drift_stage"]].op.command))) == 0.0
    )
    still = Plant.build(q["path"], q["input_field"], q["dm_indices"])
    assert still.at(1.0) is still


def test_with_drift_sets_the_drift_screen_and_leaves_the_plant():
    """Fails if with_drift misses the drift screen or mutates the original."""
    q, _, plant = _maintain_objects()
    stage = q["drift_stage"]
    coefficients = jnp.arange(1.0, plant.path.stages[stage].op.command.size + 1.0)
    drifted = plant.with_drift(coefficients)
    np.testing.assert_array_equal(
        np.asarray(drifted.path.stages[stage].op.command), np.asarray(coefficients)
    )
    assert float(jnp.max(jnp.abs(plant.path.stages[stage].op.command))) == 0.0


class _Spy(AbstractEstimator):
    """Logs the drift screens the model and the plant carry, then delegates."""

    inner: AbstractEstimator
    log: list = eqx.field(static=True)

    def estimate(self, model, command, plant, *, key=None):
        self.log.append(
            (
                np.asarray(model.path.stages[0].op.command),
                np.asarray(plant.path.stages[0].op.command),
            )
        )
        inner, e_hat = self.inner.estimate(model, command, plant, key=key)
        return eqx.tree_at(lambda spy: spy.inner, self, inner), e_hat


@pytest.mark.parametrize("estimator", ["pairwise", "kalman"])
def test_maintenance_keeps_the_probe_model_on_the_undrifted_design(estimator):
    """Fails if a probing estimator in the maintenance loop sees the drift.

    The estimator is handed the design model unchanged, so its probe model (the
    design field through the design path) carries the undrifted drift screen
    while the plant carries the drifted one. Before the plant owned the truth,
    the driver handed the estimator a model view with the drift screen
    advanced, so the probe model was propagated through the drifted path.
    """
    q, model, plant = _maintain_objects()
    probes = tuple(dig_from_cold(n_steps=1).params["probes"])
    inner = (
        PairwiseEstimator(probes)
        if estimator == "pairwise"
        else KalmanEstimator.build(model, probes=probes)
    )
    log = []
    maintain_dark_hole(
        plant,
        model,
        EFCController.build(model, gain=q["gain"], regularization=q["regularization"]),
        _Spy(inner, log),
        n_steps=3,
        dt_s=q["dt_s"],
        command0=q["command0"],
    )
    assert len(log) == 3
    for design_screen, true_screen in log:
        np.testing.assert_array_equal(design_screen, 0.0)
        assert float(np.max(np.abs(true_screen))) > 0.0


def test_probe_field_does_not_depend_on_the_drift():
    """Fails if the probe model changes when the plant drifts."""
    q, model, plant = _maintain_objects()
    probe = dig_from_cold(n_steps=1).params["probes"][0]
    command = q["command0"]
    still, _ = probe_measurement(plant, model, command, probe)
    drifted, _ = probe_measurement(plant.at(0.0), model, command, probe)
    np.testing.assert_array_equal(np.asarray(still), np.asarray(drifted))
    # the measured difference image does see the drift
    _, diff_still = probe_measurement(plant, model, command, probe)
    _, diff_drifted = probe_measurement(plant.at(0.0), model, command, probe)
    assert float(jnp.max(jnp.abs(diff_still - diff_drifted))) > 0.0


def test_drivers_refuse_a_plant_that_does_not_fit_the_model():
    """Fails if a plant with another command layout or focal grid is accepted."""
    p, model, plant = _dig_objects()
    controller = EFCController.build(model, gain=0.5, regularization=1e-8)
    other = hold_against_drift(n_steps=1).params
    wrong_layout = Plant.build(other["path"], other["input_field"], (0, 1))
    with pytest.raises(ValueError, match="split the stacked command"):
        close_dark_hole(wrong_layout, model, controller, OracleEstimator(), n_steps=1)
    small = DarkZoneModel.build(
        p["path"],
        p["dm_indices"],
        jnp.pad(p["mask"], 1, constant_values=True),
        jacobian_field=p["model_field"],
        materialize_jacobian=False,
    )
    with pytest.raises(ValueError, match="focal grid"):
        close_dark_hole(plant, small, controller, OracleEstimator(), n_steps=1)
    with pytest.raises(TypeError, match="Plant"):
        close_dark_hole(model, model, controller, OracleEstimator(), n_steps=1)


def test_a_drift_law_needs_its_stage():
    """Fails if a plant accepts a drift law without the stage that carries it."""
    q = hold_against_drift(n_steps=1).params
    with pytest.raises(ValueError, match="together"):
        Plant.build(q["path"], q["input_field"], 1, drift=q["drift"])
    with pytest.raises(TypeError, match="PhaseScreen"):
        Plant.build(q["path"], q["input_field"], 1, drift=q["drift"], drift_stage=2)


def test_a_plain_drift_callable_comes_back_unchanged():
    """Fails if ``_coefficients_of`` wraps a callable that has no ``coefficients``.

    The maintained-residual driver tells a drift field from a plain callable by
    identity (``eps_of is drift``) and runs the callable on the host, one float
    at a time, because it need not trace. Truth: a plain function and a callable
    object are returned as the very same object, and an object with a
    ``coefficients`` method is wrapped in a new callable that reads the method
    at the object's own clock. Exact.
    """

    def law(time_d):
        return jnp.zeros(2) + time_d

    class Callable:
        def __call__(self, time_d):
            return jnp.zeros(2)

    instance = Callable()

    class DriftField:
        def elapsed_s(self, time_d):
            return 86400.0 * time_d

        def coefficients(self, *, elapsed_s):
            return jnp.asarray([elapsed_s, 2.0 * elapsed_s])

    field = DriftField()
    assert _coefficients_of(law) is law
    assert _coefficients_of(instance) is instance
    wrapped = _coefficients_of(field)
    assert wrapped is not field
    np.testing.assert_array_equal(wrapped(1.0), [86400.0, 172800.0])


def test_embed_command_places_a_mirror_and_refuses_a_stranger():
    """Fails if a single mirror's coefficients land on the wrong mirror."""
    scenario = one_dm_vs_two_dm(n_steps=1)["two_dm"].params
    model = DarkZoneModel.build(
        scenario["path"],
        scenario["dm_indices"],
        scenario["mask"],
        jacobian_field=scenario["input_field"],
        materialize_jacobian=False,
    )
    n = model.n_total // 2
    coefficients = jnp.arange(1.0, n + 1)
    first = model.embed_command(coefficients, 0)
    second = model.embed_command(coefficients, 2)
    np.testing.assert_array_equal(np.asarray(first[:n]), np.asarray(coefficients))
    np.testing.assert_array_equal(np.asarray(first[n:]), 0.0)
    np.testing.assert_array_equal(np.asarray(second[n:]), np.asarray(coefficients))
    np.testing.assert_array_equal(np.asarray(second[:n]), 0.0)
    with pytest.raises(ValueError, match="not one of the model's mirrors"):
        model.embed_command(coefficients, 1)
    with pytest.raises(ValueError, match="coefficients"):
        model.embed_command(coefficients[:-1], 0)


def test_maintained_residual_field_refuses_a_plant_without_a_drift_law():
    """Fails if the drift-law guard is dropped (it would be an AttributeError)."""
    _q, model, _plant = _maintain_objects()
    still = Plant.build(_q["path"], _q["input_field"], _q["dm_indices"])
    controller = EFCController.build(model, gain=0.5, regularization=1e-8)
    with pytest.raises(ValueError, match="drift law"):
        maintained_residual_field(
            still,
            model,
            controller,
            OracleEstimator(),
            n_steps=2,
            dt_s=10.0,
            epoch=None,
        )


def _tabulated_drift_loop():
    q, model, _plant = _maintain_objects()
    epoch = Epoch(2451545.0)
    dt_s = q["dt_s"]
    n_modes = q["path"].stages[q["drift_stage"]].op.command.size
    focal, _ = q["path"].propagate(q["input_field"])
    response = FocalResponse(
        focal.data,
        jnp.zeros((n_modes, *focal.data.shape), dtype=focal.data.dtype),
        focal.grid,
        q["input_field"].energy(),
        focal.grid.frame.reference_wavelength_nm,
        wavelength_law="opd",
    )
    modes = np.arange(1.0, n_modes + 1.0)
    eps_table = np.stack([0.125 * modes, 0.25 * modes[::-1]])
    # At epoch_d == 0, a dependency bug gives Python-float times a complex dtype.
    drift = TabulatedSpeckleField(
        response, [-0.5 * dt_s, 1.5 * dt_s], eps_table, epoch=epoch, epoch_d=1.0
    )
    plant = Plant.build(
        q["path"],
        q["input_field"],
        q["dm_indices"],
        drift=drift,
        drift_stage=q["drift_stage"],
    )
    controller = EFCController.build(model, gain=0.5, regularization=1e-8)
    loop = (plant, model, controller, OracleEstimator())
    return drift, loop, dt_s


def test_maintained_residual_field_refuses_a_drift_on_another_epoch():
    """Fails if an epoch mismatch is accepted or the error omits the remedy."""
    drift, loop, dt_s = _tabulated_drift_loop()
    with pytest.raises(ValueError, match=r"Omit epoch \(it defaults to plant\.drift"):
        maintained_residual_field(
            *loop,
            n_steps=2,
            dt_s=dt_s,
            epoch=Epoch(drift.epoch.jd1 + 1.0),
            epoch_d=drift.epoch_d,
        )


def test_maintained_residual_field_accepts_the_drift_epoch_split_differently():
    """Fails if the same instant with another jd1/jd2 split counts as a mismatch."""
    drift, loop, dt_s = _tabulated_drift_loop()
    same_instant = Epoch(drift.epoch.jd1 - 0.5, drift.epoch.jd2 + 0.5)
    residual, _ = maintained_residual_field(
        *loop, n_steps=2, dt_s=dt_s, epoch=same_instant, epoch_d=drift.epoch_d
    )
    assert residual.epoch == drift.epoch


def test_maintained_residual_field_reads_the_drift_on_its_clock():
    """Fails if either frame interpolates the drift at the wrong time."""
    drift, loop, dt_s = _tabulated_drift_loop()
    residual, _ = maintained_residual_field(
        *loop, n_steps=2, dt_s=dt_s, epoch=drift.epoch, epoch_d=drift.epoch_d
    )
    first_knot, last_knot = np.asarray(drift.times_s)
    first_row, last_row = np.asarray(drift.eps_table)
    weights = (np.array([0.0, dt_s]) - first_knot) / (last_knot - first_knot)
    expected = first_row + weights[:, None] * (last_row - first_row)

    assert residual.epoch == drift.epoch
    # tol: adding the elapsed days to epoch_d rounds before subtracting it again.
    np.testing.assert_allclose(
        residual.eps_table[:, : first_row.size], expected, rtol=1e-12
    )


def test_maintained_residual_field_defaults_to_the_drift_epoch():
    """Fails if omitting the epoch changes the drift clock or requires an epoch."""
    drift, loop, dt_s = _tabulated_drift_loop()
    kwargs = dict(n_steps=2, dt_s=dt_s, epoch_d=drift.epoch_d)
    residual, _ = maintained_residual_field(*loop, **kwargs)
    explicit, _ = maintained_residual_field(*loop, **kwargs, epoch=drift.epoch)

    assert residual.epoch == drift.epoch
    np.testing.assert_array_equal(residual.eps_table, explicit.eps_table)


def test_maintained_residual_field_defaults_epoch_d_with_the_epoch():
    """Fails if omitting both clock arguments does not read the drift's own clock."""
    drift, loop, dt_s = _tabulated_drift_loop()
    defaulted, _ = maintained_residual_field(*loop, n_steps=2, dt_s=dt_s)
    explicit, _ = maintained_residual_field(
        *loop, n_steps=2, dt_s=dt_s, epoch=drift.epoch, epoch_d=drift.epoch_d
    )
    np.testing.assert_array_equal(defaulted.eps_table, explicit.eps_table)


def test_maintained_residual_field_needs_an_epoch_for_a_plain_drift():
    """Fails if omitting the epoch for a plain callable does not raise ValueError."""
    q, model, plant = _maintain_objects()
    controller = EFCController.build(model, gain=0.5, regularization=1e-8)
    with pytest.raises(ValueError, match="epoch"):
        maintained_residual_field(
            plant, model, controller, OracleEstimator(), n_steps=2, dt_s=q["dt_s"]
        )


def test_maintained_residual_field_ignores_an_epoch_on_a_plain_drift():
    """Fails if a plain callable's unrelated epoch triggers the field's check."""
    q, model, _plant = _maintain_objects()

    class Drift:
        epoch = Epoch(2451546.0)

        def __call__(self, time_d):
            return q["drift"](time_d)

    plant = Plant.build(
        q["path"],
        q["input_field"],
        q["dm_indices"],
        drift=Drift(),
        drift_stage=q["drift_stage"],
    )
    controller = EFCController.build(model, gain=0.5, regularization=1e-8)
    epoch = Epoch(2451545.0)
    residual, _ = maintained_residual_field(
        plant,
        model,
        controller,
        OracleEstimator(),
        n_steps=2,
        dt_s=q["dt_s"],
        epoch=epoch,
        epoch_d=1.0,
    )
    assert residual.epoch == epoch


def test_maintained_residual_field_type_checks_before_reading_the_plant():
    """Fails if a wrong first argument gives AttributeError instead of TypeError."""
    _q, model, _plant = _maintain_objects()
    controller = EFCController.build(model, gain=0.5, regularization=1e-8)
    with pytest.raises(TypeError, match="Plant"):
        maintained_residual_field(
            model,
            model,
            controller,
            OracleEstimator(),
            n_steps=2,
            dt_s=10.0,
            epoch=None,
        )


def test_a_plant_checks_its_drift_pairing_when_built_directly():
    """Fails if constructing Plant without build skips the structural checks."""
    _q, _model, plant = _maintain_objects()
    with pytest.raises(ValueError, match="together"):
        Plant(
            path=plant.path,
            input_field=plant.input_field,
            indices=plant.indices,
            split_points=plant.split_points,
            drift=plant.drift,
        )


def test_a_detector_plant_without_a_key_names_the_missing_key():
    """Fails if a missing key reaches JAX as split(None)."""
    p, model, _plant = _dig_objects()
    plant = Plant.build(
        p["path"],
        p["input_field"],
        p["dm_indices"],
        detector=lambda image, key: image,
    )
    with pytest.raises(ValueError, match="pass key"):
        plant.intensity(jnp.zeros(model.n_total))
    with pytest.raises(ValueError, match="pass key"):
        probe_measurement(plant, model, jnp.zeros(model.n_total), p["probes"][0])


def test_close_dark_hole_refuses_a_drifting_plant():
    """Fails if a dig silently scores a plant whose drift it never advances."""
    _q, model, plant = _maintain_objects()
    controller = EFCController.build(model, gain=0.5, regularization=1e-8)
    with pytest.raises(ValueError, match="maintain_dark_hole"):
        close_dark_hole(plant, model, controller, OracleEstimator(), n_steps=1)


def test_probe_sets_are_checked_at_construction():
    """Fails if an empty or mis-sized probe set waits for the first estimate."""
    _p, model, _plant = _dig_objects()
    with pytest.raises(ValueError, match="at least one probe"):
        PairwiseEstimator(())
    with pytest.raises(ValueError, match="at least one probe"):
        KalmanEstimator.build(model, probes=())
    with pytest.raises(ValueError, match="stacked command of length"):
        KalmanEstimator.build(model, probes=(jnp.zeros(model.n_total + 1),))


def test_maintain_scenario_builds_its_model_on_the_model_field(monkeypatch):
    """Fails if the testbed maintain runner ignores a scenario's model_field."""
    scenario = hold_against_drift(n_steps=2)
    design = Field(
        data=scenario.params["input_field"].data * 0.5,
        grid=scenario.params["input_field"].grid,
        plane=scenario.params["input_field"].plane,
    )
    scenario.params["model_field"] = design
    seen = []
    real = testbed.maintain_dark_hole

    def spy(plant, model, *args, **kwargs):
        seen.append(model)
        return real(plant, model, *args, **kwargs)

    monkeypatch.setattr(testbed, "maintain_dark_hole", spy)
    run(scenario, "oracle-efc")
    assert jnp.array_equal(seen[0].design_field.data, design.data)
    assert not jnp.array_equal(
        seen[0].design_field.data, scenario.params["input_field"].data
    )


def test_testbed_refuses_a_stale_probe_dm():
    """Fails if a scenario's removed probe_dm key is silently ignored."""
    scenario = dig_from_cold(n_steps=1)
    scenario.params["probe_dm"] = 0
    with pytest.raises(ValueError, match="probe_dm"):
        run(scenario, "pairwise-efc")
