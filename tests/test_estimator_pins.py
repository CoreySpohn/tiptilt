"""Contrast histories of the three loop drivers against stored references.

Each driver runs the estimators (oracle, pairwise or Kalman) on its own
path: ``close_dark_hole``, ``maintain_dark_hole`` and the testbed's ``run``.
The smallest scenarios exercise each estimator on each driver, and the
histories are compared with the references in ``data/estimator_histories.npz``
(float64 lane; the file also holds the stroke-capped command of the testbed
dig). The loops are deterministic, so the only freedom is the XLA reduction
order of the dark-zone sums and the least-squares solves.

Bound: ``ulps(N_ULPS, peak)`` with ``peak`` the largest contrast of the
history, for the oracle and pairwise paths. The references were made on the Mac
CPU build, where a rerun matches them exactly; ``N_ULPS`` is a stated allowance
for the reduction order of another XLA build (the Linux runner). The Kalman
update amplifies that round-off: on the Linux runner the dig history moved by
1.4e-7 relative by its fourth step, and the maintained Kalman history by 1.6e-7
(0.267 of the earlier bound of 6e-7), so the Kalman paths are held to
``KALMAN_RTOL``, four times the larger measurement. For the oracle and pairwise
paths the Linux difference was at most 0.267 of ``N_ULPS`` on the same run.
Every key is checked before the test fails, and the failure lists each key with
its worst difference.

Two keys were re-baselined when the loops took a ``Plant``: ``maintain_pairwise``
and ``maintain_kalman``. Before, ``maintain_dark_hole`` handed the estimator a
model whose path carried the drift screen, so the probe images were modeled
with the design field propagated through the drifted path, a model that does
not exist in the design. Now the model stays on the undrifted design path and
only the plant drifts, so the probe model no longer sees the drift and the
estimate, hence the control history, moves (by about 3e-4 and 1e-3 of peak).
Every other key, including the maintained oracle history and all digs, is
unchanged bit for bit.

Regenerate with ``TIPTILT_REGEN_GOLDEN=1``.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import PeakRtol, PeakUlps, stored_reference

from tiptilt import Plant
from tiptilt.control import (
    DarkZoneModel,
    EFCController,
    MatrixFreeEFCController,
    close_dark_hole,
)
from tiptilt.maintenance import maintain_dark_hole
from tiptilt.sensing import KalmanEstimator, OracleEstimator, PairwiseEstimator
from tiptilt.testbed import (
    ALGORITHMS,
    dig_from_cold,
    hold_against_drift,
    one_dm_vs_two_dm,
    run,
)

GOLDEN = Path(__file__).parent / "data" / "estimator_histories.npz"
N_ULPS = 64
KALMAN_RTOL = 6.5e-7  # tol: algorithm, 4x the Linux-vs-macOS Kalman drift (1.6e-7)

pytestmark = pytest.mark.float64_only(reason="wavefront control")


def _close(p, estimator, *, matrix_free=False, detector=None, key=None):
    """The dig scenario through ``close_dark_hole``: ``(command, history)``.

    Estimated loops build the controller and the estimator on the design
    field (``model_field``); the oracle builds on the true field.
    """
    design = p["model_field"] if estimator != "oracle" else p["input_field"]
    model = DarkZoneModel.build(
        p["path"],
        p["dm_indices"],
        p["mask"],
        jacobian_field=design,
        materialize_jacobian=not matrix_free,
    )
    if matrix_free:
        controller = MatrixFreeEFCController.build(
            model,
            gain=p["gain"],
            regularization=p["regularization"],
            max_iterations=300,
            tol=1e-9,
        )
    else:
        controller = EFCController.build(
            model, gain=p["gain"], regularization=p["regularization"]
        )
    plant = Plant.build(p["path"], p["input_field"], p["dm_indices"], detector=detector)
    if estimator == "oracle":
        sensor = OracleEstimator()
    elif estimator == "pairwise":
        sensor = PairwiseEstimator(
            tuple(p["probes"]), regularization=p["regularization"]
        )
    else:
        sensor = KalmanEstimator.build(model, probes=p["probes"])
    return close_dark_hole(
        plant, model, controller, sensor, n_steps=p["n_steps"], key=key
    )


def _histories():
    out = {}
    dig = dig_from_cold(n_steps=4)
    p = dig.params
    for name in ("oracle", "pairwise", "kalman"):
        _, history = _close(p, name)
        out[f"close_{name}"] = np.asarray(history)
    for algorithm in ("oracle-efc", "pairwise-efc", "kalman-efc"):
        result = run(dig, algorithm)
        out[f"testbed_{algorithm}"] = np.asarray(result.history)
    out["testbed_command"] = np.asarray(run(dig, "oracle-efc").command)
    hold = hold_against_drift(n_steps=4)
    out.update(_maintained(hold.params, dig.params["probes"]))
    return out


def _maintained(q, probes):
    """The maintenance scenario through ``maintain_dark_hole`` for each estimator.

    The model is linearized at the held command, on the true field for the
    oracle and on the design field for the estimated loops.
    """
    out = {}
    for name in ("oracle", "pairwise", "kalman"):
        model = DarkZoneModel.build(
            q["path"],
            q["dm_indices"],
            q["mask"],
            jacobian_field=q["input_field"],
            operating_point=q["command0"],
        )
        controller = EFCController.build(
            model, gain=q["gain"], regularization=q["regularization"]
        )
        plant = Plant.build(
            q["path"],
            q["input_field"],
            q["dm_indices"],
            drift=q["drift"],
            drift_stage=q["drift_stage"],
        )
        if name == "oracle":
            sensor = OracleEstimator()
        elif name == "pairwise":
            sensor = PairwiseEstimator(
                tuple(probes), regularization=q["regularization"]
            )
        else:
            sensor = KalmanEstimator.build(model, probes=probes, process_noise=1e-10)
        _, history = maintain_dark_hole(
            plant,
            model,
            controller,
            sensor,
            n_steps=q["n_steps"],
            dt_s=q["dt_s"],
            command0=q["command0"],
        )
        out[f"maintain_{name}"] = np.asarray(history)
    return out


def _bound(key):
    return PeakRtol(KALMAN_RTOL) if "kalman" in key else PeakUlps(N_ULPS)


def test_driver_histories_match_stored_references():
    """Fails if any driver's estimator path changes its contrast history."""
    got = _histories()
    stored_reference(GOLDEN, None, got, _bound, "TIPTILT_REGEN_GOLDEN")
    stored = np.load(GOLDEN)
    # the references must not be trivially flat
    assert float(jnp.min(jnp.asarray(stored["close_oracle"]))) < float(
        stored["close_oracle"][0]
    )


@pytest.mark.parametrize("estimator", ["oracle", "kalman", None])
def test_maintenance_refuses_an_estimator_that_is_not_an_object(estimator):
    """Fails if a string estimator is accepted by the maintenance driver."""
    q = hold_against_drift(n_steps=2).params
    model = DarkZoneModel.build(
        q["path"], q["dm_indices"], q["mask"], jacobian_field=q["input_field"]
    )
    controller = EFCController.build(
        model, gain=q["gain"], regularization=q["regularization"]
    )
    plant = Plant.build(
        q["path"],
        q["input_field"],
        q["dm_indices"],
        drift=q["drift"],
        drift_stage=q["drift_stage"],
    )
    with pytest.raises(TypeError, match="AbstractEstimator"):
        maintain_dark_hole(
            plant,
            model,
            controller,
            estimator,
            n_steps=2,
            dt_s=q["dt_s"],
        )


def test_testbed_pairwise_without_probes_raises_value_error():
    """Fails if a missing probe set surfaces as a KeyError."""
    scenario = dig_from_cold(n_steps=2)
    del scenario.params["probes"]
    with pytest.raises(ValueError, match="requires probes"):
        run(scenario, "pairwise-efc")


def test_testbed_spec_places_the_probes_on_the_first_mirror():
    """Fails if the testbed stops placing its probes on the model's first mirror."""
    scenario = dig_from_cold(n_steps=2)
    p = scenario.params
    model = DarkZoneModel.build(
        p["path"], p["dm_indices"], p["mask"], jacobian_field=p["input_field"]
    )
    estimator = ALGORITHMS["pairwise-efc"]["estimator"](scenario, model)(p)
    assert len(estimator.probes) == len(p["probes"])
    for stacked, probe in zip(estimator.probes, p["probes"], strict=True):
        np.testing.assert_array_equal(np.asarray(stacked), np.asarray(probe))


def test_testbed_spec_accepts_stacked_probes_on_the_second_mirror():
    """Fails if stacked probes are re-embedded or bare probes miss the first mirror."""
    scenario = one_dm_vs_two_dm(n_steps=1)["two_dm"]
    p = scenario.params
    model = DarkZoneModel.build(
        p["path"],
        p["dm_indices"],
        p["mask"],
        jacobian_field=p["input_field"],
        materialize_jacobian=False,
    )
    first, second = model.indices
    bare = p["probes"][0]
    stacked = tuple(model.embed_command(probe, second) for probe in p["probes"][1:])
    p["probes"] = (*stacked, bare)

    estimator = ALGORITHMS["pairwise-efc"]["estimator"](scenario, model)(p)
    expected = (*stacked, model.embed_command(bare, first))
    for got, want in zip(estimator.probes, expected, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
