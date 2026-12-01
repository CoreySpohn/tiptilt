"""Contrast histories of the three loop drivers against stored references.

Each driver builds its estimator (oracle, pairwise or Kalman) on its own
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
1.4e-7 relative by its fourth step, so the Kalman paths are held to
``KALMAN_RTOL``, four times that measurement. Every key is checked before the
test fails, and the failure lists each key with its worst difference.

Regenerate with ``TIPTILT_REGEN_GOLDEN=1``.
"""

from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import PeakRtol, PeakUlps, stored_reference

from tiptilt.control import (
    DarkZoneModel,
    EFCController,
    MatrixFreeEFCController,
    close_dark_hole,
)
from tiptilt.maintenance import maintain_dark_hole
from tiptilt.sensing import KalmanEstimator, OracleEstimator, PairwiseEstimator
from tiptilt.testbed import ALGORITHMS, dig_from_cold, hold_against_drift, run

GOLDEN = Path(__file__).parent / "data" / "estimator_histories.npz"
N_ULPS = 64
KALMAN_RTOL = 6e-7  # tol: algorithm, 4x the Linux-vs-macOS Kalman drift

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
            jacobian_field=design,
            gain=p["gain"],
            regularization=p["regularization"],
            max_iterations=300,
            tol=1e-9,
        )
    else:
        controller = EFCController.build(
            model, gain=p["gain"], regularization=p["regularization"]
        )
    if estimator == "oracle":
        sensor = OracleEstimator(p["input_field"])
    elif estimator == "pairwise":
        sensor = PairwiseEstimator(
            p["input_field"],
            p["model_field"],
            tuple(p["probes"]),
            p["dm_indices"],
            detector=detector,
            regularization=p["regularization"],
        )
    else:
        sensor = KalmanEstimator.build(
            model,
            input_field=p["input_field"],
            model_field=p["model_field"],
            probes=p["probes"],
            probe_dm=p["dm_indices"],
        )
    return close_dark_hole(
        p["path"],
        p["input_field"],
        p["dm_indices"],
        p["mask"],
        n_steps=p["n_steps"],
        controller=controller,
        estimator=sensor,
        key=key,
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
    q = hold.params
    probes = dig.params["probes"]
    for name in ("oracle", "pairwise", "kalman"):
        kwargs = {}
        if name != "oracle":
            kwargs = {"probes": probes, "probe_dm": 1, "model_field": q["input_field"]}
        _, history = maintain_dark_hole(
            q["path"],
            q["input_field"],
            q["dm_indices"],
            q["mask"],
            drift=q["drift"],
            drift_stage=q["drift_stage"],
            n_steps=q["n_steps"],
            dt_s=q["dt_s"],
            gain=q["gain"],
            regularization=q["regularization"],
            command0=q["command0"],
            estimator=name,
            **kwargs,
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


@pytest.mark.parametrize(
    ("estimator", "message"),
    [("typo", "estimator must be"), ("pairwise", "requires probes")],
)
def test_bad_maintenance_estimator_is_refused_before_the_model_build(
    monkeypatch, estimator, message
):
    """Fails if an estimator typo or missing probes costs a Jacobian build."""
    q = hold_against_drift(n_steps=2).params

    def fail(*args, **kw):
        raise AssertionError("DarkZoneModel.build was called")

    monkeypatch.setattr("tiptilt.maintenance.DarkZoneModel.build", fail)
    with pytest.raises(ValueError, match=message):
        maintain_dark_hole(
            q["path"],
            q["input_field"],
            q["dm_indices"],
            q["mask"],
            drift=q["drift"],
            drift_stage=q["drift_stage"],
            n_steps=2,
            dt_s=q["dt_s"],
            gain=q["gain"],
            regularization=q["regularization"],
            command0=q["command0"],
            estimator=estimator,
        )


def test_testbed_pairwise_without_probes_raises_value_error():
    """Fails if a missing probe set surfaces as a KeyError."""
    scenario = dig_from_cold(n_steps=2)
    del scenario.params["probes"]
    with pytest.raises(ValueError, match="requires probes"):
        run(scenario, "pairwise-efc")


def test_testbed_spec_without_probe_dm_probes_the_first_mirror():
    """Fails if the testbed stops defaulting the probe mirror to the model's first."""
    scenario = dig_from_cold(n_steps=2)
    params = dict(scenario.params)
    params.pop("probe_dm", None)
    model = SimpleNamespace(indices=(7, 9))
    estimator = ALGORITHMS["pairwise-efc"]["estimator"](scenario, model)(params)
    assert estimator.probe_dm == 7
