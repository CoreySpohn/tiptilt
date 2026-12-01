"""Contrast histories of the three loop drivers against stored references.

Each driver builds its estimator (oracle, pairwise or Kalman) on its own
path: ``close_dark_hole``, ``maintain_dark_hole`` and the testbed's ``run``.
The smallest scenarios exercise each estimator on each driver, and the
histories are compared with the references in ``data/estimator_histories.npz``
(float64 lane; the file also holds the stroke-capped command of the testbed
dig). The loops are deterministic, so the only freedom is the XLA reduction
order of the dark-zone sums and the least-squares solves.

Bound: ``ulps(N_ULPS, peak)`` with ``peak`` the largest contrast of the
history. The references were made on the Mac CPU build, where a rerun matches
them exactly; ``N_ULPS`` is a stated allowance for the reduction order of
another XLA build (the Linux runner), to be tightened to four times the
larger observed maximum once a runner log gives one.

Regenerate with ``TIPTILT_REGEN_GOLDEN=1``.
"""

import os
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps

from tiptilt.control import close_dark_hole
from tiptilt.maintenance import maintain_dark_hole
from tiptilt.testbed import dig_from_cold, hold_against_drift, run

GOLDEN = Path(__file__).parent / "data" / "estimator_histories.npz"
N_ULPS = 64

pytestmark = pytest.mark.float64_only(reason="wavefront control")


def _histories():
    out = {}
    dig = dig_from_cold(n_steps=4)
    p = dig.params
    for name in ("oracle", "pairwise", "kalman"):
        _, history = close_dark_hole(
            p["path"],
            p["input_field"],
            p["dm_indices"],
            p["mask"],
            n_steps=p["n_steps"],
            gain=p["gain"],
            regularization=p["regularization"],
            estimator=name,
            model_field=p["model_field"],
            probes=p["probes"],
        )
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


def test_driver_histories_match_stored_references():
    """Fails if any driver's estimator path changes its contrast history."""
    got = _histories()
    if os.environ.get("TIPTILT_REGEN_GOLDEN") == "1":
        GOLDEN.parent.mkdir(exist_ok=True)
        np.savez(GOLDEN, **got)
    stored = np.load(GOLDEN)
    assert set(stored.files) == set(got)
    for key, value in got.items():
        reference = stored[key]
        assert value.shape == reference.shape, key
        peak = np.max(np.abs(reference))
        np.testing.assert_allclose(
            value, reference, rtol=0, atol=float(ulps(N_ULPS, peak)), err_msg=key
        )
    # the references must not be trivially flat
    assert float(jnp.min(jnp.asarray(stored["close_oracle"]))) < float(
        stored["close_oracle"][0]
    )


@pytest.mark.parametrize("driver", ["close", "maintain"])
@pytest.mark.parametrize(
    ("estimator", "message"),
    [("typo", "estimator must be"), ("pairwise", "requires probes")],
)
def test_bad_estimator_is_refused_before_the_model_build(
    monkeypatch, driver, estimator, message
):
    """Fails if an estimator typo or missing probes costs a Jacobian build."""

    if driver == "close":
        p = dig_from_cold(n_steps=2).params
        call = lambda: close_dark_hole(  # noqa: E731
            p["path"],
            p["input_field"],
            p["dm_indices"],
            p["mask"],
            n_steps=2,
            gain=p["gain"],
            regularization=p["regularization"],
            estimator=estimator,
        )
    else:
        q = hold_against_drift(n_steps=2).params
        call = lambda: maintain_dark_hole(  # noqa: E731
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

    def fail(*args, **kw):
        raise AssertionError("DarkZoneModel.build was called")

    monkeypatch.setattr("tiptilt.control.DarkZoneModel.build", fail)
    monkeypatch.setattr("tiptilt.maintenance.DarkZoneModel.build", fail)
    with pytest.raises(ValueError, match=message):
        call()


def test_testbed_pairwise_without_probes_raises_value_error():
    """Fails if a missing probe set surfaces as a KeyError."""
    scenario = dig_from_cold(n_steps=2)
    del scenario.params["probes"]
    with pytest.raises(ValueError, match="requires probes"):
        run(scenario, "pairwise-efc")
