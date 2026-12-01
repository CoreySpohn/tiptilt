"""Loop-driver histories against stored references, beyond the estimator pins.

``test_estimator_pins`` holds the oracle, pairwise and Kalman histories of the
dark-hole drivers. This file pins the remaining paths of the loop drivers: the
matrix-free controller and a keyed detector in ``close_dark_hole``, the
maintained-residual export (its drift table is read through a tabulated field
on a nonzero epoch), and the cross-channel and pointing loops. The references
are in ``data/close_variants.npz``, ``data/maintained_residual.npz`` and
``data/channel_loops.npz`` (float64 lane). The loops are deterministic, so the
only freedom is the XLA reduction order of the dark-zone sums, the conjugate
gradient products and the least-squares solves.

Bound: ``ulps(N_ULPS, peak)`` with ``peak`` the largest magnitude of each
stored array. The references were made on the Mac CPU build, where a rerun
matches them exactly; ``N_ULPS`` is the allowance carried over from the
estimator pins for the reduction order of another XLA build. The Linux maxima
of these keys have not been measured.

Regenerate with ``TIPTILT_REGEN_GOLDEN=1``.
"""

from pathlib import Path

import jax
import numpy as np
import pytest
from hwoutils.epoch import Epoch
from hwoutils.testing import PeakUlps, stored_reference
from optixstuff import FocalResponse
from optixstuff.grids import Frame, PixelGrid

from tiptilt.control import (
    DarkZoneModel,
    EFCController,
    MatrixFreeEFCController,
    close_dark_hole,
)
from tiptilt.maintenance import maintained_residual_field
from tiptilt.sensing import KalmanEstimator, OracleEstimator, PairwiseEstimator
from tiptilt.speckle import TabulatedSpeckleField
from tiptilt.testbed import (
    dig_from_cold,
    dual_science_common_mode,
    hold_against_drift,
    pointing_jitter,
    run,
    wfs_plus_science,
    wfs_private_aliasing,
)

DATA = Path(__file__).parent / "data"
N_ULPS = 64  # tol: algorithm, the estimator pins' cross-platform allowance
REGEN = "TIPTILT_REGEN_GOLDEN"

pytestmark = pytest.mark.float64_only(reason="wavefront control")


def _noisy_detector(image, key):
    """A keyed additive noise, standing in for a detector readout."""
    return image + 1e-8 * jax.random.normal(key, image.shape)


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


def _residual_drift():
    """A tabulated drift field on a nonzero epoch: four modes over 40 s."""
    response = FocalResponse(
        np.ones((4, 4), complex),
        np.ones((4, 4, 4), complex),
        PixelGrid.focal(4, 0.25, Frame(500.0, 1.0, "circumscribed")),
        1.0,
        500.0,
        wavelength_law="opd",
    )
    directions = np.asarray([1.0, -0.7, 0.4, 0.9])
    table = np.arange(1, 5)[:, None] * 0.3 * directions[None, :]
    return TabulatedSpeckleField(
        response, [0.0, 10.0, 20.0, 40.0], table, epoch=Epoch(), epoch_d=60000.5
    )


def _close_variants():
    p = dig_from_cold(n_steps=4).params
    out = {}
    command, history = _close(p, "oracle", matrix_free=True)
    out["oracle_matrix_free"] = history
    out["oracle_matrix_free_command"] = command
    out["pairwise_matrix_free"] = _close(p, "pairwise", matrix_free=True)[1]
    out["pairwise_noisy"] = _close(
        p, "pairwise", detector=_noisy_detector, key=jax.random.PRNGKey(3)
    )[1]
    return out


def _maintained_residual():
    q = hold_against_drift(n_steps=4).params
    field, history = maintained_residual_field(
        q["path"],
        q["input_field"],
        q["dm_indices"],
        q["mask"],
        drift=_residual_drift(),
        drift_stage=q["drift_stage"],
        n_steps=4,
        dt_s=10.0,
        gain=q["gain"],
        regularization=q["regularization"],
        command0=q["command0"],
        epoch=Epoch(),
        epoch_d=60000.5,
    )
    return {"eps_table": field.eps_table, "history": history}


def _channel_loops():
    out = {}
    for stem, scenario, algorithm in (
        ("ncpa", wfs_plus_science(), "feedforward"),
        ("aliasing", wfs_private_aliasing(), "feedforward"),
        ("dual", dual_science_common_mode(), "feedforward"),
        ("pointing", pointing_jitter(), "lowfs-integrator"),
    ):
        result = run(scenario, algorithm)
        out[f"{stem}_history"] = result.history
        out[f"{stem}_command"] = result.command
        for channel, values in result.excess.items():
            out[f"{stem}_{channel}"] = values
    return out


def test_close_dark_hole_variants_match_stored_references():
    """Fails if the matrix-free or keyed-detector loop changes its history."""
    stored_reference(
        DATA / "close_variants.npz", None, _close_variants(), PeakUlps(N_ULPS), REGEN
    )


def test_maintained_residual_matches_stored_references():
    """Fails if the drift table or the maintained history changes."""
    stored_reference(
        DATA / "maintained_residual.npz",
        None,
        _maintained_residual(),
        PeakUlps(N_ULPS),
        REGEN,
    )


def test_channel_and_pointing_loops_match_stored_references():
    """Fails if a cross-channel or pointing history changes."""
    stored_reference(
        DATA / "channel_loops.npz", None, _channel_loops(), PeakUlps(N_ULPS), REGEN
    )
