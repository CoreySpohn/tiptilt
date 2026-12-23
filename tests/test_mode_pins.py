"""Dig histories for the Jacobian and weighting modes against stored references.

A broadband field (two wavelengths), two deformable mirrors, nonuniform
``pixel_weights``, a stateful ``PredictiveController`` and a
``StrokeMinController``, each applied to the known field step by step. The
references are in ``data/mode_pins.npz`` (float64 lane).

Bounds: ``ulps(N_ULPS, peak)`` for the keys that are direct linear algebra. The
commands of the broadband, two-DM, predictive and stroke-minimization digs and
the stroke-min history amplify the round-off of another XLA build (the Linux
runner), so those keys are held to a relative-to-peak bound of four times the
Linux-vs-macOS difference measured on the first CI run, as a fraction of the
stored peak of each array:

- broadband command: 2.4e-14 of peak;
- predictive command: 2.1e-14 of peak;
- stroke-min command: 2.6e-11 of peak (the multiplier search is ill conditioned);
- stroke-min history: 4.8e-12 of peak;
- two-DM command: 1.1e-12 of peak.

Regenerate with ``TIPTILT_REGEN_GOLDEN=1``.
"""

from collections import namedtuple
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import PeakRtol, PeakUlps, stored_reference
from optixstuff.spectral import Band, Quadrature
from physicaloptix import broadcast_to_spectrum
from scenes import dig
from test_control import (
    WL,
    _relay_setup,
    _setup,
    _weighted_setup,
)

from tiptilt.control import (
    DarkZoneModel,
    EFCController,
    PredictiveController,
    StrokeMinController,
)

GOLDEN = Path(__file__).parent / "data" / "mode_pins.npz"
N_ULPS = 64  # tol: algorithm, the estimator pins' cross-platform allowance
# tol: algorithm, 4x the Linux-vs-macOS drift of each key, relative to its stored peak
COMMAND_RTOL = {
    "broadband_oracle_command": 9.7e-14,
    "predictive_command": 8.3e-14,
    "strokemin_command": 1.1e-10,
    "two_dm_oracle_command": 4.3e-12,
    "strokemin_history": 1.9e-11,
}
REGEN = "TIPTILT_REGEN_GOLDEN"
STROKE_TARGET = 1e-8  # a target contrast the dig reaches, so the multiplier moves

pytestmark = pytest.mark.float64_only(reason="wavefront control")

Case = namedtuple("Case", "field model controller n_steps")


def _band(field):
    """The field on two wavelengths across a 10 percent band."""
    spectrum = Quadrature.build((Band(WL * 0.95, WL * 1.05),), order=2)
    return broadcast_to_spectrum(field, spectrum)


def _pixel_weights(mask):
    rng = np.random.default_rng(0)
    return jnp.asarray(rng.uniform(0.1, 2.0, int(jnp.sum(mask))))


def _cases():
    """Every pinned loop as ``(field, model, controller, n_steps)``."""
    cases = {}

    path, mono, mask = _setup()
    field = _band(mono)
    model = DarkZoneModel.build(path, 0, mask, jacobian_field=field)
    cases["broadband_oracle"] = Case(
        field,
        model,
        EFCController.build(model, gain=0.5, regularization=1e-6),
        4,
    )

    model = DarkZoneModel.build(path, 0, mask, jacobian_field=mono)
    cases["predictive"] = Case(
        mono,
        model,
        PredictiveController.build(model, gain=0.5, regularization=1e-6, alpha=1.0),
        6,
    )
    cases["strokemin"] = Case(
        mono,
        model,
        StrokeMinController.build(model, target_contrast=STROKE_TARGET),
        6,
    )

    path, mono, mask = _relay_setup()
    model = DarkZoneModel.build(path, (0, 2), mask, jacobian_field=mono)
    cases["two_dm_oracle"] = Case(
        mono,
        model,
        EFCController.build(model, gain=0.5, regularization=1e-7),
        4,
    )

    path, field, mask, _ = _weighted_setup()
    weights = _pixel_weights(mask)
    model = DarkZoneModel.build(
        path, 0, mask, jacobian_field=field, pixel_weights=weights
    )
    cases["weighted_oracle"] = Case(
        field,
        model,
        EFCController.build(model, gain=0.5, regularization=1e-6),
        4,
    )
    return cases


def _bound(key):
    if key in COMMAND_RTOL:
        return PeakRtol(COMMAND_RTOL[key])
    return PeakUlps(N_ULPS)


def _histories():
    out = {}
    for name, case in _cases().items():
        command, history = dig(case.model, case.controller, case.field, case.n_steps)
        out[f"{name}_history"] = history
        out[f"{name}_command"] = command
    return out


@pytest.mark.medium
def test_mode_histories_match_stored_references():
    """Fails if a broadband, two-DM, weighted, predictive or stroke-min dig moves."""
    got = _histories()
    stored_reference(GOLDEN, None, got, _bound, REGEN)
    stored = np.load(GOLDEN)
    for name in ("predictive", "strokemin", "weighted_oracle"):
        history = stored[f"{name}_history"]
        assert history[-1] < history[0]  # the references are not trivially flat
    # the stored predictive reference is not the plain EFC history
    assert not np.allclose(stored["predictive_history"], stored["strokemin_history"])
