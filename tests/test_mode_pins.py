"""Loop histories for the Jacobian and weighting modes against stored references.

``test_estimator_pins`` and ``test_loop_pins`` pin the dig-from-cold monochromatic
loops. This file pins the modes they do not reach: a broadband field (two
wavelengths), two deformable mirrors, nonuniform ``pixel_weights`` (oracle and
Kalman, so the Kalman prediction through the weighted Jacobian is held), a
stateful ``PredictiveController`` and a ``StrokeMinController``. The references
are in ``data/mode_pins.npz`` (float64 lane).

The references were made by the loop drivers as they stood before the driver
took the model and read the truth field from the estimator, and they still hold
now that the truth is a ``Plant``, so they check both changes. The predictive
reference comes from the seams driven by hand (the unrolled route that carries
the controller state), never from the oracle ``lax.scan`` of that older driver,
which dropped the controller state.

Bounds: ``ulps(N_ULPS, peak)`` for the keys that are direct linear algebra
(a rerun on the Mac CPU build matches the references exactly). The commands of
the oracle, pairwise, predictive and stroke-minimization loops, the stroke-min
history and the Kalman commands amplify the round-off of another XLA build (the
Linux runner), so those keys are held to a relative-to-peak bound of four times
the Linux-vs-macOS difference measured on the first CI run, as a fraction of the
stored peak of each array:

- broadband oracle command: 2.4e-14 of peak;
- predictive command: 2.1e-14 of peak;
- stroke-min command: 2.6e-11 of peak (the multiplier search is ill conditioned);
- stroke-min history: 4.8e-12 of peak;
- two-DM oracle command: 1.1e-12 of peak;
- two-DM broadband pairwise command: 1.1e-13 of peak (0.699 of the earlier bound
  of 1.6e-13 on the Linux quick tier; the first CI run gave 4.0e-14);
- Kalman commands: 9.3e-7 of peak.

Every other key keeps ``N_ULPS`` or ``KALMAN_RTOL``. The bounds stay far below the
change a different gain or stroke penalty makes.

Regenerate with ``TIPTILT_REGEN_GOLDEN=1``.
"""

from collections import namedtuple
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import PeakRtol, PeakUlps, stored_reference
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature
from physicaloptix import Field, PlaneKind, broadcast_to_spectrum
from test_control import (
    WL,
    _fourier_dm,
    _relay_estimated_setup,
    _relay_setup,
    _setup,
    _weighted_setup,
)

from tiptilt import Plant
from tiptilt.control import (
    DarkZoneModel,
    EFCController,
    PredictiveController,
    StrokeMinController,
    close_dark_hole,
)
from tiptilt.sensing import (
    KalmanEstimator,
    OracleEstimator,
    PairwiseEstimator,
    probe_set,
)

GOLDEN = Path(__file__).parent / "data" / "mode_pins.npz"
N_ULPS = 64  # tol: algorithm, the estimator pins' cross-platform allowance
KALMAN_RTOL = 6e-7  # tol: algorithm, 4x the Linux-vs-macOS Kalman drift of the dig pin
# tol: algorithm, 4x the Linux-vs-macOS drift of each key, relative to its stored peak
COMMAND_RTOL = {
    "broadband_oracle_command": 9.7e-14,
    "predictive_command": 8.3e-14,
    "strokemin_command": 1.1e-10,
    "two_dm_oracle_command": 4.3e-12,
    "two_dm_broadband_pairwise_command": 4.5e-13,
    "two_dm_broadband_kalman_command": 3.7e-6,
    "strokemin_history": 1.9e-11,
}
REGEN = "TIPTILT_REGEN_GOLDEN"
STROKE_TARGET = 1e-8  # a target contrast the dig reaches, so the multiplier moves

pytestmark = pytest.mark.float64_only(reason="wavefront control")

Case = namedtuple("Case", "plant model controller estimator n_steps")


def _band(field):
    """The field on two wavelengths across a 10 percent band."""
    spectrum = Quadrature.build((Band(WL * 0.95, WL * 1.05),), order=2)
    return broadcast_to_spectrum(field, spectrum)


def _aperture_field(npix=16):
    """The unaberrated entrance field of the 16 pixel setups."""
    pupil = PixelGrid.pupil(npix)
    x_grid, y_grid = map(np.asarray, pupil.coordinates())
    aperture = (x_grid**2 + y_grid**2 <= 0.25).astype(complex)
    return Field(data=jnp.asarray(aperture), grid=pupil, plane=PlaneKind.PUPIL)


def _pixel_weights(mask):
    rng = np.random.default_rng(0)
    return jnp.asarray(rng.uniform(0.1, 2.0, int(jnp.sum(mask))))


def _cases():
    """Every pinned loop as ``(model, controller, estimator, n_steps)``."""
    cases = {}

    path, mono, mask = _setup()
    field = _band(mono)
    model = DarkZoneModel.build(path, 0, mask, jacobian_field=field)
    cases["broadband_oracle"] = Case(
        Plant.build(path, field, 0),
        model,
        EFCController.build(model, gain=0.5, regularization=1e-6),
        OracleEstimator(),
        4,
    )

    model = DarkZoneModel.build(path, 0, mask, jacobian_field=mono)
    cases["predictive"] = Case(
        Plant.build(path, mono, 0),
        model,
        PredictiveController.build(model, gain=0.5, regularization=1e-6, alpha=1.0),
        OracleEstimator(),
        6,
    )
    cases["strokemin"] = Case(
        Plant.build(path, mono, 0),
        model,
        StrokeMinController.build(model, target_contrast=STROKE_TARGET),
        OracleEstimator(),
        6,
    )

    path, mono, mask = _relay_setup()
    model = DarkZoneModel.build(path, (0, 2), mask, jacobian_field=mono)
    cases["two_dm_oracle"] = Case(
        Plant.build(path, mono, (0, 2)),
        model,
        EFCController.build(model, gain=0.5, regularization=1e-7),
        OracleEstimator(),
        4,
    )

    path, dm_basis, mono, model_mono, mask = _relay_estimated_setup()
    field, design = _band(mono), _band(model_mono)
    model = DarkZoneModel.build(path, (0, 2), mask, jacobian_field=design)
    probes = tuple(
        model.embed_command(probe, 0)
        for probe in probe_set(
            dm_basis, amplitude_nm=2.0, light=model_mono.data, n_probes=3
        )
    )
    controller = EFCController.build(model, gain=0.4, regularization=1e-6)
    plant = Plant.build(path, field, (0, 2))
    cases["two_dm_broadband_pairwise"] = Case(
        plant,
        model,
        controller,
        PairwiseEstimator(probes, regularization=1e-6),
        4,
    )
    cases["two_dm_broadband_kalman"] = Case(
        plant, model, controller, KalmanEstimator.build(model, probes=probes), 4
    )

    path, field, mask, _ = _weighted_setup()
    weights = _pixel_weights(mask)
    design = _aperture_field()
    probes = tuple(
        probe_set(_fourier_dm(16), amplitude_nm=2.0, light=design.data, n_probes=3)
    )
    model = DarkZoneModel.build(
        path, 0, mask, jacobian_field=field, pixel_weights=weights
    )
    cases["weighted_oracle"] = Case(
        Plant.build(path, field, 0),
        model,
        EFCController.build(model, gain=0.5, regularization=1e-6),
        OracleEstimator(),
        4,
    )
    model = DarkZoneModel.build(
        path, 0, mask, jacobian_field=design, pixel_weights=weights
    )
    cases["weighted_kalman"] = Case(
        Plant.build(path, field, 0),
        model,
        EFCController.build(model, gain=0.5, regularization=1e-6),
        KalmanEstimator.build(model, probes=probes),
        4,
    )
    return cases


def hand_loop(case):
    """The seams driven by hand: the unrolled route that carries every state."""
    plant, model = case.plant, case.model
    law, sensor = case.controller, case.estimator
    command = jnp.zeros(model.n_total)
    history = []
    for _ in range(case.n_steps):
        history.append(model.contrast(plant.field(command)))
        sensor, e_hat = sensor.estimate(model, command, plant)
        law, delta = law.command_delta(e_hat)
        command = command + delta
    return command, jnp.stack(history)


def _bound(key):
    if key in COMMAND_RTOL:
        return PeakRtol(COMMAND_RTOL[key])
    return PeakRtol(KALMAN_RTOL) if "kalman" in key else PeakUlps(N_ULPS)


def _histories():
    out = {}
    for name, case in _cases().items():
        command, history = close_dark_hole(
            case.plant,
            case.model,
            case.controller,
            case.estimator,
            n_steps=case.n_steps,
        )
        out[f"{name}_history"] = history
        out[f"{name}_command"] = command
    return out


@pytest.mark.medium
def test_mode_histories_match_stored_references():
    """Fails if a broadband, two-DM, weighted, predictive or stroke-min loop moves."""
    got = _histories()
    stored_reference(GOLDEN, None, got, _bound, REGEN)
    stored = np.load(GOLDEN)
    for name in ("predictive", "strokemin", "weighted_kalman"):
        history = stored[f"{name}_history"]
        assert history[-1] < history[0]  # the references are not trivially flat
    # the stored predictive reference is not the plain EFC history
    assert not np.allclose(stored["predictive_history"], stored["strokemin_history"])
