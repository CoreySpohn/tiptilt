"""The WFSC algorithm testbed: scenarios x algorithms, scored on one axis set.

A benchmark harness is the cartesian product {algorithm} x {scenario} run on
fixed seams and scored on a fixed metric set, so digging laws, maintenance
filters, and estimators are compared apples-to-apples. Four regimes share
the drivers built on the estimator/controller seams:

- ``dig``: dark hole from cold (the seam loop; oracle-EFC is the reference).
- ``maintain``: hold a dug hole against injected drift
  (``maintain_dark_hole``).
- ``multichannel``: forked-system co-runs with cross-channel feed-forward
  (``run_multichannel``), including the NCPA-aliasing stress case.
- ``pointing``: a low-order loop holding the beam against line-of-sight
  jitter (``run_pointing_loop``).

Scenario builders return self-contained ``Scenario`` objects (path/system,
fields, masks, drift, probes, stroke cap); ``ALGORITHMS`` maps a name to the
estimator/controller construction; ``run`` dispatches by regime and returns
histories plus ``Metrics``; ``sweep`` tabulates the product. Commands are
clipped to ``stroke_cap_nm`` on the dig regime only; the other regimes pass
the cap to the metrics, which flag saturation without clipping.
"""

from dataclasses import dataclass
from dataclasses import field as dataclass_field

import jax.numpy as jnp
import numpy as np
from hwoutils.constants import d2s, nm2m
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import require_float64
from optixstuff.grids import Frame, PixelGrid
from physicaloptix import (
    BeamSplitter,
    Branch,
    Field,
    Fraunhofer,
    Fresnel,
    ModeBasis,
    OpticalPath,
    OpticalSystem,
    PhaseScreen,
    PlaneKind,
    Stage,
    zernike_basis,
)

from tiptilt.control import (
    DarkZoneModel,
    EFCController,
    PredictiveController,
    StrokeMinController,
    close_dark_hole,
)
from tiptilt.lowfs import run_pointing_loop
from tiptilt.maintenance import maintain_dark_hole
from tiptilt.multichannel import run_multichannel
from tiptilt.plant import Plant
from tiptilt.sensing import (
    KalmanEstimator,
    OracleEstimator,
    PairwiseEstimator,
    probe_set,
)

WL = 500.0
DIAM_M = 0.02


@dataclass
class Scenario:
    """One benchmark configuration (regime + optics + drive + budget)."""

    regime: str  # "dig" | "maintain" | "multichannel" | "pointing"
    params: dict = dataclass_field(default_factory=dict)
    stroke_cap_nm: float | None = None


@dataclass
class Metrics:
    """The comparison axes every run reports."""

    initial_contrast: float
    final_contrast: float
    dig_factor: float
    convergence_rate: float
    stroke_rms: float
    stroke_peak: float
    saturated: bool


@dataclass
class RunResult:
    """A run's histories, final command, and metrics."""

    history: jnp.ndarray
    command: jnp.ndarray
    metrics: Metrics
    excess: dict | None = None


def compute_metrics(history, command, *, stroke_cap_nm=None):
    """Score a contrast history and a final command.

    ``convergence_rate`` is pinned as the log10-contrast slope over the
    pre-floor dig phase (iterations until within 2x of the final floor).

    Args:
        history: Dark-zone contrast per iteration.
        command: The final stacked command (nm coefficients).
        stroke_cap_nm: Optional actuator range; at or beyond it the run is
            flagged saturated.

    Returns:
        A ``Metrics``.
    """
    history = jnp.asarray(history)
    initial = float(history[0])
    final = float(history[-1])
    floor = max(final, 1e-300)
    above = np.asarray(history) > 2.0 * floor
    k = int(above.sum()) if bool(above.any()) else 1
    k = max(min(k, history.shape[0] - 1), 1)
    rate = (
        np.log10(max(float(history[k]), 1e-300)) - np.log10(max(initial, 1e-300))
    ) / k
    peak = float(jnp.max(jnp.abs(command))) if command.size else 0.0
    saturated = stroke_cap_nm is not None and peak >= 0.999 * stroke_cap_nm
    return Metrics(
        initial_contrast=initial,
        final_contrast=final,
        dig_factor=final / max(initial, 1e-300),
        convergence_rate=float(rate),
        stroke_rms=float(jnp.sqrt(jnp.mean(command**2))) if command.size else 0.0,
        stroke_peak=peak,
        saturated=bool(saturated),
    )


# ---------------------------------------------------------------------------
# Algorithms: name -> (estimator builder, controller builder) on the seams.


def _estimator(build):
    """An estimator entry: ``(scenario, model) -> params -> sensor``."""

    def entry(scenario, model):
        del scenario
        return lambda p: build(model, p)

    return entry


def _oracle(model, p):
    del model, p
    return OracleEstimator()


def _probes(model, p):
    """Accept stacked probes or embed bare commands on the first mirror."""
    if "probe_dm" in p:
        raise ValueError(
            "probe_dm is no longer read: put each probe on its mirror with "
            "DarkZoneModel.embed_command and give the stacked probes in 'probes'"
        )
    if p.get("probes") is None:
        raise ValueError("a probing estimator requires probes")
    return tuple(
        probe
        if probe.shape == (model.n_total,)
        else model.embed_command(probe, model.indices[0])
        for probe in map(as_float_leaf, p["probes"])
    )


def _pairwise(model, p):
    return PairwiseEstimator(
        _probes(model, p), regularization=p.get("regularization", 0.0)
    )


def _kalman(model, p):
    return KalmanEstimator.build(model, probes=_probes(model, p))


def _plant(p):
    """The scenario's true system: path, entrance field, detector and drift."""
    return Plant.build(
        p["path"],
        p["input_field"],
        p["dm_indices"],
        detector=p.get("detector"),
        drift=p.get("drift"),
        drift_stage=p.get("drift_stage"),
    )


_DIG = ("dig",)
_ALL = ("dig", "maintain", "multichannel", "pointing")

# ``regimes`` names the regimes whose runner honors the entry's estimator and
# controller; an entry without the key (a user registration) means ``("dig",)``.
# The value must be a tuple of regime names; anything else raises ValueError.
# The estimator entry reads these scenario-param keys: ``probes`` (the
# coefficients of the dark-zone model's first mirror, placed on the stacked
# command) and ``regularization``. Missing ``regularization`` is 0.0; a pairwise
# or kalman entry without ``probes`` raises ValueError. The scenario's
# ``input_field``, ``detector`` and drift belong to its plant. The built-in
# estimator entries construct the estimator objects directly; the registry
# names (``oracle-efc`` and so on) are the testbed's own.
# The maintain, multichannel and pointing runners read only the gain, so the
# entries they cannot honor are refused rather than run under another name.
ALGORITHMS = {
    "oracle-efc": {
        "estimator": _estimator(_oracle),
        "controller": "efc",
        "gain": None,
        "regimes": ("dig", "maintain"),
    },
    "pairwise-efc": {
        "estimator": _estimator(_pairwise),
        "controller": "efc",
        "gain": None,
        "regimes": _DIG,
    },
    "kalman-efc": {
        "estimator": _estimator(_kalman),
        "controller": "efc",
        "gain": None,
        "regimes": _DIG,
    },
    "oracle-strokemin": {
        "estimator": _estimator(_oracle),
        "controller": "strokemin",
        "gain": None,
        "regimes": _DIG,
    },
    "oracle-predictive": {
        "estimator": _estimator(_oracle),
        "controller": "predictive",
        "gain": None,
        "regimes": _DIG,
    },
    "feedforward": {
        "estimator": None,
        "controller": None,
        "gain": None,
        "regimes": ("multichannel",),
    },
    "lowfs-integrator": {
        "estimator": None,
        "controller": None,
        "gain": None,
        "regimes": ("pointing",),
    },
    "open-loop": {
        "estimator": _estimator(_oracle),
        "controller": "efc",
        "gain": 0.0,
        "regimes": _ALL,
    },
}


def _regimes_of(algorithm):
    """The validated ``regimes`` of a registered algorithm (default dig only)."""
    regimes = ALGORITHMS[algorithm].get("regimes", _DIG)
    if not isinstance(regimes, tuple) or not set(regimes) <= set(_ALL):
        raise ValueError(
            f"algorithm {algorithm!r} has regimes={regimes!r}; it must be a "
            f"tuple of regime names drawn from {list(_ALL)}"
        )
    return regimes


def _supports(algorithm, regime):
    return regime in _regimes_of(algorithm)


def _supported_names(regime):
    return sorted(name for name in ALGORITHMS if _supports(name, regime))


def _controller_for(kind, model, p, gain):
    if callable(kind):  # a user-registered builder: (model, params, gain) -> law
        return kind(model, p, gain)
    if kind == "efc":
        return EFCController.build(model, gain=gain, regularization=p["regularization"])
    if kind == "strokemin":
        return StrokeMinController.build(model, target_contrast=p["target_contrast"])
    if kind == "predictive":
        return PredictiveController.build(
            model, gain=gain, regularization=p["regularization"], alpha=0.5
        )
    raise KeyError(f"unknown controller kind {kind!r}")


def _clip(command, cap):
    return command if cap is None else jnp.clip(command, -cap, cap)


def _run_dig(scenario, spec):
    p = scenario.params
    model = DarkZoneModel.build(
        p["path"],
        p["dm_indices"],
        p["mask"],
        jacobian_field=p.get("model_field") or p["input_field"],
    )
    gain = spec["gain"] if spec["gain"] is not None else p["gain"]
    controller = _controller_for(spec["controller"], model, p, gain)
    sensor = spec["estimator"](scenario, model)(p)
    plant = _plant(p)
    cap = scenario.stroke_cap_nm
    command = jnp.zeros(model.n_total)
    history = []
    for _ in range(p["n_steps"]):
        history.append(model.contrast(plant.field(command)))
        sensor, e_hat = sensor.estimate(model, command, plant)
        controller, delta = controller.command_delta(e_hat)
        command = _clip(command + delta, cap)
    history = jnp.stack(history)
    return RunResult(
        history=history,
        command=command,
        metrics=compute_metrics(history, command, stroke_cap_nm=cap),
    )


def _run_maintain(scenario, spec):
    p = scenario.params
    gain = spec["gain"] if spec["gain"] is not None else p["gain"]
    model = DarkZoneModel.build(
        p["path"],
        p["dm_indices"],
        p["mask"],
        jacobian_field=p.get("model_field") or p["input_field"],
        operating_point=p.get("command0"),
    )
    command, history = maintain_dark_hole(
        _plant(p),
        model,
        _controller_for(spec["controller"], model, p, gain),
        spec["estimator"](scenario, model)(p),
        n_steps=p["n_steps"],
        dt_s=p["dt_s"],
    )
    return RunResult(
        history=history,
        command=command,
        metrics=compute_metrics(history, command, stroke_cap_nm=scenario.stroke_cap_nm),
    )


def _run_multichannel(scenario, spec):
    p = scenario.params
    gain = spec["gain"] if spec["gain"] is not None else p["gain"]
    result = run_multichannel(
        p["system"],
        p["input_field"],
        shared_dm_stage=p["shared_dm_stage"],
        drift_stage=p["drift_stage"],
        sense=p["sense"],
        masks=p["masks"],
        wavelength_nm=WL,
        drift_table=p["drift_table"],
        n_steps=p["n_steps"],
        gain=gain,
        regularization=p["regularization"],
        local_drift=p.get("local_drift"),
    )
    science = p["science"]
    history = result["history"][science]
    return RunResult(
        history=history,
        command=result["command"],
        metrics=compute_metrics(
            history, result["command"], stroke_cap_nm=scenario.stroke_cap_nm
        ),
        excess=result["excess"],
    )


def _run_pointing(scenario, spec):
    p = scenario.params
    gain = spec["gain"] if spec["gain"] is not None else p["gain"]
    result = run_pointing_loop(
        p["system"],
        p["input_field"],
        corrector_stage=p["corrector_stage"],
        drift_stage=p["drift_stage"],
        sense=p["sense"],
        science=p["science"],
        mask=p["mask"],
        drift_table=p["drift_table"],
        n_steps=p["n_steps"],
        gain=gain,
        regularization=p["regularization"],
    )
    # Score the reference-subtracted series: the absolute mask intensity is
    # dominated by the static diffraction floor; the excess is the jitter axis.
    return RunResult(
        history=result["excess"],
        command=result["command"],
        metrics=compute_metrics(
            result["excess"], result["command"], stroke_cap_nm=scenario.stroke_cap_nm
        ),
        excess={"residual_nm": result["residual_nm"], "absolute": result["history"]},
    )


def run(scenario, algorithm):
    """Run one algorithm on one scenario.

    Args:
        scenario: A ``Scenario`` from a builder below.
        algorithm: A name in ``ALGORITHMS`` that supports the scenario's
            regime.

    Returns:
        A ``RunResult``.

    Raises:
        KeyError: The algorithm is not registered.
        ValueError: The regime is unknown, or its runner does not honor the
            algorithm (see the ``regimes`` key of each entry).
    """
    if algorithm not in ALGORITHMS:
        raise KeyError(
            f"unknown algorithm {algorithm!r}; registered: {sorted(ALGORITHMS)}"
        )
    spec = ALGORITHMS[algorithm]
    dispatch = {
        "dig": _run_dig,
        "maintain": _run_maintain,
        "multichannel": _run_multichannel,
        "pointing": _run_pointing,
    }
    if scenario.regime not in dispatch:
        raise ValueError(f"unknown regime {scenario.regime!r}")
    if not _supports(algorithm, scenario.regime):
        raise ValueError(
            f"algorithm {algorithm!r} is not supported on the "
            f"{scenario.regime!r} regime, whose runner would ignore it; "
            f"supported: {_supported_names(scenario.regime)}"
        )
    require_float64("run", scenario.params["input_field"])
    return dispatch[scenario.regime](scenario, spec)


def sweep(scenarios, algorithms, *, skip_unsupported=False):
    """The cartesian product: metrics per (scenario, algorithm) pair.

    Args:
        scenarios: Dict of name -> ``Scenario``.
        algorithms: Iterable of algorithm names.
        skip_unsupported: When False (default) a pair whose regime does not
            support the algorithm raises ``ValueError``. When True the pair
            is left out of the result.

    Returns:
        Dict mapping ``(scenario_name, algorithm)`` to ``Metrics``.
    """
    algorithms = list(algorithms)
    table = {}
    for scenario_name, scenario in scenarios.items():
        for algorithm in algorithms:
            if (
                skip_unsupported
                and algorithm in ALGORITHMS
                and not _supports(algorithm, scenario.regime)
            ):
                continue
            table[(scenario_name, algorithm)] = run(scenario, algorithm).metrics
    return table


# ---------------------------------------------------------------------------
# Scenario builders (small, fast, deterministic).


def _fourier_basis(npix, freqs, amp_nm=5.0):
    xg, yg = map(np.asarray, PixelGrid.pupil(npix).coordinates())
    modes = []
    for kx, ky in freqs:
        arg = 2 * np.pi * (kx * xg + ky * yg)
        modes.append(amp_nm * np.cos(arg))
        modes.append(amp_nm * np.sin(arg))
    stack = jnp.asarray(np.stack(modes))
    return ModeBasis(B=stack, coeffs=jnp.zeros(stack.shape[0]))


def _aperture(npix):
    grid = PixelGrid.pupil(npix)
    xg, yg = map(np.asarray, grid.coordinates())
    # In half-pixel units the pupil radius and all pixel centers are integers.
    axis = 2 * np.arange(npix) - (npix - 1)
    aperture = axis[:, None] ** 2 + axis[None, :] ** 2 <= npix**2
    return grid, xg, yg, aperture


def dig_from_cold(npix=16, n_steps=15, stroke_cap_nm=None, actuator_dm=False):
    """A single-DM dig from a static phase aberration (the digging baseline).

    Args:
        npix: Pupil sampling.
        n_steps: Control iterations.
        stroke_cap_nm: Optional actuator range.
        actuator_dm: Command a programmable actuator-lattice ``ActuatorDM``
            (influence functions, actuator-space commands) instead of the
            modal Fourier mirror.

    Returns:
        A ``Scenario`` (regime ``dig``).
    """
    grid, xg, yg, aperture = _aperture(npix)
    focal = PixelGrid.focal(32, 0.5, Frame(WL, DIAM_M, "circumscribed"))
    if actuator_dm:
        from tiptilt.dm import ActuatorDM

        n_across = max(12, npix // 2)
        device = ActuatorDM.build(
            grid, n_across=n_across, pitch=1.0 / n_across, wavelength_nm=WL
        )
        dm = device.basis.influence_basis(grid)
        dm_stage = Stage("dm", device)
    else:
        dm = _fourier_basis(npix, [(3, 1), (3, 0), (2, 1), (4, 1)])
        dm_stage = Stage("dm", PhaseScreen(dm, grid, wavelength_nm=WL))
    path = OpticalPath(
        stages=(
            dm_stage,
            Stage("science", Fraunhofer(grid_in=grid, grid_out=focal)),
        )
    )
    opd = 3.0 * np.cos(2 * np.pi * (3 * xg + yg))
    input_field = Field(
        data=jnp.asarray(aperture * np.exp(1j * 2 * np.pi * opd / WL)),
        grid=grid,
        plane=PlaneKind.PUPIL,
    )
    model_field = Field(data=aperture, grid=grid, plane=PlaneKind.PUPIL)
    fxg, fyg = map(np.asarray, focal.coordinates())
    mask = jnp.asarray((np.abs(fxg - 3.0) < 0.6) & (np.abs(fyg - 1.0) < 0.8))
    # Stroke minimization aims at a RELATIVE target: 5 percent of the actual
    # starting contrast (an absolute default can sit above the initial level,
    # where the least-stroke answer is correctly to do nothing).
    out, _ = path.propagate(input_field)
    initial = float(jnp.mean(jnp.abs(out.data[mask]) ** 2))
    return Scenario(
        regime="dig",
        stroke_cap_nm=stroke_cap_nm,
        params=dict(
            path=path,
            input_field=input_field,
            model_field=model_field,
            dm_indices=0,
            mask=mask,
            n_steps=n_steps,
            gain=0.6,
            regularization=1e-8,
            probes=probe_set(dm, amplitude_nm=2.0, light=aperture, n_probes=3),
            target_contrast=0.05 * initial,
        ),
    )


def one_dm_vs_two_dm(npix=16, n_steps=25):
    """The two-sided amplitude-speckle pair: one DM floors, two DMs dig.

    Args:
        npix: Pupil sampling.
        n_steps: Control iterations.

    Returns:
        Dict with ``one_dm`` and ``two_dm`` ``Scenario`` objects.
    """
    grid, xg, _yg, aperture = _aperture(npix)
    focal = PixelGrid.focal(32, 0.5, Frame(WL, DIAM_M, "circumscribed"))
    ripple = 1.0 + 0.15 * np.cos(2 * np.pi * 3 * xg)
    input_field = Field(
        data=aperture * ripple,
        grid=grid,
        plane=PlaneKind.PUPIL,
    )
    z = 0.0556 * DIAM_M**2 / (WL * nm2m)

    def fresnel(dist, pin, pout):
        return Fresnel(
            grid=grid,
            distance_m=dist,
            beam_diameter_m=DIAM_M,
            wavelength_nm=WL,
            plane_in=pin,
            plane_out=pout,
            on_undersampled="record",
        )

    dm = _fourier_basis(
        npix,
        [(3, 0), (3, 1), (3, -1), (2, 0), (4, 0), (2, 1), (4, 1), (3, 2), (3, -2)],
    )
    path = OpticalPath(
        stages=(
            Stage("dm1", PhaseScreen(dm, grid, wavelength_nm=WL)),
            Stage("relay", fresnel(z, PlaneKind.PUPIL, PlaneKind.INTERMEDIATE)),
            Stage(
                "dm2",
                PhaseScreen(dm, grid, wavelength_nm=WL, plane=PlaneKind.INTERMEDIATE),
            ),
            Stage("back", fresnel(-z, PlaneKind.INTERMEDIATE, PlaneKind.PUPIL)),
            Stage("science", Fraunhofer(grid_in=grid, grid_out=focal)),
        )
    )
    fxg, fyg = map(np.asarray, focal.coordinates())
    both = (np.abs(fxg - 3.0) < 0.6) | (np.abs(fxg + 3.0) < 0.6)
    mask = jnp.asarray(both & (np.abs(fyg) < 0.6))
    common = dict(
        path=path,
        input_field=input_field,
        mask=mask,
        n_steps=n_steps,
        gain=0.5,
        regularization=1e-7,
        probes=probe_set(dm, amplitude_nm=2.0, light=aperture, n_probes=3),
        target_contrast=1e-8,
    )
    return {
        "one_dm": Scenario(regime="dig", params={**common, "dm_indices": (0,)}),
        "two_dm": Scenario(regime="dig", params={**common, "dm_indices": (0, 2)}),
    }


def hold_against_drift(npix=16, n_steps=12):
    """Dig, then hold a ramp drift: the maintenance benchmark.

    Args:
        npix: Pupil sampling.
        n_steps: Maintenance frames.

    Returns:
        A ``Scenario`` (regime ``maintain``) with the dug ``command0``.
    """
    grid, _xg, _yg, aperture = _aperture(npix)
    focal = PixelGrid.focal(32, 0.5, Frame(WL, DIAM_M, "circumscribed"))
    drift_basis = _fourier_basis(npix, [(3, 1), (3, 0)], amp_nm=4.0)
    dm = _fourier_basis(npix, [(3, 1), (3, 0), (2, 1), (4, 1)], amp_nm=4.0)
    path = OpticalPath(
        stages=(
            Stage("wfe", PhaseScreen(drift_basis, grid, wavelength_nm=WL)),
            Stage("dm", PhaseScreen(dm, grid, wavelength_nm=WL)),
            Stage("science", Fraunhofer(grid_in=grid, grid_out=focal)),
        )
    )
    input_field = Field(data=aperture, grid=grid, plane=PlaneKind.PUPIL)
    fxg, fyg = map(np.asarray, focal.coordinates())
    mask = jnp.asarray(
        ((np.abs(fxg - 3.0) < 0.6) & (np.abs(fyg - 1.0) < 0.6))
        | ((np.abs(fxg - 3.0) < 0.6) & (np.abs(fyg) < 0.6))
    )
    model = DarkZoneModel.build(path, 1, mask, jacobian_field=input_field)
    command0, _ = close_dark_hole(
        Plant.build(path, input_field, 1),
        model,
        EFCController.build(model, gain=0.6, regularization=1e-8),
        OracleEstimator(),
        n_steps=15,
    )
    directions = np.asarray([1.0, -0.7, 0.4, 0.9])
    table = jnp.asarray(np.arange(1, n_steps + 1)[:, None] * 0.3 * directions[None, :])
    dt_s = 10.0

    def drift(time_d):
        index = jnp.clip(jnp.asarray(time_d * d2s / dt_s, dtype=int), 0, n_steps - 1)
        return table[index]

    return Scenario(
        regime="maintain",
        params=dict(
            path=path,
            input_field=input_field,
            dm_indices=1,
            mask=mask,
            drift=drift,
            drift_stage=0,
            n_steps=n_steps,
            dt_s=dt_s,
            gain=0.7,
            regularization=1e-8,
            command0=command0,
        ),
    )


def _forked_system(npix=16, sci_ncpa_nm=0.0):
    grid, _xg, _yg, aperture = _aperture(npix)
    focal = PixelGrid.focal(32, 0.5, Frame(WL, DIAM_M, "circumscribed"))
    shared = _fourier_basis(npix, [(3, 1), (3, 0)], amp_nm=4.0)
    corrector = _fourier_basis(npix, [(3, 1), (3, 0)], amp_nm=4.0)
    private = _fourier_basis(npix, [(2, 1)], amp_nm=4.0)

    def screen(basis, coeffs=None):
        b = basis if coeffs is None else ModeBasis(B=basis.B, coeffs=coeffs)
        return PhaseScreen(b, grid, wavelength_nm=WL)

    trunk = OpticalPath(
        stages=(
            Stage("drift", screen(shared)),
            Stage("shared_dm", screen(corrector)),
        )
    )
    split = BeamSplitter.energy(0.5, grid=grid, plane=PlaneKind.PUPIL)
    sci = OpticalPath(
        stages=(
            Stage("ncpa", screen(private, jnp.asarray([sci_ncpa_nm / 4.0, 0.0]))),
            Stage("science", Fraunhofer(grid_in=grid, grid_out=focal)),
        )
    )
    wfs = OpticalPath(
        stages=(
            Stage("wfs_ncpa", screen(private)),
            Stage("sensorcam", Fraunhofer(grid_in=grid, grid_out=focal)),
        )
    )
    system = OpticalSystem(
        trunk=trunk,
        split=split,
        branches=(Branch("sci", "transmit", sci), Branch("wfs", "reflect", wfs)),
    )
    input_field = Field(data=aperture, grid=grid, plane=PlaneKind.PUPIL)
    fxg, fyg = map(np.asarray, focal.coordinates())
    mask = jnp.asarray((np.abs(fxg - 3.0) < 0.6) & (np.abs(np.abs(fyg) - 0.5) < 0.7))
    return system, input_field, {"sci": mask, "wfs": mask}


def _ramp(n_steps, n_modes, scale_nm):
    directions = np.asarray([1.0, -0.6, 0.8, -0.4])[:n_modes]
    return jnp.asarray(
        np.arange(1, n_steps + 1)[:, None] * scale_nm * directions[None, :]
    )


def wfs_plus_science(npix=16, n_steps=8, sci_ncpa_nm=2.0):
    """Sense on the WFS arm, correct the shared DM, score the science arm.

    Args:
        npix: Pupil sampling.
        n_steps: Frames.
        sci_ncpa_nm: The science arm's private NCPA (the floor).

    Returns:
        A ``Scenario`` (regime ``multichannel``).
    """
    system, input_field, masks = _forked_system(npix, sci_ncpa_nm=sci_ncpa_nm)
    return Scenario(
        regime="multichannel",
        params=dict(
            system=system,
            input_field=input_field,
            shared_dm_stage="shared_dm",
            drift_stage="drift",
            sense=("wfs",),
            science="sci",
            masks=masks,
            drift_table=_ramp(n_steps, 4, 0.3),
            n_steps=n_steps,
            gain=1.0,
            regularization=1e-10,
        ),
    )


def ncpa_limited(npix=16, n_steps=8, sci_ncpa_nm=3.0):
    """The science-side blindness floor: shared drift held, NCPA remains.

    Args:
        npix: Pupil sampling.
        n_steps: Frames.
        sci_ncpa_nm: The science arm's private NCPA.

    Returns:
        A ``Scenario`` (regime ``multichannel``).
    """
    return wfs_plus_science(npix, n_steps, sci_ncpa_nm=sci_ncpa_nm)


def wfs_private_aliasing(npix=16, n_steps=8):
    """Drift in the SENSING arm's private modes only: the injection stress.

    Args:
        npix: Pupil sampling.
        n_steps: Frames.

    Returns:
        A ``Scenario`` (regime ``multichannel``).
    """
    system, input_field, masks = _forked_system(npix)
    return Scenario(
        regime="multichannel",
        params=dict(
            system=system,
            input_field=input_field,
            shared_dm_stage="shared_dm",
            drift_stage="drift",
            sense=("wfs",),
            science="sci",
            masks=masks,
            drift_table=jnp.zeros((n_steps, 4)),
            n_steps=n_steps,
            gain=1.0,
            regularization=1e-10,
            local_drift={"wfs": ("wfs_ncpa", _ramp(n_steps, 2, 0.5))},
        ),
    )


def dual_science_common_mode(npix=16, n_steps=6):
    """Two arms sense jointly (equal weights); both hold the shared drift.

    Args:
        npix: Pupil sampling.
        n_steps: Frames.

    Returns:
        A ``Scenario`` (regime ``multichannel``).
    """
    system, input_field, masks = _forked_system(npix)
    return Scenario(
        regime="multichannel",
        params=dict(
            system=system,
            input_field=input_field,
            shared_dm_stage="shared_dm",
            drift_stage="drift",
            sense=("sci", "wfs"),
            science="sci",
            masks=masks,
            drift_table=_ramp(n_steps, 4, 0.3),
            n_steps=n_steps,
            gain=1.0,
            regularization=1e-10,
        ),
    )


def _pointing_system(npix=16, sensor_defocus_nm=25.0):
    grid, _xg, _yg, aperture = _aperture(npix)
    focal = PixelGrid.focal(32, 0.5, Frame(WL, DIAM_M, "circumscribed"))
    zern = zernike_basis(grid, 4)  # Noll 1..4: piston, tip, tilt, focus
    low_order = ModeBasis(B=zern.B[1:], coeffs=jnp.zeros(3))
    corrector = ModeBasis(B=zern.B[1:], coeffs=jnp.zeros(3))
    bias = ModeBasis(B=zern.B[3:], coeffs=jnp.asarray([sensor_defocus_nm]))
    trunk = OpticalPath(
        stages=(
            Stage("jitter", PhaseScreen(low_order, grid, wavelength_nm=WL)),
            Stage("fsm", PhaseScreen(corrector, grid, wavelength_nm=WL)),
        )
    )
    split = BeamSplitter.energy(0.2, grid=grid, plane=PlaneKind.PUPIL)
    sci = OpticalPath(
        stages=(Stage("science", Fraunhofer(grid_in=grid, grid_out=focal)),)
    )
    sensor_arm = OpticalPath(
        stages=(
            Stage("defocus_bias", PhaseScreen(bias, grid, wavelength_nm=WL)),
            Stage("lowfscam", Fraunhofer(grid_in=grid, grid_out=focal)),
        )
    )
    system = OpticalSystem(
        trunk=trunk,
        split=split,
        branches=(
            Branch("sci", "transmit", sci),
            Branch("lowfs", "reflect", sensor_arm),
        ),
    )
    input_field = Field(data=aperture, grid=grid, plane=PlaneKind.PUPIL)
    fxg, fyg = map(np.asarray, focal.coordinates())
    radius = np.hypot(fxg, fyg)
    mask = jnp.asarray((radius > 1.5) & (radius < 4.0))
    return system, input_field, mask


def pointing_jitter(npix=16, n_steps=8, sensor_defocus_nm=25.0):
    """Hold the beam against tip/tilt/focus jitter with a pickoff low-order loop.

    A 20 percent pickoff feeds a defocused low-order camera; the loop
    integrates the response-matrix reconstruction onto a tip/tilt/focus
    corrector while the science arm is scored on an off-axis ring where
    jitter leaks light.

    Args:
        npix: Pupil sampling.
        n_steps: Frames.
        sensor_defocus_nm: Static defocus bias on the sensor arm (0 makes
            focus invisible at first order -- the physics the bias exists for).

    Returns:
        A ``Scenario`` (regime ``pointing``).
    """
    system, input_field, mask = _pointing_system(npix, sensor_defocus_nm)
    return Scenario(
        regime="pointing",
        params=dict(
            system=system,
            input_field=input_field,
            corrector_stage="fsm",
            drift_stage="jitter",
            sense="lowfs",
            science="sci",
            mask=mask,
            drift_table=_ramp(n_steps, 3, 0.5),
            n_steps=n_steps,
            gain=0.6,
            regularization=1e-9,
        ),
    )


def hardware_dm(npix=16, n_steps=12, dac_step_nm=None, n_dead=0, stuck_nm=None):
    """Dig against DM hardware honesty: DAC steps, dead and stuck actuators.

    The dig-from-cold configuration on an actuator-lattice ``ActuatorDM``
    whose command passes through the hardware transfer. Quantization sets a
    contrast floor no controller can pass (the model Jacobian keeps the
    ideal slope via the straight-through convention; the images see the
    staircase). Dead actuators zero their Jacobian columns -- the
    gain-calibrated model -- so regularized control digs around them. A
    stuck actuator is a static speckle source the live actuators must
    cancel. Probe amplitudes sit above any sensible ``dac_step_nm``; probing
    below the LSB is a real hardware failure mode, not a harness bug.

    Args:
        npix: Pupil sampling.
        n_steps: Control iterations.
        dac_step_nm: DAC quantization step in nm (``None`` = continuous).
        n_dead: Number of dead (gain-zero) actuators, spread over the grid.
        stuck_nm: If set, one central actuator is stuck at this value in nm.

    Returns:
        A ``Scenario`` (regime ``dig``).
    """
    from tiptilt.dm import ActuatorDM

    grid, xg, yg, aperture = _aperture(npix)
    focal = PixelGrid.focal(32, 0.5, Frame(WL, DIAM_M, "circumscribed"))
    n_across = max(12, npix // 2)
    n_active = n_across * n_across

    gains = None
    offsets = None
    if n_dead:
        dead = np.linspace(0, n_active - 1, n_dead, dtype=int)
        gains = jnp.ones(n_active).at[jnp.asarray(dead)].set(0.0)
    if stuck_nm is not None:
        stuck = n_active // 2
        gains = (jnp.ones(n_active) if gains is None else gains).at[stuck].set(0.0)
        offsets = jnp.zeros(n_active).at[stuck].set(float(stuck_nm))

    device = ActuatorDM.build(
        grid,
        n_across=n_across,
        pitch=1.0 / n_across,
        wavelength_nm=WL,
        dac_step_nm=dac_step_nm,
        actuator_gains=gains,
        actuator_offsets_nm=offsets,
    )
    path = OpticalPath(
        stages=(
            Stage("dm", device),
            Stage("science", Fraunhofer(grid_in=grid, grid_out=focal)),
        )
    )
    opd = 3.0 * np.cos(2 * np.pi * (3 * xg + yg))
    input_field = Field(
        data=jnp.asarray(aperture * np.exp(1j * 2 * np.pi * opd / WL)),
        grid=grid,
        plane=PlaneKind.PUPIL,
    )
    model_field = Field(data=aperture, grid=grid, plane=PlaneKind.PUPIL)
    fxg, fyg = map(np.asarray, focal.coordinates())
    mask = jnp.asarray((np.abs(fxg - 3.0) < 0.6) & (np.abs(fyg - 1.0) < 0.8))
    out, _ = path.propagate(input_field)
    initial = float(jnp.mean(jnp.abs(out.data[mask]) ** 2))
    return Scenario(
        regime="dig",
        params=dict(
            path=path,
            input_field=input_field,
            model_field=model_field,
            dm_indices=0,
            mask=mask,
            n_steps=n_steps,
            gain=0.6,
            regularization=1e-8,
            probes=probe_set(
                device.basis.influence_basis(grid),
                amplitude_nm=2.0,
                light=aperture,
                n_probes=3,
            ),
            target_contrast=0.05 * initial,
        ),
    )
