"""Small optical systems that the tests of the control loops share."""

from dataclasses import dataclass
from dataclasses import field as dataclass_field

import jax.numpy as jnp
import numpy as np
from hwoutils.constants import d2s, nm2m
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

from tiptilt import Plant
from tiptilt.control import DarkZoneModel, EFCController, close_dark_hole
from tiptilt.sensing import OracleEstimator, probe_set

WL = 500.0
DIAM_M = 0.02


@dataclass
class Scenario:
    """The optics, the drive and the budget of one small problem."""

    params: dict = dataclass_field(default_factory=dict)


def oracle_dig(params, gain=None):
    """Dig with a known field: ``(command, contrast history)``."""
    model = DarkZoneModel.build(
        params["path"],
        params["dm_indices"],
        params["mask"],
        jacobian_field=params.get("model_field") or params["input_field"],
    )
    controller = EFCController.build(
        model,
        gain=params["gain"] if gain is None else gain,
        regularization=params["regularization"],
    )
    plant = Plant.build(params["path"], params["input_field"], params["dm_indices"])
    return close_dark_hole(
        plant, model, controller, OracleEstimator(), n_steps=params["n_steps"]
    )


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


def dig_from_cold(npix=16, n_steps=15, actuator_dm=False):
    """A single-DM dig from a static phase aberration (the digging baseline).

    Args:
        npix: Pupil sampling.
        n_steps: Control iterations.
        actuator_dm: Command a programmable actuator-lattice ``ActuatorDM``
            (influence functions, actuator-space commands) instead of the
            modal Fourier mirror.

    Returns:
        A ``Scenario``.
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
        "one_dm": Scenario(params={**common, "dm_indices": (0,)}),
        "two_dm": Scenario(params={**common, "dm_indices": (0, 2)}),
    }


def hold_against_drift(npix=16, n_steps=12):
    """Dig, then hold a ramp drift: the maintenance benchmark.

    Args:
        npix: Pupil sampling.
        n_steps: Maintenance frames.

    Returns:
        A ``Scenario`` with the dug ``command0``.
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
        A ``Scenario``.
    """
    system, input_field, masks = _forked_system(npix, sci_ncpa_nm=sci_ncpa_nm)
    return Scenario(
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
        A ``Scenario``.
    """
    system, input_field, mask = _pointing_system(npix, sensor_defocus_nm)
    return Scenario(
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
        A ``Scenario``.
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
