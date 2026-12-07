"""Tests for the maintained-residual export through the speckle seam."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import d2s, s2d
from hwoutils.epoch import Epoch
from optixstuff import OUT_OF_LINEAR_RANGE
from optixstuff.grids import Frame, PixelGrid
from optixstuff.speckle import AbstractSpeckleField
from physicaloptix import (
    Field,
    Fraunhofer,
    ModeBasis,
    OpticalPath,
    PhaseScreen,
    PlaneKind,
    Stage,
)

from tiptilt import Plant
from tiptilt.control import DarkZoneModel, EFCController, close_dark_hole
from tiptilt.maintenance import maintain_dark_hole, maintained_residual_field
from tiptilt.sensing import OracleEstimator

EPOCH = Epoch()

pytestmark = pytest.mark.float64_only(reason="export of actively controlled residuals")

WL = 500.0
_KS = [(3, 1), (3, 0), (2, 1), (4, 1)]


def _fourier_basis(npix, freqs, amp_nm=4.0):
    xg, yg = map(np.asarray, PixelGrid.pupil(npix).coordinates())
    modes = []
    for kx, ky in freqs:
        arg = 2 * np.pi * (kx * xg + ky * yg)
        modes.append(amp_nm * np.cos(arg))
        modes.append(amp_nm * np.sin(arg))
    stack = jnp.asarray(np.stack(modes))
    return ModeBasis(B=stack, coeffs=jnp.zeros(stack.shape[0]))


def _setup(npix=16):
    pupil = PixelGrid.pupil(npix)
    focal = PixelGrid.focal(32, 0.5, Frame(WL, 1.0, "circumscribed"))
    xg, yg = map(np.asarray, pupil.coordinates())
    aperture = (xg**2 + yg**2 <= 0.25).astype(complex)
    field = Field(data=jnp.asarray(aperture), grid=pupil, plane=PlaneKind.PUPIL)
    drift_basis = _fourier_basis(npix, _KS[:2])  # 4 modes, inside the DM span
    dm_basis = _fourier_basis(npix, _KS)  # 8 modes
    path = OpticalPath(
        stages=(
            Stage("wfe", PhaseScreen(drift_basis, pupil, wavelength_nm=WL)),
            Stage("dm", PhaseScreen(dm_basis, pupil, wavelength_nm=WL)),
            Stage("science", Fraunhofer(grid_in=pupil, grid_out=focal)),
        )
    )
    fxg, fyg = map(np.asarray, focal.coordinates())
    mask = jnp.asarray((np.abs(fxg - 3.0) < 0.8) & (np.abs(fyg - 1.0) < 0.8))
    return path, field, mask


def _ramp_drift(scale_nm=0.3):
    direction = jnp.asarray([1.0, -0.6, 0.8, -0.4])

    def eps(time_d):
        return scale_nm * time_d * d2s * direction

    return eps


COMMON = dict(n_steps=6, dt_s=1.0)


def _loop(path, field, mask, *, command0=None, gain=0.7, drift=None):
    """The plant with the ramp drift, the model linearized at ``command0``, its
    EFC law and the oracle sensor."""
    model = DarkZoneModel.build(
        path, 1, mask, jacobian_field=field, operating_point=command0
    )
    return (
        Plant.build(
            path,
            field,
            1,
            drift=_ramp_drift() if drift is None else drift,
            drift_stage=0,
        ),
        model,
        EFCController.build(model, gain=gain, regularization=1e-9),
        OracleEstimator(),
    )


def test_maintain_returns_trajectory_when_asked():
    path, field, mask = _setup()
    command, history, trajectory = maintain_dark_hole(
        *_loop(path, field, mask),
        return_trajectory=True,
        **COMMON,
    )
    assert trajectory.shape == (COMMON["n_steps"], command.shape[0])
    # frame 0 is the pre-correction operating point (command0 = zeros here)
    assert jnp.allclose(trajectory[0], jnp.zeros_like(command))
    # the classic 2-tuple contract is unchanged
    command2, history2 = maintain_dark_hole(*_loop(path, field, mask), **COMMON)
    assert jnp.allclose(command2, command) and jnp.allclose(history2, history)


def _dug_command0(path, field, mask):
    # The export's contract: a maintenance loop about a DUG operating point,
    # so excursions stay drift-scale and the linearization is tight.
    model = DarkZoneModel.build(path, 1, mask, jacobian_field=field)
    command0, _ = close_dark_hole(
        Plant.build(path, field, 1),
        model,
        EFCController.build(model, gain=0.6, regularization=1e-9),
        OracleEstimator(),
        n_steps=10,
    )
    return command0


def test_realized_field_matches_direct_propagation():
    """Direct propagation anchors the residual at the design wavelength.

    At twice that wavelength the path-length derivative halves. Its isolated
    halo quarters (exact-algebra); exporting an amplitude law keeps it fixed.
    """
    path, field, mask = _setup()
    command0 = _dug_command0(path, field, mask)
    loop = _loop(path, field, mask, command0=command0)
    residual, _history = maintained_residual_field(*loop, **COMMON, epoch=EPOCH)
    _, _, trajectory = maintain_dark_hole(
        *loop,
        command0=command0,
        return_trajectory=True,
        **COMMON,
    )
    eps = _ramp_drift()
    halo = eqx.tree_at(
        lambda f: f.response.e_nom, residual, jnp.zeros_like(residual.response.e_nom)
    )
    blue, red = halo.realize(
        wavelength_nm=jnp.array([WL, 2 * WL]), elapsed_s=3.0
    ).image.data
    assert float(blue.sum()) > 0.0
    np.testing.assert_allclose(red, 0.25 * blue, rtol=1e-12, atol=0)
    for k in (0, 3, 5):
        drifted = eqx.tree_at(
            lambda p: (p.stages[0].op, p.stages[1].op),
            path,
            (
                path.stages[0].op.with_command(eps(k * COMMON["dt_s"] * s2d)),
                path.stages[1].op.with_command(trajectory[k]),
            ),
        )
        out, _ = drifted.propagate(field)
        # compare in the seam's flux-fraction units: floor + delta == full
        norm = residual.response.input_energy
        direct = jnp.abs(out.data) ** 2 * out.grid.pixel_area / norm
        linear = (
            jnp.abs(residual.response.e_nom) ** 2 * residual.grid.pixel_area / norm
            + residual.realize(
                wavelength_nm=WL, elapsed_s=k * COMMON["dt_s"]
            ).image.data
        )
        err = jnp.linalg.norm(linear - direct) / jnp.linalg.norm(direct)
        assert float(err) < 1e-3, f"frame {k}: rel err {float(err):.2e}"


def test_seam_contract_and_closed_beats_open():
    path, field, mask = _setup()
    command0 = _dug_command0(path, field, mask)
    kwargs = dict(**COMMON, epoch=EPOCH)
    closed, _ = maintained_residual_field(
        *_loop(path, field, mask, command0=command0), **kwargs
    )
    opened, _ = maintained_residual_field(
        *_loop(path, field, mask, command0=command0, gain=0.0), **kwargs
    )
    assert isinstance(closed, AbstractSpeckleField)
    late = (COMMON["n_steps"] - 1) * COMMON["dt_s"]
    # The exported tangent has no remainder bound, so it is never in range.
    assert closed.realize(wavelength_nm=WL, elapsed_s=late).status == (
        OUT_OF_LINEAR_RANGE
    )
    d_closed = closed.realize(wavelength_nm=WL, elapsed_s=late).image.data
    d_open = opened.realize(wavelength_nm=WL, elapsed_s=late).image.data
    assert d_closed.shape == d_open.shape and bool(jnp.all(jnp.isfinite(d_closed)))
    # the seam carries the controller conditioning: closed-loop residual
    # energy in the hole is far below open loop
    closed_mask = float(jnp.mean(jnp.abs(d_closed[mask])))
    open_mask = float(jnp.mean(jnp.abs(d_open[mask])))
    assert closed_mask < 0.2 * open_mask
