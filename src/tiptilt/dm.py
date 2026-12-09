"""The programmable deformable mirror: an actuator lattice with hardware.

The modal bases (Fourier, Zernike, segment piston/tip/tilt) command abstract
modes; a real deformable mirror is commanded per ACTUATOR. This module builds
that device in two parts.

``ActuatorLattice`` is a square lattice of ``n_across * n_across`` actuators
with one Gaussian influence function each, in the standard nearest-neighbor
coupling parameterization (``f(r) = coupling^((r/pitch)^2)``, so the surface
at the adjacent actuator is ``coupling`` of the poke, the ~10-15 percent of
electrostrictive and MEMS devices), peak-normalized so a unit coefficient is
a 1 nm OPD poke at the actuator. The surface is evaluated from two small
sampled matrices, never from one map per actuator.

``ActuatorDM`` is a ``PhaseScreen`` on that lattice, with optional hardware
(DAC steps, per-actuator gains and offsets, a stroke limit). Because it is an
ordinary ``PhaseScreen``, everything built on the control seams works on it
unchanged (``linearize``, ``close_dark_hole``, ``maintain_dark_hole``, the
estimators, the testbed), with the command vector in actuator space. The
lattice size sets the correctable field of view (a dark hole reaches about
``n_across / 2`` lambda/D).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf
from hwoutils.radial import get_center
from jaxtyping import Array
from physicaloptix import ModeBasis, PhaseScreen, PlaneKind

# tol: algorithm, influence samples below the smallest normal float32 are
# flushed to zero on purpose, so a float32 leaf never sees an underflow; the
# dropped tail is below 1.2e-38 of the poke.
_INFLUENCE_FLOOR = float(np.finfo(np.float32).tiny)


def _influence_samples(pix, centers, log_coupling, pitch):
    """Gaussian influence samples ``(len(pix), n)`` with the far tail flushed to 0."""
    samples = np.exp(log_coupling * (pix[:, None] - centers[None, :]) ** 2 / pitch**2)
    return np.where(samples < _INFLUENCE_FLOOR, 0.0, samples)


@jax.custom_jvp
def _round_straight_through(x):
    """``round(x)`` whose gradient is the identity (straight-through).

    The true derivative of rounding is zero almost everywhere, which would
    silently null every Jacobian column built by differentiating through a
    quantized mirror. The straight-through convention keeps the model
    Jacobian at the ideal slope -- exactly what a linearized controller
    assumes about its DAC -- while the staircase still bites in every
    propagated image.
    """
    return jnp.round(x)


@_round_straight_through.defjvp
def _round_straight_through_jvp(primals, tangents):
    (x,) = primals
    (t,) = tangents
    return jnp.round(x), t


class ActuatorLattice(eqx.Module):
    """An actuator-lattice OPD basis evaluated by two sampled matrices.

    The dense influence basis stores one ``(npix, npix)`` map per actuator,
    which stops being possible long before flight scale (two 96 x 96 lattices
    on a 2048-pixel pupil are ~600 GB). The influence function is separable,
    ``coupling^((x^2 + y^2) / pitch^2) = g(x) g(y)``, so the surface of the
    ``(n, n)`` command lattice ``C`` is evaluated as

        surface = Gy @ C @ Gx.T,   Gx[j, a] = g(x_j - cx_a)

    with ``Gx`` and ``Gy`` the Gaussian sampled at the pupil pixel
    coordinates (two ``(npix, n)`` matrices). Nothing per actuator is ever
    stored, the map is linear in the command, and it differentiates like any
    other pytree leaf. The surface equals the :meth:`influence_basis` stack
    contracted with the command, to floating-point tolerance. It does not
    wrap: an actuator at or beyond the grid edge contributes only the part of
    its influence inside the grid, and nothing appears on the opposite side.
    The lattice is square with a uniform pitch and every actuator is
    commandable; ``coeffs`` is the full ``(n * n,)`` command in row-major
    ``(y, x)`` order. Each unit coefficient is a 1 nm OPD poke at its
    actuator.

    PhaseScreen uses its coeffs, kind, grid_shape and opd map. Algorithms
    that need explicit influence functions take the sampled ModeBasis from
    :meth:`influence_basis`.

    Attributes:
        coeffs: The command, ``(n_across * n_across,)`` nm OPD pokes.
        gx: ``(npix, n_across)`` influence samples along x.
        gy: ``(npix, n_across)`` influence samples along y.
        centers: Actuator centers, ``(n_across * n_across, 2)`` in
            pupil-diameter units, row-major ``(y, x)`` order.
        n_across: Actuators across the lattice.
        npix: Pupil grid size the surface is evaluated on.
        step: Pupil grid pixel step in pupil-diameter units.
        grid_center: Optical axis ``(x, y)`` of the pupil grid in pixels.
        pitch: Actuator pitch in pupil-diameter units.
        coupling: Nearest-neighbor influence fraction.
    """

    coeffs: Array
    gx: Array
    gy: Array
    centers: Array
    n_across: int = eqx.field(static=True)
    npix: int = eqx.field(static=True)
    step: float = eqx.field(static=True)
    grid_center: tuple[float, float] = eqx.field(static=True)
    pitch: float = eqx.field(static=True)
    coupling: float = eqx.field(static=True)

    @classmethod
    def build(cls, grid, *, n_across, pitch, coupling=0.15, center=(0.0, 0.0)):
        """Build the lattice on a pupil grid.

        Args:
            grid: The pupil ``PixelGrid`` (half-pixel-offset coordinates in
                pupil-diameter units).
            n_across: Actuators across the lattice.
            pitch: Actuator pitch in pupil-diameter units.
            coupling: Influence at the adjacent actuator as a fraction of the
                poke (sets the Gaussian width, ``sigma = pitch /
                sqrt(-ln coupling)``).
            center: ``(x, y)`` of the lattice center in pupil-diameter units.

        Returns:
            An ``ActuatorLattice`` with zero command.

        Raises:
            ValueError: If ``coupling`` is not in (0, 1), ``pitch`` is not
                positive, or the grid is not axis aligned.
        """
        if not 0.0 < coupling < 1.0:
            raise ValueError(f"coupling must be in (0, 1), got {coupling}")
        if pitch <= 0.0:
            raise ValueError(f"pitch must be positive, got {pitch}")
        npix = grid.shape[0]
        _, lattice_center_x = get_center((n_across, n_across))
        lattice = (np.arange(n_across) - lattice_center_x) * pitch
        cx = lattice + center[0]
        cy = lattice + center[1]
        xc, yc = np.meshgrid(cx, cy)
        centers = np.stack([xc.ravel(), yc.ravel()], axis=1)

        coords = grid.coordinates()
        x_pix = np.asarray(coords.x)[0]
        y_pix = np.asarray(coords.y)[:, 0]
        if not (
            np.array_equal(coords.x, np.broadcast_to(x_pix[None, :], grid.shape))
            and np.array_equal(coords.y, np.broadcast_to(y_pix[:, None], grid.shape))
        ):
            raise ValueError("the lattice needs an axis-aligned pupil grid")
        # f(r) = coupling^((r/pitch)^2): Gaussian with f(0)=1, f(pitch)=coupling.
        log_coupling = np.log(coupling)
        gx = _influence_samples(x_pix, cx, log_coupling, pitch)
        gy = _influence_samples(y_pix, cy, log_coupling, pitch)
        return cls(
            coeffs=jnp.zeros(n_across * n_across),
            gx=as_float_leaf(gx),
            gy=as_float_leaf(gy),
            centers=jnp.asarray(centers),
            n_across=int(n_across),
            npix=int(npix),
            step=float(grid.step),
            grid_center=(float(grid.center_x), float(grid.center_y)),
            pitch=float(pitch),
            coupling=float(coupling),
        )

    @property
    def kind(self):
        """What the modes physically are: always ``"opd"``."""
        return "opd"

    @property
    def n_modes(self):
        """Number of commandable actuators."""
        return self.n_across * self.n_across

    @property
    def grid_shape(self):
        """Spatial shape of the sampled surface."""
        return (self.npix, self.npix)

    def opd(self):
        """The OPD map of the current command, ``(npix, npix)`` in nm."""
        return self.surface(self.coeffs)

    def surface(self, command):
        """The OPD map of an arbitrary command, ``(npix, npix)`` in nm.

        The command is cast to the lattice precision, so a float64 command on
        a float32 lattice is evaluated in float32.
        """
        lattice = jnp.reshape(command, (self.n_across, self.n_across))
        return self.gy @ lattice.astype(self.gy.dtype) @ self.gx.T

    def influence_basis(self, grid):
        """The explicit per-actuator influence maps, sampled directly on a grid.

        For work that needs one map per actuator (a dense Jacobian, probe
        amplitudes scaled by the sampled OPD). Each map is the Gaussian
        ``coupling^((r/pitch)^2)`` about one lattice center, and the stack
        contracted with a command equals :meth:`surface` to floating-point
        tolerance. The stack costs ``n_modes * npix**2`` values: use it only
        at modest scale.

        Args:
            grid: The pupil ``PixelGrid`` the lattice was built on.

        Returns:
            A ``ModeBasis`` with ``B`` of shape ``(n_modes, npix, npix)`` in nm
            and zero coefficients, in the lattice command order.

        Raises:
            ValueError: If ``grid`` is not the grid the lattice was built on
                (its size, its pixel step or its center differs).
        """
        if grid.shape != self.grid_shape:
            raise ValueError(
                f"grid {grid.shape} does not match the lattice grid {self.grid_shape}"
            )
        if float(grid.step) != self.step:
            raise ValueError(
                f"grid step {float(grid.step)} does not match the lattice grid "
                f"step {self.step}"
            )
        grid_center = (float(grid.center_x), float(grid.center_y))
        if grid_center != self.grid_center:
            raise ValueError(
                f"grid center {grid_center} does not match the lattice grid "
                f"center {self.grid_center}"
            )
        n = self.n_across
        gx = jnp.asarray(self.gx)
        gy = jnp.asarray(self.gy)
        # B[(a, b)] = outer(gy[:, a], gx[:, b]) in (y, x) row-major order.
        modes = jnp.einsum("ja,ib->abji", gy, gx).reshape(n * n, self.npix, self.npix)
        return ModeBasis(B=modes, coeffs=jnp.zeros(self.n_modes))


def _positive_finite(x):
    """Whether ``x`` is a finite number above zero."""
    return math.isfinite(x) and x > 0.0


def _optional_float_leaf(x):
    """Store an optional per-actuator table as a float leaf, ``None`` stays ``None``."""
    return None if x is None else as_float_leaf(x)


def _optional_float(x):
    """Store an optional scalar as a Python float, ``None`` stays ``None``."""
    return None if x is None else float(x)


class ActuatorDM(PhaseScreen):
    """A deformable mirror on an :class:`ActuatorLattice`: flight-scale ready.

    The inherited with_command sets the lattice command. Command derivatives
    differentiate through the separable surface evaluation. Use this device
    when a dense influence-function stack would exceed memory.

    By default the mirror is ideal: the surface is the influence-function
    sum of the commanded strokes. The optional hardware fields make it realize
    its command imperfectly, as every driver, estimator and ``jacfwd``-built
    Jacobian sees it (the ``isinstance`` seams see a ``PhaseScreen``)::

        realized = gains * quantize(command) + offsets

    - ``dac_step_nm``: DAC least-significant-bit quantization (straight-
      through gradient, so model Jacobians keep the ideal slope while every
      image sees the staircase). Probe amplitudes must exceed the step or
      pairwise probing loses its signal -- real hardware physics.
    - ``actuator_gains``: per-actuator response (1 = perfect, 0 = dead).
      Gains flow into ``jacfwd`` Jacobians, so the model is gain-CALIBRATED:
      dead columns vanish and Tikhonov-regularized control works around
      them. An uncalibrated (model does not know) device needs a model-path
      vs truth-path split, which is a driver seam, not a device property.
    - ``actuator_offsets_nm``: additive surface offsets; a stuck actuator is
      gain 0 plus its stuck value here.
    - ``stroke_limit_nm``: per-actuator OPD limit applied by :meth:`clip`; pass
      it as the harness ``stroke_cap_nm`` to enforce it inside a loop.

    Attributes:
        basis: The ``ActuatorLattice`` (its ``coeffs`` are the command).
        actuator_gains: Optional ``(n_across * n_across,)`` response gains.
        actuator_offsets_nm: Optional ``(n_across * n_across,)`` additive
            offsets in nm.
        dac_step_nm: Optional DAC step in nm (``None`` = continuous).
        stroke_limit_nm: Optional per-actuator OPD limit in nm (``None`` =
            unlimited).
    """

    basis: ActuatorLattice
    actuator_gains: Array | None = eqx.field(converter=_optional_float_leaf)
    actuator_offsets_nm: Array | None = eqx.field(converter=_optional_float_leaf)
    dac_step_nm: float | None = eqx.field(static=True, converter=_optional_float)
    stroke_limit_nm: float | None = eqx.field(static=True, converter=_optional_float)

    def __init__(
        self,
        basis,
        grid,
        *,
        wavelength_nm,
        plane=PlaneKind.PUPIL,
        actuator_gains=None,
        actuator_offsets_nm=None,
        dac_step_nm=None,
        stroke_limit_nm=None,
    ):
        """Wrap a lattice as a phase stage with an optional hardware model.

        Args:
            basis: The ``ActuatorLattice`` (its ``coeffs`` are the command).
            grid: The pupil ``PixelGrid`` the lattice was built on.
            wavelength_nm: Design wavelength of the phase screen.
            plane: The plane the mirror sits in (``INTERMEDIATE`` for an
                out-of-pupil mirror behind a Fresnel relay).
            actuator_gains: Optional per-actuator response gains (0 = dead).
            actuator_offsets_nm: Optional per-actuator offsets in nm (a stuck
                actuator is gain 0 plus its value here).
            dac_step_nm: Optional DAC quantization step in nm.
            stroke_limit_nm: Optional per-actuator OPD limit in nm.
        """
        super().__init__(basis, grid, wavelength_nm=wavelength_nm, plane=plane)
        self.actuator_gains = actuator_gains
        self.actuator_offsets_nm = actuator_offsets_nm
        self.dac_step_nm = dac_step_nm
        self.stroke_limit_nm = stroke_limit_nm

    @classmethod
    def build(
        cls,
        grid,
        *,
        n_across,
        pitch,
        wavelength_nm,
        coupling=0.15,
        center=(0.0, 0.0),
        plane=PlaneKind.PUPIL,
        **hardware,
    ):
        """Build the mirror on a pupil grid (see :meth:`ActuatorLattice.build`).

        Args:
            grid: The pupil ``PixelGrid``.
            n_across: Actuators across the lattice.
            pitch: Actuator pitch in pupil-diameter units.
            wavelength_nm: Design wavelength of the phase screen.
            coupling: Nearest-neighbor influence fraction.
            center: ``(x, y)`` of the lattice center in pupil-diameter units.
            plane: The plane the mirror sits in (``INTERMEDIATE`` for an
                out-of-pupil mirror behind a Fresnel relay).
            **hardware: Any of ``dac_step_nm``, ``actuator_gains``,
                ``actuator_offsets_nm`` and ``stroke_limit_nm`` (see the class
                docstring); omitted fields leave the mirror ideal.

        Returns:
            An ``ActuatorDM`` with zero command.
        """
        lattice = ActuatorLattice.build(
            grid, n_across=n_across, pitch=pitch, coupling=coupling, center=center
        )
        return cls(lattice, grid, wavelength_nm=wavelength_nm, plane=plane, **hardware)

    def __check_init__(self):
        """Validate the hardware fields against the lattice."""
        if self.dac_step_nm is not None and not _positive_finite(self.dac_step_nm):
            raise ValueError(f"dac_step_nm must be positive, got {self.dac_step_nm}")
        if self.stroke_limit_nm is not None and not _positive_finite(
            self.stroke_limit_nm
        ):
            raise ValueError(
                f"stroke_limit_nm must be positive, got {self.stroke_limit_nm}"
            )
        n_modes = self.basis.n_modes
        for name, values in (
            ("actuator_gains", self.actuator_gains),
            ("actuator_offsets_nm", self.actuator_offsets_nm),
        ):
            if values is not None and values.shape != (n_modes,):
                raise ValueError(
                    f"{name} must have shape ({n_modes},), got {tuple(values.shape)}"
                )

    @property
    def centers(self):
        """Actuator centers, ``(n_across * n_across, 2)`` in pupil-diameter units."""
        return self.basis.centers

    def realized_command(self, command=None):
        """The command in nm after quantization, gains and offsets.

        The DAC rounds the command to its physical staircase. Its
        straight-through derivative treats rounding as the identity, so
        command tangents retain the per-actuator gains. An ideal mirror
        returns the command unchanged.

        Args:
            command: Actuator strokes in nm; default is the current command.

        Returns:
            The strokes the actuators produce, shape ``(n_across * n_across,)``.
        """
        command = self.command if command is None else command
        if self.dac_step_nm is not None:
            command = self.dac_step_nm * _round_straight_through(
                command / self.dac_step_nm
            )
        if self.actuator_gains is not None:
            command = self.actuator_gains * command
        if self.actuator_offsets_nm is not None:
            command = command + self.actuator_offsets_nm
        return command

    def clip(self, command):
        """Per-actuator stroke clipping (identity when unlimited).

        Args:
            command: Actuator strokes in nm.

        Returns:
            The command, clipped to ``[-stroke_limit_nm, stroke_limit_nm]``.
        """
        if self.stroke_limit_nm is None:
            return command
        return jnp.clip(command, -self.stroke_limit_nm, self.stroke_limit_nm)

    def opd(self):
        """The applied optical path difference after the hardware response."""
        return self.basis.surface(self.realized_command())

    def surface(self, command):
        """The OPD map a command produces, ``(npix, npix)`` in nm."""
        return self.basis.surface(self.realized_command(command))


__all__ = [
    "ActuatorDM",
    "ActuatorLattice",
]
