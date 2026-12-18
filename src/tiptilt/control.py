"""Deformable-mirror wavefront control: models, controllers, and the EFC loop.

Wavefront control and its design calculations require float64.

The control problem factors onto two symmetric seams sharing one currency:

- ``DarkZoneModel``: the controller-facing linearization of a path -- the
  stacked dark-zone Jacobian ``g_dz = d(E_dz)/d(command)`` (broadband via
  sqrt-weighted per-wavelength stacking), built ONCE at an operating point,
  plus the command plumbing (``set_commands``/``focal_of``/``contrast``).
- ``AbstractController``: ``command_delta(estimate) -> (new_self, delta)``.
  Stateless laws (EFC / stroke minimization) return themselves unchanged;
  stateful ones (a predictive AR feed-forward) advance their state.
- ``AbstractEstimator`` (in ``tiptilt.sensing``): ``estimate(model, command,
  plant, key) -> (new_self, e_hat)``, the measurement half.

``close_dark_hole`` is a thin driver over these seams: it takes the ``Plant``
(the truth: path, entrance field, detector, drift), the model, the controller
and the estimator as objects, and scores the loop on the plant. The oracle loop
is a ``lax.scan`` with ONE propagation per step (read the true field, correct);
the estimated and relinearizing loops are Python-unrolled (probing is a
multi-propagation, keyed-noise step). Every propagation is pure, so the loops
differentiate through the feedback.
"""

from itertools import pairwise

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_complex_leaf, as_float_leaf, is_traced
from hwoutils.precision import like, require_float64
from jaxtyping import Array

from tiptilt._loop import _closed_loop
from tiptilt.plant import Plant, _apply_command, _command_layout
from tiptilt.sensing import AbstractEstimator, OracleEstimator


class DarkZoneModel(eqx.Module):
    """The controller-facing dark-zone linearization of one optical path.

    Carries the stacked control Jacobian and the command plumbing every
    estimator and controller shares. The dark-zone ordering is
    wavelength-major, pixel-minor; ``stack_weights`` map an UNWEIGHTED field
    estimate onto the Jacobian's weighted stacking.

    The model already weighted the WAVELENGTH axis (a broadband hole digs
    each sub-band in proportion to its spectral weight). ``pixel_weights``
    opens the same door on the SPATIAL axis, so "dig where it matters" is a
    controller input rather than a binary mask choice: the two compose as
    ``stack_weights[l, k] = sqrt(spectrum[l] * pixel[k])``, and weighted
    least squares is the same normal equations with the weights folded into
    the rows. Uniform weights reproduce the unweighted behavior exactly.
    Weights are used only through ratios, so their overall scale is
    irrelevant and the library deliberately does not normalize them (a
    caller may be carrying posterior probability mass and want it readable).

    Attributes:
        path: The DESIGN optical path (commands applied by ``set_commands``).
        design_field: The design entrance field the Jacobian was built on and
            the probe model propagates (the unaberrated pupil for an honest
            loop; the true field for an oracle).
        indices: DM stage indices, in command-stacking order.
        split_points: Cumulative mode counts carving the stacked command.
        mask: Boolean dark-zone mask.
        weights: Unit-sum wavelength weights (ones for a monochromatic field).
        sqrt_weights: Their square roots.
        pixel_weights: Per-dark-zone-pixel weights (ones when uniform).
        stack_weights: Per-(wavelength, pixel) sqrt weights, stacked.
        g_dz: The dark-zone Jacobian, shape ``(n_stack, n_total)``.
        operating_point: The command the Jacobian was built at.
    """

    path: eqx.Module
    design_field: eqx.Module
    indices: tuple = eqx.field(static=True)
    split_points: tuple = eqx.field(static=True)
    mask: Array
    weights: Array = eqx.field(converter=as_float_leaf)
    sqrt_weights: Array = eqx.field(converter=as_float_leaf)
    pixel_weights: Array = eqx.field(converter=as_float_leaf)
    stack_weights: Array = eqx.field(converter=as_float_leaf)
    g_dz: Array = eqx.field(converter=as_complex_leaf)
    operating_point: Array = eqx.field(converter=as_float_leaf)

    @property
    def n_total(self):
        """Total stacked command length."""
        return self.g_dz.shape[1]

    def set_commands(self, command):
        """The path with the stacked ``command`` split onto its mirrors."""
        return _apply_command(self.path, self.indices, self.split_points, command)

    def focal_of(self, command, field):
        """The focal data for a command applied to a given entrance field."""
        out, _ = self.set_commands(command).propagate(field)
        return out.data

    def focal(self, command):
        """The design focal data: ``design_field`` through the design path."""
        return self.focal_of(command, self.design_field)

    def embed_command(self, coefficients, stage):
        """A stacked command that is ``coefficients`` on one mirror, zero elsewhere.

        Args:
            coefficients: The mirror's own command vector.
            stage: Stage index of that mirror (one of ``indices``).

        Returns:
            The vector of length ``n_total``; use it to build probes for a
            model with more than one mirror.

        Raises:
            ValueError: If ``stage`` is not a commanded mirror or the length
                does not match that mirror.
        """
        if stage not in self.indices:
            raise ValueError(f"stage {stage} is not one of the model's mirrors")
        position = self.indices.index(stage)
        edges = (0, *self.split_points, self.n_total)
        start, stop = edges[position], edges[position + 1]
        coefficients = as_float_leaf(coefficients)
        if coefficients.shape != (stop - start,):
            raise ValueError(
                f"stage {stage} takes {stop - start} coefficients, got "
                f"shape {coefficients.shape}"
            )
        return jnp.zeros(self.n_total).at[start:stop].set(coefficients)

    def dark_zone_unweighted(self, data):
        """Flattened complex dark-zone vector, unweighted (mono or stacked)."""
        if data.ndim == 2:
            return data[self.mask]
        return data[:, self.mask].reshape(-1)

    def weighted_contrast(self, weighted):
        """Pixel- and spectrum-weighted mean dark-zone intensity.

        Args:
            weighted: Field already multiplied by ``stack_weights``, either
                complex or stacked as its real parts followed by its imaginary parts.
        """
        require_float64("DarkZoneModel.weighted_contrast", self, weighted)
        weighted = like(weighted, self.pixel_weights)
        return jnp.sum(jnp.abs(weighted) ** 2) / jnp.sum(self.pixel_weights)

    def contrast(self, data):
        """Pixel- and spectrum-weighted mean dark-zone intensity of focal data."""
        return self.weighted_contrast(self.weighted_dark_zone(data))

    @classmethod
    def build(
        cls,
        path,
        dm_indices,
        dark_zone_mask,
        *,
        jacobian_field,
        operating_point=None,
        pixel_weights=None,
        materialize_jacobian=True,
    ):
        """Linearize a path's dark zone about an operating point.

        Args:
            path: An ``OpticalPath`` whose ``dm_indices`` stages are
                ``PhaseScreen`` deformable mirrors.
            dm_indices: A stage index or tuple of stage indices.
            dark_zone_mask: Boolean focal-plane mask (static).
            jacobian_field: The entrance field the Jacobian is built on, kept as
                ``design_field`` (the DESIGN field for an honest loop; the true
                field for an oracle).
            operating_point: Stacked command to linearize at; defaults to
                zeros (the dig-from-cold base point). A maintenance loop
                passes the pre-dug command.
            pixel_weights: Optional nonnegative per-dark-zone-pixel weights,
                shape ``(n_dz,)`` in the mask's flattened order, defaulting to
                uniform. Only ratios matter, so the scale is free and the
                library does not normalize them. Weights are STATIC per build
                (they change per target or epoch, not per iteration), so the
                intended pattern is rebuilding the model per visit. A pixel
                weighted zero leaves the solve entirely, which also removes it
                from what the Tikhonov regularization sees.
            materialize_jacobian: Build the dense ``g_dz`` by ``jacfwd``
                (default). ``False`` leaves ``g_dz`` as an EMPTY
                ``(0, n_total)`` placeholder for the matrix-free controller,
                which linearizes on demand instead; the dense controllers
                refuse such a model.

        Returns:
            A ``DarkZoneModel``.

        Raises:
            ValueError: If ``dark_zone_mask`` selects no pixels, or
                ``pixel_weights`` has the wrong shape or a negative entry.
        """
        require_float64(
            "DarkZoneModel.build", path, jacobian_field, operating_point, pixel_weights
        )
        indices, split_points = _command_layout(path, dm_indices)
        mask = jnp.asarray(dark_zone_mask)
        if not bool(jnp.any(mask)):
            raise ValueError("dark_zone_mask selects no pixels")

        n_total = sum(path.stages[i].op.command.size for i in indices)

        spectrum = jacobian_field.spectrum
        weights = jnp.ones(1)
        if spectrum is not None and spectrum.bands[0].width_nm > 0:
            weights = spectrum.weights()[0] / spectrum.bands[0].width_nm
        sqrt_weights = jnp.sqrt(weights)
        n_dark = int(jnp.sum(mask))
        if pixel_weights is None:
            pixel_w = jnp.ones(n_dark)
        else:
            pixel_w = as_float_leaf(pixel_weights)
            if pixel_w.shape != (n_dark,):
                raise ValueError(
                    f"pixel_weights has shape {pixel_w.shape}; expected "
                    f"({n_dark},) to match the dark-zone pixel count"
                )
            if bool(jnp.any(pixel_w < 0.0)):
                raise ValueError("pixel_weights must be nonnegative")
        sqrt_pixel_w = jnp.sqrt(pixel_w)
        # Composed sqrt weights: stack_weights[l, k] = sqrt(spectrum_l * pixel_k),
        # so the spectral and spatial axes multiply rather than compete.
        stack_weights = (sqrt_weights[:, jnp.newaxis] * sqrt_pixel_w).reshape(-1)
        if operating_point is None:
            operating_point = jnp.zeros(n_total)
        else:
            operating_point = as_float_leaf(operating_point)

        # A weighted view for the Jacobian only; the model's public
        # dark-zone vector stays unweighted (the estimators' convention).
        # Scaling a row by sqrt(w) is what turns the least squares the
        # controllers solve into the WEIGHTED least squares.
        def weighted_dark_zone(data):
            if data.ndim == 2:
                return sqrt_pixel_w * data[mask]
            return (
                sqrt_weights[:, jnp.newaxis] * sqrt_pixel_w * data[:, mask]
            ).reshape(-1)

        model = cls(
            path=path,
            design_field=jacobian_field,
            indices=indices,
            split_points=split_points,
            mask=mask,
            weights=weights,
            sqrt_weights=sqrt_weights,
            pixel_weights=pixel_w,
            stack_weights=stack_weights,
            g_dz=jnp.zeros((0, n_total)),  # placeholder, replaced below
            operating_point=operating_point,
        )
        if not materialize_jacobian:
            return model
        g_dz = jax.jacfwd(
            lambda c: weighted_dark_zone(model.focal_of(c, jacobian_field))
        )(operating_point)
        return eqx.tree_at(lambda m: m.g_dz, model, g_dz)

    @property
    def has_jacobian(self):
        """Whether the dense ``g_dz`` was materialized."""
        return self.g_dz.shape[0] > 0

    def weighted_dark_zone(self, data):
        """The sqrt-weighted dark-zone vector for a slice or spectral stack."""
        require_float64("DarkZoneModel.weighted_dark_zone", self, data)
        if data.ndim == 2:
            return jnp.sqrt(self.pixel_weights) * data[self.mask]
        return self.stack_weights * self.dark_zone_unweighted(data)


def _require_jacobian(model, law):
    if not model.has_jacobian:
        raise ValueError(
            f"{law} needs a materialized Jacobian; build the DarkZoneModel with "
            "materialize_jacobian=True or use MatrixFreeEFCController"
        )


class AbstractController(eqx.Module):
    """The control seam: a field estimate in, a command delta out.

    ``command_delta`` returns ``(new_self, delta)`` so stateful laws (a
    predictive feed-forward carrying an AR state) advance while stateless
    ones (EFC, stroke minimization) return themselves unchanged. A law that
    linearizes on demand also defines ``relinearize(command) -> new_self``,
    and the loop drivers call it at the current command before every step.
    """

    def command_delta(self, estimate):
        """The command update for an unweighted dark-zone field estimate."""
        raise NotImplementedError


class EFCController(AbstractController):
    """Electric-field conjugation: one regularized real least squares.

    The classic dark-hole law: stack the Jacobian's real and imaginary rows
    (a real command cancels a complex field), Tikhonov-regularize, and apply
    a fixed gain. Energy minimization with a fixed multiplier is the same
    matrix; stroke minimization differs only in how the multiplier is chosen.

    Attributes:
        control_matrix: ``(n_total, 2 n_stack)`` solve of the regularized
            normal equations.
        stack_weights: The model's per-(wavelength, pixel) sqrt weights.
        gain: Loop gain (a differentiable leaf).
    """

    control_matrix: Array = eqx.field(converter=as_float_leaf)
    stack_weights: Array = eqx.field(converter=as_float_leaf)
    gain: Array = eqx.field(converter=as_float_leaf)

    @classmethod
    def build(cls, model, *, gain, regularization):
        """The EFC law for a dark-zone model.

        Args:
            model: The ``DarkZoneModel`` (its ``g_dz`` is the linear model of the
                true system).
            gain: Loop gain.
            regularization: Positive Tikhonov term.

        Returns:
            An ``EFCController``.
        """
        require_float64("EFCController.build", model, gain, regularization)
        if regularization <= 0.0:
            raise ValueError(f"regularization must be positive, got {regularization}")
        _require_jacobian(model, "EFCController")
        response = jnp.concatenate([jnp.real(model.g_dz), jnp.imag(model.g_dz)], axis=0)
        gram = response.T @ response + regularization * jnp.eye(model.n_total)
        return cls(
            control_matrix=jnp.linalg.solve(gram, response.T),
            stack_weights=model.stack_weights,
            gain=gain,
        )

    def command_delta(self, estimate):
        """Weight the estimate, stack Re/Im, and apply the control matrix."""
        require_float64("EFCController.command_delta", self, estimate)
        weighted = self.stack_weights * estimate.reshape(-1)
        residual = jnp.concatenate([jnp.real(weighted), jnp.imag(weighted)])
        return self, -self.gain * (self.control_matrix @ residual)


class StrokeMinController(AbstractController):
    """Stroke minimization: the least command that reaches a target contrast.

    The dual framing of the same convex program as EFC: instead of a fixed
    Tikhonov weight, pick per step the LARGEST multiplier (least stroke)
    whose predicted linear residual still meets ``target_contrast``, falling
    back to the deepest available correction when the target is out of
    reach. Stateless.

    Attributes:
        response: Stacked real Jacobian rows ``[Re g_dz; Im g_dz]``.
        rtr: Its Gram matrix.
        model: Dark-zone model supplying the stack weights and contrast metric.
        mu_grid: Candidate multipliers, ascending.
        target_contrast: Target in units of ``DarkZoneModel.contrast``, the
            pixel-weighted mean intensity (plain pixel mean for uniform weights).
        gain: Step gain on the chosen delta.
    """

    response: Array = eqx.field(converter=as_float_leaf)
    rtr: Array = eqx.field(converter=as_float_leaf)
    model: DarkZoneModel
    mu_grid: Array = eqx.field(converter=as_float_leaf)
    target_contrast: Array = eqx.field(converter=as_float_leaf)
    gain: Array = eqx.field(converter=as_float_leaf)

    @classmethod
    def build(cls, model, *, target_contrast, mu_grid=None, gain=1.0):
        """The stroke-minimizing law for a dark-zone model.

        Args:
            model: The ``DarkZoneModel``.
            target_contrast: Target in units of ``DarkZoneModel.contrast``, the
                pixel-weighted mean intensity (plain pixel mean for uniform weights).
            mu_grid: Candidate Lagrange multipliers (ascending); defaults to
                a wide log grid.
            gain: Step gain on the chosen delta.

        Returns:
            A ``StrokeMinController``.
        """
        require_float64(
            "StrokeMinController.build", model, target_contrast, mu_grid, gain
        )
        if mu_grid is None:
            mu_grid = jnp.logspace(-12, 0, 13)
        _require_jacobian(model, "StrokeMinController")
        response = jnp.concatenate([jnp.real(model.g_dz), jnp.imag(model.g_dz)], axis=0)
        return cls(
            response=response,
            rtr=response.T @ response,
            model=model,
            mu_grid=mu_grid,
            target_contrast=target_contrast,
            gain=gain,
        )

    def contrast(self, estimate):
        """Pixel- and spectrum-weighted mean intensity of an unweighted estimate.

        Args:
            estimate: Complex dark-zone field, flat or shaped ``(nlam, n_dark)``.
        """
        require_float64("StrokeMinController.contrast", self, estimate)
        return self.model.weighted_contrast(
            self.model.stack_weights * estimate.reshape(-1)
        )

    def command_delta(self, estimate):
        """Pick the least-stroke multiplier that meets the target contrast."""
        require_float64("StrokeMinController.command_delta", self, estimate)
        weighted = self.model.stack_weights * estimate.reshape(-1)
        residual = jnp.concatenate([jnp.real(weighted), jnp.imag(weighted)])
        rhs = self.response.T @ residual
        eye = jnp.eye(self.rtr.shape[0])

        def candidate(mu):
            delta = -jnp.linalg.solve(self.rtr + mu * eye, rhs)
            predicted = residual + self.response @ delta
            return delta, self.model.weighted_contrast(predicted)

        deltas, contrasts = jax.vmap(candidate)(self.mu_grid)
        feasible = contrasts <= self.target_contrast
        # Largest feasible mu = least stroke; else the deepest correction.
        least_stroke = jnp.argmax(
            jnp.where(feasible, jnp.arange(self.mu_grid.shape[0]), -1)
        )
        deepest = jnp.argmin(contrasts)
        chosen = jnp.where(jnp.any(feasible), least_stroke, deepest)
        return self, self.gain * deltas[chosen]


class MatrixFreeEFCController(AbstractController):
    """Electric-field conjugation that never stores the Jacobian.

    The same regularized real least squares as :class:`EFCController`, but the
    normal equations ``(R^T R + reg I) delta = -R^T residual`` are solved by
    conjugate gradients with the two matrix-vector products supplied by
    autodiff: ``R v`` is the linearized propagation (``jax.linearize`` at the
    controller's ``command``) and ``R^T w`` its transpose. Nothing of size
    ``(n_stack, n_total)`` ever exists, which is what a flight-scale mirror
    (tens of thousands of actuators against tens of thousands of dark-zone
    pixels per wavelength) needs. Each solve costs ``2 * max_iterations``
    linearized propagations instead of one dense factorization, and the
    controller RE-LINEARIZES wherever it is pointed (``relinearize``), so it
    doubles as a relinearizing EFC for large excursions.

    The linearization point is state (``command``); ``command_delta`` is
    otherwise stateless, so the seam contract holds.

    A step that closes over the controller can make XLA evaluate large
    MFT kernel products at compile time. :func:`close_dark_hole` disables
    constant folding for the standalone matrix-free oracle step when its
    inputs are concrete. If you JIT the loop, its derivative or your own
    step at large pupil sizes, pass
    ``compiler_options={"xla_disable_hlo_passes": "constant_folding"}``
    to the outermost ``eqx.filter_jit`` or ``jax.jit``.

    Attributes:
        model: The ``DarkZoneModel`` (its path, design field, mask, and
            weights; ``g_dz`` may be empty). The linearization is taken on its
            design field.
        command: The stacked command the controller is linearized at.
        gain: Loop gain (a differentiable leaf).
        regularization: Positive Tikhonov term.
        max_iterations: Conjugate-gradient iteration cap per solve.
        tol: Conjugate-gradient relative tolerance.
    """

    model: DarkZoneModel
    command: Array = eqx.field(converter=as_float_leaf)
    gain: Array = eqx.field(converter=as_float_leaf)
    regularization: float = eqx.field(static=True)
    max_iterations: int = eqx.field(static=True)
    tol: float = eqx.field(static=True)

    @classmethod
    def build(
        cls,
        model,
        *,
        gain,
        regularization,
        max_iterations=100,
        tol=1e-6,
        operating_point=None,
    ):
        """The matrix-free EFC law for a dark-zone model.

        Args:
            model: The ``DarkZoneModel`` (dense ``g_dz`` not required); the law
                linearizes on its ``design_field``.
            gain: Loop gain.
            regularization: Positive Tikhonov term.
            max_iterations: Conjugate-gradient iteration cap per solve.
            tol: Conjugate-gradient relative tolerance.
            operating_point: Initial linearization command; defaults to the
                model's.

        Returns:
            A ``MatrixFreeEFCController``.
        """
        require_float64(
            "MatrixFreeEFCController.build",
            model,
            operating_point,
            gain,
            regularization,
            tol,
        )
        if regularization <= 0.0:
            raise ValueError(f"regularization must be positive, got {regularization}")
        if max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {max_iterations}")
        command = model.operating_point if operating_point is None else operating_point
        return cls(
            model=model,
            command=command,
            gain=gain,
            regularization=float(regularization),
            max_iterations=int(max_iterations),
            tol=float(tol),
        )

    def relinearize(self, command):
        """The same law linearized at ``command``."""
        require_float64("MatrixFreeEFCController.relinearize", self, command)
        return eqx.tree_at(lambda c: c.command, self, as_float_leaf(command))

    def _stacked(self, command):
        data = self.model.focal(command)
        weighted = self.model.weighted_dark_zone(data)
        return jnp.concatenate([jnp.real(weighted), jnp.imag(weighted)])

    def command_delta(self, estimate):
        """Solve the regularized normal equations by CG on jvp/vjp products."""
        require_float64("MatrixFreeEFCController.command_delta", self, estimate)
        _, jvp_fn = jax.linearize(self._stacked, self.command)
        vjp_fn = jax.linear_transpose(jvp_fn, self.command)

        def normal(v):
            return vjp_fn(jvp_fn(v))[0] + self.regularization * v

        weighted = self.model.stack_weights * estimate.reshape(-1)
        residual = jnp.concatenate([jnp.real(weighted), jnp.imag(weighted)])
        rhs = -vjp_fn(residual)[0]
        delta, _ = jax.scipy.sparse.linalg.cg(
            normal, rhs, maxiter=self.max_iterations, tol=self.tol
        )
        return self, self.gain * delta


class PredictiveController(AbstractController):
    """A linear predictive feed-forward wrapped around EFC. Stateful.

    Extrapolates the field estimate one step ahead
    (``e_pred = e + alpha (e - e_prev)``) before applying the EFC law, so a
    steadily drifting field is corrected at its predicted, not lagged,
    value. ``alpha = 0`` reduces exactly to EFC.

    Attributes:
        efc: The inner EFC law.
        prev_estimate: Last step's estimate (the carried state).
        alpha: Extrapolation weight.
        primed: Whether ``prev_estimate`` is real data yet.
    """

    efc: EFCController
    prev_estimate: Array = eqx.field(converter=as_complex_leaf)
    alpha: Array = eqx.field(converter=as_float_leaf)
    primed: Array

    @classmethod
    def build(cls, model, *, gain, regularization, alpha=1.0):
        """A predictive law sharing EFC's matrix.

        Args:
            model: The ``DarkZoneModel``.
            gain: Loop gain of the inner EFC.
            regularization: Tikhonov term of the inner EFC.
            alpha: Extrapolation weight (0 = plain EFC).

        Returns:
            A ``PredictiveController``.
        """
        require_float64(
            "PredictiveController.build", model, gain, regularization, alpha
        )
        n_stack = model.stack_weights.shape[0]
        return cls(
            efc=EFCController.build(model, gain=gain, regularization=regularization),
            prev_estimate=jnp.zeros(n_stack, dtype=jnp.result_type(model.g_dz, 1j)),
            alpha=alpha,
            primed=jnp.asarray(False),
        )

    def command_delta(self, estimate):
        """Extrapolate the estimate, apply EFC, and advance the state."""
        require_float64("PredictiveController.command_delta", self, estimate)
        flat = as_complex_leaf(estimate).reshape(-1)
        predicted = jnp.where(
            self.primed, flat + self.alpha * (flat - self.prev_estimate), flat
        )
        _, delta = self.efc.command_delta(predicted)
        new_self = eqx.tree_at(
            lambda c: (c.prev_estimate, c.primed),
            self,
            (flat, jnp.asarray(True)),
        )
        return new_self, delta


def _require_pair(plant, model):
    """Refuse a plant and a model that disagree on the command or the focal grid."""
    if plant.n_total != model.n_total or plant.split_points != model.split_points:
        raise ValueError(
            "plant and model split the stacked command differently: the plant's "
            f"mirrors take {_sizes(plant.split_points, plant.n_total)} modes, the "
            f"model's {_sizes(model.split_points, model.n_total)}"
        )
    focal_shape = plant.focal_shape
    if focal_shape[-2:] != model.mask.shape:
        raise ValueError(
            f"the plant's focal grid {focal_shape[-2:]} does not match the "
            f"model's dark-zone mask {model.mask.shape}"
        )


def _sizes(split_points, total):
    edges = (0, *split_points, total)
    return tuple(b - a for a, b in pairwise(edges))


def _check_loop_objects(plant, model, controller, estimator):
    """Type-check the four loop objects and that the plant fits the model."""
    if not isinstance(plant, Plant):
        raise TypeError(
            "plant must be a Plant such as Plant.build(path, input_field, "
            f"dm_indices), got {plant!r}"
        )
    if not isinstance(model, DarkZoneModel):
        raise TypeError(
            "model must be a DarkZoneModel such as DarkZoneModel.build(path, "
            f"dm_indices, mask, jacobian_field=field), got {model!r}"
        )
    if not isinstance(controller, AbstractController):
        raise TypeError(
            "controller must be an AbstractController such as "
            f"EFCController.build(model, ...), got {controller!r}"
        )
    if not isinstance(estimator, AbstractEstimator):
        raise TypeError(
            "estimator must be an AbstractEstimator such as "
            f"OracleEstimator(), got {estimator!r}"
        )
    _require_pair(plant, model)


def close_dark_hole(plant, model, controller, estimator, *, n_steps, key=None):
    """Dig a dark hole with deformable mirrors by electric-field conjugation.

    Each step reads the dark-zone field through the ``estimator``, takes the
    command update from the ``controller`` and applies it to the stacked DM
    command through each mirror's with_command method. The plant, the model,
    the controller and the estimator are built by the caller. The ``plant`` is
    the truth: the true path, the true entrance field and the detector. The
    ``model`` is the design: the design path, the dark-zone mask, the pixel
    weights, the Jacobian and the design field. The controller (and a Kalman
    estimator) are built on the model (the control Jacobian is constant to
    first order in the small-signal dark-hole regime, so
    :class:`EFCController` linearizes ONCE). The loop scores itself as
    ``model.contrast(plant.field(command))``, so the metric is the model's and
    the field is the plant's. Build the model on the unaberrated design field
    so the loop floors on the model mismatch instead of digging arbitrarily
    deep. The loop starts from the zero command.

    With an :class:`OracleEstimator`, the loop is a differentiable ``lax.scan``
    with ONE propagation per step, and the controller is carried through the
    scan, so a stateful law (:class:`PredictiveController`) advances exactly
    as it does when the seams are driven by hand. The final contrast is
    differentiable with respect to the loop gain (build the controller inside
    the differentiated function). Any other estimator runs a Python-unrolled
    loop (probing is a multi-propagation, keyed step); so does a controller
    that defines ``relinearize`` (:class:`MatrixFreeEFCController`,
    re-linearized at the current command every step, nothing of Jacobian size
    stored), where the law is taken as stateless apart from its linearization
    point. Every propagation is pure, so all of them differentiate through the
    feedback.

    With one pupil DM the loop reaches only the PHASE quadrature, so it
    corrects a one-sided dark zone and floors on any amplitude speckle. Adding
    a second, out-of-pupil DM (a ``PhaseScreen`` at an ``INTERMEDIATE`` plane,
    reached through a ``Fresnel`` relay) supplies the amplitude quadrature via
    the Talbot conversion, which is what a symmetric (two-sided) or broadband
    dark hole needs. The commands of every mirror the model lists are
    concatenated into one vector and solved together.

    A chromatic ``input_field`` digs a BROADBAND hole: the dark-zone response
    is stacked across wavelengths (each weighted by ``sqrt`` of the spectrum
    weight, so the solve is a weighted least-squares) and the reported
    contrast is the weight-averaged dark-zone intensity. A chromatic loop
    driven by probes estimates the field per wavelength (``probe_measurement``
    reads a per-sub-band image).

    Args:
        plant: The ``Plant`` of the loop: true path, true entrance field and
            detector. Its mirrors must split the stacked command like the
            model's, and its focal grid must match the model's mask.
        model: The ``DarkZoneModel`` of the loop: design path, DM stages,
            design field, dark-zone mask and pixel weights. The controller
            (and a Kalman estimator) are built on it.
        controller: An ``AbstractController`` built on that model, for example
            ``EFCController.build(model, gain=..., regularization=...)``.
        estimator: An ``AbstractEstimator``, for example ``OracleEstimator()``
            (read the true field), ``PairwiseEstimator`` (probe images, a full
            probe set every step) or ``KalmanEstimator.build`` (recursive, one
            probe pair per step).
        n_steps: Number of control iterations.
        key: PRNG key for the plant's detector, split per step.

    Returns:
        ``(command, dark_zone_history)``: the final stacked DM command (the DMs'
        coefficients concatenated in ``model.indices`` order) and the mean
        dark-zone intensity at each iteration.

    Raises:
        TypeError: If ``plant``, ``model``, ``controller`` or ``estimator`` is
            not a ``Plant``, ``DarkZoneModel``, ``AbstractController`` or
            ``AbstractEstimator``.
        ValueError: If the plant and the model do not split the command alike
            or do not share a focal grid, or if the plant carries a drift law
            (a dig never advances the drift; use ``maintain_dark_hole``).
    """
    require_float64("close_dark_hole", plant, model, controller, estimator)
    _check_loop_objects(plant, model, controller, estimator)
    if plant.drift is not None:
        raise ValueError(
            "close_dark_hole does not advance a plant's drift law, so the dig "
            "would score the undrifted plant; use maintain_dark_hole to run a "
            "drifting plant, or build the plant for the dig without drift="
        )
    relinearize = getattr(controller, "relinearize", None)
    command0 = jnp.zeros(model.n_total)

    if isinstance(estimator, OracleEstimator) and relinearize is None:

        def read_and_correct(state, _):
            command, law = state
            data = plant.field(command)  # ONE oracle read
            law, delta = law.command_delta(model.dark_zone_unweighted(data))
            return (command + delta, law), model.contrast(data)

        (command, _), history = _closed_loop(
            read_and_correct, (command0, controller), n_steps, False
        )
        return command, history

    if isinstance(estimator, OracleEstimator):

        def relinearize_and_correct(command):
            data = plant.field(command)  # ONE oracle read
            _, delta = relinearize(command).command_delta(
                model.dark_zone_unweighted(data)
            )
            return command + delta, model.contrast(data)

        # Capture the controller so its model's boolean mask stays concrete.
        # Only the outermost jit accepts compiler options. An enclosing jit
        # can trace just command0, while autodiff can trace just the gain.
        options = None
        if (
            isinstance(controller, MatrixFreeEFCController)
            and not is_traced(command0)
            and not any(map(is_traced, jax.tree.leaves((plant, model, controller))))
        ):
            options = {"xla_disable_hlo_passes": "constant_folding"}
        jitted = eqx.filter_jit(relinearize_and_correct, compiler_options=options)
        return _closed_loop(lambda command, _: jitted(command), command0, n_steps, True)

    # Probe-and-estimate loops: Python-unrolled (still a pure composition, so
    # they differentiate); probing is a multi-propagation, keyed step.
    keys = None if key is None else jax.random.split(key, n_steps)

    def step(state, i):
        command, sensor, law = state
        contrast = model.contrast(plant.field(command))
        sensor, e_hat = sensor.estimate(
            model, command, plant, key=None if keys is None else keys[i]
        )
        if relinearize is not None:
            law = law.relinearize(command)
        law, delta = law.command_delta(e_hat)
        return (command + delta, sensor, law), contrast

    (command, _, _), history = _closed_loop(
        step, (command0, estimator, controller), n_steps, True
    )
    return command, history
