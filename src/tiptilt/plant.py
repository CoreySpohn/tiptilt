"""The plant: the true system a dark-hole loop controls and measures.

A dark-hole loop holds three kinds of state. The truth is what the system
really is: the true optical path, the true entrance field, the detector and
the drift. The design is what the controller believes (``DarkZoneModel``: the
design path, the mask, the weights, the Jacobian). The algorithm is the probes,
the filter and the control law. ``Plant`` is the first of these as one object,
so the truth is stated once, the drivers take it, and an estimator reaches it
only through ``Plant.intensity``, never through a stored true value.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import require_float64
from physicaloptix import PhaseScreen


def _as_indices(dm_indices):
    """Normalize one stage index or a sequence of them to a tuple."""
    return (dm_indices,) if isinstance(dm_indices, int) else tuple(dm_indices)


def _command_layout(path, dm_indices):
    """The stage indices and the split points of a stacked deformable-mirror command.

    Args:
        path: An ``OpticalPath`` whose ``dm_indices`` stages are ``PhaseScreen``
            deformable mirrors.
        dm_indices: A stage index or a sequence of stage indices.

    Returns:
        ``(indices, split_points)``: the stage indices in stacking order and the
        cumulative mode counts that carve the stacked command per mirror.

    Raises:
        TypeError: If a listed stage is not a ``PhaseScreen``.
    """
    indices = _as_indices(dm_indices)
    for i in indices:
        stage_op = path.stages[i].op
        if not isinstance(stage_op, PhaseScreen):
            raise TypeError(
                f"stage {i} is not a PhaseScreen deformable mirror; got "
                f"{type(stage_op).__name__}"
            )
    split_points = []
    running = 0
    for i in indices[:-1]:
        running += path.stages[i].op.command.size
        split_points.append(running)
    return indices, tuple(split_points)


def _apply_command(path, indices, split_points, command):
    """The path with the stacked ``command`` split onto its mirrors."""
    chunks = jnp.split(command, list(split_points))
    return eqx.tree_at(
        lambda p: tuple(p.stages[i].op for i in indices),
        path,
        tuple(
            path.stages[i].op.with_command(chunk)
            for i, chunk in zip(indices, chunks, strict=True)
        ),
    )


def _coefficients_of(drift):
    """A ``callable(time_d) -> coefficients`` for a drift field or callable.

    A field converts scene days on its own clock; the times here are host
    floats, so the conversion is exact in either precision.
    """
    if hasattr(drift, "coefficients"):
        return lambda time_d: drift.coefficients(elapsed_s=drift.elapsed_s(time_d))
    return drift


class Plant(eqx.Module):
    """The true system: path, entrance field, detector and drift.

    The mirrors of the true path are the same ones the model commands, but the
    true path may carry stages the design path lacks (a drift screen), so the
    plant keeps its own stage indices. The drivers score a loop with
    ``model.contrast(plant.field(command))``; an honest estimator measures with
    :meth:`intensity` only. :meth:`field` is for the oracle and for scoring.

    Attributes:
        path: The true optical path.
        input_field: The true entrance field.
        indices: Stage indices of the commanded mirrors in ``path``, in
            command-stacking order.
        split_points: Cumulative mode counts carving the stacked command.
        detector: Optional noise model ``callable(image, key) -> image``
            applied to every measured image.
        drift: Optional drift law, a ``TabulatedSpeckleField`` (its
            ``coefficients``, read at ``elapsed_s(time_d)``) or any
            ``callable(time_d) -> coefficients`` for the drift screen.
        drift_stage: Stage index of the wavefront-error ``PhaseScreen`` that
            carries the drift in ``path``.
    """

    path: eqx.Module
    input_field: eqx.Module
    indices: tuple = eqx.field(static=True)
    split_points: tuple = eqx.field(static=True)
    detector: object = eqx.field(static=True, default=None)
    drift: object = None
    drift_stage: int | None = eqx.field(static=True, default=None)

    def __check_init__(self):
        """Refuse a structurally invalid object at construction."""
        if (self.drift is None) != (self.drift_stage is None):
            raise ValueError("drift and drift_stage must be given together")
        if self.drift_stage is not None and not isinstance(
            self.path.stages[self.drift_stage].op, PhaseScreen
        ):
            raise TypeError(
                f"drift_stage {self.drift_stage} is not a PhaseScreen; got "
                f"{type(self.path.stages[self.drift_stage].op).__name__}"
            )

    @classmethod
    def build(
        cls,
        path,
        input_field,
        dm_indices,
        *,
        detector=None,
        drift=None,
        drift_stage=None,
    ):
        """The plant of a loop.

        Args:
            path: The true ``OpticalPath``.
            input_field: The true entrance field.
            dm_indices: A stage index or a sequence of stage indices of the
                commanded mirrors (``PhaseScreen`` stages of ``path``).
            detector: Optional ``callable(image, key) -> image`` noise model,
                for example :func:`tiptilt.maintenance.make_detector`.
            drift: Optional drift law (see the class attributes). Needs
                ``drift_stage``.
            drift_stage: Stage index of the drift ``PhaseScreen``.

        Returns:
            A ``Plant``.

        Raises:
            TypeError: If a mirror or the drift stage is not a ``PhaseScreen``.
            ValueError: If only one of ``drift`` and ``drift_stage`` is given.
        """
        require_float64("Plant.build", path, input_field)
        indices, split_points = _command_layout(path, dm_indices)
        return cls(
            path=path,
            input_field=input_field,
            indices=indices,
            split_points=split_points,
            detector=detector,
            drift=drift,
            drift_stage=drift_stage,
        )

    @property
    def n_total(self):
        """Total stacked command length."""
        return sum(self.path.stages[i].op.command.size for i in self.indices)

    @property
    def focal_shape(self):
        """The shape of the focal data, ``(ny, nx)`` or ``(nlam, ny, nx)``."""
        return jax.eval_shape(self._focal, jnp.zeros(self.n_total)).shape

    def at(self, time_d):
        """The plant with the drift screen advanced to ``time_d`` scene days.

        A plant without a drift law is returned unchanged.
        """
        if self.drift is None:
            return self
        return self.with_drift(as_float_leaf(_coefficients_of(self.drift)(time_d)))

    def with_drift(self, coefficients):
        """The plant with the drift screen set to ``coefficients``.

        Args:
            coefficients: Drift mode coefficients, the shape of the drift
                screen's command.

        Returns:
            A plant whose drift screen carries ``coefficients``.
        """
        optic = self.path.stages[self.drift_stage].op
        return eqx.tree_at(
            lambda plant: plant.path.stages[self.drift_stage].op,
            self,
            optic.with_command(coefficients),
        )

    def _focal(self, command):
        path = _apply_command(self.path, self.indices, self.split_points, command)
        out, _ = path.propagate(self.input_field)
        return out.data

    def field(self, command):
        """The true complex focal data at a stacked command.

        For the oracle estimator and for scoring only: an honest estimator
        measures through :meth:`intensity`.
        """
        return self._focal(command)

    def intensity(self, command, *, key=None):
        """The measured focal intensity ``|field|^2`` at a stacked command.

        Passed through the plant's detector when it has one (``key`` then
        seeds the noise).

        Raises:
            ValueError: If the plant has a detector and no ``key`` is given.
        """
        image = jnp.abs(self._focal(command)) ** 2
        if self.detector is None:
            return image
        if key is None:
            raise ValueError(
                "this plant has a detector; pass key= (to the driver or to "
                "Plant.intensity)"
            )
        return self.detector(image, key)
