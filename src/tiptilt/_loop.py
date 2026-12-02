"""The step loop and the mask statistics shared by the control drivers."""

import jax
import jax.numpy as jnp
from physicaloptix import PhaseScreen


def _closed_loop(step_fn, state0, n_steps, unrolled):
    """Run ``step_fn(state, i) -> (state, out)`` for ``n_steps`` steps.

    ``unrolled=False`` is one ``lax.scan`` (``i`` is ``None`` there, so the
    step cannot depend on the index); ``unrolled=True`` is a Python loop with
    the concrete index ``i``, for steps that hold host bookkeeping, keyed
    noise or a jitted inner step. Either way the per-step outputs come back
    stacked along a new leading axis, leaf by leaf.

    Args:
        step_fn: The pure step.
        state0: The initial carried state.
        n_steps: Number of steps.
        unrolled: Python loop (True) or ``lax.scan`` (False).

    Returns:
        ``(final_state, stacked_outputs)``.
    """
    if not unrolled:
        return jax.lax.scan(step_fn, state0, None, length=n_steps)
    state, outputs = state0, []
    for i in range(n_steps):
        state, out = step_fn(state, i)
        outputs.append(out)
    return state, jax.tree.map(lambda *leaves: jnp.stack(leaves), *outputs)


def _mask_stats(dark_zone, reference):
    """Mean intensity of a masked field and of its excess over a reference."""
    return (
        jnp.mean(jnp.abs(dark_zone) ** 2),
        jnp.mean(jnp.abs(dark_zone - reference) ** 2),
    )


def _stage_screen(path, name, what):
    """The ``PhaseScreen`` op of the named stage of ``path``.

    Raises:
        KeyError: If no stage has that name.
        TypeError: If the stage is not a ``PhaseScreen``.
    """
    op = path.stage(name)
    if not isinstance(op, PhaseScreen):
        raise TypeError(f"{what} stage {name!r} is not a PhaseScreen")
    return op


def _require_stages(system, *, branches=(), screens=(), branch_stages=()):
    """Raise unless every named branch and stage of ``system`` resolves.

    Validation only; nothing is returned. Checks run in the order of the
    arguments: branches, trunk screens, then branch stages.

    Args:
        system: The ``OpticalSystem``.
        branches: Branch names that must exist.
        screens: ``(stage_name, what)`` pairs naming trunk stages that must be
            ``PhaseScreen`` ops; ``what`` words the error.
        branch_stages: ``(branch_name, stage_name)`` pairs that must resolve.

    Raises:
        KeyError: If a branch or stage name does not resolve.
        TypeError: If a named trunk screen is not a ``PhaseScreen``.
    """
    for name in branches:
        system.branch(name)
    for stage_name, what in screens:
        _stage_screen(system.trunk, stage_name, what)
    for branch_name, stage_name in branch_stages:
        system.branch(branch_name).path.stage(stage_name)
