"""The step loop shared by the control drivers."""

import jax
import jax.numpy as jnp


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
