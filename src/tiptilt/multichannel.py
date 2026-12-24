"""Cross-channel wavefront control: sense one arm, correct them all.

The shared-segment physics gives every channel the SAME shared-mode
coefficients through its OWN sensitivity block, so a field measured in one
arm determines a correction valid in every arm -- up to the sensing arm's
private (non-common-path) error, which the solve cannot distinguish from
shared drift and therefore INJECTS into the other arms (the aliasing failure
mode this module makes measurable, not just avoidable).

The machinery is two pieces on the existing seams:

- ``MultiChannelModel``: the dark-zone views of a
  ``physicaloptix.MultiChannelLinearization`` -- per channel, the masked
  shared-mode block ``g = d(E_dz)/d(shared mode)``.
- ``shared_dm_command`` / ``FeedForwardController``: the analytic map from a
  sensed dark-zone field to shared-mode coefficients (a real least squares
  over the sensing arms' stacked blocks) and its negation as the shared-DM
  command. Exact matmuls; no re-propagation.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_complex_leaf, as_float_leaf
from hwoutils.precision import require_float64
from jaxtyping import Array

from tiptilt.control import AbstractController


def _channel_fields(blocks):
    return tuple(as_complex_leaf(block) for block in blocks)


class MultiChannelModel(eqx.Module):
    """Masked dark-zone views of the per-channel shared-mode blocks.

    Attributes:
        names: Channel names, in linearization order.
        g_blocks: Per channel, the ``(n_dark, m)`` complex shared-mode block.
        e_refs: Per channel, the nominal (reference) dark-zone field.
        masks: Per channel, the boolean focal mask.
    """

    names: tuple = eqx.field(static=True)
    g_blocks: tuple = eqx.field(converter=_channel_fields)
    e_refs: tuple = eqx.field(converter=_channel_fields)
    masks: tuple

    @classmethod
    def build(cls, mcl, masks):
        """Mask each channel's shared block onto its dark zone.

        Args:
            mcl: A ``physicaloptix.MultiChannelLinearization``.
            masks: Dict mapping every channel name to its boolean focal mask.

        Returns:
            A ``MultiChannelModel``.
        """
        require_float64("MultiChannelModel.build", mcl)
        missing = [name for name in mcl.names if name not in masks]
        if missing:
            raise ValueError(f"masks missing for channel(s) {missing}")
        g_blocks, e_refs, mask_list = [], [], []
        for name in mcl.names:
            channel = mcl[name]
            mask = jnp.asarray(masks[name])
            g_blocks.append(channel.g_shared[:, mask].T)  # (n_dark, m)
            e_refs.append(channel.e_nom[mask])
            mask_list.append(mask)
        return cls(
            names=tuple(mcl.names),
            g_blocks=tuple(g_blocks),
            e_refs=tuple(e_refs),
            masks=tuple(mask_list),
        )

    def _index(self, name):
        if name not in self.names:
            raise KeyError(f"unknown channel {name!r}; channels are {self.names}")
        return self.names.index(name)

    def g_block(self, name):
        """The named channel's ``(n_dark, m)`` shared-mode dark-zone block."""
        return self.g_blocks[self._index(name)]

    def mask(self, name):
        """The named channel's boolean focal mask."""
        return self.masks[self._index(name)]


def shared_dm_command(model, sense, e_hat, *, regularization, gain=1.0):
    """Estimate the shared coefficients from a sensed field; negate them.

    Solves the real least squares ``min_eps || [Re; Im](G_sense eps - e) ||``
    over the sensing arm's shared block and returns the shared-DM command
    that cancels the estimate (the corrector shares the drift basis, so the
    command is the negated estimate).

    Args:
        model: The ``MultiChannelModel``.
        sense: The sensing channel name.
        e_hat: The sensed dark-zone field DELTA (reference-subtracted),
            shape ``(n_dark,)`` complex.
        regularization: Tikhonov term of the modal solve.
        gain: Fraction of the correction applied.

    Returns:
        ``(command, eps_hat)``: the shared-DM command and the raw estimate.
    """
    require_float64("shared_dm_command", model, e_hat, gain, regularization)
    g = model.g_block(sense)
    h = jnp.concatenate([jnp.real(g), jnp.imag(g)], axis=0)  # (2n, m)
    z = jnp.concatenate([jnp.real(e_hat), jnp.imag(e_hat)])
    gram = h.T @ h + regularization * jnp.eye(h.shape[1])
    penalty = eqx.error_if(
        as_float_leaf(regularization),
        ~(jnp.asarray(regularization) >= 0),
        "negative regularization",
    )
    eps_hat = jax.lax.cond(
        penalty == 0,
        lambda: jnp.linalg.pinv(h) @ z,
        lambda: jnp.linalg.solve(gram, h.T @ z),
    )
    return -gain * eps_hat, eps_hat


class FeedForwardController(AbstractController):
    """Cross-channel feed-forward: sensed fields in, a shared command out.

    Stacks the sensing arms' shared blocks into one real least-squares fit,
    weighting each arm's squared residual by its inverse variance. The delta
    is the negated shared-mode estimate times the gain. Because the arms' private
    errors are indistinguishable from shared drift in this solve, they are injected
    into every corrected arm: measure that aliasing before trusting a
    feed-forward loop.

    Attributes:
        solve_matrix: ``(m, 2 n_stacked)`` least-squares operator.
        gain: Fraction of the correction applied per step.
    """

    solve_matrix: Array = eqx.field(converter=as_float_leaf)
    gain: Array = eqx.field(converter=as_float_leaf)

    @classmethod
    def build(cls, model, *, sense, gain, regularization, weights=None):
        """The stacked-arm feed-forward law.

        Args:
            model: The ``MultiChannelModel``.
            sense: Tuple of sensing channel names (their estimates are
                concatenated in this order).
            gain: Loop gain.
            regularization: Tikhonov term of the modal solve.
            weights: Inverse variances of the arms' estimates (ones by default),
                up to a common factor that has no effect without regularization.

        Returns:
            A ``FeedForwardController``.

        Raises:
            ValueError: If the weights are not a vector of one finite,
                nonnegative weight per sensing arm with positive total weight.
        """
        require_float64(
            "FeedForwardController.build", model, gain, regularization, weights
        )
        sense = tuple(sense)
        weights = np.ones(len(sense)) if weights is None else np.asarray(weights)
        if weights.shape != (len(sense),):
            raise ValueError(
                f"weights must have shape ({len(sense)},), got {weights.shape}"
            )
        if not np.all(np.isfinite(weights)):
            raise ValueError("weights must be finite")
        if np.any(weights < 0):
            raise ValueError("weights must be nonnegative")
        if not np.any(weights > 0):
            raise ValueError("weights must have a positive sum")

        blocks = [model.g_block(name) for name in sense]
        g = jnp.concatenate(blocks, axis=0)  # (n_stacked, m)
        h = jnp.concatenate([jnp.real(g), jnp.imag(g)], axis=0)
        pixel_weights = np.repeat(weights, [block.shape[0] for block in blocks])
        ht_w = h.T * jnp.tile(jnp.asarray(pixel_weights), 2)
        gram = ht_w @ h + regularization * jnp.eye(h.shape[1])
        root = jnp.sqrt(jnp.tile(jnp.asarray(pixel_weights), 2))
        penalty = eqx.error_if(
            as_float_leaf(regularization),
            ~(jnp.asarray(regularization) >= 0),
            "negative regularization",
        )
        solve_matrix = jax.lax.cond(
            penalty == 0,
            lambda: jnp.linalg.pinv(h * root[:, None]) * root,
            lambda: jnp.linalg.solve(gram, ht_w),
        )
        return cls(solve_matrix=solve_matrix, gain=gain)

    def command_delta(self, estimate):
        """The negated weighted-least-squares shared-mode estimate."""
        require_float64("FeedForwardController.command_delta", self, estimate)
        flat = estimate.reshape(-1)
        z = jnp.concatenate([jnp.real(flat), jnp.imag(flat)])
        eps_hat = self.solve_matrix @ z
        return self, -self.gain * eps_hat
