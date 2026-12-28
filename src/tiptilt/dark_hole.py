"""Sense and hold a dark hole on the frames of the science.

The loop makes no image. The caller gives a function ``(truth, command, key) -> (truth,
frame)``, such as a camera with a sky behind a drifting telescope, and the loop holds
what it believes: how the star's field answers named modes (a ``StarField``), how
those modes drift (a ``priorities.Process``), and where they are now (a ``Gaussian``
about ``drift.states``: the modes, and with a settling time the leads of their drives).

**What a frame says.** Let ``F`` be the field that the loop expects of the star at the
command and the predicted drift ``m``, and ``J`` its response to the drift. The light of
a pixel is

``y = sum |F|**2 + 2 Re(sum conj(F) * J @ (d - m)) + b + noise``

The sums run over everything that adds as light: wavelengths, points on the star,
polarizations and places inside the pixel. The number ``b`` belongs to the pixel. It is
the light of planets, dust and sky, the dark charge, and starlight that the loop does
not know of. All frames of a step share it and nothing is assumed about it, so a loop on
science frames needs no model of the sky. That leaves the changes between frames, and
:meth:`DarkHoleLoop.hold` takes some with known dithers. Two opposite ones are the
classical pair of probes.

**What it leaves out** is of second order in the drift that is not predicted, and does
not cancel between frames as far as the drift moves from one to the next. So the dithers
have to be bright enough. With frames of 900 s and a drift that forgets in 2e5 s a
fiftieth of the light of the open drift was. For one that forgets in 2e4 s, errors were
1.0 to 1.1 times what the loop believed with twice that light, and 1.1 to 2.9 times with
0.4 of it, because a few nights were far off.

Units: fields are in roots of recorded electrons per second, so ``|field|**2`` summed
over copies and times the length of a frame is the starlight in a pixel. Modes are in
nm, times in seconds.
"""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import require_float64
from hwoutils.status import NONFINITE, REJECTED, is_unknown
from jax import Array
from optixstuff.light import Wavefront
from optixstuff.star_field import StarField
from priorities import Gaussian, GridNoise, Patterns, Process, SetLaw

__all__ = ["DarkHoleLoop", "Held", "conjugate", "sense_field"]


def conjugate(
    star: StarField, field, names, ridge, weights=1.0, *, rtol=1e-8, max_steps=500
) -> Array:
    """Return the command that takes the most of a field away.

    It minimizes ``sum(weights * |field + answer(command)|**2) + ridge * |command|**2``,
    one step of electric field conjugation, by conjugate gradients on products with the
    response. No matrix is formed. A solution that stops at ``max_steps`` is a smaller
    correction and not a wrong one.

    It has derivatives in everything. For a wanted light, for several ridges, or to
    know how far a command is from the solution, use :class:`tiptilt.CommandPath`.

    Args:
        star: The star's field. Only its response is read.
        field: The field to remove, shape ``(C, ny, nx)``.
        names: The modes that may be commanded.
        ridge: Price of a command, in the unit of the light per nm squared: electrons
            per second for a star's field. Without one, a command that moves only pixels
            of weight zero has no answer, and is refused.
        weights: Weight of each pixel, broadcast to the field. Zero outside the hole.
        rtol: Largest residual of the equations over their right side.
        max_steps: Largest number of iterations, each one product forward and one back.

    Returns:
        Coefficients in nm in the order of ``names``.
    """
    rows, still = star.places(names), jnp.zeros(len(star.names))
    slope = star.linear_map()
    ridge, least = as_float_leaf(ridge), jnp.min(as_float_leaf(weights))
    ridge = eqx.error_if(
        ridge,
        ~((ridge >= 0) & (least >= 0) & (ridge + least > 0)),
        "no weight may be negative, and the ridge has to be positive where some pixels "
        "have no weight",
    )

    def push(command):
        change = slope(still.at[rows].set(command, unique_indices=True))
        return change.real, change.imag

    pull = jax.linear_transpose(push, jnp.zeros(len(rows)))

    def normal(command):
        real, imag = push(command)
        return pull((weights * real, weights * imag))[0] + ridge * command

    (away,) = pull((weights * field.real, weights * field.imag))
    command, _ = jax.scipy.sparse.linalg.cg(normal, -away, tol=rtol, maxiter=max_steps)
    return command


def _expect(light, slopes, variance, belief, reads) -> SetLaw:
    """Return the law of frames in which every pixel has light of its own.

    Args:
        light: Expected light where the unknowns are zero, shape ``(K, ny, nx)``.
        slopes: Its derivative in the unknowns that each frame reads, one more axis.
        variance: Noise of each pixel, shape ``(K, ny, nx)``.
        belief: The unknowns.
        reads: Which of them each frame reads.
    """
    # Project out the common level. Even a broad finite prior would constrain
    # the field where the probes have little or no diversity.
    shared = jnp.ones((len(light), 1), light.dtype)
    own = Patterns(jnp.ones_like(light), loads=jnp.zeros_like(shared), free=shared)
    noise = GridNoise(variance, jnp.zeros_like(variance))
    words = jnp.zeros(light.shape, jnp.int32)
    return SetLaw(light, words, noise, own, slopes, belief, reads)


def _unless(refused, new, old):
    """Return the new values, or the old ones where a status refuses the new."""
    return jax.tree.map(lambda a, b: jnp.where(refused, b, a), new, old)


def sense_field(
    star: StarField, data, status, variance, probes, sd, *, frame_s, sensed_on
) -> tuple[StarField, Array]:
    """Measure the star's field in each pixel on frames with known probes.

    This is pairwise probing for any set of three or more probes, opposite pairs or not.
    It holds for one coherent field per pixel: a narrow band, and pixels that are small
    against lambda/D. Where the wavefront has known modes, :class:`DarkHoleLoop` has
    neither limit.

    **It takes each pixel by itself.** The result is the best guess for a field that
    may differ from ``star`` by ``sd``, and its error is independent from pixel to
    pixel. Neighbors of a real field are alike, and nothing here uses that. In a study
    of a planet on such a field, its quoted error was 0.9 of the real one where the
    probes left 1 to 3 percent of the light unknown, and 0.6 at 10 to 30 percent.

    Args:
        star: What is known of the field before the frames, with one copy. A camera
            (``coronagraphoto.night.star_field``) gives four places in each pixel, and
            more for wavelengths and for a star with a size. In a narrow band and small
            pixels these are nearly alike and make one field::

                def one_field(nm):
                    copies = field_of(nm)
                    return copies.sum(axis=0, keepdims=True) / len(copies) ** 0.5

            Sixteen copies over a band of 10 nm kept 0.92 of the light of a hole that
            way. How much worse the field is then found was not measured.
        data: Electrons, shape ``(K, ny, nx)``.
        status: Status words of the data, as in ``hwoutils.status``.
        variance: Variance of the data, one for each value or for each pixel. Take it
            from a mean over the frames and not from each value, which would weigh a low
            count more than a high one.
        probes: Field that the mirror adds in each frame, complex ``(K, ny, nx)``, in
            the unit of ``star``.
        sd: How far the real and the imaginary part of the field may be from ``star``,
            one or one for each pixel. A far too wide one gives the raw estimate.
        frame_s: Length of a frame, the same for all.
        sensed_on: Identities of the exposures of these frames.

    Returns:
        The star's field with the new values, their ``error`` and the names of the
        exposures. The error has a row for each pixel, so sense no more pixels than the
        hole has. Then the reason why a pixel was refused, or 0, shape ``(ny, nx)``. A
        refused pixel stays as it was in ``star``, and its error is ``sqrt(2) * sd``,
        that of both parts together.
    """
    require_float64("sense_field", data, variance, probes)
    shape = data.shape[1:]
    if star.field.shape != (1, *shape):
        raise ValueError(
            f"sense_field finds one field in each pixel of {shape}, and the field of "
            f"the star has the shape {star.field.shape}. Copies that are nearly alike, "
            "such as four places in a small pixel, make one field: their sum along the "
            "first axis, which stays, over the root of their number"
        )
    prior = Gaussian(("re", "im"), jnp.zeros(2), jnp.eye(2))
    status, variance = (jnp.broadcast_to(x, data.shape) for x in (status, variance))
    sd = jnp.broadcast_to(as_float_leaf(sd), shape)
    # The unknowns are departures from the star's field, in prior widths. Light that all
    # frames share belongs to the pixel.
    known = jnp.abs(probes) ** 2 + 2 * (probes.conj() * star.field).real
    slopes = jnp.stack([probes.real, probes.imag], axis=-1) * sd[..., None]

    def pixel(y, words, var, light, slope):
        y, words, var, light, slope = (
            x[:, None, None] for x in (y, words, var, light, slope)
        )
        law = _expect(light, slope, var, prior, ((0, 1),) * len(y))
        scored = law.given(y, words)
        refused = is_unknown(scored.status)
        found = _unless(refused, scored.belief, prior)
        return found.mean, found.root, jnp.where(refused, scored.status, 0)

    parts = data, status, variance, frame_s * known, 2 * frame_s * slopes
    mean, root, words = jax.vmap(jax.vmap(pixel, 1), 1)(*parts)
    field = star.field + sd * (mean[..., 0] + 1j * mean[..., 1])
    left = sd * jnp.linalg.norm(root, axis=(-2, -1))
    error = jnp.diag(left.ravel()).reshape(-1, 1, *shape)
    names = (*star.sensed_on, *sensed_on)
    return replace(star, field=field, error=error, sensed_on=names), words


class Held(eqx.Module):
    """What a loop did, step by step, for whoever analyzes its frames.

    The leading axes are steps and the frames of a step.

    Attributes:
        states: The drifting states: the modes, and with a settling time the lead of
            the drive of each.
        command_nm: Command of each frame, dither included, ``(S, K, A)``. Record it in
            the exposure.
        drift_nm: Mean of each state in the window of a frame, as the loop believed it
            after it had seen the step, ``(S, K, P)``.
        root_nm: Root of the covariance of that, ``(S, K, P, R)``.
        frames: What the caller's function returned.
        status: Why a step was refused, or 0. A refused step changes no belief.
    """

    states: tuple[str, ...] = eqx.field(static=True)
    command_nm: Array
    drift_nm: Array
    root_nm: Array
    frames: eqx.Module
    status: Array

    def about(self, identities) -> Gaussian:
        """Return the drift in each window, as the first point to expand a law about.

        A command and the drift that it cancels are both large, and the light is that of
        their sum. So a law of these frames has to start from both. It is a start: lay
        the line twice more, about the mean that the law finds and with no width. After
        one pass, even light is off by a third of its error to one.

        Args:
            identities: Names of the exposures, in the order of time.

        Returns:
            A belief about ``"identity:state"``, without how windows vary together.
        """
        names = [f"{one}:{state}" for one in identities for state in self.states]
        roots = self.root_nm.reshape(-1, *self.root_nm.shape[-2:])
        root = jax.scipy.linalg.block_diag(*roots)
        return Gaussian(names, self.drift_nm.ravel(), root)


class DarkHoleLoop(eqx.Module):
    """A belief about a telescope, and the steps that hold a dark hole with it.

    A static error that is not known is a mode that never forgets (``tau_s`` infinite)
    and starts wide. So the same loop digs, with some hundred modes of the mirror as its
    drift. For more, use :func:`sense_field` and :func:`conjugate`, which hold no table.

    Attributes:
        star: The star's field, linear in the modes of the mirror and of the drift.
        drift: How the modes move, as the loop believes it.
        held: The command where the drift is zero.
        gain: Command per nm of each drifting mode, shape ``(A, M)``.
        hole: Which pixels the loop reads, shape ``(ny, nx)``.
        frame_s: Length of a frame. It collects light in all of it.
        gap_s: Time between two frames.
        noise_e2: Variance of a pixel that is not from starlight: the electrons that the
            loop expects of dust, sky and dark charge, and the read noise squared.
        passes: How often the light of a step is expanded, each time about the drift
            that the frames gave last.
    """

    star: StarField
    drift: Process
    held: Wavefront
    gain: Array = eqx.field(converter=as_float_leaf)
    hole: Array = eqx.field(converter=lambda x: jnp.asarray(x, bool))
    frame_s: Array = eqx.field(converter=as_float_leaf)
    gap_s: Array = eqx.field(converter=as_float_leaf)
    noise_e2: Array = eqx.field(converter=as_float_leaf)
    passes: int = eqx.field(static=True, default=3)

    def __check_init__(self):
        """Refuse parts that do not fit each other."""
        shape = len(self.held.names), len(self.drift.names)
        if self.gain.shape != shape or self.held.spread_nm is not None:
            raise ValueError(f"expected a gain of shape {shape} and a known command")
        if self.passes < 1:
            raise ValueError("a step needs one pass at least")

    @classmethod
    def build(
        cls, star, drift, held, ridge, *, hole, frame_s, gap_s, noise_e2, passes=3
    ) -> "DarkHoleLoop":
        """Solve for the held gain: :func:`conjugate` of the field of each mode.

        The arguments are the attributes, and the ``ridge`` of the gain, in electrons
        per second for each nm squared. The pixels of the ``hole`` count alike in the
        gain, and the others not at all.
        """
        linear = star.held()

        def one(field):
            return conjugate(linear, field, held.names, ridge, hole)

        gain = jax.lax.map(one, linear.answers(drift.names)).T
        return cls(star, drift, held, gain, hole, frame_s, gap_s, noise_e2, passes)

    def predict(self, belief: Gaussian, gaps_s) -> Gaussian:
        """Carry a belief through the next frames, and add ``"k:state"`` for each.

        Args:
            belief: What is known about the drifting states now.
            gaps_s: Time in front of each frame.
        """
        for k, gap_s in enumerate(gaps_s):
            belief = self.drift.advance(belief, gap_s, self.frame_s, str(k))
        return belief

    def control(self, ahead: Gaussian, dithers_nm: Array) -> Array:
        """Return the command of each frame, ``(K, A)``, for its predicted drift."""
        windows = ahead.mean[len(self.drift.states) :].reshape(len(dithers_nm), -1)
        drift_nm = windows[:, : len(self.drift.names)]  # the mirror holds no lead
        return self.held.mean_nm + drift_nm @ self.gain.T + dithers_nm

    def _law(self, answers, ahead, commands_nm, about) -> SetLaw:
        """Return the law of the next frames. Its ``given`` is the estimate.

        Args:
            answers: Change of the field of a frame per nm of each drifting mode.
            ahead: The belief from :meth:`predict`.
            commands_nm: Command of each frame, ``(K, A)``.
            about: Belief with the names of ``ahead`` about whose mean the light is
                expanded. It moves the line and not the prior.
        """
        count, size = len(self.drift.names), len(self.drift.states)

        def frame(k):
            rows = jnp.arange(count) + (k + 1) * size
            mean, root = about.mean[rows], about.root[rows]
            command = Wavefront(self.held.names, commands_nm[k])
            now = command + Wavefront(self.drift.names, mean)
            field = jnp.sqrt(self.frame_s) * self.star.at(now)
            slopes = 2 * jnp.einsum("cyx,mcyx->yxm", field.conj(), answers).real
            loose = jnp.einsum("mr,mcyx->rcyx", root, answers)
            light = jnp.sum(jnp.abs(field) ** 2, axis=0)
            unsure = jnp.sum(jnp.abs(loose) ** 2, axis=(0, 1))
            return light - slopes @ mean, slopes, light + unsure + self.noise_e2

        frames = len(commands_nm)
        reads = [[(k + 1) * size + m for m in range(count)] for k in range(frames)]
        return _expect(*jax.lax.map(frame, jnp.arange(frames)), ahead, reads)

    def sense(self, ahead, commands_nm, data, status) -> tuple[Gaussian, Array]:
        """Learn from the frames of a step, expanded again about what they say.

        Args:
            ahead: The belief from :meth:`predict`.
            commands_nm: Command of each frame, ``(K, A)``.
            data: Electrons, shape ``(K, ny, nx)``.
            status: Status words of the data, as in ``hwoutils.status``.

        Returns:
            The belief after the frames, and why the step was refused, or 0. A refused
            step gives back the prediction.
        """
        answers = jnp.sqrt(self.frame_s) * self.star.answers(self.drift.names)
        words = status | jnp.where(self.hole, 0, REJECTED)
        # A value that breaks the step is taken out, or it would break the derivatives.
        whole = jnp.isfinite(data)
        broken = jnp.any(~is_unknown(words) & ~whole)
        data, why = jnp.where(whole, data, 0.0), jnp.where(broken, NONFINITE, 0)
        about = ahead
        for _ in range(self.passes):
            scored = self._law(answers, ahead, commands_nm, about).given(data, words)
            why = why | jnp.where(is_unknown(scored.status), scored.status, 0)
            about = _unless(why != 0, scored.belief, ahead)
        return about, why

    @eqx.filter_jit
    def hold(self, observe, truth, belief, dithers_nm, key, *, first_gap_s):
        """Run the loop, one step for each set of dithers.

        **Time** passes in ``truth`` only. The first frame has to start ``first_gap_s``
        after the moment of ``belief``, and each other one ``gap_s`` after the last.
        A slew kicks the modes at the start of the next frame. So wait up to there, add
        the kick, and start with a gap of zero::

            belief = drift.kick(drift.advance(belief, slew_s, 0.0, "slew"), kick)

        Args:
            observe: Function ``(truth, command, key) -> (truth, frame)``. The command
                is a ``Wavefront``, and the frame has ``data`` in electrons and
                ``status``, both ``(ny, nx)``. The key is new for each frame: it is for
                its noise, and the history of the drift needs one key for the night. A
                new function compiles anew, and an ``equinox.Module`` with new values
                not.
            truth: Whatever the function hands from one frame to the next.
            belief: What is known about the drifting states, such as
                ``drift.stationary()``. Other coordinates are dropped.
            dithers_nm: What is added to the command, ``(S, K, A)``. A step needs two
                frames at least, since the light that belongs to a pixel takes one.
            key: PRNG key for the frames.
            first_gap_s: Time from the belief to the first frame.

        Returns:
            The truth and the belief at the end, and a :class:`Held`.
        """
        states = self.drift.states
        count = len(states)
        # The linear map is laid once for all steps.
        loop = replace(self, star=self.star.held())

        def step(carry, item):
            truth, belief = carry
            dithers, key, first_s = item
            gaps_s = [first_s, *[self.gap_s] * (len(dithers) - 1)]
            ahead = loop.predict(belief, gaps_s)
            commands = loop.control(ahead, dithers)

            def one(truth, item):
                command, key = item
                return observe(truth, Wavefront(self.held.names, command), key)

            keys = jax.random.split(key, len(dithers))
            truth, frames = jax.lax.scan(one, truth, (commands, keys))
            after, status = loop.sense(ahead, commands, frames.data, frames.status)
            windows = [
                after.select([f"{k}:{state}" for state in states])
                for k in range(len(dithers))
            ]
            held = Held(
                states,
                commands,
                jnp.stack([w.mean for w in windows]),
                jnp.stack([w.root for w in windows]),
                frames,
                status,
            )
            return (truth, after.select(states)), held

        belief = belief.select(states)
        if belief.root.shape != (count, count):
            raise ValueError(f"expected a root with a column for each of {states}")
        if dithers_nm.ndim != 3 or not dithers_nm.shape[0] or dithers_nm.shape[1] < 2:
            raise ValueError("expected steps of two frames or more, as (S, K, A)")
        steps = len(dithers_nm)
        firsts_s = jnp.broadcast_to(self.gap_s, steps).at[0].set(first_gap_s)
        items = dithers_nm, jax.random.split(key, steps), firsts_s
        (truth, belief), held = jax.lax.scan(step, (truth, belief), items)
        return truth, belief, held
