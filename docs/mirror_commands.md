# From a field to a mirror command

Starlight in a dark hole is the square of a field `E`, and a mirror adds `J c` to that
field for a command `c`. A command has two sides: the light `|E + J c|^2` that it leaves,
and its size `|c|`, the Euclidean norm of the mode coefficients in nm. `CommandPath` holds the best answers to both at once. For
each price of a command, called the ridge, one command makes

`|E + J c|^2 + ridge * |c|^2`

least within the computed subspace. The squared field norm sums over copies and pixels,
with each pixel multiplied by its weight. All of them lie on one path, and
it is laid once for a field.

## The least command for a wanted light

The star's field is a `StarField` of `optixstuff`: from an optic, from a camera
(`coronagraphoto.night.star_field`), from a delivered table, or from frames with probes.
[A dark hole with two mirrors](two_mirrors.md) goes through all of it with an optic. Here the
field is a table of random numbers for 6 x 6 pixels, in roots of electrons per second, with
four modes of a mirror and one mode that drifts.

```python
import jax
import jax.numpy as jnp
from hwoutils.precision import enable_x64
from optixstuff.star_field import StarField

from tiptilt import CommandPath

enable_x64()  # a star's field needs 64 bits
keys = jax.random.split(jax.random.key(0), 3)
mirror = ("dm0", "dm1", "dm2", "dm3")
answer = 30.0 * jax.random.normal(keys[0], (4, 1, 6, 6), complex)  # per nm
ripple = 0.8 * answer[0] - 0.5 * answer[2]
table = jnp.concatenate([answer, ripple[None]])
field = 0.2 * answer[1] + 0.02 * jax.random.normal(keys[1], (1, 6, 6), complex)
star = StarField.from_table((*mirror, "ripple"), jnp.zeros(5), field, table)
hole = jnp.ones((6, 6)).at[0].set(0.0)  # weight of each pixel

path = CommandPath.build(star, star.field, mirror, hole)
start, end = path.light(jnp.inf), path.least_light  # without a command, and at best
nm = path.for_light(0.1 * start)  # the least command that leaves a tenth
print(start, end, nm)
nm = path.at_ridge(1.0)  # the best one at 1 electron/s for each nm squared
```

Several channels are copies along the first axis of the field, and the modes of a second
mirror are more names. For other arrays, such as the image of a low-order sensor, use
`CommandPath.from_map` with a linear function.

**The full mirror response matrix is optional.** For `K = min(steps, number of modes)`,
the path uses K forward products and K + 1 transpose products, including the
initial direction. It factors a (K + 1) by (K + 1) matrix. The default is 100 steps.
At a given ridge, `path.miss_nm(ridge)` bounds the distance to the command on the
complete path at that same ridge. The default `rtol=0.01` rejects a bound above
one percent of the command norm. Increase `steps` or relax `rtol` in that case.

Use a nonnegative ridge. For a target below the starting light, `for_light`
requires a value strictly above `path.least_light`. To request the endpoint
directly, use `at_ridge(0.0)` on a complete path.

**The command of a real optic** is the end of several paths, because the field is not
linear in the command. Take the field of the optic at the last command and add the command
of its path, or linearize again. With `star.at` of a flat mirror as the field, the price is on
the whole command and not on its change.

**A loop that asks for a command in every step** should not send images through the optic
for each of them. Take the answers once, for the pixels of the hole alone. The following slice preserves the objective because every included pixel has unit weight.

```python continuation
inside = hole > 0
answers = star.answers(mirror)[:, :, None, inside]
cut = StarField.from_table(mirror, jnp.zeros(4), field[:, None, inside], answers)
nm = CommandPath.build(cut, cut.field, mirror).at_ridge(1.0)
```

## A field from pairs of probes

The mirror adds a known field `p` in one frame and `-p` in the next. The difference of the
frames is `4 Re(conj(E) p)`, linear in the two parts of `E`. So a normal belief about these
parts meets linear data, which is `Gaussian.given` of `priorities`. It gives the field and
its error, pixel by pixel. A pixel without light from the probes keeps what was known.

```python continuation
from priorities import Factor, Gaussian

parts = ("re", "im")


def learn(belief, probe, difference, sd):
    """One pixel: what the difference of two frames with noise sd says."""
    row = 4 * jnp.stack([probe.real, probe.imag]) / sd
    seen = Factor(parts, jnp.zeros(2), row[None], difference[None] / sd, 0.0)
    return belief.given(seen)[0]


def wait(belief, change, sd):
    """One pixel: the field after a known change and an unknown one of size sd."""
    mean = belief.mean + jnp.stack([change.real, change.imag])
    root = jnp.hstack([belief.root, sd * jnp.eye(2)])
    return Gaussian(parts, mean, root).select(parts)


pixels = 36
probes = 0.5 * jax.random.normal(keys[2], (3, pixels), complex)
truth = field.ravel()
wide = Gaussian(parts, jnp.zeros(2), 20.0 * jnp.eye(2))
belief = jax.tree.map(lambda x: jnp.stack([x] * pixels), wide)
for probe in probes:
    belief = jax.vmap(wait, (0, None, None))(belief, jnp.array(0j), 0.01)
    difference = 4 * (truth.conj() * probe).real
    belief = jax.vmap(learn, (0, 0, 0, None))(belief, probe, difference, 0.1)
sensed = belief.mean[:, 0] + 1j * belief.mean[:, 1]
error = jnp.linalg.norm(belief.root, axis=-1)  # of both parts, (pixels, 2)
print(jnp.abs(sensed - truth).max(), error.max())
```

Two more ways are ready. `tiptilt.dark_hole.sense_field` reads raw frames with any set of
three or more probes, in electrons. To constrain both quadratures after removing a
common background, the probe fields must span two directions after centering. `tiptilt.dark_hole.DarkHoleLoop` learns named modes of a
drift from all pixels together and holds the hole on its own.

The low-order sensor is the same problem. `lowfs_calibrate` gives an image at rest and its
answer to the modes, one row for each pixel. Subtract the reference image and flatten the difference in row-major order.
Whiten both the difference and the response with the noise model before passing
the resulting factor to `given`.

## A command for a drift that is foreseen

A `Process` of `priorities` carries a belief about a drift to the next frame. With a
settling time it also knows where the drift is heading. The path takes the field
that this drift will make.

```python continuation
from optixstuff.light import Wavefront
from priorities import Process

drift = Process(("ripple",), sigma=[0.3], tau_s=[4e4], settle_s=[6e3])
now = Gaussian(drift.states, jnp.array([0.2, 0.05]), 0.01 * jnp.eye(2))
ahead = drift.advance(now, 30.0, 870.0, "next").select(("next:ripple",))
expected = star.at(Wavefront(("ripple",), ahead.mean))
nm = CommandPath.build(star, expected, mirror, hole).at_ridge(1.0)
```

A drift that one channel sees and all channels share is treated alike: learn its
modes from the channel that senses, and take away the field that they make in all of them, or
give the channels that do not sense a weight of zero. An error that only the sensing channel
has is taken for the drift and goes into the others.

## Derivatives

`tiptilt.dark_hole.conjugate` gives the command at one ridge too. Use it for derivatives
in the field, the weights or the optic, which the path refuses.
