# A dark hole with two mirrors

A telescope mirror is never quite the shape that it should be. At 550 nm an optical path
error of 1 nm is 1/550 of a wave. It sends starlight past the coronagraph as speckles.
Two deformable mirrors can reduce that light. To
do so they have to know the *field* of the starlight, and a detector shows its square alone.

This page goes through one such correction, with everything in it:

1. a coronagraph with two mirrors in front,
2. a telescope with an error of 1 nm that nobody knows,
3. frames with probes, which show the field,
4. the command that takes the field away, and the dark hole before and after.

## Two mirrors in front of a coronagraph

The telescope is round and 6 m wide. Behind it come a vortex mask and a round stop, drawn on 64 samples to keep this page
quick. How such a design is made, also for a mirror with segments, is on a
[page of its own](https://coronagraphoto.readthedocs.io/en/latest/how-to/draw_your_own_coronagraph.html).

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from optixstuff import Band
from physicaloptix.design import (
    Prescription,
    SamplingPlan,
    VortexMask,
    circular_outline,
)

diameter_m = 6.0
parts = (("mask", VortexMask(4)), ("stop", circular_outline(0.45 * diameter_m)))
design = Prescription(circular_outline(diameter_m / 2), parts, 550.0, diameter_m)
drawn = design.draw(SamplingPlan(64))
pupil = drawn.entrance.grid
```

The shape of a mirror is a sum of waves, each with a name and a size in nm. A wave with 5 periods across the
mirror moves light that lies 5 lambda/D from the star. We want a dark hole from 3 to 7 lambda/D, so both mirrors
get sine and cosine modes with integer frequency components and radii from 2.5 to 7.5 cycles per aperture.

```python continuation
from dataclasses import replace

from physicaloptix import fourier_dm_basis

waves = fourier_dm_basis(pupil, n_actuators=16, k_min=2.5, k_max=7.5)
first = replace(waves, names=tuple(f"first {i}" for i in range(waves.n_modes)))
second = replace(waves, names=tuple(f"second {i}" for i in range(waves.n_modes)))
names = first.names + second.names
print(len(names), "waves")
```

**Why two mirrors?** A mirror at an image of the telescope changes the phase of the light and not its amplitude. But a
coating that reflects a little more in one place than in another is an error of the amplitude. A second mirror that
stands some way behind the first one reaches it: on that way a wave of phase turns partly into one of amplitude. So the
second mirror sits between two stretches of free space, a +1 m propagation followed by a -1 m propagation, in a beam that is 48 mm wide.

```python continuation
from physicaloptix import Fresnel, OpticalPath, PhaseScreen, PlaneKind, Stage
from physicaloptix.live import LiveOptics

between = PlaneKind.INTERMEDIATE  # neither a pupil nor an image
space = dict(beam_diameter_m=0.048, wavelength_nm=550.0, npad=2)
there = Fresnel(pupil, distance_m=1.0, plane_out=between, **space)
back = Fresnel(
    pupil, distance_m=-1.0, plane_in=between, plane_out=PlaneKind.PUPIL, **space
)
path = OpticalPath(
    (
        Stage("there", there),
        Stage(
            "second mirror",
            PhaseScreen(second, pupil, wavelength_nm=550.0, plane=between),
        ),
        Stage("back", back),
        *drawn.path.stages,
    )
)
model = LiveOptics(drawn.entrance, path, Band(545.0, 555.0), diameter_m, modes=first)
```

`modes` are the waves of the first mirror, at the entrance. A `PhaseScreen` in the path whose basis has names is
one more mirror. From here on nobody has to know which wave belongs to which mirror: a command is a list of
sizes in nm, in the order of `names`.

## The telescope as it is

The real telescope has errors that we do not know: 1 nm rms in the path of the light, and 0.002 rms in the
logarithm of its amplitude. `with_errors` puts maps of both onto the light that enters. `synthesize_psd_surface` draws maps that look like
polished glass.

```python continuation
from physicaloptix import synthesize_psd_surface

light = jnp.abs(drawn.entrance.data)  # 1 on the mirror, 0 beside it


def bumps(seed):
    """A map with a mean of 0 and an rms of 1 over the mirror."""
    error = synthesize_psd_surface(seed, pupil, rms_nm=1.0, k_max=20.0)
    error = error - jnp.average(error, weights=light**2)
    return error / jnp.sqrt(jnp.average(error**2, weights=light**2))


real = model.with_errors(path_nm=1.0 * bumps(3), log_amplitude=0.002 * bumps(4))
```

What does the star look like through it? `fields` gives the field of a source, and we want it in the unit in which `tiptilt`
works, **roots of electrons per second**: its square is what a pixel counts in a second. For a Sun-like star at 10 pc we assume 1.1e6
photons per second, square meter and nm at 550 nm. The band is 10 nm wide, and of 100 photons 36 become electrons.

```python continuation
from optixstuff.grids import PixelGrid
from optixstuff.light import Wavefront

lod_arcsec = model.lod_arcsec(550.0)
pixels = PixelGrid.regular((40, 40), 0.45 * lod_arcsec, "arcsec")
electrons_per_s = 1.1e6 * 10.0 * 0.36 * model.open_area_m2()  # all of the star's light
root = np.sqrt(electrons_per_s * pixels.pixel_area)


def field_of(command_nm, optic=model):
    """The star's field in each pixel for a command to both mirrors."""
    held = Wavefront(names, command_nm)
    return root * optic.fields(jnp.zeros(2), None, jnp.array([550.0]), pixels, held)[0]


x, y = pixels.coordinates()
r = jnp.hypot(x, y) / lod_arcsec
hole = (r > 3.0) & (r < 7.0)
peak = (
    root**2
    * model.without_mask()
    .columns(jnp.zeros(2), None, jnp.array([550.0]), pixels)
    .data.max()
)


@jax.jit
def contrast(command_nm):
    """Mean starlight in the hole of the real telescope, over the peak without the mask."""
    return jnp.mean(jnp.abs(field_of(command_nm, real)[0]) ** 2, where=hole) / peak


flat = jnp.zeros(len(names))
without = jnp.mean(jnp.abs(field_of(flat)[0]) ** 2, where=hole) / peak
print(f"a perfect telescope: {without:.1e}, the real one: {contrast(flat):.1e}")
```

## Probes show the field

Push the mirrors by a small known command. The field gets a known part `p` more, and the light of a pixel changes from
`|E|^2` to `|E + p|^2`. Push by the opposite, and it is `|E - p|^2`. The difference of the two frames is `4 Re(conj(E) p)`, which
is a line in the unknown `E`. Two pairs determine both parts of `E` if their complex probes are noncollinear at that pixel.
The example uses three pairs and multiplies rates by the exposure time to get counts.

`probe_set` makes pushes for one mirror. It needs light on the pupil and a nonzero
response there for every push. `sense_field` turns the frames into the field. It wants to know how far the field
may be from the one that the model expects (`sd`), and believes that a pixel holds one coherent field. So the band has to be
narrow and the pixels small.

```python continuation
from optixstuff.star_field import StarField

from tiptilt import CommandPath, probe_set
from tiptilt.dark_hole import sense_field

frame_s = 1000.0


@jax.jit
def frame(command_nm, key):
    """One frame of the real telescope, with a dark charge of 3 electrons in each pixel."""
    counts = frame_s * jnp.abs(field_of(command_nm, real)[0]) ** 2 + 3.0
    return jax.random.poisson(key, counts).astype(float)


def sense(command_nm, level, key):
    """The star's field at a command, from three pairs of frames."""
    expected = StarField.linearize(field_of, names, command_nm)
    size_nm = 550.0 / (2 * np.pi) * np.sqrt(100 * level)  # as bright as the starlight
    pushes = probe_set(waves, amplitude_nm=size_nm, light=light, n_probes=3)
    pushes = [
        jnp.concatenate([sign * push, jnp.zeros(waves.n_modes)])
        for push in pushes
        for sign in (1, -1)
    ]
    data = jnp.stack(
        [
            frame(command_nm + push, one)
            for push, one in zip(pushes, jax.random.split(key, 6))
        ]
    )
    return sense_field(
        expected,
        data,
        jnp.zeros(data.shape, int),  # every pixel is good
        jnp.broadcast_to(data.mean(axis=0) + 1.0, data.shape),  # variance of a count
        jnp.stack([expected.slope(push)[0] for push in pushes]),
        sd=float(np.sqrt(level * peak)),
        frame_s=frame_s,
        sensed_on=[f"push {k}" for k in range(6)],
    )


sensed, refused = sense(flat, float(contrast(flat)), jax.random.key(0))
truth = field_of(flat, real)
print(
    f"error of the field: {float(jnp.linalg.norm((sensed.field - truth) * hole) / jnp.linalg.norm(truth * hole)):.1%}"
)
assert not refused[hole].any()
```

## The command

`CommandPath` holds the best command at every price. We ask it for the smallest one that leaves a tenth of the light, or twice
the minimum light on this path, whichever is greater.

The field is not quite a line in the command. So one step does not end the matter: sense again at the new command, and take away
what is left. Three rounds are enough here. The path takes a step for each product with the answer of the mirrors, and says so if it
needs more: 200 are plenty for these waves.

```python continuation
command_nm, before = flat, float(contrast(flat))
level = before
for round_ in range(3):
    sensed, _ = sense(command_nm, level, jax.random.key(round_))
    path = CommandPath.build(sensed, sensed.field, names, hole.astype(float), steps=200)
    wanted = max(0.1 * float(path.light(jnp.inf)), 2 * float(path.least_light))
    command_nm = command_nm + path.for_light(wanted)
    level = float(contrast(command_nm))
    print(
        f"round {round_ + 1}: contrast {level:.1e}, command coefficient norm {jnp.linalg.norm(command_nm):.1f} nm"
    )
assert level < 2e-2 * before
```

The final mean contrast is below that of the error-free sampled model. The printed
stroke is the norm of the combined command vector in nm. Each mode has unit rms
on a disk, but the modes need not be orthogonal there, so the norm does not
measure the rms optical path of their sum.

A real loop does not know `contrast`, since that is the truth. It takes the light in its own frames without a push.

## What one mirror can do

Leave the second mirror flat, and the error of the amplitude is out of reach:

```python continuation
alone = jnp.zeros(len(names))
for round_ in range(3):
    star = StarField.linearize(field_of, names, alone)
    here = field_of(alone, real)  # no frames, the true field, to be kind
    path = CommandPath.build(star, here, first.names, hole.astype(float), steps=200)
    step = path.for_light(
        max(0.1 * float(path.light(jnp.inf)), 2 * float(path.least_light))
    )
    alone = alone.at[: waves.n_modes].add(step)
print(f"one mirror: {contrast(alone):.1e}, two mirrors: {level:.1e}")
assert contrast(alone) > 3 * level
```

To estimate the scale, 1 nm of path gives $2\pi/550 \simeq 0.0114$ radians at 550 nm.
For small errors with comparable spatial spectra, the ratio of amplitude to phase
power is approximately $(0.002/0.0114)^2 = 0.031$. Multiplying the initial contrast
of $5.6\times10^{-7}$ by this ratio gives about $1.7\times10^{-8}$, close to the
one-mirror result of $1.9\times10^{-8}$. The two-mirror result is $3.3\times10^{-9}$.

One mirror darkens one *side* of the star, where it needs to be right in half of the places only. Give the pixels of the other side
a weight of zero to see it.

## With a camera

The frames of this page are made by hand. In the camera of `coronagraphoto` an exposure holds the command,
`Exposure(..., command=Wavefront(names, command_nm))`, and `simulate` takes the frames, with planets, dust and the noise of the
detector. `coronagraphoto.night.star_field(ready, names)` is the function `field_of` for such an exposure, for a star with a size and
over the whole band. It splits each pixel into four places, which `CommandPath` takes and `sense_field` does not.

To *hold* a hole while the telescope drifts, see `DarkHoleLoop` in the README. It learns from the frames of the science
themselves.
