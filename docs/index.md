# tiptilt

Differentiable wavefront-error generation and wavefront control for the
HWO direct imaging simulation suite.

> Named for tip and tilt, the humblest wavefront correction.

`tiptilt` owns the two halves of the wavefront program that the
propagation engine (`physicaloptix`) deliberately leaves out:

1. **Aberration generation.** A physically meaningful mode basis
   (segment piston/tip/tilt, deformable-mirror influence functions,
   Zernikes) plus per-mode temporal statistics produce a drifting
   wavefront: a table of the modes against time, for a
   `WavefrontHistory` of `optixstuff`.
2. **Wavefront control.** Focal-plane and low-order sensing, the path
   from a field to a mirror command, deformable-mirror models, and a
   loop that holds a dark hole on science frames.

A history is a part of the telescope of a camera, so images, frames and
laws follow it through any optic that knows its modes. Space wavefront
control is the priority. The screens of an atmosphere are maps of the optical path
difference in nm, the unit of the modes.

The module `tiptilt.dark_hole` closes a loop on the frames of the
science, whatever makes them. It senses the star's field with known dithers,
holds a dark hole with a gain solved once, and hands on the commands and the
drift that it believed in, so that all frames of a held hole can be fitted
together. The README has an example. Enable JAX x64 before constructing a
`StarField` or calibrating a sensor. A field has shape `(copies, rows, columns)`,
and the squared magnitudes add over copies to give electrons per second.

New here? [A dark hole with two mirrors](two_mirrors) starts with a mirror that has an error
of 1 nm, senses its starlight and takes it away.

For a loop of your own, `tiptilt.CommandPath` gives the command for a field: the least one
for a wanted light, or the best one at a price. [One page](mirror_commands) shows it, with
estimates of the field and their errors.

For this example install `coronagraphoto` as well as `tiptilt`.
The times of a history are seconds from the epoch of the scene, like the start of
an exposure. With `held="linear"`, rows give modes at instants, and the
history must cover the entire exposure. Here one mode has a variance of 1 nm squared and a memory of ten minutes.

```python notest
import jax
import jax.numpy as jnp
from coronagraphoto import Telescope
from optixstuff.history import WavefrontHistory
from priorities import Process

jax.config.update("jax_enable_x64", True)
names, covariance_nm2, memories_s = ("focus",), [[1.0]], [600.0]
key = jax.random.key(0)
area_m2 = 25.0
times_s = jnp.arange(0.0, 8 * 3600.0, 60.0)
drift = Process.from_covariance(names, covariance_nm2, memories_s)  # of priorities
nm = drift.sample(key, times_s)
history = WavefrontHistory(names, times_s, nm, held="linear")
telescope = Telescope(area_m2, history=history)
```

```{toctree}
:maxdepth: 1

A dark hole with two mirrors <two_mirrors>
From a field to a mirror command <mirror_commands>
API reference <autoapi/index>
```
