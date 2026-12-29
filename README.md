# tiptilt

<p align="center">
  <a href="https://pypi.org/project/tiptilt/"><img src="https://img.shields.io/pypi/v/tiptilt.svg?style=flat-square&logo=pypi" alt="PyPI"/></a>
  <a href="https://tiptilt.readthedocs.io"><img src="https://readthedocs.org/projects/tiptilt/badge/?version=latest&style=flat-square" alt="Documentation Status"/></a>
  <a href="https://github.com/CoreySpohn/tiptilt/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CoreySpohn/tiptilt/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/CoreySpohn/tiptilt/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/tiptilt/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
</p>

Differentiable wavefront-error generation and wavefront control for the HWO
direct imaging simulation suite.

> Named for tip and tilt, the humblest wavefront correction.

## What it is

`tiptilt` owns the two halves of the wavefront program that the propagation
engine (`physicaloptix`) deliberately leaves out:

1. **Aberration generation.** A physically meaningful mode basis (segment
   piston/tip/tilt, deformable-mirror influence functions, Zernikes) plus
   per-mode temporal statistics produce a drifting wavefront: a table of the
   modes against time. An `optixstuff` `WavefrontHistory` holds it, and the
   telescope of a camera plays it through any optic that knows the modes.
2. **Wavefront control.** Focal-plane and low-order sensing, the path from a field to a
   mirror command, deformable-mirror models, and a loop that holds a dark hole on
   science frames. Sensing and closed-loop execution require float64. Enable JAX x64
   before building the optical model. A star's field in float32 raises
   `hwoutils.precision.PrecisionError` with instructions for converting it.

Space wavefront control is the priority. The screens of an atmosphere are maps of the
optical path difference in nm, the unit of the modes.

## What is here

- **A loop on science frames** (`dark_hole`): `DarkHoleLoop` senses and holds a
  dark hole on whatever frames the caller's function returns, with planets, dust
  and detector noise in them. It believes a `priorities.Process` about the drift
  and an `optixstuff` `StarField` about the optics, and it hands on the commands and the drift
  that a joint fit of the frames needs. See below.
- **Commands** (`command`): `CommandPath` holds the commands that take a field away, from
  the least to the best. Ask it for the least one that leaves a wanted light, or for the
  best one at a price. It forms no matrix, so it serves mirrors with thousands of
  actuators, and it says how far a command may be from the end of its path. The page
  `docs/mirror_commands.md` shows it.
- **Aberration sources** (`speckle`, `turbulence`): paths of the modes as tables
  for a history, and von Karman / frozen-flow screens. The tables are those of drifts
  that no spectrum can express: a random walk whose variance grows in time, and
  one-sided creep with a skewed marginal. A drift that forgets is a
  `priorities.Process`, whose `sample` draws such a table too.
- **hwo_sim reader** (`hwo_sim`): `load_hwo_sim` reads an hwo_sim linear
  E-field directory (nominal field and sensitivity matrix on the dark-zone
  pixel list), `hwo_sim_star` makes it an optic for a telescope with a known
  history of the wavefront, and `segment_zernike_series` shapes the series of its
  modes for that history.
- **Sensing** (`sensing`): `probe_set` makes the commands of pairwise probes. The field
  of each pixel and its error come from `priorities.Gaussian.given`, also for a field that
  moves between the pairs. `docs/mirror_commands.md` has the few lines that it takes.
- **Pointing** (`lowfs`): `lowfs_calibrate` builds the response matrix of a
  defocused low-order sensor on a forked pickoff arm.
- **Hardware** (`dm`): a programmable actuator-grid deformable mirror
  (Gaussian influence functions, per-actuator stroke limits) whose command
  vector is actuator-space, the language published control algorithms speak.

The mode-basis constructors it builds on (`zernike_basis`,
`segment_ptt_basis`, `fourier_dm_basis`) live in `physicaloptix`.

## Quick start

Install with `pip install tiptilt`.

Two modes that creep and also wander, without an optical path or external data. They
are pushed together, and forget the push in 600 and in 7200 seconds. Rates are in nm/s;
rows contain mode coefficients in nm at each sample time.

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from priorities import Process

from tiptilt import compose_trajectories, creep_trajectory

times_s = jnp.arange(0.0, 3600.0, 60.0)
push_nm2 = jnp.array([[4.0, 1.5], [1.5, 1.0]])
drift = Process.from_covariance(("tip", "tilt"), push_nm2, [600.0, 7200.0])
coefficients_nm = compose_trajectories(
    creep_trajectory(jnp.array([0.02, -0.005]), times_s=times_s),
    drift.sample(jax.random.key(0), times_s),
)
assert coefficients_nm.shape == (60, 2)

# How the wandering part goes together now, and that of its means over an exposure.
now_nm2 = drift.covariance([0.0])[0, :, 0]
exposure_nm2 = drift.covariance([0.0], [1000.0])[0, :, 0]
assert exposure_nm2[0, 0] < now_nm2[0, 0]
```

## Holding a dark hole on science frames

The loop never makes an image. You give it a function of the truth, a command and a
key, and it returns what it commanded and what it believed.

```python
import jax
import jax.numpy as jnp
from optixstuff.light import Image, Wavefront
from optixstuff.grids import PixelGrid
from optixstuff.star_field import StarField
from priorities import Process

from tiptilt.dark_hole import DarkHoleLoop

# A star's field in 6 x 6 pixels, in roots of electrons per second, and what 1 nm of each
# of three mirror modes and of one drifting mode adds to it.
keys = jax.random.split(jax.random.key(0), 3)
names = ("dm0", "dm1", "dm2", "ripple")
field = 0.07 * jax.random.normal(keys[0], (1, 6, 6), complex)
mirror = 30.0 * jax.random.normal(keys[1], (3, 1, 6, 6), complex)
ripple = 0.8 * mirror[0] - 0.5 * mirror[2]
star = StarField.from_table(
    names, jnp.zeros(4), field, jnp.concatenate([mirror, ripple[None]])
)
drift = Process(("ripple",), [0.02], [2e4])  # nm and seconds
grid = PixelGrid.regular((6, 6), 0.01, "arcsec")
path = drift.path(jax.random.key(1))


def observe(clock_s, command, key):
    """Stand in for a telescope: the star on a background of 5 electrons."""
    now = Wavefront(("ripple",), path.window(clock_s + 30, clock_s + 900))
    light = 870.0 * jnp.sum(jnp.abs(star.at(command + now)) ** 2, axis=0) + 5.0
    data = 1.0 * jax.random.poisson(key, light)
    return clock_s + 900.0, Image(data, 0, grid, (), "total")


held = Wavefront(names[:3], jnp.zeros(3))
hole = jnp.ones((6, 6), bool)  # the pixels that the loop reads
loop = DarkHoleLoop.build(
    star, drift, held, ridge=1e-3, hole=hole, frame_s=870.0, gap_s=30.0, noise_e2=5.0
)
dithers = 0.01 * jax.random.normal(keys[2], (10, 1, 3))
dithers = jnp.concatenate([dithers, -dithers], axis=1)  # ten opposite pairs
night_of = observe, jnp.array(0.0), drift.stationary(), dithers
_, belief, night = loop.hold(*night_of, jax.random.key(2), first_gap_s=30.0)
print(night.command_nm.shape, night.about([f"e{i}" for i in range(20)]).mean.shape)
```

`night.command_nm` belongs into the exposures that a fit reads. The law of those frames
is a line, and it matters where the line lies:

1. Lay it first about `night.about(names)`.
2. Lay it twice more, each time about the drift that the law itself found last, with a
   width of zero. After a single pass even light, such as dust, is off by a third of its
   error to one, and a planet by a seventh of its error.
3. Hold the wavefront still in no fewer than 16 parts of a frame when you simulate
   frames. The law has the light of what moves within a frame, and the frames miss what
   moves within a part: with 4 parts a sixteenth of that light for a steady drift, and a
   quarter for a random walk.

## Layout

- `src/tiptilt/` -- the package.
- `tests/` -- the test suite (pytest, CPU/x64-pinned like `physicaloptix`).
