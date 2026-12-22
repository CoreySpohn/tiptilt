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
   per-mode temporal statistics produce a drifting wavefront-error realization.
   It is delivered as a time-varying speckle residual implementing the
   `optixstuff.AbstractSpeckleField` contract, built on the `(E_nom, G)`
   linearization `physicaloptix` provides, so the image and yield layers consume
   it unchanged.
2. **Wavefront control.** Wavefront-sensor estimators, a reconstructor over the
   same `(E_nom, G)` product (electric-field conjugation in space, a modal loop
   on the ground), and a differentiable control loop that commands the
   deformable mirror. Sensing, controller design and closed-loop execution
   require float64. Enable JAX x64 before building the optical model. Passing
   a float32 control model raises `hwoutils.precision.PrecisionError` with
   instructions for converting it.

Space wavefront control is the priority; atmospheric turbulence shares the loop,
the mode basis, and the residual interface.

## What is here

- **A loop on science frames** (`dark_hole`): `DarkHoleLoop` senses and holds a
  dark hole on whatever frames the caller's function returns, with planets, dust
  and detector noise in them. It believes a `priorities.Process` about the drift
  and an `optixstuff` `StarField` about the optics, and it hands on the commands and the drift
  that a joint fit of the frames needs. See below.
- **Aberration sources** (`speckle`, `turbulence`): a stationary
  spectrally-factorized drift field, a tabulated replay field, correlated
  multi-channel realizations, and von Karman / frozen-flow screens. Trajectory
  builders fill the replay field: an exact per-mode Ornstein-Uhlenbeck process
  (autocorrelation `exp(-lag/tau)` at every lag and every step size, which the
  spectral synthesis only approximates over a few decorrelation times), plus
  the non-stationary regimes it cannot express at all -- a random walk whose
  variance grows in time, and one-sided creep with a skewed marginal. For
  spectral synthesis, grids with distinct lines that collapse in float32
  require float64. Pass concrete host times to replay fields when absolute
  elapsed seconds would lose the sample spacing in float32.
- **hwo_sim reader** (`hwo_sim`): `load_hwo_sim` reads an hwo_sim linear
  E-field directory (nominal field and sensitivity matrix on the dark-zone
  pixel list), and `HwoSimSpeckleField` evaluates it as a speckle field with a
  sinusoid or tabulated drift.
- **Sensing** (`sensing`): pairwise probe estimation, Zernike wavefront
  sensor calibration and reconstruction, and Kalman field estimators behind
  a common `AbstractEstimator` seam.
- **Pointing** (`lowfs`): `lowfs_calibrate` builds the response matrix of a
  defocused low-order sensor on a forked pickoff arm, and `run_pointing_loop`
  closes an integrator on the reconstructed coefficients to hold the beam
  against line-of-sight jitter (the `pointing_jitter` testbed scenario).
- **Control** (`control`): electric-field conjugation, stroke minimization,
  and a predictive law behind a common `AbstractController` seam, with
  `close_dark_hole` as the driver.
- **Operations** (`maintenance`, `multichannel`): dark-hole maintenance
  under injected drift with honest model/truth separation, and cross-channel
  feed-forward on a shared deformable mirror.
- **Hardware** (`dm`): a programmable actuator-grid deformable mirror
  (Gaussian influence functions, per-actuator stroke limits) whose command
  vector is actuator-space, the language published control algorithms speak.
- **Benchmarking** (`testbed`): an algorithm registry, scenario builders
  (dig from cold, hold against drift, NCPA-limited, dual-channel), metrics,
  and `run`/`sweep` drivers. Custom laws plug in by implementing one method;
  see `examples/custom_controller.py`. A registration in `ALGORITHMS` may carry
  a `regimes` tuple naming the regimes (`"dig"`, `"maintain"`, `"multichannel"`,
  `"pointing"`) whose runner honors its estimator and controller. Without the
  key it is dig only, and running it on another regime raises `ValueError`; a
  value that is not a tuple of those names also raises `ValueError`.

The mode-basis constructors it builds on (`zernike_basis`,
`segment_ptt_basis`, `fourier_dm_basis`) live in `physicaloptix`.

## Quick start

Generate a deterministic two-mode creep trajectory without an optical path or
external data. Rates are in nm/s; rows contain mode coefficients in nm at each
sample time.

```python
import jax.numpy as jnp

from tiptilt import creep_trajectory

times_s = jnp.array([0.0, 10.0, 20.0])
coefficients_nm = creep_trajectory(jnp.array([0.02, -0.005]), times_s=times_s)
print(coefficients_nm)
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
   width of zero. After a single pass even light, such as dust, is off by about one of
   its errors. A planet moves by a seventh of its error.
3. Hold the wavefront still in no fewer than 16 parts of a frame when you simulate
   frames. Light that moves within a frame is a part of the law, and with 4 parts a
   sixteenth of it is missing from the frames.

## Replaying a residual through the renderer

A speckle field belongs to one configuration of an `optixstuff.Observatory`.
Every field carries a static `epoch`, its own day zero, and `epoch_d` counts
days from it. The renderer states the event on that epoch with
`Exposure.on_epoch(field.epoch)`, so the hardware clock never reads a scene
epoch. Pass the epoch that `epoch_d` was measured from when you build a field.
The replay is signed: the residual adds to the calibrated stellar floor of the
coronagraph and can lower it where it interferes against the nominal field.

The block below needs a coronagraph, a detector and a scene, which are built
elsewhere, so it is not run here.

```python notest
import coronagraphoto as cp
from hwoutils.epoch import Epoch

from tiptilt import Plant
from tiptilt.control import DarkZoneModel, EFCController
from tiptilt.maintenance import maintained_residual_field
from tiptilt.sensing import OracleEstimator

epoch = Epoch(2451545.0)
model = DarkZoneModel.build(
    path, 1, mask, jacobian_field=field, operating_point=command0
)
plant = Plant.build(path, field, 1, drift=drift, drift_stage=0)
residual, history = maintained_residual_field(
    plant,
    model,
    EFCController.build(model, gain=0.7, regularization=1e-9),
    OracleEstimator(),
    command0=command0,
    epoch=epoch,
    n_steps=6,
    dt_s=1.0,
)
observatory = eqx.tree_at(
    lambda o: o.instruments[0].speckle,
    observatory,
    residual,
    is_leaf=lambda v: v is None,
)
exposure = cp.build_exposure(bands, epoch=epoch, instrument="imager", time_d=0.0)
sampling = cp.build_sampling(observatory, exposure, scene=scene)
rates = cp.expected(scene, observatory, exposure, sampling=sampling)
```

## Layout

- `src/tiptilt/` -- the package.
- `tests/` -- the test suite (pytest, CPU/x64-pinned like `physicaloptix`).
- `examples/` -- worked examples (bring-your-own control algorithm).
