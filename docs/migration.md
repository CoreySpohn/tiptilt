# Moving from 2.0 to 3.0

tiptilt 3.0 gives every speckle field its own epoch and replays a residual through the
`optixstuff.Observatory` renderer.

## What changed

- The speckle fields (`TabulatedSpeckleField`, `HwoSimSpeckleField`) and their builders
  (`correlated_drift_field`, `grouped_drift_field`, `correlated_channel_fields`,
  `maintained_residual_field`) take a required `epoch=`. Pass the scene epoch that `epoch_d`
  was measured from to keep a released replay. `epoch_d` now counts days from that epoch.
- `HwoSimSpeckleField.with_drift` and `with_tabulated_drift` take a keyword-only `epoch`.
  The local finiteness check on `epoch_d` is gone because the abstract speckle field now
  enforces the epoch type and a finite `epoch_d`.

## Before and after

```text
# 2.0
field = correlated_drift_field(...)

# 3.0
field = correlated_drift_field(..., epoch=scene.epoch)
```

## The truth moves onto a Plant

The loop drivers no longer read the true system from the model or the estimator. A `Plant`
owns the true path, the true entrance field, the detector and the drift law, and every loop
entry point takes it first. An estimator measures only through `Plant.intensity`.

- Build the truth once: `plant = Plant.build(path, input_field, dm_indices, detector=None,
  drift=None, drift_stage=None)`. A plant has `field(command)`, `intensity(command, *, key)`
  and `at(time_d)`. A plant with a detector needs a `key` whenever an estimator measures it.
  `drift` and `drift_stage` go together, and the drift stage must be a `PhaseScreen`.
- `close_dark_hole(plant, model, controller, estimator, n_steps=..., key=...)`. A dig refuses a
  plant that carries a drift law; run a drifting plant with `maintain_dark_hole`.
- `maintain_dark_hole(plant, model, controller, estimator, ...)`: the drift and `drift_stage`
  move from the call to `Plant.build`. `maintained_residual_field` takes the plant the same way
  and raises `ValueError` for a plant without a drift law.
- `estimate(model, command, plant, *, key)` on every estimator; `estimate_field_pairwise` and
  `probe_measurement` take the plant first.
- `OracleEstimator()` holds nothing. `PairwiseEstimator(probes, regularization=0.0)` and
  `KalmanEstimator.build(model, probes=..., ...)` no longer take `input_field`, `detector` or
  `probe_dm`. Probes are stacked-command vectors of length `model.n_total`; place a single
  mirror's probe with `model.embed_command(probe, stage)`. An empty probe tuple is refused.
- `DarkZoneModel.build(..., jacobian_field=field)` stores the field as `model.design_field`,
  which replaces the `model_field` of the probing estimators and the `field` of
  `MatrixFreeEFCController`. Build the model on the unaberrated design field.
- `maintain_dark_hole` keeps the probe model on the undrifted design path and drifts only the
  plant, so the maintained pairwise and Kalman histories change. The oracle histories and all
  digs are unchanged.
- The testbed refuses a scenario that still carries `probe_dm`. A `maintain` scenario builds
  its model on `model_field` when it sets one, as a `dig` scenario does.
- `run_pointing_loop` is unchanged.

```text
# before
close_dark_hole(model, controller, PairwiseEstimator(input_field=f, probe_dm=1, ...), ...)

# after
plant = Plant.build(path, f, 1)
close_dark_hole(plant, model, controller, PairwiseEstimator(probes), n_steps=...)
```

## Unknown stage and branch names raise KeyError

`run_multichannel` now resolves its trunk stage, local-drift stage and local-drift branch
names through `physicaloptix`, so an unknown name raises `KeyError`, where it used to raise
`ValueError`. The arm and stage lookups of `lowfs_calibrate` and `run_pointing_loop` already
raised `KeyError` and are unchanged. The example is a sketch with the other arguments elided, so it is not executed.

```python notest
# before
try:
    run_multichannel(system, ..., drift_stage="missing")
except ValueError:
    ...

# after
try:
    run_multichannel(system, ..., drift_stage="missing")
except KeyError:
    ...
```

## One deformable-mirror class

`ActuatorDM`, the actuator-lattice mirror whose surface is a sampled separable Gaussian, is the only
deformable-mirror class. `DeformableMirror` (a device that wrapped a `PhaseScreen` on a dense
influence stack), `HardwareDM` and the function `dm_influence_basis` are removed. The hardware
model moved onto `ActuatorDM` as optional fields; the defaults are the ideal device, and a
command through an ideal `ActuatorDM` is unchanged.

| Before | After |
| --- | --- |
| `DeformableMirror.build(grid, n_actuators=n, ...)` | `ActuatorDM.build(grid, n_across=n, pitch=1.0 / n, ...)` |
| `dm.screen` (the element placed in a `Stage`) | `dm` itself is the `PhaseScreen` |
| `dm.screen.basis` (dense `ModeBasis`) | `dm.basis.influence_basis(grid)` |
| `margin_actuators=` | none: the lattice is the full `n_across` by `n_across` square |
| `coupling=`, `plane=` | unchanged |
| `stroke_limit_nm=`, `dac_step_nm=`, `actuator_gains=`, `actuator_offsets_nm=` | unchanged, fields of `ActuatorDM` |
| `dm.n_active` | `dm.command.size` (`n_across * n_across`) |
| `dm.centers`, or the `centers` returned by `dm_influence_basis` | `dm.centers` or `lattice.centers` (all lattice actuators, row-major `(y, x)`) |
| `dm.clip(command)` | `dm.clip(command)` |
| `HardwareDM(basis, grid, ...)` | `ActuatorDM(lattice, grid, ...)` (first argument named `basis`) with the same hardware keywords |
| `dm_influence_basis(grid, n_actuators=n)` returning `(basis, centers)` | `ActuatorLattice.build(grid, n_across=n, pitch=1.0 / n).influence_basis(grid)` returning a `ModeBasis` |

Four behaviors differ from the dense mirror:

- The lattice keeps every actuator of the square. The dense mirror dropped actuators whose
  centers fell more than `margin_actuators` pitches outside the aperture, so command vectors
  are longer and the actuator indices (a dead or stuck actuator at a given index) refer to a
  different actuator.
- The surface is evaluated from two sampled Gaussian matrices and equals the
  `influence_basis` stack contracted with the command. It does not wrap: an actuator at or
  beyond the grid edge contributes only the part of its influence inside the grid, and nothing
  reaches the opposite edge, so the surface is not periodic. The testbed actuator scenarios
  (`dig_from_cold(actuator_dm=True)`, `hardware_dm`) command 144 actuators.
- `ActuatorLattice` fields `transfer`, `fx` and `fy` are replaced by `gx` and `gy`, the two
  sampled Gaussian matrices, so code that constructs the class directly must change.
- `ActuatorLattice.kind` is a read-only property, not a constructor field.

The example is a sketch with undefined names, so it is not executed.

```python notest
# before
dm = DeformableMirror.build(grid, n_actuators=12, wavelength_nm=500.0, dac_step_nm=0.5)
stage = Stage("dm", dm.screen)
probes = probe_set(dm.screen.basis, amplitude_nm=2.0, n_probes=3)

# after
dm = ActuatorDM.build(
    grid, n_across=12, pitch=1.0 / 12, wavelength_nm=500.0, dac_step_nm=0.5
)
stage = Stage("dm", dm)
probes = probe_set(dm.basis.influence_basis(grid), amplitude_nm=2.0, n_probes=3)
```

## Dependency floors

tiptilt 3.0 requires `optixstuff>=8.0.0`, `hwoutils>=4.0.0` and `physicaloptix>=5.0.0`. The
test extra also requires `coronagraphoto>=8.0.0`. The release note of the commit that
introduced the epoch argument names `hwoutils 3.1` as a floor. That version was never
released; the floor is 4.0.0.
