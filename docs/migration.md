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

## Dependency floors

tiptilt 3.0 requires `optixstuff>=8.0.0`, `hwoutils>=4.0.0` and `physicaloptix>=5.0.0`. The
test extra also requires `coronagraphoto>=8.0.0`. The release note of the commit that
introduced the epoch argument names `hwoutils 3.1` as a floor. That version was never
released; the floor is 4.0.0.
