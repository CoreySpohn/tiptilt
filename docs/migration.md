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

## Dependency floors

tiptilt 3.0 requires `optixstuff>=8.0.0`, `hwoutils>=4.0.0` and `physicaloptix>=5.0.0`. The
test extra also requires `coronagraphoto>=8.0.0`. The release note of the commit that
introduced the epoch argument names `hwoutils 3.1` as a floor. That version was never
released; the floor is 4.0.0.
