# tiptilt

Differentiable wavefront-error generation and wavefront control for the
HWO direct imaging simulation suite.

> Named for tip and tilt, the humblest wavefront correction.

`tiptilt` owns the two halves of the wavefront program that the
propagation engine (`physicaloptix`) deliberately leaves out:

1. **Aberration generation.** A physically meaningful mode basis
   (segment piston/tip/tilt, deformable-mirror influence functions,
   Zernikes) plus per-mode temporal statistics produce a drifting
   wavefront-error realization, delivered as a time-varying speckle
   residual implementing the `optixstuff.AbstractSpeckleField` contract
   on top of the `(E_nom, G)` linearization the engine provides.
2. **Wavefront control.** Wavefront-sensor estimators, a reconstructor
   over the same `(E_nom, G)` product (electric-field conjugation in
   space, a modal loop on the ground), and a differentiable control
   loop that commands the deformable mirror.

The library keeps its devices and control loop private and exposes only
the resulting residual through the speckle seam, so the image and yield
layers pick it up without any change. Space wavefront control is the
priority; atmospheric turbulence shares the loop, the mode basis, and
the residual interface.

A speckle field sits on one named configuration of an `optixstuff.Observatory`
and carries its own static `epoch`. Its `epoch_d` counts days from that epoch,
and the renderer reads the field at the event stated on it with
`Exposure.on_epoch`, so the field clock is independent of any scene. The
replay is signed: the residual adds to the calibrated stellar floor and can
lower it where it interferes against the nominal field. A released replay
keeps its meaning when its field is built with `epoch` set to the scene epoch
that `epoch_d` was measured from.

```{toctree}
:maxdepth: 1

Moving from 2.x <migration>
API reference <autoapi/index>
```
