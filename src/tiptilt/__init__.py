"""tiptilt -- differentiable wavefront-error generation and control.

A downstream consumer of physicaloptix (the differentiable propagation engine)
and optixstuff (the hardware and speckle-field contracts), parallel to
coronagraphoto (image simulation). It owns the two halves of the wavefront
program that the propagation engine deliberately does not:

- **Aberration generation.** A physically meaningful mode basis (segment
  piston/tip/tilt, deformable-mirror influence functions, Zernikes) plus
  per-mode temporal statistics produce a drifting wavefront-error realization,
  delivered as a time-varying speckle residual that implements the
  ``optixstuff.LinearSpeckleField`` contract on top of the ``(E_nom, G)``
  linearization the engine provides.
- **Wavefront control.** Wavefront-sensor estimators, a reconstructor over the
  same ``(E_nom, G)`` product (electric-field conjugation in space, a modal
  loop on the ground), and the differentiable control loop that commands the
  deformable mirror.

The library keeps its devices and control loop private and exposes only the
resulting residual through the speckle seam, so the image and yield layers pick
it up without any change. Space wavefront control is the priority; atmospheric
turbulence shares the loop, the mode basis, and the residual interface.

Named for tip and tilt, the humblest wavefront correction.
"""

from tiptilt._version import __version__
from tiptilt.control import (
    AbstractController,
    DarkZoneModel,
    EFCController,
    MatrixFreeEFCController,
    PredictiveController,
    StrokeMinController,
    close_dark_hole,
)
from tiptilt.dm import (
    ActuatorDM,
    ActuatorLattice,
)
from tiptilt.hwo_sim import HwoSimSpeckleField, load_hwo_sim, segment_zernike_series
from tiptilt.lowfs import lowfs_calibrate
from tiptilt.maintenance import (
    maintain_dark_hole,
    maintained_residual_field,
    make_detector,
)
from tiptilt.multichannel import (
    FeedForwardController,
    MultiChannelModel,
    shared_dm_command,
)
from tiptilt.plant import Plant
from tiptilt.sensing import (
    AbstractEstimator,
    KalmanEstimator,
    KalmanFieldEstimator,
    OracleEstimator,
    PairwiseEstimator,
    estimate_field_pairwise,
    pairwise_estimate,
    probe_set,
    zwfs_reconstruct,
)
from tiptilt.speckle import (
    TabulatedSpeckleField,
    compose_trajectories,
    correlated_drift_field,
    creep_trajectory,
    ou_covariance,
    ou_lag_covariance,
    ou_trajectory,
    random_walk_trajectory,
)
from tiptilt.turbulence import frozen_flow_sequence, von_karman_screen

__all__ = [
    "AbstractController",
    "AbstractEstimator",
    "ActuatorDM",
    "ActuatorLattice",
    "DarkZoneModel",
    "EFCController",
    "FeedForwardController",
    "HwoSimSpeckleField",
    "KalmanEstimator",
    "KalmanFieldEstimator",
    "MatrixFreeEFCController",
    "MultiChannelModel",
    "OracleEstimator",
    "PairwiseEstimator",
    "Plant",
    "PredictiveController",
    "StrokeMinController",
    "TabulatedSpeckleField",
    "__version__",
    "close_dark_hole",
    "compose_trajectories",
    "correlated_drift_field",
    "creep_trajectory",
    "estimate_field_pairwise",
    "frozen_flow_sequence",
    "load_hwo_sim",
    "lowfs_calibrate",
    "maintain_dark_hole",
    "maintained_residual_field",
    "make_detector",
    "ou_covariance",
    "ou_lag_covariance",
    "ou_trajectory",
    "pairwise_estimate",
    "probe_set",
    "random_walk_trajectory",
    "segment_zernike_series",
    "shared_dm_command",
    "von_karman_screen",
    "zwfs_reconstruct",
]
