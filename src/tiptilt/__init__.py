"""tiptilt -- differentiable wavefront-error generation and control.

A downstream consumer of physicaloptix (the differentiable propagation engine)
and optixstuff (the hardware contracts), parallel to
coronagraphoto (image simulation). It owns the two halves of the wavefront
program that the propagation engine deliberately does not:

- **Aberration generation.** A physically meaningful mode basis (segment
  piston/tip/tilt, deformable-mirror influence functions, Zernikes) plus
  per-mode temporal statistics produce a drifting wavefront, as a table of the
  modes against time for a ``WavefrontHistory`` of optixstuff.
- **Wavefront control.** Focal-plane and low-order sensing, control laws over
  a dark-zone linearization, deformable-mirror models, and a loop that holds a
  dark hole on frames of the camera (``tiptilt.dark_hole``).

A history is a part of the telescope of a camera, so images, frames and laws
follow it through any optic that knows its modes. Space wavefront control is the
priority; atmospheric turbulence shares the mode basis.

Named for tip and tilt, the humblest wavefront correction.
"""

from tiptilt._version import __version__
from tiptilt.command import CommandPath
from tiptilt.control import (
    AbstractController,
    DarkZoneModel,
    EFCController,
    MatrixFreeEFCController,
    PredictiveController,
    StrokeMinController,
)
from tiptilt.dm import (
    ActuatorDM,
    ActuatorLattice,
)
from tiptilt.hwo_sim import (
    hwo_sim_star,
    load_hwo_sim,
    segment_zernike_series,
)
from tiptilt.lowfs import lowfs_calibrate
from tiptilt.multichannel import (
    FeedForwardController,
    MultiChannelModel,
    shared_dm_command,
)
from tiptilt.sensing import (
    KalmanFieldEstimator,
    pairwise_estimate,
    probe_set,
    zwfs_reconstruct,
)
from tiptilt.speckle import (
    compose_trajectories,
    creep_trajectory,
    ou_covariance,
    ou_lag_covariance,
    ou_trajectory,
    random_walk_trajectory,
)
from tiptilt.turbulence import frozen_flow_sequence, von_karman_screen

__all__ = [
    "AbstractController",
    "ActuatorDM",
    "ActuatorLattice",
    "CommandPath",
    "DarkZoneModel",
    "EFCController",
    "FeedForwardController",
    "KalmanFieldEstimator",
    "MatrixFreeEFCController",
    "MultiChannelModel",
    "PredictiveController",
    "StrokeMinController",
    "__version__",
    "compose_trajectories",
    "creep_trajectory",
    "frozen_flow_sequence",
    "hwo_sim_star",
    "load_hwo_sim",
    "lowfs_calibrate",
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
