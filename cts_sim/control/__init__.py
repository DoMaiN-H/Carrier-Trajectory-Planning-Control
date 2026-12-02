"""Generic moving-surface tracking controllers and their shared dynamics."""

from .baselines import CKinConfig, KinematicBaselineController
from .nmpc import (
    ControllerMode, CruisingTerminalCertificate, DeckPreviewProvider, ImplicitRadauNMPC,
    NMPCConfig, TrackingResult, compute_backward_riccati_weights, run_closed_loop_tracking,
)
from .symbolic_model import (
    SymbolicVehicleModel, body_projected_error_8d, compile_or_wrap, disc_centers_symbolic,
)

__all__ = [
    "CKinConfig", "ControllerMode", "CruisingTerminalCertificate", "DeckPreviewProvider",
    "ImplicitRadauNMPC", "KinematicBaselineController", "NMPCConfig", "SymbolicVehicleModel",
    "TrackingResult", "body_projected_error_8d", "compile_or_wrap", "compute_backward_riccati_weights",
    "disc_centers_symbolic", "run_closed_loop_tracking",
]
