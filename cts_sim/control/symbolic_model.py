"""Compatibility exports for symbolic vehicle dynamics."""

# Retain the compiler-discovery patch point used by existing callers.
import shutil

from ..dynamics.symbolic import (
    IPOPT_QUIET, RADAU_NODES, SymbolicVehicleModel, _RadauTranscription,
    body_projected_error_8d, compile_or_wrap, disc_centers_symbolic,
)

__all__ = [
    "IPOPT_QUIET", "RADAU_NODES", "SymbolicVehicleModel", "_RadauTranscription",
    "body_projected_error_8d", "compile_or_wrap", "disc_centers_symbolic",
]
