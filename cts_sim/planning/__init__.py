"""Adhesion-aware motion planning on generic moving platforms."""

from importlib import import_module

from .planner import (
    CheckpointLog, CorridorPath, HomotopySTDPPlanner, PlanCost, PlanResult, PlanTrajectory,
    PlannerConfig, ThreeCheckpointReplanner, TimeExpandedHybridAStar, VehicleFootprints, build_smooth_corridor_path,
)
from .risk_field import AdhesionRisk, AdhesionRiskEvaluator, RiskMode, SpatialRiskCache
from .corridor_synth import synthesize_corridor_paths, synthesize_risk_guided_corridor

_STAGE2_EXPORTS = (
    "CorridorSafeBoxes", "ReferenceSnapshot", "Stage2Config", "Stage2CorridorNLP", "compute_corridor_safe_boxes",
)


def __getattr__(name):
    # CasADi is needed only at the dynamic refinement entry points.
    if name not in _STAGE2_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(".stage2_nlp", __name__)
    for export in _STAGE2_EXPORTS:
        globals()[export] = getattr(module, export)
    return globals()[name]

__all__ = [
    "AdhesionRisk", "AdhesionRiskEvaluator", "CheckpointLog", "CorridorPath", "HomotopySTDPPlanner",
    "PlanCost", "PlanResult", "PlanTrajectory", "PlannerConfig", "RiskMode", "SpatialRiskCache",
    "ThreeCheckpointReplanner", "TimeExpandedHybridAStar", "VehicleFootprints", "build_smooth_corridor_path",
    "synthesize_corridor_paths", "synthesize_risk_guided_corridor",
    *_STAGE2_EXPORTS,
]
