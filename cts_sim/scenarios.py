"""Scenario inputs shared by bindings and experiment runners."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from .config import PlantConfig
    from .environment.frames import SurfaceFrame
    from .environment.geometry import Scene, SceneSDF
    from .planning.planner import CorridorPath, VehicleFootprints


@dataclass(frozen=True)
class ScenarioBundle:
    scene_id: str
    scene: Scene
    sdf: SceneSDF | None
    footprints: VehicleFootprints
    plant_config: PlantConfig
    frame: SurfaceFrame
    corridors: tuple[CorridorPath, ...]
    x_gate: float
    wave_headings_deg: tuple[float, ...]
    goal_pose: tuple[float, ...] | np.ndarray | None
    sdf_resolution: float
    allow_risk_corridor: bool = False
