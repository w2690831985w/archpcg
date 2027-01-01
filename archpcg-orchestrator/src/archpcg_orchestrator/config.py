from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

import yaml
from pydantic import BaseModel, Field

from archpcg_contract import LightingMode


class BuildingTaskSpec(BaseModel):
    """Unified specification for one building passing through the full ArchPCG DAG."""

    id: str
    footprint: List[List[float]]
    height: float = 20.0
    building_type: str = "public"
    climate_zone: str = "hot_summer_cold_winter"
    style_preset: str = "sunny_modern_cbd"
    podium_floors: int = 1
    preferred_entrance_side: str = "S"
    seed: int = 101

    # Optional multi-zone heights / skybridge & porch/corridor/arcade parameters
    height_zones: Optional[List[Dict[str, Any]]] = None
    corridor_depth_m: float = 0.0
    corridor_sides: Optional[List[str]] = None
    corridor_column_spacing_m: float = 3.6
    corridor_railing: bool = True
    corridor_open_ends: bool = True

    # Stage toggles & parameters
    enable_podium: bool = True
    podium_mode: Literal["auto", "retail_strip", "integrated_mall", "hybrid_podium"] = "auto"
    custom_shops: Optional[List[Dict[str, Any]]] = None
    podium_prompt: str = ""

    enable_interior: bool = True
    interior_typology: Literal["auto", "residential", "office", "hotel", "rd_public"] = "auto"
    glass_alpha_override: Optional[float] = 0.22
    interior_prompt: str = ""

    enable_facade: bool = True
    facade_preset: str = "commercial_mall"
    facade_density: Literal["low", "medium", "high"] = "low"
    custom_sign_texts: Optional[List[str]] = None
    custom_crown_text: Optional[str] = None
    facade_prompt: str = ""


class DistrictOrchestratorConfig(BaseModel):
    """Top-level configuration for running a single building or multi-building district."""

    tile_id: str = "archpcg_district"
    lighting_mode: LightingMode = "both"
    llm_mode: Literal["cpu_only", "remote_api", "auto"] = "cpu_only"
    add_ground: bool = True
    use_gltfpack: bool = False
    buildings: List[BuildingTaskSpec] = Field(default_factory=list)

    @classmethod
    def load(cls, path: Path | str) -> "DistrictOrchestratorConfig":
        p = Path(path)
        raw = p.read_text(encoding="utf-8")
        data = json.loads(raw) if p.suffix.lower() == ".json" else yaml.safe_load(raw)
        return cls.model_validate(data)


class BuildingRunReport(BaseModel):
    building_id: str
    passed: bool
    stages_completed: List[str] = Field(default_factory=list)
    metrics_by_stage: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    errors: List[str] = Field(default_factory=list)


class DistrictRunReport(BaseModel):
    tile_id: str
    passed: bool
    buildings: List[BuildingRunReport] = Field(default_factory=list)
    merged_outputs: Dict[str, Any] = Field(default_factory=dict)
