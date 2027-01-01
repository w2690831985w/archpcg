from __future__ import annotations

import re
from typing import Any, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, field_validator


InteriorTypology = Literal["auto", "residential", "office", "hotel", "rd_public"]

RoomKind = Literal[
    "living_room",
    "bedroom",
    "kitchen",
    "bathroom",
    "open_office",
    "conference_room",
    "private_office",
    "reception",
    "pantry",
    "restroom",
    "hotel_room",
    "lab_zone",
    "corridor",
    "elevator_lobby",
    "stairwell_core",
]


def _fix_hex(v: Any, default: str = "#F4F1EA") -> str:
    s = str(v or "").strip()
    if not s.startswith("#"):
        s = "#" + s
    return s if re.match(r"^#[0-9A-Fa-f]{6}$", s) else default


class InteriorProgramPlan(BaseModel):
    """Structured per-building interior program plan produced by LLM or HeuristicInteriorBackend."""

    typology: Literal["residential", "office", "hotel", "rd_public"] = "office"
    concept: str = ""
    corridor_width_m: float = Field(default=2.0, ge=1.4, le=3.4)
    target_unit_width_m: float = Field(default=6.4, ge=3.4, le=12.0)
    open_office_ratio: float = Field(default=0.58, ge=0.2, le=0.85)
    furniture_density: Literal["minimal", "standard", "rich"] = "standard"
    night_lit_ratio: float = Field(default=0.55, ge=0.0, le=1.0)
    wall_hex: str = "#F3F0EA"
    floor_wood_hex: str = "#B98B5E"
    floor_tile_hex: str = "#DCD9D2"
    accent_hex: str = "#3B82F6"
    warm_light_hex: str = "#FFE4B5"
    office_light_hex: str = "#E6F2FF"

    @field_validator("wall_hex", "floor_wood_hex", "floor_tile_hex", "accent_hex", "warm_light_hex", "office_light_hex", mode="before")
    @classmethod
    def _v_hex(cls, v: Any) -> str:
        return _fix_hex(v)


class RoomIR(BaseModel):
    """One solved interior room in building OBB-local (u, v) coordinates."""

    room_id: str
    floor_idx: int
    kind: RoomKind
    unit_id: str = ""
    u0: float
    u1: float
    v0: float
    v1: float
    z0: float
    z1: float
    poly_xy: List[List[float]] = Field(default_factory=list)
    corridor_side: Literal["N", "S", "E", "W", "none"] = "S"
    exterior_side: Literal["N", "S", "E", "W", "none"] = "N"
    build_left_wall: bool = True
    build_right_wall: bool = True
    build_corridor_wall: bool = True
    glass_corridor_wall: bool = False
    lit_at_night: bool = True
    daylight_priority: Literal["must_preserve", "normal", "can_cover"] = "normal"


class SolvedFloorPlanIR(BaseModel):
    """Complete solved floorplan for one building story inheriting frozen VerticalShaftRegistry."""

    floor_idx: int
    z0: float
    z1: float
    bucket_key: str
    typology: str
    origin_xy: Tuple[float, float]
    u_dir: Tuple[float, float]
    v_dir: Tuple[float, float]
    yaw_rad: float
    L_u: float
    W_v: float
    corridor_uv: Tuple[float, float, float, float]
    rooms: List[RoomIR] = Field(default_factory=list)
    inherited_shaft_ids: List[str] = Field(default_factory=list)
    pier_snapped_partitions: int = 0
    window_split_conflicts: int = 0
