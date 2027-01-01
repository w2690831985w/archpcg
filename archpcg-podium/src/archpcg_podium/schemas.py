from __future__ import annotations

import re
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


PodiumMode = Literal["auto", "retail_strip", "integrated_mall", "hybrid_podium"]
ShopCategory = Literal[
    "cafe",
    "restaurant",
    "convenience",
    "boutique",
    "fashion",
    "tech_store",
    "cosmetics",
    "bookstore",
    "home_living",
    "pharmacy",
    "bakery",
    "lobby",
]


def _fix_hex(v: Any, default: str = "#C85A32") -> str:
    s = str(v or "").strip()
    if not s.startswith("#"):
        s = "#" + s
    return s if re.match(r"^#[0-9A-Fa-f]{6}$", s) else default


class ShopUnitSpec(BaseModel):
    """Desired commercial tenant unit for street-front retail partitioning."""

    brand_name: str = Field(min_length=1, max_length=24)
    brand_subtitle: str = Field(default="", max_length=28)
    shop_type: ShopCategory = "cafe"
    width_weight: float = Field(default=1.0, ge=0.5, le=2.8)
    primary_color_hex: str = "#1E293B"
    accent_color_hex: str = "#F59E0B"
    outdoor_seating: bool = False
    openness: Literal["auto", "single_front", "corner_two_sides", "open_360"] = "auto"
    secondary_prop_type: str = ""
    recess_door_m: float = Field(default=0.45, ge=0.0, le=1.2)
    double_height: bool = False

    @field_validator("primary_color_hex", "accent_color_hex", mode="before")
    @classmethod
    def _v_hex(cls, v: Any) -> str:
        return _fix_hex(v)


class MallAtriumSpec(BaseModel):
    """Configuration for an integrated multi-floor shopping mall atrium."""

    enabled: bool = True
    atrium_width_ratio: float = Field(default=0.38, ge=0.22, le=0.55)
    atrium_depth_ratio: float = Field(default=0.36, ge=0.22, le=0.55)
    concourse_width_m: float = Field(default=3.6, ge=2.6, le=6.0)
    add_escalators: bool = True
    escalator_layout: Literal["scissor", "parallel"] = "scissor"
    add_skylight: bool = True
    center_feature: Literal["sculpture_plaza", "pop_up_kiosk", "garden_court"] = "sculpture_plaza"
    mall_theme_hex: str = "#E2D5C1"
    accent_hex: str = "#C8A97E"

    @field_validator("mall_theme_hex", "accent_hex", mode="before")
    @classmethod
    def _v_mhex(cls, v: Any) -> str:
        return _fix_hex(v, "#C8A97E")


class PodiumProgramPlan(BaseModel):
    """Structured podium commercial program plan produced by LLM or HeuristicPodiumBackend."""

    mode: Literal["retail_strip", "integrated_mall", "hybrid_podium"] = "retail_strip"
    concept: str = ""
    target_shops_per_main_edge: int = Field(default=4, ge=1, le=10)
    shop_depth_m: float = Field(default=6.5, ge=3.5, le=14.0)
    shops: List[ShopUnitSpec] = Field(default_factory=list, max_length=24)
    mall_atrium: MallAtriumSpec = Field(default_factory=MallAtriumSpec)
    interior_warm_hex: str = "#FFE4B5"
    floor_tile_hex: str = "#E5E2DC"

    @field_validator("interior_warm_hex", "floor_tile_hex", mode="before")
    @classmethod
    def _v_phex(cls, v: Any) -> str:
        return _fix_hex(v, "#FFE4B5")
