from __future__ import annotations

import re
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


FacadePreset = Literal[
    "auto",
    "hk_neon_street",
    "commercial_mall",
    "historic_street",
    "corporate_landmark",
    "festive_luxury",
]
DensityLevel = Literal["low", "medium", "high", "extreme"]
SignOrientation = Literal["cantilever_vertical", "cantilever_horizontal", "wall_horizontal", "fascia_band", "crown_logo"]
PlacementMode = Literal[
    "auto",
    "wall_flat",
    "cantilever_perp",
    "angled_45",
    "corner_wrap_l",
    "roof_standing",
    "canopy_top",
    "arcade_hanging",
]
ZoneBand = Literal["auto", "ground_fascia", "low_podium", "mid_body", "upper_body", "roof_crown"]
HorizontalAlign = Literal["auto", "left", "center", "right", "corner_left", "corner_right"]
SignStyle = Literal[
    "modern_sleek_dark",
    "modern_gradient_pill",
    "modern_glass_gold",
    "hk_neon_red_white",
    "hk_neon_cyan_pink",
    "hk_neon_gold_red",
    "hk_neon_green_yellow",
    "mall_promo_cyber",
    "mall_luxury_gold",
    "historic_wood_gold",
    "corporate_minimal",
]


def _fix_hex(v: Any, default: str = "#FFD166") -> str:
    s = str(v or "").strip()
    if not s.startswith("#"):
        s = "#" + s
    return s if re.match(r"^#[0-9A-Fa-f]{6}$", s) else default


class SignCopySpec(BaseModel):
    """Semantic content, visual style, and flexible placement control for one procedural signboard."""

    title: str = Field(min_length=1, max_length=24)
    subtitle: str = Field(default="", max_length=32)
    category: str = Field(default="retail")
    orientation: SignOrientation = "wall_horizontal"
    placement_mode: PlacementMode = "auto"
    zone_band: ZoneBand = "auto"
    horizontal_align: HorizontalAlign = "auto"
    along_ratio: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    angle_deg: float = Field(default=45.0, ge=-75.0, le=75.0)  # Used by angled_45 placement
    scale: float = Field(default=1.0, ge=0.5, le=2.2)
    style: SignStyle = "modern_sleek_dark"
    bg_hex: str = "#111827"
    fg_hex: str = "#F8FAFC"
    accent_hex: str = "#38BDF8"
    neon_border: bool = True
    importance: int = Field(default=2, ge=1, le=3)  # 3=hero large, 2=medium, 1=small
    target_edge_dir: Literal["main", "side", "N", "S", "E", "W", "corner", "any"] = "main"

    @field_validator("bg_hex", "fg_hex", "accent_hex", mode="before")
    @classmethod
    def _v_hex(cls, v: Any) -> str:
        return _fix_hex(v)


class MediaScreenSpec(BaseModel):
    """Large commercial 3D/flat LED display screen."""

    headline: str = "GRAND PLAZA"
    subline: str = "FASHION · DINING · ART"
    prefer_corner_l: bool = True
    theme: Literal["cyber_blue", "luxury_gold", "vivid_coral", "emerald_tech"] = "cyber_blue"
    target_edge_dir: Literal["main", "N", "S", "E", "W"] = "main"
    height_ratio: float = Field(default=0.42, ge=0.18, le=0.78)
    width_ratio: float = Field(default=0.38, ge=0.18, le=0.65)


class LedStripSpec(BaseModel):
    """Architectural LED contour & floor-belt lighting strips."""

    enabled: bool = True
    color_hex: str = "#38BDF8"
    secondary_color_hex: str = "#F472B6"
    corner_verticals: bool = True
    spandrel_belts: bool = True
    parapet_crown: bool = True
    belt_every_n_floors: int = Field(default=2, ge=1, le=5)

    @field_validator("color_hex", "secondary_color_hex", mode="before")
    @classmethod
    def _v_hex(cls, v: Any) -> str:
        return _fix_hex(v, "#38BDF8")


class DoubleSkinSpec(BaseModel):
    """Parametric perforated louver / wave-fin secondary facade skin."""

    enabled: bool = False
    kind: Literal["vertical_wave_fins", "perforated_frame_panels", "horizontal_louver_band"] = "vertical_wave_fins"
    color_hex: str = "#C8B08A"
    fin_spacing_m: float = Field(default=0.75, ge=0.40, le=1.60)
    standoff_m: float = Field(default=0.48, ge=0.35, le=0.85)
    target_edge_dir: Literal["main", "side", "all"] = "main"

    @field_validator("color_hex", mode="before")
    @classmethod
    def _v_hex(cls, v: Any) -> str:
        return _fix_hex(v, "#C8B08A")


class FacadeDecorPlan(BaseModel):
    """Structured facade decoration plan produced by LLM or HeuristicFacadeBackend."""

    preset: Literal["hk_neon_street", "commercial_mall", "historic_street", "corporate_landmark", "festive_luxury"] = "hk_neon_street"
    density: DensityLevel = "high"
    concept: str = ""
    sign_copies: List[SignCopySpec] = Field(default_factory=list, max_length=28)
    media_screens: List[MediaScreenSpec] = Field(default_factory=list, max_length=3)
    led_strips: LedStripSpec = Field(default_factory=LedStripSpec)
    double_skin: DoubleSkinSpec = Field(default_factory=DoubleSkinSpec)
    add_storefront_canopies: bool = True
    add_hanging_lanterns: bool = False
    add_ac_pipe_stacks: bool = False
    # Extended ornament types (festive / luxury / streetscape)
    add_medallion_sculpture: bool = False
    medallion_primary_hex: str = "#FFD479"
    medallion_core_hex: str = "#1D4ED8"
    add_window_planters: bool = False
    window_planter_festive_baubles: bool = True
    add_icicle_lights: bool = False
    icicle_light_hex: str = "#FFE08A"
    add_vertical_banners: bool = False
    ornament_scale: float = Field(default=1.25, ge=0.6, le=2.2)
    crown_logo_text: Optional[str] = None
    crown_logo_hex: str = "#FFE082"

    @field_validator("crown_logo_hex", "medallion_primary_hex", "medallion_core_hex", "icicle_light_hex", mode="before")
    @classmethod
    def _v_chex(cls, v: Any) -> str:
        return _fix_hex(v, "#FFE082")
