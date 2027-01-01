from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field


CompassDir = Literal["N", "S", "E", "W"]
AnchorZoneType = Literal[
    "solid_pier",
    "spandrel_beam",
    "corner_pier",
    "parapet_wall",
    "blank_wall",
    "storefront_lintel",
]
OpeningKind = Literal[
    "window",
    "door",
    "balcony_opening",
    "fire_rescue_window",
    "storefront_glass",
]
DaylightPriority = Literal["critical", "normal", "low"]
LoadClass = Literal["light", "medium", "heavy"]


class SpatialRefIR(BaseModel):
    """Shared coordinate anchor guaranteeing zero-drift alignment across all packages."""

    working_crs: str = "LOCAL_METERS"
    origin_offset_xy: Tuple[float, float] = (0.0, 0.0)
    axis_convention: Literal["Z-up"] = "Z-up"
    gltf_axis_convention: str = "Y-up (glTF_X = X - ox, glTF_Z = -(Y - oy), glTF_Y = Z)"
    local_bounds_xy: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


class NeighborEdgeClearanceIR(BaseModel):
    edge_id: str
    nearest_neighbor_id: Optional[str] = None
    nearest_distance_m: Optional[float] = None
    estimated_street_width_m: Optional[float] = None
    is_street_facing: bool = True


class NeighborContextIR(BaseModel):
    """Surrounding buildings & street clearance used to cap billboard cantilevers safely."""

    neighbor_ids: List[str] = Field(default_factory=list)
    edge_clearances: Dict[str, NeighborEdgeClearanceIR] = Field(default_factory=dict)


class BuildingProfileIR(BaseModel):
    building_type: Literal["residential", "public", "industrial"] = "public"
    sub_type: str = "auto"
    style_preset: str = "modern"
    zone_code: str = "DEFAULT"
    climate_zone: str = "hot_summer_cold_winter"
    total_height_m: float = 18.0
    is_high_rise: bool = False
    is_zoned_height: bool = False
    seed: int = 42
    user_prompt: str = ""
    fixed_attrs: Dict[str, Any] = Field(default_factory=dict)


class MaterialPaletteIR(BaseModel):
    wall_mat_id: str = "mat_stone_limestone"
    podium_mat_id: str = "mat_granite_base"
    accent_mat_id: str = "mat_metal_panel"
    base_color_hex: str = "#DCD6CA"
    secondary_color_hex: str = "#B5AEA2"
    podium_color_hex: str = "#7A7670"
    accent_color_hex: str = "#383E48"
    glass_tint_hex: str = "#6B92B0"
    glass_alpha: float = 1.0
    wall_pattern: str = "stone_blocks"


class AnchorableZoneIR(BaseModel):
    """Solid structural/masonry facade zone where heavy mounts & brackets may be anchored."""

    zone_id: str = ""
    zone_type: AnchorZoneType
    s0: float
    s1: float
    z0: float
    z1: float
    max_load_class: LoadClass = "heavy"

    def contains_point(self, s: float, z: float, tol: float = 0.02) -> bool:
        return (self.s0 - tol <= s <= self.s1 + tol) and (self.z0 - tol <= z <= self.z1 + tol)


class FacadeOpeningIR(BaseModel):
    """Non-structural glazed/open aperture where brackets MUST NOT be anchored."""

    opening_id: str = ""
    kind: OpeningKind
    floor_idx: int
    s0: float
    s1: float
    z0: float
    z1: float
    daylight_priority: DaylightPriority = "normal"

    def contains_point(self, s: float, z: float, pad: float = 0.0) -> bool:
        return (self.s0 - pad < s < self.s1 + pad) and (self.z0 - pad < z < self.z1 + pad)

    def overlaps_rect(self, s0: float, s1: float, z0: float, z1: float, pad: float = 0.0) -> bool:
        return not (
            s1 <= self.s0 - pad
            or s0 >= self.s1 + pad
            or z1 <= self.z0 - pad
            or z0 >= self.z1 + pad
        )


class FacadeEdgeIR(BaseModel):
    """Unfolded 2D facade strip (s along edge, z vertical) with anchor/opening separation."""

    edge_id: str
    tier_idx: int
    edge_idx: int
    p0: Tuple[float, float]
    p1: Tuple[float, float]
    wall_p0: Tuple[float, float]
    wall_p1: Tuple[float, float]
    edir: Tuple[float, float]
    out_n: Tuple[float, float]
    yaw_rad: float
    compass: CompassDir
    elen: float
    z0: float
    z1: float
    floor_zs: List[float] = Field(default_factory=list)
    is_main: bool = False
    is_street_facing: bool = True
    is_fire_rescue_side: bool = False
    has_balcony: bool = False
    is_corridor: bool = False
    corridor_depth_m: float = 0.0
    is_podium: bool = False
    is_delegated_facade: bool = False
    solid_piers: List[float] = Field(default_factory=list)
    bay_seams: List[float] = Field(default_factory=list)
    openings: List[FacadeOpeningIR] = Field(default_factory=list)
    anchorable_zones: List[AnchorableZoneIR] = Field(default_factory=list)
    neighbor_clearance_m: Optional[float] = None


class TierIR(BaseModel):
    tier_idx: int
    orig_idx: int = 0
    zone_id: Optional[str] = None
    is_podium: bool = False
    is_refuge: bool = False
    is_skybridge: bool = False
    z0: float
    z1: float
    inset_m: float = 0.0
    n_floors: int = 1
    actual_fh: float = 3.6
    floor_zs: List[float] = Field(default_factory=list)
    poly_xy: List[List[float]] = Field(default_factory=list)
    core_poly_xy: List[List[float]] = Field(default_factory=list)
    corridor_edge_ids: List[str] = Field(default_factory=list)
    edge_ids: List[str] = Field(default_factory=list)


class RoofZoneIR(BaseModel):
    roof_idx: int = 0
    z: float
    is_top: bool = True
    roof_type: str = "flat_modern"
    area_m2: float = 0.0
    poly_xy: List[List[float]] = Field(default_factory=list)
    exposed_edges: List[Tuple[Tuple[float, float], Tuple[float, float]]] = Field(default_factory=list)


class EntranceIR(BaseModel):
    entrance_id: str
    kind: Literal["main_entrance", "side_commercial_door", "office_secondary_lobby", "garage_loading_gate"]
    edge_id: str
    edge_idx: int
    compass: CompassDir
    s0: float
    s1: float
    z0: float = 0.0
    z1: float = 3.6
    width_m: float
    height_m: float
    center_xy: Tuple[float, float]
    out_n: Tuple[float, float]
    yaw_rad: float


class ReservedRangeIR(BaseModel):
    """Reserved horizontal interval on a delegated podium edge (e.g. tower lobby, garage, firewall)."""

    kind: str
    s0: float
    s1: float
    z0: float = 0.0
    z1: float = 4.5
    notes: str = ""


class PodiumEdgeSlotIR(BaseModel):
    """Rigid geometric aperture for seam-free podium facade replacement.

    Horizontal shop count & widths may be freely redesigned inside [s_start, s_end]
    excluding reserved_s_ranges, while vertical floor_zs and corner/slab overlaps
    are strictly locked to guarantee zero gaps and zero Z-fighting.
    """

    edge_id: str
    tier_idx: int
    edge_idx: int
    p0: Tuple[float, float]
    p1: Tuple[float, float]
    edir: Tuple[float, float]
    out_n: Tuple[float, float]
    yaw_rad: float
    compass: CompassDir
    elen: float
    is_main: bool = False
    s_start: float
    s_end: float
    corner_overlap_m: float = 0.04
    z_ground: float = 0.0
    floor_zs: List[float] = Field(default_factory=list)
    slab_thickness_m: float = 0.24
    top_belt_bottom_z: float = 4.5
    slab_overlap_m: float = 0.03
    reserved_s_ranges: List[ReservedRangeIR] = Field(default_factory=list)
    wall_plane_offset_m: float = 0.0
    structural_column_s: List[float] = Field(default_factory=list)


class PodiumApertureSpec(BaseModel):
    """Complete rigid envelope exported by archproto for archpcg-podium."""

    podium_tier_indices: List[int] = Field(default_factory=list)
    podium_z0: float = 0.0
    podium_z1: float = 4.5
    floor_zs: List[float] = Field(default_factory=list)
    slab_thickness_m: float = 0.24
    podium_poly_xy: List[List[float]] = Field(default_factory=list)
    podium_area_m2: float = 0.0
    edge_slots: List[PodiumEdgeSlotIR] = Field(default_factory=list)
    is_delegated_facade: bool = False
    is_delegated_interior: bool = False


class ColumnGridHintIR(BaseModel):
    origin_xy: Tuple[float, float]
    u_dir: Tuple[float, float]
    v_dir: Tuple[float, float]
    yaw_rad: float
    spacing_u_m: float = 7.8
    spacing_v_m: float = 7.8
    u_lines: List[float] = Field(default_factory=list)
    v_lines: List[float] = Field(default_factory=list)


class OccupancyVolumeIR(BaseModel):
    volume_id: str = ""
    owner_lib: str = "archproto"
    tag: str = ""
    kind: Literal["solid", "clearance", "no_opening", "fire_rescue"] = "solid"
    priority: int = 0  # 0=P0 safety, 1=P1 structural shaft, 2=P2 storefront/critical, 3=P3 decor
    poly_xy: List[List[float]]
    z0: float
    z1: float
    meta: Dict[str, Any] = Field(default_factory=dict)


class BuildingContextIR(BaseModel):
    """Standard building layout condition package exported by archproto (ArchIR v1.0)."""

    spec_version: Literal["1.0"] = "1.0"
    building_id: str
    tile_id: str = "tile_0"
    spatial_ref: SpatialRefIR = Field(default_factory=SpatialRefIR)
    footprint_xy: List[List[float]]
    neighbor_context: NeighborContextIR = Field(default_factory=NeighborContextIR)
    profile: BuildingProfileIR = Field(default_factory=BuildingProfileIR)
    palette: MaterialPaletteIR = Field(default_factory=MaterialPaletteIR)
    corner_w: float = 0.6
    tiers: List[TierIR] = Field(default_factory=list)
    roofs: List[RoofZoneIR] = Field(default_factory=list)
    facade_edges: List[FacadeEdgeIR] = Field(default_factory=list)
    entrances: List[EntranceIR] = Field(default_factory=list)
    podium_aperture: Optional[PodiumApertureSpec] = None
    column_grid_hint: Optional[ColumnGridHintIR] = None
    refuge_floors_z: List[float] = Field(default_factory=list)
    delegated_slots: Dict[str, str] = Field(default_factory=dict)
    initial_occupancy: List[OccupancyVolumeIR] = Field(default_factory=list)

    def get_edge(self, edge_id: str) -> Optional[FacadeEdgeIR]:
        for e in self.facade_edges:
            if e.edge_id == edge_id:
                return e
        return None
