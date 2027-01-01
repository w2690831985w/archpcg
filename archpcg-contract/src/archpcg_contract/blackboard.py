from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from archpcg_contract.ir import (
    AnchorableZoneIR,
    BuildingContextIR,
    DaylightPriority,
    FacadeOpeningIR,
    OccupancyVolumeIR,
)
from archpcg_contract.occupancy import SerializableOccupancy3D
from archpcg_contract.shafts import VerticalShaftRegistry


class StorefrontSlotIR(BaseModel):
    """Published by archpcg-podium for archpcg-facade (1-to-1 aligned shop signage)."""

    slot_id: str
    shop_id: str
    edge_id: str
    floor_idx: int = 0
    shop_type: str = "retail"  # cafe | restaurant | convenience | boutique | lobby | mall_entry
    brand_name: str = ""
    brand_subtitle: str = ""
    primary_color_hex: str = "#D94E34"
    accent_color_hex: str = "#F5E6C8"
    # Horizontal span of the whole shopfront
    shop_s0: float
    shop_s1: float
    # Dedicated lintel sign band above storefront glass
    sign_s0: float
    sign_s1: float
    sign_z0: float
    sign_z1: float
    has_canopy: bool = False
    canopy_depth_m: float = 0.0
    canopy_z: float = 3.2


class WindowPriorityIR(BaseModel):
    """Published by archpcg-interior so archpcg-facade avoids occluding critical rooms."""

    edge_id: str
    opening_id: str = ""
    floor_idx: int
    s0: float
    s1: float
    room_type: str = "living"
    priority: DaylightPriority = "normal"


class LightingZoneIR(BaseModel):
    """Published by extensions to coordinate Day/Night emissive lighting zones."""

    zone_id: str
    owner_lib: str
    kind: Literal["sign_emissive", "led_strip", "interior_window_glow", "storefront_glow", "mall_atrium"]
    color_hex: str = "#FFE6B3"
    night_strength: float = 2.0
    day_strength: float = 0.1
    meta: Dict[str, Any] = Field(default_factory=dict)


class FacadeCutoutPatchIR(BaseModel):
    """Instructs archproto re-assembler to open or delegate a facade range on an existing shell."""

    tier_idx: int
    edge_id: str
    s0: float
    s1: float
    z0: float
    z1: float
    action: Literal["cutout", "replace_blank"] = "cutout"
    owner_lib: str = "archpcg-podium"


class SlabVoidPatchIR(BaseModel):
    """Instructs archproto to punch a 2D void in specific floor slabs (e.g. mall atrium, vertical shafts)."""

    void_id: str
    owner_lib: str
    floor_indices: List[int] = Field(default_factory=list)
    z_min: Optional[float] = None
    z_max: Optional[float] = None
    poly_xy: List[List[float]]


class ShellPatchIR(BaseModel):
    """Collection of shell modifications requested by extension libraries for seamless mount-back."""

    facade_cutouts: List[FacadeCutoutPatchIR] = Field(default_factory=list)
    slab_voids: List[SlabVoidPatchIR] = Field(default_factory=list)
    glass_alpha_override: Optional[float] = None
    penthouse_anchor_xy: Optional[Tuple[float, float]] = None

    def is_empty(self) -> bool:
        return (
            not self.facade_cutouts
            and not self.slab_voids
            and self.glass_alpha_override is None
            and self.penthouse_anchor_xy is None
        )


class ExtensionAuditIR(BaseModel):
    """Unified audit & compliance summary emitted by every extension library."""

    lib_name: str
    building_id: str
    passed: bool = True
    score: float = 100.0
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    metrics: Dict[str, Any] = Field(default_factory=dict)


class SharedBlackboard(BaseModel):
    """Cross-library collaboration state passed along the DAG (Base -> Podium -> Interior -> Facade)."""

    spec_version: Literal["1.0"] = "1.0"
    building_id: str
    completed_stages: List[str] = Field(default_factory=list)
    vertical_shafts: Optional[VerticalShaftRegistry] = None
    occupancy_volumes: List[OccupancyVolumeIR] = Field(default_factory=list)
    storefront_slots: List[StorefrontSlotIR] = Field(default_factory=list)
    # Updated facade anchor/opening overrides contributed by podium storefront redesign
    podium_anchor_zones_by_edge: Dict[str, List[AnchorableZoneIR]] = Field(default_factory=dict)
    podium_openings_by_edge: Dict[str, List[FacadeOpeningIR]] = Field(default_factory=dict)
    window_priorities: List[WindowPriorityIR] = Field(default_factory=list)
    lighting_zones: List[LightingZoneIR] = Field(default_factory=list)
    shell_patch: ShellPatchIR = Field(default_factory=ShellPatchIR)
    audits: List[ExtensionAuditIR] = Field(default_factory=list)
    overlay_files: Dict[str, Dict[str, str]] = Field(default_factory=dict)  # lib -> {"day": path, "night": path}

    @classmethod
    def from_context(
        cls,
        ctx: BuildingContextIR,
        shafts: Optional[VerticalShaftRegistry] = None,
    ) -> "SharedBlackboard":
        bb = cls(
            building_id=ctx.building_id,
            completed_stages=["archproto_base"],
            vertical_shafts=shafts,
            occupancy_volumes=list(ctx.initial_occupancy),
        )
        if shafts is not None:
            bb.completed_stages.append("vertical_shafts")
            # Register every frozen vertical shaft as a P1 structural volume & slab void
            for sh in shafts.shafts:
                bb.occupancy_volumes.append(
                    OccupancyVolumeIR(
                        volume_id=f"shaft_{sh.shaft_id}",
                        owner_lib="archpcg-contract",
                        tag=f"vertical_shaft:{sh.shaft_kind}",
                        kind="solid",
                        priority=1,
                        poly_xy=sh.poly_xy,
                        z0=sh.z_bottom,
                        z1=sh.z_top,
                        meta={"shaft_id": sh.shaft_id, "tower_group_id": sh.tower_group_id},
                    )
                )
                if sh.shaft_kind in ("stairwell", "elevator_shaft") and len(sh.served_floors) > 1:
                    bb.shell_patch.slab_voids.append(
                        SlabVoidPatchIR(
                            void_id=f"shaft_void_{sh.shaft_id}",
                            owner_lib="archpcg-contract",
                            floor_indices=list(sh.served_floors[1:]),
                            z_min=sh.z_bottom + 0.5,
                            z_max=sh.z_top - 0.1,
                            poly_xy=sh.poly_xy,
                        )
                    )
                if sh.needs_roof_penthouse and bb.shell_patch.penthouse_anchor_xy is None:
                    bb.shell_patch.penthouse_anchor_xy = sh.center_xy
        return bb

    def build_occupancy_manager(self) -> SerializableOccupancy3D:
        return SerializableOccupancy3D.from_volumes(self.occupancy_volumes)

    def sync_occupancy_manager(self, occ: SerializableOccupancy3D) -> None:
        self.occupancy_volumes = occ.to_volumes()

    def effective_facade_zones(
        self,
        ctx: BuildingContextIR,
        edge_id: str,
    ) -> Tuple[List[AnchorableZoneIR], List[FacadeOpeningIR]]:
        """Return effective anchorable zones & openings for an edge, incorporating podium & interior updates."""
        edge = ctx.get_edge(edge_id)
        if edge is None:
            return [], []

        anchors = list(self.podium_anchor_zones_by_edge.get(edge_id, edge.anchorable_zones))
        openings = [op.model_copy() for op in self.podium_openings_by_edge.get(edge_id, edge.openings)]

        # Merge interior daylight priorities onto openings
        prio_for_edge = [wp for wp in self.window_priorities if wp.edge_id == edge_id]
        if prio_for_edge:
            for op in openings:
                for wp in prio_for_edge:
                    if wp.floor_idx != op.floor_idx:
                        continue
                    if wp.opening_id and wp.opening_id == op.opening_id:
                        op.daylight_priority = wp.priority
                        break
                    if not (wp.s1 <= op.s0 + 0.05 or wp.s0 >= op.s1 - 0.05):
                        op.daylight_priority = wp.priority
                        break
        return anchors, openings


class ExtensionOutputBundle(BaseModel):
    """Standard metadata manifest emitted by any extension library run."""

    lib_name: str
    building_id: str
    lighting_mode: Literal["day", "night", "both"] = "both"
    overlay_zup_path: Optional[str] = None
    overlay_day_glb: Optional[str] = None
    overlay_night_glb: Optional[str] = None
    audit: ExtensionAuditIR
    meta: Dict[str, Any] = Field(default_factory=dict)
