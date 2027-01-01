from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, Field
from shapely.geometry import Polygon

from archpcg_contract import (
    AnchorableZoneIR,
    BuildingContextIR,
    FacadeEdgeIR,
    FacadeOpeningIR,
    SerializableOccupancy3D,
    SharedBlackboard,
    validate_facade_anchor_and_overlap,
)
from archpcg_facade.schemas import FacadeDecorPlan, MediaScreenSpec, SignCopySpec


AttachmentKind = Literal[
    "cantilever_vertical_sign",
    "cantilever_horizontal_sign",
    "wall_horizontal_sign",
    "angled_sign",
    "canopy_top_sign",
    "roof_standing_sign",
    "arcade_hanging_sign",
    "corner_l_sign",
    "fascia_sign",
    "corner_l_screen",
    "flat_media_screen",
    "led_corner_vertical",
    "led_spandrel_belt",
    "led_parapet_crown",
    "double_skin_fins",
    "storefront_canopy",
    "hanging_lantern_row",
    "crown_logo",
    "ac_pipe_stack",
    "facade_medallion_sculpture",
    "window_planter_box",
    "icicle_light_curtain",
    "vertical_banner_flag",
]


class PlacedAttachment(BaseModel):
    """Fully solved, anchor-validated facade attachment ready for 3D geometry synthesis."""

    att_id: str
    kind: AttachmentKind
    edge_id: str
    second_edge_id: Optional[str] = None  # Used by corner_l_screen
    s_center: float
    width_m: float
    height_m: float
    z0: float
    z1: float
    standoff_m: float = 0.35
    cantilever_depth_m: float = 0.0
    # Every (s, z) bracket mount point guaranteed inside AnchorableZoneIR & outside openings
    mount_points: List[Tuple[float, float]] = Field(default_factory=list)
    second_mount_points: List[Tuple[float, float]] = Field(default_factory=list)
    body_rect_sz: Tuple[float, float, float, float]
    window_overlap_policy: Literal["forbidden", "span_only_non_anchor", "avoid_critical_window"] = "span_only_non_anchor"
    sign_copy: Optional[SignCopySpec] = None
    media_screen: Optional[MediaScreenSpec] = None
    color_hex: str = "#38BDF8"
    secondary_color_hex: str = "#F472B6"
    meta: Dict[str, Any] = Field(default_factory=dict)


def _make_outward_box_2d(
    edge: FacadeEdgeIR,
    s_center: float,
    width: float,
    out_start: float,
    out_end: float,
) -> Polygon:
    p0 = np.array(edge.wall_p0, dtype=float)
    edir = np.array(edge.edir, dtype=float)
    out_n = np.array(edge.out_n, dtype=float)
    c = p0 + edir * s_center
    hw = width * 0.5
    pts = [
        c - edir * hw + out_n * out_start,
        c + edir * hw + out_n * out_start,
        c + edir * hw + out_n * out_end,
        c - edir * hw + out_n * out_end,
    ]
    return Polygon([(float(x), float(y)) for x, y in pts])


def _point_in_anchor_only(
    s: float,
    z: float,
    anchors: Sequence[AnchorableZoneIR],
    openings: Sequence[FacadeOpeningIR],
) -> bool:
    if any(op.contains_point(s, z, pad=0.03) for op in openings):
        return False
    return any(az.contains_point(s, z, tol=0.02) for az in anchors)


def _snap_mount_point(
    target_s: float,
    target_z: float,
    anchors: Sequence[AnchorableZoneIR],
    openings: Sequence[FacadeOpeningIR],
    max_ds: float = 1.8,
    max_dz: float = 1.2,
    prefer_types: Optional[Sequence[str]] = None,
) -> Optional[Tuple[float, float]]:
    """Find the closest valid solid AnchorableZoneIR point (s, z) outside all window/door openings."""
    if _point_in_anchor_only(target_s, target_z, anchors, openings):
        return (round(target_s, 3), round(target_z, 3))

    cands: List[Tuple[float, float, float]] = []
    for az in anchors:
        if prefer_types and az.zone_type not in prefer_types:
            continue
        # Clamp target onto anchorable zone with slight inset
        in_s0 = min(az.s1, az.s0 + min(0.10, (az.s1 - az.s0) * 0.25))
        in_s1 = max(az.s0, az.s1 - min(0.10, (az.s1 - az.s0) * 0.25))
        in_z0 = min(az.z1, az.z0 + min(0.08, (az.z1 - az.z0) * 0.25))
        in_z1 = max(az.z0, az.z1 - min(0.08, (az.z1 - az.z0) * 0.25))
        cs = max(in_s0, min(in_s1, target_s))
        cz = max(in_z0, min(in_z1, target_z))
        ds, dz = abs(cs - target_s), abs(cz - target_z)
        if ds <= max_ds and dz <= max_dz and _point_in_anchor_only(cs, cz, anchors, openings):
            # Prefer piers & spandrel beams slightly
            type_pen = 0.0 if az.zone_type in ("solid_pier", "corner_pier", "spandrel_beam", "storefront_lintel") else 0.15
            cands.append((math.hypot(ds, dz) + type_pen, cs, cz))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0])
    return (round(cands[0][1], 3), round(cands[0][2], 3))


def _find_bracket_mounts_for_span(
    s0: float,
    s1: float,
    z0: float,
    z1: float,
    anchors: Sequence[AnchorableZoneIR],
    openings: Sequence[FacadeOpeningIR],
    min_mounts: int = 2,
) -> Optional[List[Tuple[float, float]]]:
    """Locate >=2 structural wall mount points (on solid piers or spandrel beams) to support a spanning element."""
    zm = 0.5 * (z0 + z1)
    zl = z0 + (z1 - z0) * 0.22
    zh = z1 - (z1 - z0) * 0.22
    s_targets = [
        (s0 + 0.15, zl),
        (s0 + 0.15, zh),
        (s1 - 0.15, zl),
        (s1 - 0.15, zh),
    ]
    if (s1 - s0) >= 6.0:
        sm = 0.5 * (s0 + s1)
        s_targets.extend([(sm, zl), (sm, zh)])

    found: List[Tuple[float, float]] = []
    for ts, tz in s_targets:
        mp = _snap_mount_point(ts, tz, anchors, openings, max_ds=2.4, max_dz=1.4)
        if mp is not None:
            # Keep mounts reasonably within [s0 - 1.2, s1 + 1.2] and [z0 - 1.2, z1 + 1.2]
            if (s0 - 1.2 <= mp[0] <= s1 + 1.2) and (z0 - 1.2 <= mp[1] <= z1 + 1.2):
                if all(math.hypot(mp[0] - ex[0], mp[1] - ex[1]) >= 0.20 for ex in found):
                    found.append(mp)

    if len(found) < min_mounts:
        # Fallback: try spandrel beams directly above/below center
        for tz in (z0 - 0.15, z1 + 0.15, zm):
            for ts in (s0 + 0.2, s1 - 0.2):
                mp = _snap_mount_point(ts, tz, anchors, openings, max_ds=2.2, max_dz=1.0)
                if mp is not None and all(math.hypot(mp[0] - ex[0], mp[1] - ex[1]) >= 0.20 for ex in found):
                    found.append(mp)
    return found if len(found) >= min_mounts else None


def _max_safe_cantilever(edge: FacadeEdgeIR, desired_depth: float) -> float:
    if edge.neighbor_clearance_m is not None:
        # Never encroach beyond 42% of distance to neighboring building across the street
        cap = max(0.35, edge.neighbor_clearance_m * 0.42 - 0.15)
        return round(min(desired_depth, cap), 3)
    return round(min(desired_depth, 3.6), 3)


def _rank_edges_for_dir(edges: Sequence[FacadeEdgeIR], target_dir: str) -> List[FacadeEdgeIR]:
    if target_dir == "main":
        return sorted(edges, key=lambda e: (0 if e.is_main else 1, -e.elen))
    if target_dir == "side":
        return sorted(edges, key=lambda e: (0 if not e.is_main else 1, -e.elen))
    if target_dir in ("N", "S", "E", "W"):
        return sorted(edges, key=lambda e: (0 if e.compass == target_dir else 1, -e.elen))
    return sorted(edges, key=lambda e: (0 if e.is_main else 1, -e.elen))


class FacadeAnchorSolver:
    """Constraint solver separating structural anchor points from spanning body coverage."""

    def __init__(self, ctx: BuildingContextIR, blackboard: SharedBlackboard) -> None:
        self.ctx = ctx
        self.bb = blackboard
        self.occ: SerializableOccupancy3D = blackboard.build_occupancy_manager()
        self.placed: List[PlacedAttachment] = []
        self._counter = 0
        self.rejected_count = 0
        self.zone_cache: Dict[str, Tuple[List[AnchorableZoneIR], List[FacadeOpeningIR]]] = {
            e.edge_id: blackboard.effective_facade_zones(ctx, e.edge_id) for e in ctx.facade_edges
        }

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{self.ctx.building_id}_{prefix}_{self._counter:03d}"

    def _eligible_edges(self) -> List[FacadeEdgeIR]:
        # Skip extremely short edges (< 2.5m) or narrow alleys (< 2.8m clearance)
        return [
            e for e in self.ctx.facade_edges
            if e.elen >= 2.6 and (e.neighbor_clearance_m is None or e.neighbor_clearance_m >= 2.8)
        ]

    def solve(self, plan: FacadeDecorPlan) -> List[PlacedAttachment]:
        edges = self._eligible_edges()
        if not edges:
            return []

        # 1. Storefront canopies FIRST (so canopy_top signs know exact canopy coordinates!)
        if plan.add_storefront_canopies:
            self._solve_canopies(edges, plan)

        # 2. Storefront fascia signs (consume blackboard.storefront_slots first, else virtual podium bays)
        self._solve_storefront_fascia(edges, plan)

        # 2b. Hero Festive/Luxury Medallion Sculpture (if enabled, claims center main facade before smaller signs)
        if plan.add_medallion_sculpture:
            self._solve_medallion_sculpture(edges, plan)

        # 3. Commercial LED Media Screens (corner L-screen or flat spanning screen)
        for scr in plan.media_screens:
            self._solve_media_screen(edges, scr)

        # 4. Parametric Double-Skin Cladding (wave fins / louver bands)
        if plan.double_skin.enabled:
            self._solve_double_skin(edges, plan)

        # 5. Mid/Upper-zone Signboards (supports all 7 PlacementModes: wall_flat, cantilever_perp,
        #    angled_45, corner_wrap_l, roof_standing, canopy_top, arcade_hanging!)
        non_fascia = [c for c in plan.sign_copies if c.orientation != "fascia_band"]
        non_fascia.sort(key=lambda c: -c.importance)
        for copy_spec in non_fascia:
            self._solve_signboard(edges, copy_spec, plan)

        # 5b. Vertical double-pole street banner flags
        if plan.add_vertical_banners:
            self._solve_vertical_banners(edges, plan)

        # 6. Historic hanging lanterns, window sill planters & icicle light curtains
        if plan.add_hanging_lanterns:
            self._solve_hanging_lanterns(edges, plan)
        if plan.add_window_planters:
            self._solve_window_planters(edges, plan)
        if plan.add_icicle_lights:
            self._solve_icicle_lights(edges, plan)

        # 6. LED Architectural Contour & Spandrel Accent Strips
        if plan.led_strips.enabled:
            self._solve_led_strips(edges, plan)

        # 7. Rooftop Crown Logo
        if plan.crown_logo_text:
            self._solve_crown_logo(edges, plan)

        # 8. HK AC + Condensate Pipe Stacks on side piers
        if plan.add_ac_pipe_stacks:
            self._solve_ac_pipe_stacks(edges)

        self.bb.sync_occupancy_manager(self.occ)
        return self.placed

    def _solve_storefront_fascia(self, edges: Sequence[FacadeEdgeIR], plan: FacadeDecorPlan) -> None:
        fascia_copies = [c for c in plan.sign_copies if c.orientation == "fascia_band"]
        if not fascia_copies:
            fascia_copies = list(plan.sign_copies[:6])
        if not fascia_copies:
            return

        # Case A: Upstream archpcg-podium published explicit StorefrontSlotIRs -> 1-to-1 aligned!
        if self.bb.storefront_slots:
            for idx, sf in enumerate(self.bb.storefront_slots):
                edge = self.ctx.get_edge(sf.edge_id)
                if edge is None:
                    continue
                anchors, openings = self.zone_cache.get(edge.edge_id, ([], []))
                sw = sf.sign_s1 - sf.sign_s0
                sh = sf.sign_z1 - sf.sign_z0
                if sw < 1.2 or sh < 0.45:
                    continue
                sc = 0.5 * (sf.sign_s0 + sf.sign_s1)
                zc = 0.5 * (sf.sign_z0 + sf.sign_z1)
                mounts = _find_bracket_mounts_for_span(sf.sign_s0, sf.sign_s1, sf.sign_z0, sf.sign_z1, anchors, openings)
                if not mounts:
                    # Storefront lintel is explicitly designated as sign mount zone by podium
                    mounts = [(round(sf.sign_s0 + 0.2, 3), round(zc, 3)), (round(sf.sign_s1 - 0.2, 3), round(zc, 3))]
                f_standoff = 0.35 if edge.is_delegated_facade else 0.88
                sp = _make_outward_box_2d(edge, sc, sw + 0.08, 0.04, f_standoff + 0.18)
                if not self.occ.can_place(sp, sf.sign_z0, sf.sign_z1, priority=2):
                    continue
                cs = SignCopySpec(
                    title=sf.brand_name or fascia_copies[idx % len(fascia_copies)].title,
                    subtitle=sf.brand_subtitle or sf.shop_type.upper(),
                    category=sf.shop_type,
                    orientation="fascia_band",
                    style=fascia_copies[idx % len(fascia_copies)].style,
                    bg_hex=sf.primary_color_hex,
                    fg_hex=sf.accent_color_hex,
                    accent_hex="#FFD166",
                    neon_border=(plan.preset != "historic_street"),
                    importance=3,
                )
                vr = validate_facade_anchor_and_overlap(
                    anchors, openings, mounts, (sf.sign_s0, sf.sign_s1, sf.sign_z0, sf.sign_z1),
                    window_overlap_policy="span_only_non_anchor",
                )
                if not vr.ok:
                    continue
                self.placed.append(
                    PlacedAttachment(
                        att_id=self._next_id("fascia"),
                        kind="fascia_sign",
                        edge_id=edge.edge_id,
                        s_center=round(sc, 3),
                        width_m=round(sw, 3),
                        height_m=round(sh, 3),
                        z0=round(sf.sign_z0, 3),
                        z1=round(sf.sign_z1, 3),
                        standoff_m=f_standoff,
                        mount_points=mounts,
                        body_rect_sz=(round(sf.sign_s0, 3), round(sf.sign_s1, 3), round(sf.sign_z0, 3), round(sf.sign_z1, 3)),
                        window_overlap_policy="span_only_non_anchor",
                        sign_copy=cs,
                        meta={"shop_id": sf.shop_id, "slot_id": sf.slot_id},
                    )
                )
                self.occ.register_poly(sp, sf.sign_z0, sf.sign_z1, owner_lib="archpcg-facade", tag="fascia_sign", priority=2)
            return

        # Case B: Standalone mode (no podium extension run) -> place fascia signs on podium floor-0 lintel/spandrel
        podium_edges = [e for e in edges if e.is_podium and (e.is_main or plan.preset == "hk_neon_street")]
        copy_idx = 0
        for edge in podium_edges:
            if len(edge.floor_zs) < 2:
                continue
            anchors, openings = self.zone_cache[edge.edge_id]
            zf0, zf1 = edge.floor_zs[0], edge.floor_zs[1]
            # Place fascia sign cleanly BELOW the protruding floor-1 belt course & proud of pilasters!
            sh = min(0.95, max(0.62, (zf1 - zf0) * 0.21))
            z1 = zf1 - 0.36
            z0 = max(zf0 + 2.55, z1 - sh)
            if z1 - z0 < 0.48:
                continue
            sh = z1 - z0

            # Divide along bay_seams into 2-4 shop fascia spans
            seams = sorted(set([round(max(0.5, edge.bay_seams[0] if edge.bay_seams else 0.5), 2)] + [round(s, 2) for s in edge.bay_seams] + [round(edge.elen - 0.5, 2)]))
            spans: List[Tuple[float, float]] = []
            i = 0
            while i < len(seams) - 1:
                a = seams[i]
                b = seams[i + 1]
                while (b - a) < 3.4 and (i + 2) < len(seams):
                    i += 1
                    b = seams[i + 1]
                if (b - a) >= 2.4:
                    spans.append((a + 0.15, b - 0.15))
                i += 1

            for sa, sb in spans:
                sw = min(6.2, sb - sa)
                sc = 0.5 * (sa + sb)
                s0_use, s1_use = sc - sw * 0.5, sc + sw * 0.5
                mounts = _find_bracket_mounts_for_span(s0_use, s1_use, z0, z1, anchors, openings)
                if not mounts:
                    continue
                vr = validate_facade_anchor_and_overlap(
                    anchors, openings, mounts, (s0_use, s1_use, z0, z1), window_overlap_policy="span_only_non_anchor"
                )
                if not vr.ok:
                    continue
                # Proud of ground_brick_shop_01 (-0.83m) & belt_cornice_classic_01 (-0.69m) -> zero beam occlusion!
                f_standoff = 0.35 if edge.is_delegated_facade else 0.88
                sp = _make_outward_box_2d(edge, sc, sw + 0.10, 0.06, f_standoff + 0.18)
                if not self.occ.can_place(sp, z0, z1, priority=2):
                    continue
                cs = fascia_copies[copy_idx % len(fascia_copies)]
                copy_idx += 1
                self.placed.append(
                    PlacedAttachment(
                        att_id=self._next_id("fascia"),
                        kind="fascia_sign",
                        edge_id=edge.edge_id,
                        s_center=round(sc, 3),
                        width_m=round(sw, 3),
                        height_m=round(sh, 3),
                        z0=round(z0, 3),
                        z1=round(z1, 3),
                        standoff_m=f_standoff,
                        mount_points=mounts,
                        body_rect_sz=(round(s0_use, 3), round(s1_use, 3), round(z0, 3), round(z1, 3)),
                        window_overlap_policy="span_only_non_anchor",
                        sign_copy=cs,
                    )
                )
                self.occ.register_poly(sp, z0, z1, owner_lib="archpcg-facade", tag="fascia_sign", priority=2)

    def _find_corner_pairs(self, edges: Sequence[FacadeEdgeIR], target_dir: str) -> List[Tuple[FacadeEdgeIR, FacadeEdgeIR]]:
        """Find adjacent ~90° edge pairs on the same tier meeting at ea.p1 == eb.p0 (both main-right and main-left corners)."""
        ranked = _rank_edges_for_dir(edges, target_dir)
        by_tier: Dict[int, List[FacadeEdgeIR]] = {}
        for e in edges:
            by_tier.setdefault(e.tier_idx, []).append(e)

        pairs: List[Tuple[FacadeEdgeIR, FacadeEdgeIR]] = []
        seen = set()
        for ea in ranked:
            if ea.elen < 6.0 or (ea.z1 - ea.z0) < 4.5:
                continue
            for eb in by_tier.get(ea.tier_idx, []):
                if eb.edge_id == ea.edge_id or eb.elen < 5.5:
                    continue
                dot_n = ea.out_n[0] * eb.out_n[0] + ea.out_n[1] * eb.out_n[1]
                if abs(dot_n) >= 0.25:
                    continue
                # Right corner of ea: ea.p1 meets eb.p0
                if math.hypot(ea.p1[0] - eb.p0[0], ea.p1[1] - eb.p0[1]) < 0.35:
                    key = (ea.edge_id, eb.edge_id)
                    if key not in seen:
                        seen.add(key)
                        pairs.append((ea, eb))
                # Left corner of ea: eb.p1 meets ea.p0 -> ordered as (eb, ea)
                if math.hypot(eb.p1[0] - ea.p0[0], eb.p1[1] - ea.p0[1]) < 0.35:
                    key = (eb.edge_id, ea.edge_id)
                    if key not in seen:
                        seen.add(key)
                        pairs.append((eb, ea))
        return pairs

    def _solve_media_screen(self, edges: Sequence[FacadeEdgeIR], scr: MediaScreenSpec) -> None:
        # Try L-shaped corner wrap 3D mega-screen first when requested
        if scr.prefer_corner_l:
            for ea, eb in self._find_corner_pairs(edges, scr.target_edge_dir):
                th = ea.z1 - ea.z0
                scr_h = min(th * 0.56, max(3.6, min(8.0, th * 0.36)))
                wa = min(ea.elen * 0.42, max(4.2, scr_h * 1.15))
                wb = min(eb.elen * 0.40, max(3.6, scr_h * 0.95))
                # Try multiple vertical bands to cleanly avoid any fire rescue window on upper floors
                z_tries = [
                    max(3.6, ea.z0 + 0.45, min(ea.z1 - scr_h - 0.35, self.ctx.profile.total_height_m * scr.height_ratio - scr_h * 0.5)),
                    max(3.6, ea.z0 + 0.45),
                    max(3.6, ea.z1 - scr_h - 0.45),
                ]
                for z0_c in z_tries:
                    z0 = round(float(z0_c), 3)
                    z1 = round(min(ea.z1 - 0.30, z0 + scr_h), 3)
                    if z1 - z0 < 3.0:
                        continue
                    sa0, sa1 = round(ea.elen - wa, 3), round(ea.elen, 3)
                    sb0, sb1 = 0.0, round(wb, 3)
                    anc_a, op_a = self.zone_cache[ea.edge_id]
                    anc_b, op_b = self.zone_cache[eb.edge_id]
                    ma = _find_bracket_mounts_for_span(sa0, sa1, z0, z1, anc_a, op_a)
                    mb = _find_bracket_mounts_for_span(sb0, sb1, z0, z1, anc_b, op_b)
                    if not (ma and mb):
                        continue
                    va = validate_facade_anchor_and_overlap(anc_a, op_a, ma, (sa0, sa1, z0, z1), "avoid_critical_window")
                    vb = validate_facade_anchor_and_overlap(anc_b, op_b, mb, (sb0, sb1, z0, z1), "avoid_critical_window")
                    if not (va.ok and vb.ok):
                        continue
                    spa = _make_outward_box_2d(ea, 0.5 * (sa0 + sa1), wa + 0.45, 0.10, 0.95)
                    spb = _make_outward_box_2d(eb, 0.5 * (sb0 + sb1), wb + 0.45, 0.10, 0.95)
                    if self.occ.can_place(spa, z0 - 0.35, z1 + 0.35, priority=2) and self.occ.can_place(spb, z0 - 0.35, z1 + 0.35, priority=2):
                        self.placed.append(
                            PlacedAttachment(
                                att_id=self._next_id("lscreen"),
                                kind="corner_l_screen",
                                edge_id=ea.edge_id,
                                second_edge_id=eb.edge_id,
                                s_center=round(0.5 * (sa0 + sa1), 3),
                                width_m=round(wa, 3),
                                height_m=round(z1 - z0, 3),
                                z0=z0,
                                z1=z1,
                                standoff_m=0.62,
                                mount_points=ma,
                                second_mount_points=mb,
                                body_rect_sz=(sa0, sa1, z0, z1),
                                window_overlap_policy="avoid_critical_window",
                                media_screen=scr,
                                meta={"width_b_m": round(wb, 3), "sb0": sb0, "sb1": sb1},
                            )
                        )
                        self.occ.register_poly(spa, z0 - 0.40, z1 + 0.40, "archpcg-facade", "corner_l_screen_a", priority=2)
                        self.occ.register_poly(spb, z0 - 0.40, z1 + 0.40, "archpcg-facade", "corner_l_screen_b", priority=2)
                        return

        # Fallback: flat facade LED mega-screen anchored to piers/spandrels
        for edge in _rank_edges_for_dir(edges, scr.target_edge_dir):
            th = edge.z1 - edge.z0
            if edge.elen < 6.0 or th < 3.6:
                continue
            sw = min(edge.elen * 0.56, max(4.2, edge.elen * scr.width_ratio))
            sh = min(th * 0.65, max(2.6, sw * 0.56))
            z0 = max(3.6, edge.z0 + 0.45, min(edge.z1 - sh - 0.35, self.ctx.profile.total_height_m * scr.height_ratio - sh * 0.5))
            z1 = min(edge.z1 - 0.30, z0 + sh)
            if z1 - z0 < 2.4:
                continue
            sh = z1 - z0
            anchors, openings = self.zone_cache[edge.edge_id]
            for ratio in (0.50, 0.35, 0.65, 0.25, 0.75):
                sc = max(sw * 0.5 + 0.5, min(edge.elen - sw * 0.5 - 0.5, edge.elen * ratio))
                s0, s1 = sc - sw * 0.5, sc + sw * 0.5
                mounts = _find_bracket_mounts_for_span(s0, s1, z0, z1, anchors, openings)
                if not mounts:
                    continue
                vr = validate_facade_anchor_and_overlap(anchors, openings, mounts, (s0, s1, z0, z1), "avoid_critical_window")
                if not vr.ok:
                    continue
                sp = _make_outward_box_2d(edge, sc, sw + 0.45, 0.10, 0.92)
                if not self.occ.can_place(sp, z0 - 0.40, z1 + 0.40, priority=2):
                    continue
                self.placed.append(
                    PlacedAttachment(
                        att_id=self._next_id("screen"),
                        kind="flat_media_screen",
                        edge_id=edge.edge_id,
                        s_center=round(sc, 3),
                        width_m=round(sw, 3),
                        height_m=round(sh, 3),
                        z0=round(z0, 3),
                        z1=round(z1, 3),
                        standoff_m=0.60,
                        mount_points=mounts,
                        body_rect_sz=(round(s0, 3), round(s1, 3), round(z0, 3), round(z1, 3)),
                        window_overlap_policy="avoid_critical_window",
                        media_screen=scr,
                    )
                )
                self.occ.register_poly(sp, z0 - 0.45, z1 + 0.45, "archpcg-facade", "flat_media_screen", priority=2)
                return

    def _solve_double_skin(self, edges: Sequence[FacadeEdgeIR], plan: FacadeDecorPlan) -> None:
        ds = plan.double_skin
        cand_edges = _rank_edges_for_dir([e for e in edges if not e.is_podium] or list(edges), ds.target_edge_dir)
        placed_cnt = 0
        max_edges = 2 if ds.target_edge_dir != "all" else 4
        for edge in cand_edges:
            if placed_cnt >= max_edges or edge.elen < 5.0 or (edge.z1 - edge.z0) < 4.0:
                continue
            anchors, openings = self.zone_cache[edge.edge_id]
            z0 = max(edge.z0 + 0.35, 4.2)
            z1 = edge.z1 - 0.35
            if z1 - z0 < 3.2:
                continue
            # Try left/right/center architectural wave-fin bands cleanly avoiding screens & fire rescue windows
            for w_frac in (0.32, 0.24):
                band_w = min(8.5, max(2.8, edge.elen * w_frac))
                placed_here = False
                for sc in (edge.elen * 0.18, edge.elen * 0.82, edge.elen * 0.32, edge.elen * 0.68, edge.elen * 0.50):
                    s0 = max(0.55, sc - band_w * 0.5)
                    s1 = min(edge.elen - 0.55, s0 + band_w)
                    if s1 - s0 < 2.6:
                        continue
                    mounts = _find_bracket_mounts_for_span(s0, s1, z0, z1, anchors, openings)
                    if not mounts:
                        continue
                    vr = validate_facade_anchor_and_overlap(anchors, openings, mounts, (s0, s1, z0, z1), "span_only_non_anchor")
                    if not vr.ok:
                        continue
                    sp = _make_outward_box_2d(edge, 0.5 * (s0 + s1), (s1 - s0) + 0.15, 0.10, ds.standoff_m + 0.32)
                    if not self.occ.can_place(sp, z0, z1, priority=3):
                        continue
                    self.placed.append(
                        PlacedAttachment(
                            att_id=self._next_id("skin"),
                            kind="double_skin_fins",
                            edge_id=edge.edge_id,
                            s_center=round(0.5 * (s0 + s1), 3),
                            width_m=round(s1 - s0, 3),
                            height_m=round(z1 - z0, 3),
                            z0=round(z0, 3),
                            z1=round(z1, 3),
                            standoff_m=ds.standoff_m,
                            mount_points=mounts,
                            body_rect_sz=(round(s0, 3), round(s1, 3), round(z0, 3), round(z1, 3)),
                            window_overlap_policy="span_only_non_anchor",
                            color_hex=ds.color_hex,
                            meta={"fin_spacing_m": ds.fin_spacing_m, "skin_kind": ds.kind},
                        )
                    )
                    self.occ.register_poly(sp, z0, z1, "archpcg-facade", "double_skin_fins", priority=3)
                    placed_cnt += 1
                    placed_here = True
                    break
                if placed_here:
                    break

    def _solve_signboard(self, edges: Sequence[FacadeEdgeIR], copy_spec: SignCopySpec, plan: FacadeDecorPlan) -> None:
        # Resolve effective placement mode (supports 7 flexible modes + zone_band + horizontal_align!)
        pmode = copy_spec.placement_mode
        orient_t = copy_spec.orientation
        if pmode == "auto":
            if orient_t in ("cantilever_vertical", "cantilever_horizontal"):
                pmode = "cantilever_perp"
            elif orient_t == "crown_logo":
                pmode = "roof_standing"
            else:
                pmode = "wall_flat"

        # 1. Special mode: canopy_top (illuminated sign standing on top of a placed storefront canopy!)
        if pmode == "canopy_top":
            canopies = [a for a in self.placed if a.kind == "storefront_canopy"]
            for can in canopies:
                edge = self.ctx.get_edge(can.edge_id)
                if edge is None:
                    continue
                sw = min(can.width_m * 0.72, max(2.8, 4.4 * copy_spec.scale))
                sh = min(1.45, max(0.85, 1.05 * copy_spec.scale))
                z0 = round(can.z1 + 0.04, 3)
                z1 = round(z0 + sh, 3)
                s0, s1 = round(can.s_center - sw * 0.5, 3), round(can.s_center + sw * 0.5, 3)
                anchors, openings = self.zone_cache[edge.edge_id]
                mounts = can.mount_points[:2] or _find_bracket_mounts_for_span(s0, s1, can.z0, can.z1, anchors, openings) or []
                if not mounts:
                    continue
                body_sz = (s0, s1, z0, z1)
                if not validate_facade_anchor_and_overlap(anchors, openings, mounts, body_sz, "span_only_non_anchor").ok:
                    continue
                stand = max(0.65, can.cantilever_depth_m * 0.65)
                sp = _make_outward_box_2d(edge, can.s_center, sw + 0.15, stand - 0.15, stand + 0.30)
                if not self.occ.can_place(
                    sp, z0, z1, priority=3, ignore_tags=("main_entrance", "main_entrance_clear", "main_entrance_clearance", "storefront_canopy")
                ):
                    continue
                self.placed.append(
                    PlacedAttachment(
                        att_id=self._next_id("canopy_sign"),
                        kind="canopy_top_sign",
                        edge_id=edge.edge_id,
                        s_center=can.s_center,
                        width_m=round(sw, 3),
                        height_m=round(sh, 3),
                        z0=z0,
                        z1=z1,
                        standoff_m=round(stand, 3),
                        mount_points=mounts,
                        body_rect_sz=body_sz,
                        window_overlap_policy="span_only_non_anchor",
                        sign_copy=copy_spec,
                    )
                )
                self.occ.register_poly(sp, z0, z1, "archpcg-facade", "canopy_top_sign", priority=3)
                return

        # 2. Special mode: roof_standing (freestanding steel-framed rooftop/parapet billboard)
        if pmode == "roof_standing":
            top_z = max(e.z1 for e in edges)
            top_edges = _rank_edges_for_dir([e for e in edges if abs(e.z1 - top_z) <= 0.35 and e.elen >= 5.0], copy_spec.target_edge_dir)
            for edge in top_edges:
                anchors, openings = self.zone_cache[edge.edge_id]
                sw = min(edge.elen * 0.56, max(3.6, 5.8 * copy_spec.scale))
                sh = min(2.4, max(1.25, 1.65 * copy_spec.scale))
                ratio = copy_spec.along_ratio if copy_spec.along_ratio is not None else (
                    0.25 if copy_spec.horizontal_align == "left" else (0.75 if copy_spec.horizontal_align == "right" else 0.50)
                )
                sc = round(max(sw * 0.5 + 0.4, min(edge.elen - sw * 0.5 - 0.4, edge.elen * ratio)), 3)
                s0, s1 = round(sc - sw * 0.5, 3), round(sc + sw * 0.5, 3)
                z0 = round(edge.z1 + 1.05, 3)
                z1 = round(z0 + sh, 3)
                mp0 = _snap_mount_point(s0 + 0.3, edge.z1 + 0.25, anchors, openings, max_ds=0.8, max_dz=0.8)
                mp1 = _snap_mount_point(s1 - 0.3, edge.z1 + 0.25, anchors, openings, max_ds=0.8, max_dz=0.8)
                if not (mp0 and mp1):
                    continue
                sp = _make_outward_box_2d(edge, sc, sw + 0.2, -0.45, 0.55)
                if not self.occ.can_place(sp, z0, z1, priority=3):
                    continue
                self.placed.append(
                    PlacedAttachment(
                        att_id=self._next_id("roof_sign"),
                        kind="roof_standing_sign",
                        edge_id=edge.edge_id,
                        s_center=sc,
                        width_m=round(sw, 3),
                        height_m=round(sh, 3),
                        z0=z0,
                        z1=z1,
                        standoff_m=0.26,
                        mount_points=[mp0, mp1],
                        body_rect_sz=(s0, s1, z0, z1),
                        window_overlap_policy="forbidden",
                        sign_copy=copy_spec,
                    )
                )
                self.occ.register_poly(sp, z0, z1, "archpcg-facade", "roof_standing_sign", priority=3)
                return

        # 3. Special mode: corner_wrap_l (90-degree L-shaped wrapped illuminated sign box)
        if pmode == "corner_wrap_l":
            for ea, eb in self._find_corner_pairs(edges, copy_spec.target_edge_dir if copy_spec.target_edge_dir != "corner" else "main"):
                th = ea.z1 - ea.z0
                sh = min(th * 0.40, max(1.15, 1.55 * copy_spec.scale))
                wa = min(ea.elen * 0.34, max(2.6, 3.8 * copy_spec.scale))
                wb = min(eb.elen * 0.34, max(2.2, 3.2 * copy_spec.scale))
                z0 = round(max(3.8, ea.z0 + 0.55), 3)
                z1 = round(min(ea.z1 - 0.35, z0 + sh), 3)
                if z1 - z0 < 1.0:
                    continue
                sa0, sa1 = round(ea.elen - wa, 3), round(ea.elen, 3)
                sb0, sb1 = 0.0, round(wb, 3)
                anc_a, op_a = self.zone_cache[ea.edge_id]
                anc_b, op_b = self.zone_cache[eb.edge_id]
                ma = _find_bracket_mounts_for_span(sa0, sa1, z0, z1, anc_a, op_a)
                mb = _find_bracket_mounts_for_span(sb0, sb1, z0, z1, anc_b, op_b)
                if not (ma and mb):
                    continue
                if not (validate_facade_anchor_and_overlap(anc_a, op_a, ma, (sa0, sa1, z0, z1), "span_only_non_anchor").ok and validate_facade_anchor_and_overlap(anc_b, op_b, mb, (sb0, sb1, z0, z1), "span_only_non_anchor").ok):
                    continue
                spa = _make_outward_box_2d(ea, 0.5 * (sa0 + sa1), wa + 0.2, 0.15, 0.90)
                spb = _make_outward_box_2d(eb, 0.5 * (sb0 + sb1), wb + 0.2, 0.15, 0.90)
                if not (self.occ.can_place(spa, z0, z1, priority=3) and self.occ.can_place(spb, z0, z1, priority=3)):
                    continue
                self.placed.append(
                    PlacedAttachment(
                        att_id=self._next_id("lsign"),
                        kind="corner_l_sign",
                        edge_id=ea.edge_id,
                        second_edge_id=eb.edge_id,
                        s_center=round(0.5 * (sa0 + sa1), 3),
                        width_m=round(wa, 3),
                        height_m=round(z1 - z0, 3),
                        z0=z0,
                        z1=z1,
                        standoff_m=0.62,
                        mount_points=ma,
                        second_mount_points=mb,
                        body_rect_sz=(sa0, sa1, z0, z1),
                        window_overlap_policy="span_only_non_anchor",
                        sign_copy=copy_spec,
                        meta={"width_b_m": round(wb, 3), "sb0": sb0, "sb1": sb1},
                    )
                )
                self.occ.register_poly(spa, z0, z1, "archpcg-facade", "corner_l_sign_a", priority=3)
                self.occ.register_poly(spb, z0, z1, "archpcg-facade", "corner_l_sign_b", priority=3)
                return

        # 4. Special mode: angled_45 (45-degree angled outward commercial street sign!)
        if pmode == "angled_45":
            ranked_a = _rank_edges_for_dir(edges, copy_spec.target_edge_dir if copy_spec.target_edge_dir != "corner" else "main")
            for edge in ranked_a:
                if edge.elen < 4.5 or (edge.z1 - edge.z0) < 3.4:
                    continue
                anchors, openings = self.zone_cache[edge.edge_id]
                piers = [az for az in anchors if az.zone_type in ("solid_pier", "corner_pier", "blank_wall")]
                if not piers:
                    continue
                sw = min(3.4, max(1.9, 2.5 * copy_spec.scale))
                sh = min(1.45, max(0.85, 1.05 * copy_spec.scale))
                z0 = round(max(4.0, edge.z0 + 0.45), 3)
                z1 = round(min(edge.z1 - 0.35, z0 + sh), 3)
                if z1 - z0 < 0.75:
                    continue
                for az in piers:
                    sc = round(0.5 * (az.s0 + az.s1), 3)
                    mp0 = _snap_mount_point(sc, z0 + 0.15, anchors, openings, max_ds=0.25, max_dz=0.45)
                    mp1 = _snap_mount_point(sc, z1 - 0.15, anchors, openings, max_ds=0.25, max_dz=0.45)
                    if not (mp0 and mp1):
                        continue
                    body_sz = (round(sc - 0.15, 3), round(sc + 0.15, 3), z0, z1)
                    if not validate_facade_anchor_and_overlap(anchors, openings, [mp0, mp1], body_sz, "forbidden").ok:
                        continue
                    out_d = _max_safe_cantilever(edge, 0.55 + sw * 0.72)
                    sp = _make_outward_box_2d(edge, sc, sw * 0.85, 0.12, out_d + 0.15)
                    if not self.occ.can_place(sp, z0 - 0.15, z1 + 0.15, priority=3):
                        continue
                    self.placed.append(
                        PlacedAttachment(
                            att_id=self._next_id("angled_sign"),
                            kind="angled_sign",
                            edge_id=edge.edge_id,
                            s_center=sc,
                            width_m=round(sw, 3),
                            height_m=round(z1 - z0, 3),
                            z0=z0,
                            z1=z1,
                            standoff_m=0.58,
                            cantilever_depth_m=out_d,
                            mount_points=[mp0, mp1],
                            body_rect_sz=body_sz,
                            window_overlap_policy="forbidden",
                            sign_copy=copy_spec,
                            meta={"angle_deg": float(copy_spec.angle_deg)},
                        )
                    )
                    self.occ.register_poly(sp, z0 - 0.15, z1 + 0.15, "archpcg-facade", "angled_sign", priority=3)
                    return

        # 5. Special mode: arcade_hanging (suspended double-sided sign hanging below podium/arcade slab)
        if pmode == "arcade_hanging":
            podium_edges = _rank_edges_for_dir([e for e in edges if e.is_podium and len(e.floor_zs) >= 2], copy_spec.target_edge_dir)
            for edge in podium_edges:
                zf1 = edge.floor_zs[1]
                sh = min(0.78, max(0.48, 0.62 * copy_spec.scale))
                z1 = round(zf1 - 0.25, 3)
                z0 = round(z1 - sh, 3)
                if z0 < 2.65:
                    continue
                anchors, openings = self.zone_cache[edge.edge_id]
                sw = min(2.4, max(1.3, 1.8 * copy_spec.scale))
                sc = round(edge.elen * (copy_spec.along_ratio if copy_spec.along_ratio is not None else 0.30), 3)
                mp0 = _snap_mount_point(sc, z1 + 0.15, anchors, openings, max_ds=0.6, max_dz=0.4)
                if not mp0:
                    continue
                body_sz = (round(sc - 0.12, 3), round(sc + 0.12, 3), z0, z1)
                if not validate_facade_anchor_and_overlap(anchors, openings, [mp0], body_sz, "span_only_non_anchor").ok:
                    continue
                sp = _make_outward_box_2d(edge, sc, 0.35, 0.15, sw + 0.45)
                if not self.occ.can_place(sp, z0, z1 + 0.25, priority=3):
                    continue
                self.placed.append(
                    PlacedAttachment(
                        att_id=self._next_id("arcade_sign"),
                        kind="arcade_hanging_sign",
                        edge_id=edge.edge_id,
                        s_center=sc,
                        width_m=0.14,
                        height_m=round(sh, 3),
                        z0=z0,
                        z1=z1,
                        standoff_m=0.35,
                        cantilever_depth_m=round(sw, 3),
                        mount_points=[mp0],
                        body_rect_sz=body_sz,
                        window_overlap_policy="span_only_non_anchor",
                        sign_copy=copy_spec,
                    )
                )
                self.occ.register_poly(sp, z0, z1 + 0.25, "archpcg-facade", "arcade_hanging_sign", priority=3)
                return

        # Restrict heavy cantilevered signs to <= 28m (wind load & authentic HK streetscape height)
        max_sign_z = 26.0 if plan.preset == "hk_neon_street" else 22.0
        ranked_edges = _rank_edges_for_dir(edges, copy_spec.target_edge_dir if copy_spec.target_edge_dir != "corner" else "main")
        # Filter edges by requested zone_band if specified
        if copy_spec.zone_band in ("ground_fascia", "low_podium"):
            band_edges = [e for e in ranked_edges if e.is_podium]
            if band_edges:
                ranked_edges = band_edges
        elif copy_spec.zone_band in ("mid_body", "upper_body"):
            band_edges = [e for e in ranked_edges if not e.is_podium]
            if band_edges:
                ranked_edges = band_edges

        # Horizontal alignment candidate ratios
        if copy_spec.along_ratio is not None:
            align_ratios: Tuple[float, ...] = (float(copy_spec.along_ratio), 0.50, 0.28, 0.72)
        elif copy_spec.horizontal_align in ("left", "corner_left"):
            align_ratios = (0.18, 0.28, 0.38)
        elif copy_spec.horizontal_align in ("right", "corner_right"):
            align_ratios = (0.82, 0.72, 0.62)
        elif copy_spec.horizontal_align == "center":
            align_ratios = (0.50, 0.42, 0.58)
        else:
            align_ratios = (0.50, 0.28, 0.72, 0.18, 0.82)

        for edge in ranked_edges:
            if edge.z0 >= max_sign_z - 1.5:
                continue
            anchors, openings = self.zone_cache[edge.edge_id]
            if not anchors:
                continue

            if orient_t == "cantilever_vertical":
                # Projecting vertical blade sign: MUST anchor strictly onto a solid_pier or corner_pier!
                pier_zones = [az for az in anchors if az.zone_type in ("solid_pier", "corner_pier", "blank_wall")]
                if not pier_zones:
                    continue
                sh = {3: 5.4, 2: 3.8, 1: 2.6}[copy_spec.importance]
                sh = min(sh, max(2.2, (edge.z1 - edge.z0) * 0.72))
                desired_depth = {3: 1.55, 2: 1.25, 1: 0.95}[copy_spec.importance]
                proj_d = _max_safe_cantilever(edge, desired_depth)
                standoff = 0.34
                z_lo_lim = max(3.4, edge.z0 + 0.35)
                z_hi_lim = min(max_sign_z, edge.z1 - 0.25) - sh
                if z_hi_lim < z_lo_lim:
                    continue

                # Sample candidate pier centers and floor bands
                z_cands = list(np.linspace(z_lo_lim, z_hi_lim, max(2, int((z_hi_lim - z_lo_lim) / 2.8) + 1)))
                for az in pier_zones:
                    s_mid = round(0.5 * (az.s0 + az.s1), 3)
                    if s_mid < 0.22 or s_mid > edge.elen - 0.22:
                        continue
                    for z0_c in z_cands:
                        z0 = round(float(z0_c), 3)
                        z1 = round(z0 + sh, 3)
                        m_bot = _snap_mount_point(s_mid, z0 + 0.35, anchors, openings, max_ds=0.25, max_dz=0.45)
                        m_top = _snap_mount_point(s_mid, z1 - 0.35, anchors, openings, max_ds=0.25, max_dz=0.45)
                        if not (m_bot and m_top):
                            continue
                        mounts = [m_bot, m_top]
                        if sh >= 4.2:
                            m_mid = _snap_mount_point(s_mid, 0.5 * (z0 + z1), anchors, openings, max_ds=0.25, max_dz=0.45)
                            if m_mid:
                                mounts.append(m_mid)
                        body_sz = (s_mid - 0.14, s_mid + 0.14, z0, z1)
                        vr = validate_facade_anchor_and_overlap(anchors, openings, mounts, body_sz, "forbidden")
                        if not vr.ok:
                            continue
                        sp = _make_outward_box_2d(edge, s_mid, 0.42, 0.08, standoff + proj_d + 0.15)
                        if not self.occ.can_place(sp, z0 - 0.15, z1 + 0.15, priority=3):
                            continue
                        self.placed.append(
                            PlacedAttachment(
                                att_id=self._next_id("hk_vsign"),
                                kind="cantilever_vertical_sign",
                                edge_id=edge.edge_id,
                                s_center=s_mid,
                                width_m=0.22,
                                height_m=round(sh, 3),
                                z0=z0,
                                z1=z1,
                                standoff_m=standoff,
                                cantilever_depth_m=proj_d,
                                mount_points=mounts,
                                body_rect_sz=body_sz,
                                window_overlap_policy="forbidden",
                                sign_copy=copy_spec,
                            )
                        )
                        self.occ.register_poly(sp, z0 - 0.15, z1 + 0.15, "archpcg-facade", "cantilever_vertical_sign", priority=3)
                        return

            elif orient_t == "cantilever_horizontal":
                # Iconic HK street-projecting horizontal sign (projecting 2.0-3.4m perpendicular to wall!)
                pier_zones = [az for az in anchors if az.zone_type in ("solid_pier", "corner_pier", "blank_wall")]
                if not pier_zones:
                    continue
                sh = {3: 1.45, 2: 1.15, 1: 0.90}[copy_spec.importance]
                desired_depth = {3: 3.35, 2: 2.55, 1: 1.85}[copy_spec.importance]
                proj_d = _max_safe_cantilever(edge, desired_depth)
                if proj_d < 1.35:
                    continue
                standoff = 0.36
                # Strict street vehicular overhang clearance >= 4.2m
                z_lo_lim = max(4.2, edge.z0 + 0.35)
                z_hi_lim = min(max_sign_z, edge.z1 - 0.30) - sh
                if z_hi_lim < z_lo_lim:
                    continue

                z_cands = list(np.linspace(z_lo_lim, z_hi_lim, max(2, int((z_hi_lim - z_lo_lim) / 2.2) + 1)))
                for az in pier_zones:
                    s_mid = round(0.5 * (az.s0 + az.s1), 3)
                    if s_mid < 0.25 or s_mid > edge.elen - 0.25:
                        continue
                    for z0_c in z_cands:
                        z0 = round(float(z0_c), 3)
                        z1 = round(z0 + sh, 3)
                        # Truss anchors + upper tension cable anchor strictly on solid pier!
                        m_bot = _snap_mount_point(s_mid, z0 + 0.15, anchors, openings, max_ds=0.25, max_dz=0.45)
                        m_top = _snap_mount_point(s_mid, z1 - 0.15, anchors, openings, max_ds=0.25, max_dz=0.45)
                        m_tie = _snap_mount_point(s_mid, min(edge.z1 - 0.15, z1 + 0.85), anchors, openings, max_ds=0.35, max_dz=0.50)
                        if not (m_bot and m_top):
                            continue
                        mounts = [m_bot, m_top] + ([m_tie] if m_tie else [])
                        body_sz = (s_mid - 0.16, s_mid + 0.16, z0, z1)
                        vr = validate_facade_anchor_and_overlap(anchors, openings, mounts, body_sz, "forbidden")
                        if not vr.ok:
                            continue
                        sp = _make_outward_box_2d(edge, s_mid, 0.50, 0.08, standoff + proj_d + 0.20)
                        if not self.occ.can_place(sp, z0 - 0.20, z1 + 0.65, priority=3):
                            continue
                        self.placed.append(
                            PlacedAttachment(
                                att_id=self._next_id("hk_hsign"),
                                kind="cantilever_horizontal_sign",
                                edge_id=edge.edge_id,
                                s_center=s_mid,
                                width_m=0.26,
                                height_m=round(sh, 3),
                                z0=z0,
                                z1=z1,
                                standoff_m=standoff,
                                cantilever_depth_m=proj_d,
                                mount_points=mounts,
                                body_rect_sz=body_sz,
                                window_overlap_policy="forbidden",
                                sign_copy=copy_spec,
                            )
                        )
                        self.occ.register_poly(sp, z0 - 0.20, z1 + 0.65, "archpcg-facade", "cantilever_horizontal_sign", priority=3)
                        return

            else:
                # wall_horizontal: wall-parallel spanning signboard (proud of pilasters/beams at standoff=0.62m!)
                sw = min(edge.elen * 0.46, {3: 6.2, 2: 4.6, 1: 3.2}[copy_spec.importance] * copy_spec.scale)
                sh = min(1.85, max(0.95, sw * 0.30))
                if edge.elen < sw + 1.0:
                    continue
                z_lo_lim = max(3.6, edge.z0 + 0.30)
                z_hi_lim = min(max_sign_z, edge.z1 - 0.30) - sh
                if z_hi_lim < z_lo_lim:
                    continue

                if copy_spec.zone_band == "upper_body":
                    z_cands = [z_hi_lim, max(z_lo_lim, z_hi_lim - 3.6)]
                elif copy_spec.zone_band == "mid_body":
                    z_cands = [0.5 * (z_lo_lim + z_hi_lim), z_lo_lim, z_hi_lim]
                else:
                    z_cands = [z - sh * 0.5 for z in edge.floor_zs[1:-1] if z_lo_lim <= (z - sh * 0.5) <= z_hi_lim]
                    if not z_cands:
                        z_cands = list(np.linspace(z_lo_lim, z_hi_lim, 3))
                for z0_c in z_cands:
                    z0 = round(float(z0_c), 3)
                    z1 = round(z0 + sh, 3)
                    for ratio in align_ratios:
                        sc = max(sw * 0.5 + 0.45, min(edge.elen - sw * 0.5 - 0.45, edge.elen * ratio))
                        s0, s1 = round(sc - sw * 0.5, 3), round(sc + sw * 0.5, 3)
                        mounts = _find_bracket_mounts_for_span(s0, s1, z0, z1, anchors, openings)
                        if not mounts:
                            continue
                        vr = validate_facade_anchor_and_overlap(
                            anchors, openings, mounts, (s0, s1, z0, z1), "avoid_critical_window"
                        )
                        if not vr.ok:
                            continue
                        sp = _make_outward_box_2d(edge, sc, sw + 0.15, 0.08, 0.86)
                        if not self.occ.can_place(sp, z0 - 0.10, z1 + 0.10, priority=3):
                            continue
                        self.placed.append(
                            PlacedAttachment(
                                att_id=self._next_id("wsign"),
                                kind="wall_horizontal_sign",
                                edge_id=edge.edge_id,
                                s_center=round(sc, 3),
                                width_m=round(sw, 3),
                                height_m=round(sh, 3),
                                z0=z0,
                                z1=z1,
                                standoff_m=0.62,
                                mount_points=mounts,
                                body_rect_sz=(s0, s1, z0, z1),
                                window_overlap_policy="avoid_critical_window",
                                sign_copy=copy_spec,
                            )
                        )
                        self.occ.register_poly(sp, z0 - 0.10, z1 + 0.10, "archpcg-facade", "wall_horizontal_sign", priority=3)
                        return

        self.rejected_count += 1

    def _solve_canopies(self, edges: Sequence[FacadeEdgeIR], plan: FacadeDecorPlan) -> None:
        # Place sleek entrance/storefront canopy on main podium edge above ground door/fascia clearance
        podium_main = [e for e in edges if e.is_podium and e.is_main and not e.is_corridor]
        for edge in podium_main[:1]:
            if len(edge.floor_zs) < 2 or edge.elen < 5.0:
                continue
            anchors, openings = self.zone_cache[edge.edge_id]
            z_can = round(max(3.35, edge.floor_zs[1] - 0.22), 3)
            cw = min(edge.elen * 0.65, 10.0)
            sc = edge.elen * 0.5
            s0, s1 = round(sc - cw * 0.5, 3), round(sc + cw * 0.5, 3)
            depth = _max_safe_cantilever(edge, 1.85 if plan.preset == "commercial_mall" else 1.35)
            mounts = _find_bracket_mounts_for_span(s0, s1, z_can - 0.15, z_can + 0.15, anchors, openings)
            if not mounts:
                continue
            body_sz = (s0, s1, round(z_can - 0.11, 3), round(z_can + 0.11, 3))
            if not validate_facade_anchor_and_overlap(anchors, openings, mounts, body_sz, "span_only_non_anchor").ok:
                continue
            sp = _make_outward_box_2d(edge, sc, cw + 0.1, 0.08, depth + 0.15)
            # Canopies intentionally shelter main entrances above pedestrian head clearance (>= 3.2m)
            if not self.occ.can_place(
                sp, z_can - 0.20, z_can + 0.30, priority=3, ignore_tags=("main_entrance", "main_entrance_clear", "main_entrance_clearance")
            ):
                continue
            self.placed.append(
                PlacedAttachment(
                    att_id=self._next_id("canopy"),
                    kind="storefront_canopy",
                    edge_id=edge.edge_id,
                    s_center=round(sc, 3),
                    width_m=round(cw, 3),
                    height_m=0.22,
                    z0=round(z_can - 0.11, 3),
                    z1=round(z_can + 0.11, 3),
                    standoff_m=0.05,
                    cantilever_depth_m=depth,
                    mount_points=mounts,
                    body_rect_sz=body_sz,
                    window_overlap_policy="span_only_non_anchor",
                    color_hex=plan.led_strips.color_hex,
                )
            )
            self.occ.register_poly(sp, z_can - 0.20, z_can + 0.30, "archpcg-facade", "storefront_canopy", priority=3)

    def _solve_hanging_lanterns(self, edges: Sequence[FacadeEdgeIR], plan: FacadeDecorPlan) -> None:
        oscl = float(plan.ornament_scale)
        for edge in [e for e in edges if e.is_podium and e.is_main][:2]:
            if len(edge.floor_zs) < 2 or edge.elen < 4.0:
                continue
            z_hang = min(edge.floor_zs[1] - 0.35, 3.45)
            s0, s1 = 0.8, edge.elen - 0.8
            if s1 - s0 < 2.4:
                continue
            anchors, openings = self.zone_cache[edge.edge_id]
            mounts = _find_bracket_mounts_for_span(s0, s1, z_hang, z_hang + 0.30, anchors, openings)
            if not mounts:
                continue
            lh = round(0.62 * oscl, 3)
            body_sz = (round(s0, 3), round(s1, 3), round(z_hang - lh, 3), round(z_hang, 3))
            if not validate_facade_anchor_and_overlap(anchors, openings, mounts, body_sz, "span_only_non_anchor").ok:
                continue
            self.placed.append(
                PlacedAttachment(
                    att_id=self._next_id("lanterns"),
                    kind="hanging_lantern_row",
                    edge_id=edge.edge_id,
                    s_center=round(0.5 * (s0 + s1), 3),
                    width_m=round(s1 - s0, 3),
                    height_m=lh,
                    z0=round(z_hang - lh, 3),
                    z1=round(z_hang, 3),
                    standoff_m=0.65,
                    mount_points=mounts,
                    body_rect_sz=body_sz,
                    window_overlap_policy="span_only_non_anchor",
                    color_hex="#FF5A36",
                    secondary_color_hex="#FFD166",
                    meta={"scale": oscl},
                )
            )

    def _solve_led_strips(self, edges: Sequence[FacadeEdgeIR], plan: FacadeDecorPlan) -> None:
        ls = plan.led_strips
        top_z = max(e.z1 for e in edges)
        for edge in edges:
            anchors, openings = self.zone_cache[edge.edge_id]
            # 1. Vertical corner LED strips along corner_pier (never over windows!)
            if ls.corner_verticals and (edge.is_main or plan.preset in ("commercial_mall", "corporate_landmark")):
                for side_idx, s_pos in enumerate((0.12, edge.elen - 0.12)):
                    z0, z1 = round(edge.z0 + 0.25, 3), round(edge.z1 - 0.20, 3)
                    if z1 - z0 < 2.2:
                        continue
                    mp0 = _snap_mount_point(s_pos, z0 + 0.2, anchors, openings, max_ds=0.25, max_dz=0.4)
                    mp1 = _snap_mount_point(s_pos, z1 - 0.2, anchors, openings, max_ds=0.25, max_dz=0.4)
                    if mp0 and mp1:
                        body_sz = (round(mp0[0] - 0.05, 3), round(mp0[0] + 0.05, 3), z0, z1)
                        if not validate_facade_anchor_and_overlap(anchors, openings, [mp0, mp1], body_sz, "forbidden").ok:
                            continue
                        self.placed.append(
                            PlacedAttachment(
                                att_id=self._next_id("led_v"),
                                kind="led_corner_vertical",
                                edge_id=edge.edge_id,
                                s_center=round(mp0[0], 3),
                                width_m=0.12,
                                height_m=round(z1 - z0, 3),
                                z0=z0,
                                z1=z1,
                                standoff_m=0.24,
                                mount_points=[mp0, mp1],
                                body_rect_sz=body_sz,
                                window_overlap_policy="forbidden",
                                color_hex=ls.color_hex if side_idx == 0 else ls.secondary_color_hex,
                            )
                        )

            # 2. Horizontal spandrel LED belts along floor slabs (mounts on corners/spandrels; may span curtain-wall mullions)
            if ls.spandrel_belts and len(edge.floor_zs) >= 2:
                for fi in range(1, len(edge.floor_zs) - 1, ls.belt_every_n_floors):
                    zf = round(float(edge.floor_zs[fi]), 3)
                    s0, s1 = 0.25, round(edge.elen - 0.25, 3)
                    mp0 = _snap_mount_point(s0 + 0.1, zf, anchors, openings, max_ds=0.4, max_dz=0.3)
                    mp1 = _snap_mount_point(s1 - 0.1, zf, anchors, openings, max_ds=0.4, max_dz=0.3)
                    if mp0 and mp1:
                        body_sz = (s0, s1, round(zf - 0.05, 3), round(zf + 0.05, 3))
                        if not validate_facade_anchor_and_overlap(anchors, openings, [mp0, mp1], body_sz, "span_only_non_anchor").ok:
                            continue
                        self.placed.append(
                            PlacedAttachment(
                                att_id=self._next_id("led_belt"),
                                kind="led_spandrel_belt",
                                edge_id=edge.edge_id,
                                s_center=round(0.5 * (s0 + s1), 3),
                                width_m=round(s1 - s0, 3),
                                height_m=0.10,
                                z0=round(zf - 0.05, 3),
                                z1=round(zf + 0.05, 3),
                                standoff_m=0.16,
                                mount_points=[mp0, mp1],
                                body_rect_sz=body_sz,
                                window_overlap_policy="span_only_non_anchor",
                                color_hex=ls.secondary_color_hex if fi % 2 == 0 else ls.color_hex,
                            )
                        )

            # 3. Parapet crown LED halo around top tier edges
            if ls.parapet_crown and abs(edge.z1 - top_z) <= 0.35:
                s0, s1 = 0.15, round(edge.elen - 0.15, 3)
                zc = round(edge.z1 + 0.85, 3)
                mp0 = _snap_mount_point(s0 + 0.2, edge.z1 - 0.15, anchors, openings, max_ds=0.4, max_dz=0.5)
                mp1 = _snap_mount_point(s1 - 0.2, edge.z1 - 0.15, anchors, openings, max_ds=0.4, max_dz=0.5)
                if mp0 and mp1:
                    body_sz = (s0, s1, round(zc - 0.07, 3), round(zc + 0.07, 3))
                    if not validate_facade_anchor_and_overlap(anchors, openings, [mp0, mp1], body_sz, "span_only_non_anchor").ok:
                        continue
                    self.placed.append(
                        PlacedAttachment(
                            att_id=self._next_id("led_crown"),
                            kind="led_parapet_crown",
                            edge_id=edge.edge_id,
                            s_center=round(0.5 * (s0 + s1), 3),
                            width_m=round(s1 - s0, 3),
                            height_m=0.14,
                            z0=round(zc - 0.07, 3),
                            z1=round(zc + 0.07, 3),
                            standoff_m=0.18,
                            mount_points=[mp0, mp1],
                            body_rect_sz=body_sz,
                            window_overlap_policy="span_only_non_anchor",
                            color_hex=ls.color_hex,
                        )
                    )

    def _solve_crown_logo(self, edges: Sequence[FacadeEdgeIR], plan: FacadeDecorPlan) -> None:
        top_z = max(e.z1 for e in edges)
        top_main = sorted(
            [e for e in edges if abs(e.z1 - top_z) <= 0.35 and e.elen >= 6.0],
            key=lambda e: (0 if e.is_main else 1, -e.elen),
        )
        if not top_main:
            return
        edge = top_main[0]
        anchors, openings = self.zone_cache[edge.edge_id]
        lw = min(edge.elen * 0.52, 8.8)
        lh = min(2.1, max(1.25, self.ctx.profile.total_height_m * 0.06))
        sc = edge.elen * 0.5
        s0, s1 = round(sc - lw * 0.5, 3), round(sc + lw * 0.5, 3)
        z0 = round(edge.z1 + 0.95, 3)
        z1 = round(z0 + lh, 3)
        mp0 = _snap_mount_point(s0 + 0.3, edge.z1 + 0.3, anchors, openings, max_ds=0.6, max_dz=0.8)
        mp1 = _snap_mount_point(s1 - 0.3, edge.z1 + 0.3, anchors, openings, max_ds=0.6, max_dz=0.8)
        if not (mp0 and mp1):
            return
        cs = SignCopySpec(
            title=str(plan.crown_logo_text),
            subtitle="",
            category="crown",
            orientation="crown_logo",
            style="mall_luxury_gold" if plan.preset != "hk_neon_street" else "hk_neon_gold_red",
            bg_hex="#141822",
            fg_hex=plan.crown_logo_hex,
            accent_hex=plan.crown_logo_hex,
            neon_border=True,
            importance=3,
        )
        self.placed.append(
            PlacedAttachment(
                att_id=self._next_id("crown"),
                kind="crown_logo",
                edge_id=edge.edge_id,
                s_center=round(sc, 3),
                width_m=round(lw, 3),
                height_m=round(lh, 3),
                z0=z0,
                z1=z1,
                standoff_m=0.22,
                mount_points=[mp0, mp1],
                body_rect_sz=(s0, s1, z0, z1),
                window_overlap_policy="forbidden",
                sign_copy=cs,
            )
        )

    def _solve_ac_pipe_stacks(self, edges: Sequence[FacadeEdgeIR]) -> None:
        side_edges = [e for e in edges if (not e.is_main) and (not e.is_podium) and e.elen >= 4.0]
        if not side_edges:
            side_edges = [e for e in edges if (not e.is_podium) and e.elen >= 6.0]
        for edge in side_edges[:2]:
            anchors, openings = self.zone_cache[edge.edge_id]
            piers = [az for az in anchors if az.zone_type == "solid_pier" and (az.s1 - az.s0) >= 0.45]
            if not piers:
                continue
            az = piers[len(piers) // 2]
            sc = round(0.5 * (az.s0 + az.s1), 3)
            z0 = round(max(3.6, edge.z0 + 0.35), 3)
            z1 = round(edge.z1 - 0.35, 3)
            if z1 - z0 < 3.0:
                continue
            mp0 = _snap_mount_point(sc, z0 + 0.3, anchors, openings, max_ds=0.2, max_dz=0.3)
            mp1 = _snap_mount_point(sc, z1 - 0.3, anchors, openings, max_ds=0.2, max_dz=0.3)
            if not (mp0 and mp1):
                continue
            sp = _make_outward_box_2d(edge, sc, 0.95, 0.05, 0.62)
            if not self.occ.can_place(sp, z0, z1, priority=3):
                continue
            self.placed.append(
                PlacedAttachment(
                    att_id=self._next_id("ac_stack"),
                    kind="ac_pipe_stack",
                    edge_id=edge.edge_id,
                    s_center=sc,
                    width_m=0.88,
                    height_m=round(z1 - z0, 3),
                    z0=z0,
                    z1=z1,
                    standoff_m=0.28,
                    mount_points=[mp0, mp1],
                    body_rect_sz=(round(sc - 0.44, 3), round(sc + 0.44, 3), z0, z1),
                    window_overlap_policy="forbidden",
                    meta={"floor_zs": list(edge.floor_zs)},
                )
            )
            self.occ.register_poly(sp, z0, z1, "archpcg-facade", "ac_pipe_stack", priority=3)

    def _solve_medallion_sculpture(self, edges: Sequence[FacadeEdgeIR], plan: FacadeDecorPlan) -> None:
        """Place a giant illuminated festive/luxury star-medallion & garland sculpture on the main upper facade."""
        cand_edges = _rank_edges_for_dir([e for e in edges if not e.is_podium] or list(edges), "main")
        for edge in cand_edges[:2]:
            th = edge.z1 - edge.z0
            if edge.elen < 7.5 or th < 4.5:
                continue
            anchors, openings = self.zone_cache[edge.edge_id]
            mh = min(th * 0.84, max(5.2, min(11.5, edge.elen * 0.56)))
            mw = min(edge.elen * 0.78, max(6.4, mh * 1.25))
            z0 = round(max(3.8, edge.z0 + 0.18), 3)
            z1 = round(min(edge.z1 - 0.18, z0 + mh), 3)
            if z1 - z0 < 4.0:
                continue
            sc = round(edge.elen * 0.5, 3)
            s0 = round(max(0.45, sc - mw * 0.5), 3)
            s1 = round(min(edge.elen - 0.45, sc + mw * 0.5), 3)
            mounts = _find_bracket_mounts_for_span(s0, s1, z0, z1, anchors, openings, min_mounts=2)
            if not mounts:
                continue
            body_sz = (s0, s1, z0, z1)
            vr = validate_facade_anchor_and_overlap(anchors, openings, mounts, body_sz, "span_only_non_anchor")
            if not vr.ok:
                # If centered overlaps a fire rescue window, try slightly shifted left/right
                placed_alt = False
                for r_try in (0.35, 0.65):
                    sc2 = round(max(mw * 0.45 + 0.4, min(edge.elen - mw * 0.45 - 0.4, edge.elen * r_try)), 3)
                    s0_2, s1_2 = round(sc2 - mw * 0.42, 3), round(sc2 + mw * 0.42, 3)
                    m2 = _find_bracket_mounts_for_span(s0_2, s1_2, z0, z1, anchors, openings, min_mounts=2)
                    if m2 and validate_facade_anchor_and_overlap(anchors, openings, m2, (s0_2, s1_2, z0, z1), "span_only_non_anchor").ok:
                        sc, s0, s1, mounts, body_sz = sc2, s0_2, s1_2, m2, (s0_2, s1_2, z0, z1)
                        placed_alt = True
                        break
                if not placed_alt:
                    continue
            sp = _make_outward_box_2d(edge, sc, (s1 - s0) + 0.2, 0.12, 0.92)
            if not self.occ.can_place(sp, z0, z1, priority=2):
                continue
            self.placed.append(
                PlacedAttachment(
                    att_id=self._next_id("medallion"),
                    kind="facade_medallion_sculpture",
                    edge_id=edge.edge_id,
                    s_center=sc,
                    width_m=round(s1 - s0, 3),
                    height_m=round(z1 - z0, 3),
                    z0=z0,
                    z1=z1,
                    standoff_m=0.64,
                    mount_points=mounts,
                    body_rect_sz=body_sz,
                    window_overlap_policy="span_only_non_anchor",
                    color_hex=plan.medallion_primary_hex,
                    secondary_color_hex=plan.medallion_core_hex,
                )
            )
            self.occ.register_poly(sp, z0, z1, "archpcg-facade", "facade_medallion_sculpture", priority=2)
            return

    def _solve_window_planters(self, edges: Sequence[FacadeEdgeIR], plan: FacadeDecorPlan) -> None:
        """Place greenery & festive bauble planter boxes strictly on solid sill spandrels below windows."""
        target_edges = [e for e in edges if (e.is_main or plan.preset == "festive_luxury") and not e.is_podium]
        if not target_edges:
            target_edges = [e for e in edges if e.is_main]
        placed_cnt = 0
        oscl = float(plan.ornament_scale)
        for edge in target_edges:
            anchors, openings = self.zone_cache[edge.edge_id]
            win_ops = [op for op in openings if op.kind == "window" and (op.s1 - op.s0) >= 0.85]
            for op in win_ops:
                if placed_cnt >= 28:
                    return
                # Mount strictly on the sill spandrel BELOW op.z0 (bolder scale for street-level visibility!)
                pz1 = round(op.z0 - 0.04, 3)
                pz0 = round(max(edge.z0 + 0.05, pz1 - min(0.52, 0.38 * oscl)), 3)
                if pz1 - pz0 < 0.20:
                    continue
                pw = round(min(2.6, max(0.95, (op.s1 - op.s0) * 0.90)), 3)
                sc = round(0.5 * (op.s0 + op.s1), 3)
                ps0, ps1 = round(sc - pw * 0.5, 3), round(sc + pw * 0.5, 3)
                zm = round(0.5 * (pz0 + pz1), 3)
                mp_l = _snap_mount_point(ps0 + 0.15, zm, anchors, openings, max_ds=0.30, max_dz=0.14)
                mp_r = _snap_mount_point(ps1 - 0.15, zm, anchors, openings, max_ds=0.30, max_dz=0.14)
                if not (mp_l and mp_r):
                    continue
                body_sz = (ps0, ps1, pz0, pz1)
                if not validate_facade_anchor_and_overlap(anchors, openings, [mp_l, mp_r], body_sz, "forbidden").ok:
                    continue
                sp = _make_outward_box_2d(edge, sc, pw + 0.08, 0.04, 0.58 * oscl)
                if not self.occ.can_place(sp, pz0, pz1 + 0.32 * oscl, priority=3):
                    continue
                self.placed.append(
                    PlacedAttachment(
                        att_id=self._next_id("planter"),
                        kind="window_planter_box",
                        edge_id=edge.edge_id,
                        s_center=sc,
                        width_m=pw,
                        height_m=round(pz1 - pz0, 3),
                        z0=pz0,
                        z1=pz1,
                        standoff_m=0.06,
                        mount_points=[mp_l, mp_r],
                        body_rect_sz=body_sz,
                        window_overlap_policy="forbidden",
                        color_hex="#D91E2A" if plan.window_planter_festive_baubles else "#F472B6",
                        secondary_color_hex="#FFE08A",
                        meta={"festive_baubles": bool(plan.window_planter_festive_baubles), "scale": oscl},
                    )
                )
                self.occ.register_poly(sp, pz0, pz1 + 0.32 * oscl, "archpcg-facade", "window_planter_box", priority=3)
                placed_cnt += 1

    def _solve_icicle_lights(self, edges: Sequence[FacadeEdgeIR], plan: FacadeDecorPlan) -> None:
        """Drape cascading icicle/curtain fairy light strings along podium cornices & main floor ledges."""
        oscl = float(plan.ornament_scale)
        cand_edges = [e for e in edges if e.is_main or plan.preset == "festive_luxury"]
        for edge in cand_edges:
            if edge.elen < 3.6:
                continue
            anchors, openings = self.zone_cache[edge.edge_id]
            z_lines: List[float] = []
            if edge.is_podium:
                z_lines.append(round(edge.z1 - 0.12, 3))
            elif len(edge.floor_zs) >= 2:
                z_lines.append(round(edge.floor_zs[-1] - 0.15, 3))
                if len(edge.floor_zs) >= 4:
                    z_lines.append(round(edge.floor_zs[len(edge.floor_zs) // 2] - 0.12, 3))

            for z_top in z_lines:
                drop_h = round(min(1.55, 1.05 * oscl), 3)
                z0 = round(z_top - drop_h, 3)
                if z0 < 2.55:
                    continue
                s0, s1 = 0.35, round(edge.elen - 0.35, 3)
                mp0 = _snap_mount_point(s0 + 0.1, z_top, anchors, openings, max_ds=0.45, max_dz=0.35)
                mp1 = _snap_mount_point(s1 - 0.1, z_top, anchors, openings, max_ds=0.45, max_dz=0.35)
                if not (mp0 and mp1):
                    continue
                body_sz = (s0, s1, round(z_top - 0.12, 3), z_top)
                if not validate_facade_anchor_and_overlap(anchors, openings, [mp0, mp1], body_sz, "span_only_non_anchor").ok:
                    continue
                self.placed.append(
                    PlacedAttachment(
                        att_id=self._next_id("icicle"),
                        kind="icicle_light_curtain",
                        edge_id=edge.edge_id,
                        s_center=round(0.5 * (s0 + s1), 3),
                        width_m=round(s1 - s0, 3),
                        height_m=round(0.42 * oscl, 3) if edge.is_podium else drop_h,
                        z0=round(z_top - (0.42 * oscl if edge.is_podium else drop_h), 3),
                        z1=z_top,
                        standoff_m=0.72 if edge.is_podium else 0.62,
                        mount_points=[mp0, mp1],
                        body_rect_sz=body_sz,
                        window_overlap_policy="span_only_non_anchor",
                        color_hex=plan.icicle_light_hex,
                        meta={"scale": oscl},
                    )
                )

    def _solve_vertical_banners(self, edges: Sequence[FacadeEdgeIR], plan: FacadeDecorPlan) -> None:
        """Hang double-pole vertical fabric street banners anchored strictly to solid piers."""
        oscl = float(plan.ornament_scale)
        copies = plan.sign_copies or []
        if not copies:
            return
        cand_edges = [e for e in edges if e.is_main or plan.preset in ("festive_luxury", "commercial_mall")]
        placed_cnt = 0
        for edge in cand_edges:
            if edge.is_podium or (edge.z1 - edge.z0) < 3.6:
                continue
            anchors, openings = self.zone_cache[edge.edge_id]
            piers = [az for az in anchors if az.zone_type in ("solid_pier", "corner_pier") and (az.s1 - az.s0) >= 0.35]
            bh = min(4.2, (edge.z1 - edge.z0) * 0.58 * oscl)
            z0 = round(max(4.0, edge.z0 + 0.6), 3)
            z1 = round(min(edge.z1 - 0.5, z0 + bh), 3)
            if z1 - z0 < 2.0:
                continue
            for p_idx, az in enumerate(piers):
                if placed_cnt >= 6:
                    return
                if p_idx % 2 == 1:
                    continue
                sc = round(0.5 * (az.s0 + az.s1), 3)
                mp0 = _snap_mount_point(sc, z0 + 0.12, anchors, openings, max_ds=0.25, max_dz=0.35)
                mp1 = _snap_mount_point(sc, z1 - 0.12, anchors, openings, max_ds=0.25, max_dz=0.35)
                if not (mp0 and mp1):
                    continue
                body_sz = (round(sc - 0.08, 3), round(sc + 0.08, 3), z0, z1)
                if not validate_facade_anchor_and_overlap(anchors, openings, [mp0, mp1], body_sz, "forbidden").ok:
                    continue
                proj_d = _max_safe_cantilever(edge, 1.05 * oscl)
                sp = _make_outward_box_2d(edge, sc, 0.28, 0.06, 0.22 + proj_d + 0.12)
                if not self.occ.can_place(sp, z0 - 0.1, z1 + 0.1, priority=3):
                    continue
                cs = copies[placed_cnt % len(copies)].model_copy(update={"orientation": "cantilever_vertical"})
                self.placed.append(
                    PlacedAttachment(
                        att_id=self._next_id("banner"),
                        kind="vertical_banner_flag",
                        edge_id=edge.edge_id,
                        s_center=sc,
                        width_m=0.06,
                        height_m=round(z1 - z0, 3),
                        z0=z0,
                        z1=z1,
                        standoff_m=0.22,
                        cantilever_depth_m=proj_d,
                        mount_points=[mp0, mp1],
                        body_rect_sz=body_sz,
                        window_overlap_policy="forbidden",
                        sign_copy=cs,
                    )
                )
                self.occ.register_poly(sp, z0 - 0.1, z1 + 0.1, "archpcg-facade", "vertical_banner_flag", priority=3)
                placed_cnt += 1
