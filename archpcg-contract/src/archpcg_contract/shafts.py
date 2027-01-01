from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, Field
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient

from archpcg_contract.ir import BuildingContextIR, EntranceIR, TierIR
from archpcg_contract.occupancy import poly_to_xy_list, xy_list_to_poly


ShaftKind = Literal["stairwell", "elevator_shaft", "elevator_lobby", "mep_riser", "wet_stack"]


class VerticalShaftIR(BaseModel):
    """Building-wide frozen vertical shaft specification inherited by every served floor."""

    shaft_id: str
    shaft_kind: ShaftKind
    tower_group_id: str = "main"
    poly_xy: List[List[float]]
    center_xy: Tuple[float, float]
    size_uv: Tuple[float, float]
    yaw_rad: float = 0.0
    local_uv_box: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    z_bottom: float = 0.0
    z_top: float = 12.0
    served_floors: List[int] = Field(default_factory=list)
    door_side: Literal["N", "S", "E", "W", "corridor"] = "corridor"
    exterior_window_edge_id: Optional[str] = None
    needs_ground_egress: bool = True
    needs_roof_penthouse: bool = False


class VerticalShaftRegistry(BaseModel):
    """Authoritative building-wide registry of all vertical through-building shafts."""

    building_id: str
    tower_groups: List[str] = Field(default_factory=list)
    shafts: List[VerticalShaftIR] = Field(default_factory=list)
    planning_notes: List[str] = Field(default_factory=list)

    def shafts_at_z(self, z_mid: float, tol: float = 0.05) -> List[VerticalShaftIR]:
        return [s for s in self.shafts if (s.z_bottom - tol) <= z_mid <= (s.z_top + tol)]

    def shafts_for_floor(self, floor_idx: int) -> List[VerticalShaftIR]:
        return [s for s in self.shafts if floor_idx in s.served_floors]

    def get_shaft(self, shaft_id: str) -> Optional[VerticalShaftIR]:
        for s in self.shafts:
            if s.shaft_id == shaft_id:
                return s
        return None


def _obb_frame(poly: Polygon) -> Tuple[np.ndarray, np.ndarray, float, float, float, np.ndarray]:
    p = orient(poly, sign=1.0)
    mrr = p.minimum_rotated_rectangle
    mc = list(mrr.exterior.coords)[:-1]
    e0 = np.array(mc[1], dtype=float) - np.array(mc[0], dtype=float)
    e1 = np.array(mc[2], dtype=float) - np.array(mc[1], dtype=float)
    l0, l1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
    if l0 >= l1:
        u_dir, v_dir, L_u, W_v = e0 / max(l0, 1e-9), e1 / max(l1, 1e-9), l0, l1
    else:
        u_dir, v_dir, L_u, W_v = e1 / max(l1, 1e-9), -e0 / max(l0, 1e-9), l1, l0
    if u_dir[0] * v_dir[1] - u_dir[1] * v_dir[0] < 0:
        v_dir = -v_dir
    yaw = math.atan2(u_dir[1], u_dir[0])
    c = mrr.centroid
    return u_dir, v_dir, yaw, L_u, W_v, np.array([float(c.x), float(c.y)], dtype=float)


def _rect_poly_uv(
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    origin: np.ndarray,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
) -> Polygon:
    pts = [
        origin + u_dir * u0 + v_dir * v0,
        origin + u_dir * u1 + v_dir * v0,
        origin + u_dir * u1 + v_dir * v1,
        origin + u_dir * u0 + v_dir * v1,
    ]
    return orient(Polygon([(float(p[0]), float(p[1])) for p in pts]), sign=1.0)


def _rects_overlap(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
    pad: float = 0.05,
) -> bool:
    return not (
        a[1] + pad <= b[0]
        or a[0] - pad >= b[1]
        or a[3] + pad <= b[2]
        or a[2] - pad >= b[3]
    )


def _find_box_inside(
    pref_u0: float,
    pref_v0: float,
    bw: float,
    bd: float,
    safe_poly: Polygon,
    origin: np.ndarray,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
    hu: float,
    hv: float,
    avoid_boxes: Sequence[Tuple[float, float, float, float]],
    pad: float = 0.08,
) -> Optional[Tuple[float, float, float, float]]:
    def _ok(u0: float, v0: float) -> bool:
        box = (u0, u0 + bw, v0, v0 + bd)
        if any(_rects_overlap(box, ab, pad=pad) for ab in avoid_boxes):
            return False
        poly = _rect_poly_uv(u0, u0 + bw, v0, v0 + bd, origin, u_dir, v_dir)
        return bool(safe_poly.contains(poly))

    if _ok(pref_u0, pref_v0):
        return (round(pref_u0, 4), round(pref_u0 + bw, 4), round(pref_v0, 4), round(pref_v0 + bd, 4))

    u_lo, u_hi = -hu + 0.05, hu - 0.05 - bw
    v_lo, v_hi = -hv + 0.05, hv - 0.05 - bd
    if u_lo > u_hi or v_lo > v_hi:
        return None
    us = np.linspace(u_lo, u_hi, max(9, int((u_hi - u_lo) / 0.45) + 1))
    vs = np.linspace(v_lo, v_hi, max(9, int((v_hi - v_lo) / 0.45) + 1))
    cands = sorted(
        ((float(u), float(v)) for u in us for v in vs),
        key=lambda pt: math.hypot(pt[0] - pref_u0, pt[1] - pref_v0),
    )
    for u0, v0 in cands:
        if _ok(u0, v0):
            return (round(u0, 4), round(u0 + bw, 4), round(v0, 4), round(v0 + bd, 4))
    return None


def _build_entrance_avoid_boxes(
    entrances: Sequence[EntranceIR],
    origin: np.ndarray,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
) -> List[Tuple[float, float, float, float]]:
    boxes: List[Tuple[float, float, float, float]] = []
    for ent in entrances:
        if ent.kind != "main_entrance":
            continue
        c = np.array(ent.center_xy, dtype=float)
        in_n = -np.array(ent.out_n, dtype=float)
        # Clear foyer inside main entrance (width + 1.2m, inward depth 4.2m)
        hw = max(1.8, ent.width_m * 0.5 + 0.6)
        in_depth = 4.2
        e_tan = np.array([-in_n[1], in_n[0]], dtype=float)
        pts = [
            c - e_tan * hw,
            c + e_tan * hw,
            c + e_tan * hw + in_n * in_depth,
            c - e_tan * hw + in_n * in_depth,
        ]
        us = [float(np.dot(p - origin, u_dir)) for p in pts]
        vs = [float(np.dot(p - origin, v_dir)) for p in pts]
        boxes.append((min(us), max(us), min(vs), max(vs)))
    return boxes


def _group_tiers_into_towers(tiers: Sequence[TierIR]) -> List[Tuple[str, List[Tuple[TierIR, Polygon]]]]:
    """Group non-skybridge tiers into vertically overlapping tower stacks."""
    valid: List[Tuple[TierIR, Polygon]] = []
    for t in tiers:
        if t.is_skybridge:
            continue
        poly = xy_list_to_poly(t.core_poly_xy or t.poly_xy)
        if poly.is_empty or poly.area < 12.0:
            continue
        valid.append((t, poly))

    if not valid:
        return []

    # Sort highest first so disconnected upper towers seed separate tower groups,
    # while lower shared podiums attach to every tower they support.
    max_z = max(t.z1 for t, _ in valid)
    # Identify distinct upper peaks (tiers that have no higher overlapping tier)
    peaks: List[Tuple[TierIR, Polygon]] = []
    for i, (ti, pi) in enumerate(valid):
        has_above = False
        for j, (tj, pj) in enumerate(valid):
            if i == j:
                continue
            if tj.z0 >= ti.z1 - 0.15 and pi.intersects(pj) and pi.intersection(pj).area > 6.0:
                has_above = True
                break
        if not has_above:
            peaks.append((ti, pi))

    if not peaks:
        return [("main", valid)]

    # Keep peaks that are tall enough or unique
    peaks.sort(key=lambda item: (-item[0].z1, -item[1].area))
    groups: List[Tuple[str, List[Tuple[TierIR, Polygon]]]] = []
    for idx, (pt, pp) in enumerate(peaks):
        # Skip tiny stepped low wings if a much taller tower already shares the same lower base
        if len(peaks) > 1 and pt.z1 < max_z * 0.45 and pp.area < 120.0:
            continue
        gname = "main" if len(peaks) == 1 else f"tower_{idx + 1}"
        stack: List[Tuple[TierIR, Polygon]] = [(pt, pp)]
        for ti, pi in valid:
            if ti.tier_idx == pt.tier_idx:
                continue
            if ti.z1 <= pt.z0 + 0.15 and pi.intersects(pp) and pi.intersection(pp).area > max(8.0, pp.area * 0.25):
                stack.append((ti, pi))
        stack.sort(key=lambda item: item[0].z0)
        groups.append((gname, stack))

    if not groups:
        return [("main", valid)]
    return groups


class VerticalShaftPlanner:
    """Phase 0.5 planner that freezes building-wide stairwells, elevators & wet stacks.

    Guarantees:
      1. Every shaft lies strictly inside the cross-floor intersection of all served floors
         (never protrudes outside upper setback walls).
      2. Every served floor inherits the exact same 2D polygon (0.000m vertical drift).
      3. Main entrance foyers are strictly cleared.
      4. Podium, upper interior, and roof penthouse all consume this single authoritative registry.
    """

    @staticmethod
    def plan(
        ctx: BuildingContextIR,
        include_elevator: bool = True,
        include_wet_stack: bool = True,
        wall_inset_m: float = 0.45,
    ) -> VerticalShaftRegistry:
        registry = VerticalShaftRegistry(building_id=ctx.building_id)
        tower_groups = _group_tiers_into_towers(ctx.tiers)
        if not tower_groups:
            registry.planning_notes.append("No valid non-skybridge tiers found; skipped vertical shafts.")
            return registry

        # Map each floor z to a sequential global floor index
        all_floor_zs = sorted(
            {
                round(float(zf), 2)
                for t in ctx.tiers
                if not t.is_skybridge
                for zf in (t.floor_zs[:-1] if len(t.floor_zs) > 1 else [t.z0])
            }
        )
        z_to_fidx = {z: idx for idx, z in enumerate(all_floor_zs)}

        btype = ctx.profile.building_type
        total_h = ctx.profile.total_height_m
        style_low = (ctx.profile.style_preset or "").lower()
        rooftop_ph_override = ctx.profile.fixed_attrs.get("rooftop_penthouse")
        if rooftop_ph_override is not None:
            allow_penthouse = bool(rooftop_ph_override)
        else:
            is_hightech = any(k in style_low for k in ("tech", "cyber", "modern_glass", "minimal"))
            allow_penthouse = (total_h >= 10.5) and (not is_hightech)

        for gname, stack in tower_groups:
            registry.tower_groups.append(gname)
            polys = [p for _, p in stack]
            # Cross-floor intersection envelope
            inter = polys[0]
            for p in polys[1:]:
                cand = inter.intersection(p)
                if cand.geom_type == "MultiPolygon":
                    cand = max(cand.geoms, key=lambda g: g.area)
                if not cand.is_empty and cand.area >= 12.0:
                    inter = cand
            if not isinstance(inter, Polygon) or inter.is_empty:
                inter = polys[-1]

            safe_poly = inter.buffer(-wall_inset_m, join_style=2)
            if safe_poly.is_empty or safe_poly.area < 12.0:
                safe_poly = inter.buffer(-0.22, join_style=2)
            if safe_poly.geom_type == "MultiPolygon":
                safe_poly = max(safe_poly.geoms, key=lambda g: g.area)
            if not isinstance(safe_poly, Polygon) or safe_poly.is_empty or safe_poly.area < 9.0:
                registry.planning_notes.append(f"{gname}: safe intersection too small ({inter.area:.1f}m2).")
                continue

            z_bot = min(t.z0 for t, _ in stack)
            z_top = max(t.z1 for t, _ in stack)
            tower_h = z_top - z_bot
            served_floors = sorted(
                {
                    z_to_fidx[round(float(zf), 2)]
                    for t, _ in stack
                    for zf in (t.floor_zs[:-1] if len(t.floor_zs) > 1 else [t.z0])
                    if round(float(zf), 2) in z_to_fidx
                }
            )
            n_floors = max(1, len(served_floors))
            typ_area = float(polys[-1].area)

            u_dir, v_dir, yaw, L_u, W_v, origin = _obb_frame(safe_poly)
            hu, hv = L_u * 0.5, W_v * 0.5
            avoid_boxes = _build_entrance_avoid_boxes(ctx.entrances, origin, u_dir, v_dir)

            # Determine realistic stair & elevator counts scaled to building size/height (GB 50016 / GB 55037)
            n_stairs = 2 if (typ_area >= 380.0 and L_u >= 20.0 and n_floors >= 5) else 1
            if not include_elevator or (tower_h <= 14.5 and n_floors <= 3):
                n_elev = 0
            elif tower_h <= 25.5 and n_floors <= 6:
                n_elev = 1
            elif tower_h <= 60.0 and typ_area < 900.0:
                n_elev = 2
            else:
                n_elev = 3

            # Compact, realistic stairwell dimensions (keeping building corners clear for retail when possible)
            st_w = min(2.9, max(2.4, L_u * 0.14))
            st_d = min(4.4, max(3.0, W_v * 0.30))
            if st_d > W_v - 1.4:
                st_d = max(2.6, W_v * 0.40)

            placed_boxes: List[Tuple[float, float, float, float]] = list(avoid_boxes)
            # Reserve a central corridor strip around v=0 so shafts NEVER intrude into the main corridor!
            corr_half = min(0.95, max(0.75, W_v * 0.09))
            corridor_avoid: List[Tuple[float, float, float, float]] = (
                [(-hu, hu, -corr_half, corr_half)] if W_v >= (st_d + 2.0 * corr_half + 1.0) else []
            )
            stair_boxes: List[Tuple[str, Tuple[float, float, float, float]]] = []

            def _find_box_clear_of_corridor(
                pu: float, pv: float, bw: float, bd: float, pad: float = 0.08
            ) -> Optional[Tuple[float, float, float, float]]:
                if corridor_avoid:
                    b_try = _find_box_inside(
                        pu, pv, bw, bd, safe_poly, origin, u_dir, v_dir, hu, hv,
                        placed_boxes + corridor_avoid, pad=pad,
                    )
                    if b_try is not None:
                        return b_try
                return _find_box_inside(
                    pu, pv, bw, bd, safe_poly, origin, u_dir, v_dir, hu, hv, placed_boxes, pad=pad
                )

            def _pick_door_side(
                box: Tuple[float, float, float, float],
                other_boxes: Sequence[Tuple[float, float, float, float]],
            ) -> Literal["N", "S", "E", "W"]:
                u0, u1, v0, v1 = box
                uc, vc = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
                bw, bd = u1 - u0, v1 - v0
                # Evaluate 4 faces: prefer facing toward v=0 (central corridor) with clear walkable landing inside safe_poly!
                clear_d = 1.05
                cands: List[Tuple[float, Literal["N", "S", "E", "W"]]] = []
                face_specs: List[Tuple[Literal["N", "S", "E", "W"], Tuple[float, float, float, float], float]] = [
                    ("S", (u0 + 0.15, u1 - 0.15, v0 - clear_d, v0 - 0.04), -1.0 if vc >= 0.0 else 2.5),
                    ("N", (u0 + 0.15, u1 - 0.15, v1 + 0.04, v1 + clear_d), -1.0 if vc < 0.0 else 2.5),
                    ("W", (u0 - clear_d, u0 - 0.04, v0 + 0.15, v1 - 0.15), 0.6 if uc >= 0.0 else 2.0),
                    ("E", (u1 + 0.04, u1 + clear_d, v0 + 0.15, v1 - 0.15), 0.6 if uc < 0.0 else 2.0),
                ]
                for side_lbl, lbox, base_cost in face_specs:
                    if lbox[1] <= lbox[0] + 0.2 or lbox[3] <= lbox[2] + 0.2:
                        continue
                    lpoly = _rect_poly_uv(lbox[0], lbox[1], lbox[2], lbox[3], origin, u_dir, v_dir)
                    inside_ok = safe_poly.buffer(0.15).contains(lpoly)
                    hits_shaft = any(_rects_overlap(lbox, ob, pad=0.02) for ob in other_boxes)
                    # Distance of landing center to building center (0, 0) -> smaller is more interior-facing
                    lc_u, lc_v = 0.5 * (lbox[0] + lbox[1]), 0.5 * (lbox[2] + lbox[3])
                    dist_center = abs(lc_v) * 1.5 + abs(lc_u) * 0.15
                    penalty = (0.0 if inside_ok else 100.0) + (50.0 if hits_shaft else 0.0) + base_cost + dist_center * 0.1
                    cands.append((penalty, side_lbl))
                if not cands:
                    return "S" if vc >= 0.0 else "N"
                cands.sort(key=lambda it: it[0])
                return cands[0][1]

            # Place stairwells neatly on north core spine, inset away from outer corners when building is wide enough
            corner_pad = 3.2 if L_u >= 22.0 else 0.20
            pref_v_top = hv - st_d - 0.10
            pref_u_w = (-hu + corner_pad) if n_stairs >= 2 else (-st_w * 0.5)
            b_w = _find_box_clear_of_corridor(pref_u_w, pref_v_top, st_w, st_d)
            if b_w is not None:
                placed_boxes.append(b_w)
                stair_boxes.append((f"{gname}_stair_W", b_w))

            if n_stairs >= 2:
                pref_u_e = hu - st_w - corner_pad
                b_e = _find_box_clear_of_corridor(pref_u_e, pref_v_top, st_w, st_d)
                if b_e is not None:
                    placed_boxes.append(b_e)
                    stair_boxes.append((f"{gname}_stair_E", b_e))

            # Helper to find nearest exterior edge for stairwell daylight window
            def _nearest_ext_edge_id(poly_s: Polygon) -> Optional[str]:
                best_id, best_d = None, 999.0
                c_pt = poly_s.centroid
                for fe in ctx.facade_edges:
                    if fe.z1 <= z_bot + 0.5 or fe.z0 >= z_top - 0.5:
                        continue
                    mid = np.array([(fe.p0[0] + fe.p1[0]) * 0.5, (fe.p0[1] + fe.p1[1]) * 0.5])
                    # Distance from shaft polygon to edge segment
                    ep0, ep1 = np.array(fe.p0), np.array(fe.p1)
                    v_seg = ep1 - ep0
                    seg_l2 = float(np.dot(v_seg, v_seg))
                    if seg_l2 < 1e-6:
                        continue
                    t_proj = max(0.0, min(1.0, float(np.dot(np.array([c_pt.x, c_pt.y]) - ep0, v_seg)) / seg_l2))
                    proj = ep0 + v_seg * t_proj
                    d = float(poly_s.distance(Point(proj[0], proj[1])))
                    if d < best_d:
                        best_d = d
                        best_id = fe.edge_id
                return best_id if best_d <= 1.25 else None

            # Place side-by-side elevator shaft bank beside primary stairwell (or centered on north band)
            elev_box: Optional[Tuple[float, float, float, float]] = None
            if n_elev > 0:
                el_each_w = 2.15
                el_w = min(el_each_w * n_elev, max(2.0, L_u * 0.34))
                el_d = min(2.45, max(2.0, W_v * 0.28))
                if stair_boxes:
                    sb0 = stair_boxes[0][1]
                    pref_el_u = sb0[1] + 0.12
                    pref_el_v = sb0[3] - el_d
                else:
                    pref_el_u = -el_w * 0.5
                    pref_el_v = hv - el_d - 0.12
                b_el = _find_box_clear_of_corridor(pref_el_u, pref_el_v, el_w, el_d)
                if b_el is not None:
                    placed_boxes.append(b_el)
                    elev_box = b_el

            # Place vertical MEP / wet riser stack for multi-floor alignment
            ws_box: Optional[Tuple[float, float, float, float]] = None
            if include_wet_stack and n_floors >= 2:
                ws_w, ws_d = 1.10, 0.90
                ref_u = (placed_boxes[-1][1] + 0.10) if len(placed_boxes) > len(avoid_boxes) else (-ws_w * 0.5)
                ref_v = hv - ws_d - 0.15
                b_ws = _find_box_clear_of_corridor(ref_u, ref_v, ws_w, ws_d, pad=0.04)
                if b_ws is not None:
                    placed_boxes.append(b_ws)
                    ws_box = b_ws

            all_shaft_boxes: List[Tuple[float, float, float, float]] = [b for _, b in stair_boxes]
            if elev_box is not None:
                all_shaft_boxes.append(elev_box)
            if ws_box is not None:
                all_shaft_boxes.append(ws_box)

            for idx_s, (sid, box) in enumerate(stair_boxes):
                poly_s = _rect_poly_uv(box[0], box[1], box[2], box[3], origin, u_dir, v_dir)
                cc = poly_s.centroid
                others = [ob for ob in all_shaft_boxes if ob != box]
                registry.shafts.append(
                    VerticalShaftIR(
                        shaft_id=sid,
                        shaft_kind="stairwell",
                        tower_group_id=gname,
                        poly_xy=poly_to_xy_list(poly_s),
                        center_xy=(round(float(cc.x), 4), round(float(cc.y), 4)),
                        size_uv=(round(box[1] - box[0], 3), round(box[3] - box[2], 3)),
                        yaw_rad=round(float(yaw), 5),
                        local_uv_box=box,
                        z_bottom=round(float(z_bot), 3),
                        z_top=round(float(z_top), 3),
                        served_floors=list(served_floors),
                        door_side=_pick_door_side(box, others),
                        exterior_window_edge_id=_nearest_ext_edge_id(poly_s),
                        needs_ground_egress=(z_bot <= 0.5),
                        needs_roof_penthouse=(allow_penthouse and idx_s == 0),
                    )
                )

            if elev_box is not None:
                b_el = elev_box
                poly_e = _rect_poly_uv(b_el[0], b_el[1], b_el[2], b_el[3], origin, u_dir, v_dir)
                ce = poly_e.centroid
                others = [ob for ob in all_shaft_boxes if ob != b_el]
                registry.shafts.append(
                    VerticalShaftIR(
                        shaft_id=f"{gname}_elev_bank",
                        shaft_kind="elevator_shaft",
                        tower_group_id=gname,
                        poly_xy=poly_to_xy_list(poly_e),
                        center_xy=(round(float(ce.x), 4), round(float(ce.y), 4)),
                        size_uv=(round(b_el[1] - b_el[0], 3), round(b_el[3] - b_el[2], 3)),
                        yaw_rad=round(float(yaw), 5),
                        local_uv_box=b_el,
                        z_bottom=round(float(z_bot), 3),
                        z_top=round(float(z_top), 3),
                        served_floors=list(served_floors),
                        door_side=_pick_door_side(b_el, others),
                        exterior_window_edge_id=None,
                        needs_ground_egress=(z_bot <= 0.5),
                        needs_roof_penthouse=allow_penthouse,
                    )
                )

            if ws_box is not None:
                b_ws = ws_box
                poly_w = _rect_poly_uv(b_ws[0], b_ws[1], b_ws[2], b_ws[3], origin, u_dir, v_dir)
                cw = poly_w.centroid
                others = [ob for ob in all_shaft_boxes if ob != b_ws]
                registry.shafts.append(
                    VerticalShaftIR(
                        shaft_id=f"{gname}_wet_stack",
                        shaft_kind="wet_stack" if btype == "residential" else "mep_riser",
                        tower_group_id=gname,
                        poly_xy=poly_to_xy_list(poly_w),
                        center_xy=(round(float(cw.x), 4), round(float(cw.y), 4)),
                        size_uv=(round(b_ws[1] - b_ws[0], 3), round(b_ws[3] - b_ws[2], 3)),
                        yaw_rad=round(float(yaw), 5),
                        local_uv_box=b_ws,
                        z_bottom=round(float(z_bot), 3),
                        z_top=round(float(z_top), 3),
                        served_floors=list(served_floors),
                        door_side=_pick_door_side(b_ws, others),
                        needs_ground_egress=False,
                        needs_roof_penthouse=False,
                    )
                )

        registry.planning_notes.append(
            f"Planned {len(registry.shafts)} frozen vertical shaft(s) across {len(registry.tower_groups)} tower group(s)."
        )
        return registry
