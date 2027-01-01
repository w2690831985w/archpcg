from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient

from archpcg_contract import (
    BuildingContextIR,
    SharedBlackboard,
    VerticalShaftIR,
    WindowPriorityIR,
    poly_to_xy_list,
    xy_list_to_poly,
)
from archpcg_interior.schemas import InteriorProgramPlan, RoomIR, RoomKind, SolvedFloorPlanIR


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


def _uv_rect_poly(u0: float, u1: float, v0: float, v1: float, origin: np.ndarray, u_dir: np.ndarray, v_dir: np.ndarray) -> Polygon:
    pts = [
        origin + u_dir * u0 + v_dir * v0,
        origin + u_dir * u1 + v_dir * v0,
        origin + u_dir * u1 + v_dir * v1,
        origin + u_dir * u0 + v_dir * v1,
    ]
    return orient(Polygon([(float(p[0]), float(p[1])) for p in pts]), sign=1.0)


def _fit_rect_inside_poly(
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    safe_poly: Polygon,
    origin: np.ndarray,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
    min_w: float = 1.8,
    min_d: float = 1.6,
) -> Optional[Tuple[float, float, float, float]]:
    """Clip/inscribe an OBB-local rectangle strictly inside `safe_poly` so NO interior ever protrudes outside L/U/T/Trapezoid/Chamfered footprints!"""
    if u1 - u0 < min_w or v1 - v0 < min_d:
        return None
    rpoly = _uv_rect_poly(u0, u1, v0, v1, origin, u_dir, v_dir)
    if safe_poly.contains(rpoly):
        return (round(u0, 3), round(u1, 3), round(v0, 3), round(v1, 3))

    inter = rpoly.intersection(safe_poly)
    if inter.is_empty or inter.area < min_w * min_d:
        return None
    if inter.geom_type == "MultiPolygon":
        inter = max(inter.geoms, key=lambda g: g.area)
    if inter.geom_type != "Polygon" or inter.area < min_w * min_d:
        return None

    # Project intersection vertices back to OBB (u, v) bounds, then progressively trim inward until strictly contained
    pts = [np.array(c, dtype=float) - origin for c in inter.exterior.coords]
    us = [float(np.dot(p, u_dir)) for p in pts]
    vs = [float(np.dot(p, v_dir)) for p in pts]
    au0, au1 = max(u0, min(us)), min(u1, max(us))
    av0, av1 = max(v0, min(vs)), min(v1, max(vs))

    best: Optional[Tuple[float, float, float, float]] = None
    best_area = 0.0
    # Try shrinking from outer edges (handles slanted trapezoid, chamfered corners & L/U/T re-entrant notches cleanly!)
    for du_l in (0.0, 0.4, 0.9, 1.5, 2.2):
        for du_r in (0.0, 0.4, 0.9, 1.5, 2.2):
            for dv_b in (0.0, 0.4, 0.9, 1.5):
                for dv_t in (0.0, 0.4, 0.9, 1.5):
                    cu0, cu1 = au0 + du_l, au1 - du_r
                    cv0, cv1 = av0 + dv_b, av1 - dv_t
                    if cu1 - cu0 < min_w or cv1 - cv0 < min_d:
                        continue
                    area = (cu1 - cu0) * (cv1 - cv0)
                    if area <= best_area:
                        continue
                    cand = _uv_rect_poly(cu0, cu1, cv0, cv1, origin, u_dir, v_dir)
                    if safe_poly.contains(cand):
                        best = (round(cu0, 3), round(cu1, 3), round(cv0, 3), round(cv1, 3))
                        best_area = area
    return best


def _wall_flags_vs_exterior(
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    corridor_side: str,
    tpoly: Polygon,
    origin: np.ndarray,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
    ext_tol: float = 0.85,
) -> Tuple[bool, bool, bool]:
    """Return (build_left_wall, build_right_wall, build_corridor_wall), suppressing any wall that lies against an exterior window facade!"""
    ext = tpoly.exterior
    uc, vc = 0.5 * (u0 + u1), 0.5 * (v0 + v1)

    def _near_ext(p_a: np.ndarray, p_b: np.ndarray) -> bool:
        # Check midpoint AND quarter-points so slanted/chamfered exterior walls are reliably detected!
        for t in (0.25, 0.50, 0.75):
            pt = p_a * (1.0 - t) + p_b * t
            if ext.distance(Point(float(pt[0]), float(pt[1]))) < ext_tol:
                return True
        return False

    p_bl = origin + u_dir * u0 + v_dir * v0
    p_tl = origin + u_dir * u0 + v_dir * v1
    p_br = origin + u_dir * u1 + v_dir * v0
    p_tr = origin + u_dir * u1 + v_dir * v1

    build_left = not _near_ext(p_bl, p_tl)
    build_right = not _near_ext(p_br, p_tr)
    if corridor_side == "N":
        build_corr = not _near_ext(p_tl, p_tr)
    elif corridor_side == "S":
        build_corr = not _near_ext(p_bl, p_br)
    else:
        build_corr = False
    return build_left, build_right, build_corr


def _project_window_intervals_u(
    ctx: BuildingContextIR,
    floor_idx: int,
    origin: np.ndarray,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
    side_sign: float,  # +1 for North (+v_dir), -1 for South (-v_dir)
) -> List[Tuple[float, float]]:
    """Project all exterior window openings on the given floor & side onto the OBB u-axis."""
    out: List[Tuple[float, float]] = []
    want_n = v_dir * side_sign
    for e in ctx.facade_edges:
        on = np.array(e.out_n, dtype=float)
        if float(np.dot(on, want_n)) < 0.70:
            continue
        p0 = np.array(e.p0, dtype=float)
        ed = np.array(e.edir, dtype=float)
        for op in e.openings:
            if op.floor_idx != floor_idx:
                continue
            pa = p0 + ed * float(op.s0)
            pb = p0 + ed * float(op.s1)
            ua = float(np.dot(pa - origin, u_dir))
            ub = float(np.dot(pb - origin, u_dir))
            out.append((min(ua, ub), max(ua, ub)))
    return sorted(out)


def _snap_u_to_pier(u_val: float, u_lo: float, u_hi: float, win_ivs: Sequence[Tuple[float, float]]) -> Tuple[float, bool, bool]:
    """Snap a partition u-coordinate onto a solid facade pier so it NEVER splits an exterior window.

    Returns (snapped_u, was_snapped, still_conflicts).
    """
    margin = 0.08
    for wa, wb in win_ivs:
        if wa + margin < u_val < wb - margin:
            # Snap to nearest pier edge outside [wa, wb]
            cand_a = wa - 0.02
            cand_b = wb + 0.02
            cands = [c for c in (cand_a, cand_b) if u_lo + 1.2 < c < u_hi - 1.2]
            if cands:
                best = min(cands, key=lambda c: abs(c - u_val))
                # Verify best does not land inside another window
                if not any(oa + margin < best < ob - margin for oa, ob in win_ivs):
                    return round(best, 3), True, False
            return round(u_val, 3), False, True
    return round(u_val, 3), False, False


def _det_lit(seed_key: str, ratio: float) -> bool:
    h = int(hashlib.md5(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    return (h / 0xFFFFFFFF) < ratio


def _daylight_for_kind(kind: RoomKind) -> str:
    if kind in ("living_room", "bedroom", "conference_room", "hotel_room", "open_office", "private_office"):
        return "must_preserve"
    if kind in ("bathroom", "restroom", "pantry", "stairwell_core", "corridor"):
        return "can_cover"
    return "normal"


def _shaft_door_clearance_poly(sh: VerticalShaftIR, depth: float = 1.45) -> Optional[Polygon]:
    """Return the walkable landing polygon immediately outside a stairwell/elevator door face."""
    if sh.shaft_kind not in ("stairwell", "elevator_shaft"):
        return None
    cx, cy = float(sh.center_xy[0]), float(sh.center_xy[1])
    sx, sy = float(sh.size_uv[0]), float(sh.size_uv[1])
    yaw = float(sh.yaw_rad)
    u = np.array([math.cos(yaw), math.sin(yaw)], dtype=float)
    v = np.array([-math.sin(yaw), math.cos(yaw)], dtype=float)
    o = np.array([cx, cy], dtype=float)
    ds = getattr(sh, "door_side", "S")
    if ds == "N":
        return _uv_rect_poly(-sx * 0.48, sx * 0.48, sy * 0.5, sy * 0.5 + depth, o, u, v)
    if ds == "E":
        return _uv_rect_poly(sx * 0.5, sx * 0.5 + depth, -sy * 0.48, sy * 0.48, o, u, v)
    if ds == "W":
        return _uv_rect_poly(-sx * 0.5 - depth, -sx * 0.5, -sy * 0.48, sy * 0.48, o, u, v)
    return _uv_rect_poly(-sx * 0.48, sx * 0.48, -sy * 0.5 - depth, -sy * 0.5, o, u, v)


def _subtract_shaft_u_intervals(
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    shafts: Sequence[VerticalShaftIR],
    origin: np.ndarray,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
    z_mid: float,
    include_door_clearances: bool = True,
) -> List[Tuple[float, float]]:
    """Subtract any VerticalShaftIR (and its door landing clearance!) occupying the [v0, v1] wing band from [u0, u1]."""
    cuts: List[Tuple[float, float]] = []
    for sh in shafts:
        if z_mid < sh.z_bottom - 0.1 or z_mid > sh.z_top + 0.1:
            continue
        polys_to_cut: List[Polygon] = [xy_list_to_poly(sh.poly_xy)]
        if include_door_clearances:
            dc = _shaft_door_clearance_poly(sh, depth=1.40)
            if dc is not None and not dc.is_empty:
                polys_to_cut.append(dc)
        for p_cut in polys_to_cut:
            pts = [np.array(c, dtype=float) - origin for c in p_cut.exterior.coords]
            us = [float(np.dot(p, u_dir)) for p in pts]
            vs = [float(np.dot(p, v_dir)) for p in pts]
            su0, su1 = min(us) - 0.12, max(us) + 0.12
            sv0, sv1 = min(vs) - 0.12, max(vs) + 0.12
            if sv1 > v0 + 0.20 and sv0 < v1 - 0.20:
                cuts.append((su0, su1))
    cuts.sort()
    free: List[Tuple[float, float]] = []
    cur = u0
    for ca, cb in cuts:
        if ca > cur + 1.8:
            free.append((round(cur, 3), round(min(ca, u1), 3)))
        cur = max(cur, cb)
    if u1 > cur + 1.8:
        free.append((round(cur, 3), round(u1, 3)))
    return free


def solve_building_interiors(
    ctx: BuildingContextIR,
    blackboard: SharedBlackboard,
    plan: InteriorProgramPlan,
    skip_podium_floors: bool = True,
) -> Tuple[List[SolvedFloorPlanIR], Dict[int, List[Dict[str, object]]]]:
    """Solve per-floor interior layouts strictly inheriting frozen VerticalShaftRegistry (0.000m drift).

    Also writes WindowPriorityIR feedback onto blackboard.window_priorities for archpcg-facade!
    """
    shafts = list(blackboard.vertical_shafts.shafts) if blackboard.vertical_shafts else []
    podium_z1 = float(ctx.podium_aperture.podium_z1) if ctx.podium_aperture else 0.0

    # Map floor_idx -> (tier_poly, z0, z1)
    floor_specs: List[Tuple[int, Polygon, float, float]] = []
    g_idx_cursor = 0
    for tier in ctx.tiers:
        if tier.is_skybridge:
            continue
        tpoly = xy_list_to_poly(tier.core_poly_xy or tier.poly_xy)
        n_tier_fl = max(0, len(tier.floor_zs) - 1)
        if tpoly.is_empty or tpoly.area < 45.0:
            g_idx_cursor += n_tier_fl
            continue
        for li in range(n_tier_fl):
            g_idx = g_idx_cursor + li
            zf0 = float(tier.floor_zs[li])
            zf1 = float(tier.floor_zs[li + 1])
            if skip_podium_floors and ctx.podium_aperture is not None and zf0 < podium_z1 - 0.15:
                continue
            floor_specs.append((g_idx, tpoly, zf0, zf1))
        g_idx_cursor += n_tier_fl

    solved_floors: List[SolvedFloorPlanIR] = []
    shaft_records_by_floor: Dict[int, List[Dict[str, object]]] = {}
    bucket_cache: Dict[str, SolvedFloorPlanIR] = {}

    edge_map = {e.edge_id: e for e in ctx.facade_edges}

    for f_idx, tpoly, z0, z1 in floor_specs:
        z_mid = 0.5 * (z0 + z1)
        u_dir, v_dir, yaw, L_u, W_v, origin = _obb_frame(tpoly)
        hu, hv = L_u * 0.5, W_v * 0.5

        # Active frozen shafts on this floor (inherited with 0.000m drift!)
        active_shafts = [sh for sh in shafts if sh.z_bottom - 0.1 <= z_mid <= sh.z_top + 0.1]
        shaft_records_by_floor[f_idx] = [
            {"shaft_id": sh.shaft_id, "center_xy": list(sh.center_xy)}
            for sh in active_shafts
        ]

        # Compute floor bucket key (same footprint dimensions + floor height + active shafts -> reuse topology!)
        bkey = f"{plan.typology}_{round(L_u, 1)}x{round(W_v, 1)}_{round(z1 - z0, 2)}_{len(active_shafts)}"

        if bkey in bucket_cache:
            tpl = bucket_cache[bkey]
            cloned_rooms: List[RoomIR] = []
            for r in tpl.rooms:
                lit = _det_lit(f"{ctx.building_id}_{f_idx}_{r.room_id}", plan.night_lit_ratio)
                cloned_rooms.append(
                    r.model_copy(
                        update={
                            "room_id": f"F{f_idx}_{r.room_id.split('_', 1)[-1]}",
                            "floor_idx": f_idx,
                            "z0": round(z0, 4),
                            "z1": round(z1, 4),
                            "lit_at_night": lit,
                        }
                    )
                )
            sfp = tpl.model_copy(
                update={
                    "floor_idx": f_idx,
                    "z0": round(z0, 4),
                    "z1": round(z1, 4),
                    "rooms": cloned_rooms,
                }
            )
            solved_floors.append(sfp)
            _publish_window_priorities(ctx, blackboard, sfp, edge_map, origin, u_dir, v_dir)
            continue

        # Solve central double-loaded corridor positioned STRICTLY clear of ALL vertical shafts!
        cw = min(plan.corridor_width_m, max(1.5, W_v * 0.22))
        cv0, cv1 = round(-cw * 0.5, 3), round(cw * 0.5, 3)
        # Collect v-intervals of all active shafts (with 0.10m clearance) and pick unobstructed v-band closest to 0
        sh_v_ivs: List[Tuple[float, float]] = []
        for sh in active_shafts:
            vs = [float(np.dot(np.array(c, dtype=float) - origin, v_dir)) for c in sh.poly_xy]
            sh_v_ivs.append((min(vs) - 0.10, max(vs) + 0.10))
        if sh_v_ivs:
            # Merge overlapping shaft v-intervals
            sh_v_ivs.sort()
            merged_sh: List[Tuple[float, float]] = [sh_v_ivs[0]]
            for a, b in sh_v_ivs[1:]:
                if a <= merged_sh[-1][1]:
                    merged_sh[-1] = (merged_sh[-1][0], max(merged_sh[-1][1], b))
                else:
                    merged_sh.append((a, b))
            # Find free v-gaps inside [-hv + 0.45, hv - 0.45]
            free_gaps: List[Tuple[float, float]] = []
            cur_v = -hv + 0.45
            v_lim = hv - 0.45
            for a, b in merged_sh:
                if a > cur_v + 1.35:
                    free_gaps.append((cur_v, min(a, v_lim)))
                cur_v = max(cur_v, b)
            if v_lim > cur_v + 1.35:
                free_gaps.append((cur_v, v_lim))
            # If default [cv0, cv1] overlaps any shaft, snap corridor strictly inside the best free gap!
            if any(a < cv1 and b > cv0 for a, b in merged_sh) and free_gaps:
                best_pair: Optional[Tuple[float, float, float]] = None  # (dist_to_0, g_cv0, g_cv1)
                for ga, gb in free_gaps:
                    use_cw = min(cw, gb - ga)
                    # Center as close to 0 as possible within [ga, gb]
                    c_ideal = max(ga + use_cw * 0.5, min(gb - use_cw * 0.5, 0.0))
                    cand = (abs(c_ideal), round(c_ideal - use_cw * 0.5, 3), round(c_ideal + use_cw * 0.5, 3))
                    if best_pair is None or cand[0] < best_pair[0]:
                        best_pair = cand
                if best_pair is not None:
                    cv0, cv1 = best_pair[1], best_pair[2]

        u_min, u_max = -hu + 0.35, hu - 0.35
        v_s0, v_s1 = -hv + 0.35, cv0
        v_n0, v_n1 = cv1, hv - 0.35
        safe_poly = tpoly.buffer(-0.28, join_style=2)
        if safe_poly.is_empty:
            safe_poly = tpoly.buffer(-0.15, join_style=2)

        rooms: List[RoomIR] = []
        snapped_cnt = 0
        conflict_cnt = 0
        r_cnt = 0

        # Add corridor room(s) strictly clipped inside safe_poly AND strictly clear of any vertical shaft!
        # (Corridor SHOULD overlap shaft door landings so elevator/stair doors open straight into the corridor!)
        corr_u_spans = _subtract_shaft_u_intervals(
            u_min, u_max, cv0, cv1, active_shafts, origin, u_dir, v_dir, z_mid, include_door_clearances=False
        )
        for c_i, (cua, cub) in enumerate(corr_u_spans):
            corr_fit = _fit_rect_inside_poly(cua, cub, cv0, cv1, safe_poly, origin, u_dir, v_dir, min_w=1.8, min_d=1.2)
            if corr_fit is None:
                continue
            cu0_f, cu1_f, cv0_f, cv1_f = corr_fit
            cpoly = _uv_rect_poly(cu0_f, cu1_f, cv0_f, cv1_f, origin, u_dir, v_dir)
            rooms.append(
                RoomIR(
                    room_id=f"F{f_idx}_CORRIDOR" if c_i == 0 else f"F{f_idx}_CORRIDOR_{c_i + 1}",
                    floor_idx=f_idx,
                    kind="corridor",
                    u0=cu0_f,
                    u1=cu1_f,
                    v0=cv0_f,
                    v1=cv1_f,
                    z0=round(z0, 4),
                    z1=round(z1, 4),
                    poly_xy=poly_to_xy_list(cpoly),
                    corridor_side="none",
                    exterior_side="none",
                    build_left_wall=False,
                    build_right_wall=False,
                    build_corridor_wall=False,
                    lit_at_night=True,
                    daylight_priority="can_cover",
                )
            )

        shaft_door_clears: List[Polygon] = [
            dc for sh in active_shafts
            for dc in [_shaft_door_clearance_poly(sh, depth=1.40)]
            if dc is not None and not dc.is_empty
        ]

        def _append_room_checked(
            room_id: str,
            kind: RoomKind,
            unit_id: str,
            ru0: float,
            ru1: float,
            rv0: float,
            rv1: float,
            corr_side: str,
            ext_side: str,
            glass_corr: bool,
            lit: bool,
            prio: str,
        ) -> None:
            fitted = _fit_rect_inside_poly(ru0, ru1, rv0, rv1, safe_poly, origin, u_dir, v_dir, min_w=1.8, min_d=1.6)
            if fitted is None:
                return
            fu0, fu1, fv0, fv1 = fitted
            rpoly = _uv_rect_poly(fu0, fu1, fv0, fv1, origin, u_dir, v_dir)
            # Verify room does NOT overlap any frozen vertical shaft OR any shaft door landing clearance!
            for sh in active_shafts:
                sp = xy_list_to_poly(sh.poly_xy)
                if rpoly.intersects(sp) and rpoly.intersection(sp).area > 0.15:
                    return
            for dc in shaft_door_clears:
                if rpoly.intersects(dc) and rpoly.intersection(dc).area > 0.15:
                    return
            bl, br, bc = _wall_flags_vs_exterior(fu0, fu1, fv0, fv1, corr_side, tpoly, origin, u_dir, v_dir)
            # Also suppress any interior partition wall that cuts across a shaft door clearance!
            if shaft_door_clears:
                p_bl = origin + u_dir * fu0 + v_dir * fv0
                p_tl = origin + u_dir * fu0 + v_dir * fv1
                p_br = origin + u_dir * fu1 + v_dir * fv0
                p_tr = origin + u_dir * fu1 + v_dir * fv1
                left_seg = LineString([p_bl, p_tl])
                right_seg = LineString([p_br, p_tr])
                corr_seg = LineString([p_tl, p_tr]) if corr_side == "N" else LineString([p_bl, p_br])
                for dc in shaft_door_clears:
                    if bl and left_seg.distance(dc) < 0.25:
                        bl = False
                    if br and right_seg.distance(dc) < 0.25:
                        br = False
                    if bc and corr_seg.distance(dc) < 0.25:
                        bc = False
            rooms.append(
                RoomIR(
                    room_id=room_id,
                    floor_idx=f_idx,
                    kind=kind,
                    unit_id=unit_id,
                    u0=fu0,
                    u1=fu1,
                    v0=fv0,
                    v1=fv1,
                    z0=round(z0, 4),
                    z1=round(z1, 4),
                    poly_xy=poly_to_xy_list(rpoly),
                    corridor_side=corr_side,  # type: ignore[arg-type]
                    exterior_side=ext_side,  # type: ignore[arg-type]
                    build_left_wall=bl,
                    build_right_wall=br,
                    build_corridor_wall=bc,
                    glass_corridor_wall=glass_corr,
                    lit_at_night=lit,
                    daylight_priority=prio,  # type: ignore[arg-type]
                )
            )

        # Solve South & North wings using typology-specific room programs!
        wings = [
            ("S", v_s0, v_s1, "N", "S", -1.0),
            ("N", v_n0, v_n1, "S", "N", 1.0),
        ]
        for w_lbl, wv0, wv1, corr_side, ext_side, side_sign in wings:
            if (wv1 - wv0) < 2.2:
                continue
            win_ivs = _project_window_intervals_u(ctx, f_idx, origin, u_dir, v_dir, side_sign)
            free_u_spans = _subtract_shaft_u_intervals(u_min, u_max, wv0, wv1, active_shafts, origin, u_dir, v_dir, z_mid)

            for sp_idx, (su0, su1) in enumerate(free_u_spans):
                span = su1 - su0
                if span < 2.2:
                    continue

                if plan.typology == "hotel":
                    tgt_w = min(4.6, max(3.4, plan.target_unit_width_m))
                    n_rooms = max(1, int(round(span / tgt_w)))
                    raw_splits = [su0 + k * (span / n_rooms) for k in range(1, n_rooms)]
                    u_pts = [su0]
                    for rs in raw_splits:
                        su, was_sn, conf = _snap_u_to_pier(rs, u_pts[-1], su1, win_ivs)
                        snapped_cnt += int(was_sn)
                        conflict_cnt += int(conf)
                        u_pts.append(su)
                    u_pts.append(su1)
                    for k in range(len(u_pts) - 1):
                        ra, rb = u_pts[k], u_pts[k + 1]
                        if rb - ra < 2.0:
                            continue
                        r_cnt += 1
                        _append_room_checked(
                            room_id=f"F{f_idx}_HTL_{w_lbl}{r_cnt:02d}",
                            kind="hotel_room",
                            unit_id=f"U{f_idx}_{w_lbl}{k + 1}",
                            ru0=ra,
                            ru1=rb,
                            rv0=wv0,
                            rv1=wv1,
                            corr_side=corr_side,
                            ext_side=ext_side,
                            glass_corr=False,
                            lit=_det_lit(f"{ctx.building_id}_{f_idx}_{w_lbl}_{k}", plan.night_lit_ratio),
                            prio="must_preserve",
                        )

                elif plan.typology == "residential":
                    # Each apartment unit (~6.5-9.0m wide) splits into living_room + bedroom (+ inner wet/kitchen zone)
                    tgt_u = min(9.2, max(5.6, plan.target_unit_width_m))
                    n_units = max(1, int(round(span / tgt_u)))
                    raw_splits = [su0 + k * (span / n_units) for k in range(1, n_units)]
                    u_pts = [su0]
                    for rs in raw_splits:
                        su, was_sn, conf = _snap_u_to_pier(rs, u_pts[-1], su1, win_ivs)
                        snapped_cnt += int(was_sn)
                        conflict_cnt += int(conf)
                        u_pts.append(su)
                    u_pts.append(su1)

                    for u_i in range(len(u_pts) - 1):
                        ua, ub = u_pts[u_i], u_pts[u_i + 1]
                        uw = ub - ua
                        uid = f"APT_{w_lbl}{u_i + 1}"
                        if uw >= 5.4:
                            mid_u, was_sn, conf = _snap_u_to_pier(ua + uw * 0.56, ua, ub, win_ivs)
                            snapped_cnt += int(was_sn)
                            conflict_cnt += int(conf)
                            # Living room on larger half, bedroom + inner bathroom/kitchen on secondary half
                            sub_defs = [
                                (ua, mid_u, wv0, wv1, "living_room"),
                                (mid_u, ub, wv0, wv1, "bedroom"),
                            ]
                            if (wv1 - wv0) >= 4.4:
                                # Carve inner wet/kitchen strip along corridor side of bedroom half
                                wet_d = 2.0
                                if corr_side == "N":
                                    sub_defs = [
                                        (ua, mid_u, wv0, wv1, "living_room"),
                                        (mid_u, ub, wv0, wv1 - wet_d, "bedroom"),
                                        (mid_u, ub, wv1 - wet_d, wv1, "kitchen" if u_i % 2 == 0 else "bathroom"),
                                    ]
                                else:
                                    sub_defs = [
                                        (ua, mid_u, wv0, wv1, "living_room"),
                                        (mid_u, ub, wv0 + wet_d, wv1, "bedroom"),
                                        (mid_u, ub, wv0, wv0 + wet_d, "kitchen" if u_i % 2 == 0 else "bathroom"),
                                    ]
                        else:
                            sub_defs = [(ua, ub, wv0, wv1, "living_room" if u_i % 2 == 0 else "bedroom")]

                        for ra, rb, rv0, rv1, rkind in sub_defs:
                            r_cnt += 1
                            _append_room_checked(
                                room_id=f"F{f_idx}_{rkind.upper()[:4]}_{r_cnt:02d}",
                                kind=rkind,
                                unit_id=uid,
                                ru0=ra,
                                ru1=rb,
                                rv0=rv0,
                                rv1=rv1,
                                corr_side=corr_side,
                                ext_side=ext_side if (rv0 == wv0 or rv1 == wv1) else "none",
                                glass_corr=False,
                                lit=_det_lit(f"{ctx.building_id}_{f_idx}_{uid}_{rkind}", plan.night_lit_ratio),
                                prio=_daylight_for_kind(rkind),
                            )

                else:
                    # === OFFICE / RD_PUBLIC ===
                    tgt_b = min(9.5, max(5.2, plan.target_unit_width_m))
                    n_bays = max(1, int(round(span / tgt_b)))
                    raw_splits = [su0 + k * (span / n_bays) for k in range(1, n_bays)]
                    u_pts = [su0]
                    for rs in raw_splits:
                        su, was_sn, conf = _snap_u_to_pier(rs, u_pts[-1], su1, win_ivs)
                        snapped_cnt += int(was_sn)
                        conflict_cnt += int(conf)
                        u_pts.append(su)
                    u_pts.append(su1)

                    for k in range(len(u_pts) - 1):
                        ra, rb = u_pts[k], u_pts[k + 1]
                        if rb - ra < 2.0:
                            continue
                        r_cnt += 1
                        if w_lbl == "S":
                            if k == 0 and sp_idx == 0:
                                rkind: RoomKind = "conference_room"
                            elif k == len(u_pts) - 2 and len(u_pts) >= 4:
                                rkind = "reception" if f_idx == floor_specs[0][0] else "private_office"
                            else:
                                rkind = "lab_zone" if plan.typology == "rd_public" else "open_office"
                        else:
                            if k == 0:
                                rkind = "pantry" if (f_idx % 2 == 0) else "restroom"
                            elif k == len(u_pts) - 2:
                                rkind = "conference_room"
                            else:
                                rkind = "private_office" if (k % 2 == 1) else ("lab_zone" if plan.typology == "rd_public" else "open_office")

                        _append_room_checked(
                            room_id=f"F{f_idx}_{rkind.upper()[:4]}_{r_cnt:02d}",
                            kind=rkind,
                            unit_id=f"ZONE_{w_lbl}{k + 1}",
                            ru0=ra,
                            ru1=rb,
                            rv0=wv0,
                            rv1=wv1,
                            corr_side=corr_side,
                            ext_side=ext_side,
                            glass_corr=(rkind in ("conference_room", "open_office", "reception", "lab_zone")),
                            lit=_det_lit(f"{ctx.building_id}_{f_idx}_{w_lbl}_{k}", plan.night_lit_ratio),
                            prio=_daylight_for_kind(rkind),
                        )

        # Guarantee EVERY floor of EVERY building has at least one dedicated restroom / bathroom!
        if not any(r.kind in ("restroom", "bathroom") for r in rooms):
            non_corr = [r for r in rooms if r.kind != "corridor"]
            if non_corr:
                # Pick the smallest non-corridor room (preferring North/core side) and convert to restroom/bathroom
                wc_target = min(non_corr, key=lambda r: (0 if r.exterior_side == "N" else 1, (r.u1 - r.u0) * (r.v1 - r.v0)))
                wc_kind: RoomKind = "bathroom" if plan.typology in ("residential", "hotel") else "restroom"
                wc_target.kind = wc_kind
                wc_target.glass_corridor_wall = False
                wc_target.daylight_priority = "can_cover"

        sfp = SolvedFloorPlanIR(
            floor_idx=f_idx,
            z0=round(z0, 4),
            z1=round(z1, 4),
            bucket_key=bkey,
            typology=plan.typology,
            origin_xy=(round(float(origin[0]), 4), round(float(origin[1]), 4)),
            u_dir=(round(float(u_dir[0]), 5), round(float(u_dir[1]), 5)),
            v_dir=(round(float(v_dir[0]), 5), round(float(v_dir[1]), 5)),
            yaw_rad=round(float(yaw), 5),
            L_u=round(L_u, 3),
            W_v=round(W_v, 3),
            corridor_uv=(round(u_min, 3), round(u_max, 3), cv0, cv1),
            rooms=rooms,
            inherited_shaft_ids=[sh.shaft_id for sh in active_shafts],
            pier_snapped_partitions=snapped_cnt,
            window_split_conflicts=conflict_cnt,
        )
        bucket_cache[bkey] = sfp
        solved_floors.append(sfp)
        _publish_window_priorities(ctx, blackboard, sfp, edge_map, origin, u_dir, v_dir)

    return solved_floors, shaft_records_by_floor


def _publish_window_priorities(
    ctx: BuildingContextIR,
    blackboard: SharedBlackboard,
    sfp: SolvedFloorPlanIR,
    edge_map: Dict[str, object],
    origin: np.ndarray,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
) -> None:
    """Write WindowPriorityIR back onto SharedBlackboard so archpcg-facade respects interior daylight!"""
    existing_ids = {wp.opening_id for wp in blackboard.window_priorities}
    for e in ctx.facade_edges:
        p0 = np.array(e.p0, dtype=float)
        ed = np.array(e.edir, dtype=float)
        for op in e.openings:
            if op.floor_idx != sfp.floor_idx or op.opening_id in existing_ids:
                continue
            mid = p0 + ed * (0.5 * (float(op.s0) + float(op.s1)))
            u_m = float(np.dot(mid - origin, u_dir))
            v_m = float(np.dot(mid - origin, v_dir))
            matched_room: Optional[RoomIR] = None
            for r in sfp.rooms:
                if r.kind == "corridor":
                    continue
                if r.u0 - 0.5 <= u_m <= r.u1 + 0.5 and (
                    (r.exterior_side == "N" and v_m > 0) or (r.exterior_side == "S" and v_m < 0)
                ):
                    matched_room = r
                    break
            if matched_room is not None:
                prio_map = {"must_preserve": "critical", "can_cover": "low", "normal": "normal"}
                blackboard.window_priorities.append(
                    WindowPriorityIR(
                        opening_id=op.opening_id,
                        edge_id=e.edge_id,
                        floor_idx=sfp.floor_idx,
                        s0=float(op.s0),
                        s1=float(op.s1),
                        priority=prio_map.get(matched_room.daylight_priority, "normal"),
                        room_type=matched_room.kind,
                    )
                )
                existing_ids.add(op.opening_id)
