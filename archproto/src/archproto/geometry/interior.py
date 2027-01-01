from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh
from shapely.geometry import LineString, MultiPoint, Polygon
from shapely.geometry.polygon import orient

from archproto.assets.materials import recompute_world_box_uv
from archproto.geometry.furniture import choose_room_type, make_furniture_materials, populate_room_furniture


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


def _rect_poly_local(
    u0: float, u1: float, v0: float, v1: float,
    origin: np.ndarray, u_dir: np.ndarray, v_dir: np.ndarray,
) -> Polygon:
    pts = [
        origin + u_dir * u0 + v_dir * v0,
        origin + u_dir * u1 + v_dir * v0,
        origin + u_dir * u1 + v_dir * v1,
        origin + u_dir * u0 + v_dir * v1,
    ]
    return orient(Polygon([(float(p[0]), float(p[1])) for p in pts]), sign=1.0)


def _rects_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float], pad: float = 0.0) -> bool:
    au0, au1, av0, av1 = a
    bu0, bu1, bv0, bv1 = b
    return not (au1 + pad <= bu0 or au0 - pad >= bu1 or av1 + pad <= bv0 or av0 - pad >= bv1)


def _subtract_intervals_1d(
    base: Sequence[Tuple[float, float]],
    cuts: Sequence[Tuple[float, float]],
    min_len: float = 0.05,
) -> List[Tuple[float, float]]:
    """Subtract 1D intervals `cuts` from `base` intervals."""
    segs = list(base)
    for ca, cb in cuts:
        if cb <= ca:
            continue
        nxt: List[Tuple[float, float]] = []
        for sa, sb in segs:
            if cb <= sa or ca >= sb:
                nxt.append((sa, sb))
            else:
                if ca - sa >= min_len:
                    nxt.append((sa, ca))
                if sb - cb >= min_len:
                    nxt.append((cb, sb))
        segs = nxt
    return [(a, b) for a, b in segs if b - a >= min_len]


def _find_box_inside_poly(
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
    avoid_boxes: Sequence[Tuple[float, float, float, float]] = (),
    pad: float = 0.05,
) -> Optional[Tuple[float, float, float, float]]:
    """Return (u0, u1, v0, v1) strictly inside safe_poly and clear of avoid_boxes,
    preferring (pref_u0, pref_v0) if valid.
    """
    def _ok(u0: float, v0: float) -> bool:
        box = (u0, u0 + bw, v0, v0 + bd)
        if any(_rects_overlap(box, ab, pad=pad) for ab in avoid_boxes):
            return False
        poly = _rect_poly_local(u0, u0 + bw, v0, v0 + bd, origin, u_dir, v_dir)
        return safe_poly.contains(poly)

    if _ok(pref_u0, pref_v0):
        return (round(pref_u0, 3), round(pref_u0 + bw, 3), round(pref_v0, 3), round(pref_v0 + bd, 3))

    u_lo, u_hi = -hu + 0.02, hu - 0.02 - bw
    v_lo, v_hi = -hv + 0.02, hv - 0.02 - bd
    if u_lo > u_hi or v_lo > v_hi:
        return None
    us = np.linspace(u_lo, u_hi, max(7, int((u_hi - u_lo) / 0.5) + 1))
    vs = np.linspace(v_lo, v_hi, max(7, int((v_hi - v_lo) / 0.5) + 1))
    cands = sorted(
        ((float(u), float(v)) for u in us for v in vs),
        key=lambda p: math.hypot(p[0] - pref_u0, p[1] - pref_v0),
    )
    for u0, v0 in cands:
        if _ok(u0, v0):
            return (round(u0, 3), round(u0 + bw, 3), round(v0, 3), round(v0 + bd, 3))
    return None


def _extract_exterior_u_piers_by_side(
    tiers_meta: Sequence[Dict[str, Any]],
    origin: np.ndarray,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
) -> Tuple[List[float], List[float], List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Collect exterior facade solid piers & window openings projected onto local U,
    separated into North (+V) and South (-V) facades.
    """
    ref_tier = tiers_meta[-1]
    n_piers: List[float] = []
    s_piers: List[float] = []
    n_wins: List[Tuple[float, float]] = []
    s_wins: List[Tuple[float, float]] = []

    for e in ref_tier.get("edges", []):
        dot_u = float(np.dot(e["edir"], u_dir))
        if abs(dot_u) < 0.85:
            continue
        is_north = float(np.dot(e["out_n"], v_dir)) >= 0.0
        p0 = e.get("wall_p0", e["p0"])
        edir = e["edir"]

        # Collect window intervals projected to local U
        edge_wins: List[Tuple[float, float]] = []
        f_ops = e.get("floor_openings", {})
        # Use upper typical floor if present, else floor 0
        op_list = f_ops.get(max(f_ops.keys()), []) if f_ops else []
        for op in op_list:
            if op.get("kind") != "window":
                continue
            wp0 = p0 + edir * float(op["s0"])
            wp1 = p0 + edir * float(op["s1"])
            u_a = float(np.dot(wp0 - origin, u_dir))
            u_b = float(np.dot(wp1 - origin, u_dir))
            edge_wins.append((round(min(u_a, u_b), 3), round(max(u_a, u_b), 3)))
        edge_wins.sort()

        # Pier candidates: bay seams + solid piers + midpoints between adjacent windows
        raw_cands: List[float] = []
        for s in list(e.get("solid_piers", [])) + list(e.get("bay_seams", [])):
            wp = p0 + edir * float(s)
            raw_cands.append(round(float(np.dot(wp - origin, u_dir)), 3))
        for i in range(len(edge_wins) - 1):
            mid_u = 0.5 * (edge_wins[i][1] + edge_wins[i + 1][0])
            raw_cands.append(round(mid_u, 3))

        # Keep only pier coordinates clear of window interiors
        clean_cands = [
            u for u in raw_cands
            if not any(wa + 0.08 < u < wb - 0.08 for wa, wb in edge_wins)
        ]
        if is_north:
            n_piers.extend(clean_cands)
            n_wins.extend(edge_wins)
        else:
            s_piers.extend(clean_cands)
            s_wins.extend(edge_wins)

    def _dedup(vals: List[float]) -> List[float]:
        vals.sort()
        out: List[float] = []
        for u in vals:
            if not out or abs(u - out[-1]) >= 0.22:
                out.append(u)
        return out

    n_out = _dedup(n_piers)
    s_out = _dedup(s_piers)
    if not n_out and s_out:
        n_out = list(s_out)
    elif not s_out and n_out:
        s_out = list(n_out)
    return n_out, s_out, sorted(n_wins), sorted(s_wins)


def _snap_u_to_pier(
    val_u: float,
    pier_us: Sequence[float],
    win_ivs: Sequence[Tuple[float, float]],
    lo_ok: float,
    hi_ok: float,
    tol: float = 1.65,
) -> Tuple[float, bool, bool]:
    """Snap a single U coordinate to nearest exterior pier/seam outside window glass.
    Returns (chosen_u, was_snapped, has_conflict).
    """
    val = max(lo_ok, min(hi_ok, val_u))
    if not pier_us:
        in_win = any(wa + 0.10 < val < wb - 0.10 for wa, wb in win_ivs)
        return round(val, 3), False, in_win
    cands = [p for p in pier_us if lo_ok <= p <= hi_ok and abs(p - val) <= tol]
    if cands:
        best = min(cands, key=lambda p: abs(p - val))
        return round(best, 3), True, False
    # Check if raw value lands inside an exterior window opening
    in_win = any(wa + 0.10 < val < wb - 0.10 for wa, wb in win_ivs)
    if in_win:
        # Try wider tolerance to avoid bisecting glass
        wide = [p for p in pier_us if lo_ok <= p <= hi_ok]
        if wide:
            best = min(wide, key=lambda p: abs(p - val))
            if abs(best - val) <= 2.4:
                return round(best, 3), True, False
    nearest = min(abs(p - val) for p in pier_us)
    return round(val, 3), False, (in_win or nearest > 0.45)


def _compute_room_splits_snapped(
    u0: float,
    u1: float,
    target_rw: float,
    pier_us: Sequence[float],
    win_ivs: Sequence[Tuple[float, float]] = (),
    snap_to_piers: bool = True,
    min_rw: float = 2.35,
) -> Tuple[List[float], int, int]:
    span = u1 - u0
    if span < min_rw * 1.85:
        return [], 0, 0
    tgt = max(2.6, target_rw)

    if snap_to_piers and pier_us:
        # True architectural bay-grid splitting: choose a subset of actual exterior piers
        # minimizing deviation from target_rw so NO partition ever hits a window center!
        min_snap_rw = 2.05
        max_room_w = max(5.8, tgt * 1.65)
        nodes = [round(u0, 3)] + [
            round(p, 3) for p in sorted(pier_us)
            if (u0 + min_snap_rw) <= p <= (u1 - min_snap_rw)
        ] + [round(u1, 3)]
        # Deduplicate very close nodes
        clean_nodes: List[float] = [nodes[0]]
        for x in nodes[1:-1]:
            if x - clean_nodes[-1] >= min_snap_rw:
                clean_nodes.append(x)
        if nodes[-1] - clean_nodes[-1] < min_snap_rw and len(clean_nodes) > 1:
            clean_nodes.pop()
        clean_nodes.append(nodes[-1])

        m = len(clean_nodes)
        if m >= 3:
            INF = 1e18
            dp = [INF] * m
            prev = [-1] * m
            dp[0] = 0.0
            for j in range(1, m):
                for i in range(j):
                    w = clean_nodes[j] - clean_nodes[i]
                    if w < min_snap_rw:
                        continue
                    # Strongly prefer rooms <= max_room_w, penalize tiny or huge rooms smoothly
                    pen = (w - tgt) ** 2
                    if w > max_room_w:
                        pen += 4.0 * ((w - max_room_w) ** 2)
                    if w < min_rw:
                        pen += 3.0 * ((min_rw - w) ** 2)
                    cand = dp[i] + pen
                    if cand < dp[j]:
                        dp[j] = cand
                        prev[j] = i
            if dp[m - 1] < INF * 0.5:
                path: List[int] = []
                cur = m - 1
                while cur > 0:
                    path.append(cur)
                    cur = prev[cur]
                path.reverse()
                splits = [clean_nodes[idx] for idx in path[:-1]]
                if splits:
                    return splits, len(splits), 0
        # No interior pier fits inside [u0+2.05, u1-2.05]: keep as one clean open room if reasonable
        if span <= max_room_w:
            return [], 0, 0

    n_rooms = max(1, min(7, int(round(span / tgt))))
    if n_rooms <= 1:
        return [], 0, 0

    ideals = [u0 + span * (k / n_rooms) for k in range(1, n_rooms)]
    splits: List[float] = []
    snapped_cnt, conflict_cnt = 0, 0
    for idx_i, id_u in enumerate(ideals):
        rem_rooms = n_rooms - (idx_i + 1)
        lo_ok = (splits[-1] if splits else u0) + min_rw
        hi_ok = u1 - min_rw * max(1, rem_rooms)
        if lo_ok > hi_ok:
            continue
        if snap_to_piers:
            chosen, was_snapped, is_conflict = _snap_u_to_pier(id_u, pier_us, win_ivs, lo_ok, hi_ok, tol=1.75)
            snapped_cnt += int(was_snapped)
            conflict_cnt += int(is_conflict)
        else:
            chosen = round(max(lo_ok, min(hi_ok, id_u)), 3)
        splits.append(chosen)
    return splits, snapped_cnt, conflict_cnt


def _extract_main_entrance_info(
    tiers_meta: Sequence[Dict[str, Any]],
    origin: np.ndarray,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
    hu: float,
    hv: float,
) -> Tuple[Tuple[float, float, float, float], str]:
    """Return ((u0, u1, v0, v1), side_tag) mandatory lobby clearance box behind main entrance door."""
    t0 = tiers_meta[0]
    main_edge = next((e for e in t0.get("edges", []) if e.get("is_main")), None)
    clear_w = min(4.4, max(3.2, hu * 0.56))
    clear_d = min(3.4, max(2.4, hv * 0.65))
    if main_edge is None:
        return (-clear_w * 0.5, clear_w * 0.5, -hv, -hv + clear_d), "south"
    p0 = main_edge.get("wall_p0", main_edge["p0"])
    mid_w = p0 + main_edge["edir"] * (main_edge["elen"] * 0.5)
    in_n = -main_edge["out_n"]
    cu = float(np.dot(mid_w - origin, u_dir))
    cv = float(np.dot(mid_w - origin, v_dir))
    in_u = float(np.dot(in_n, u_dir))
    in_v = float(np.dot(in_n, v_dir))
    if abs(in_v) >= abs(in_u):
        va, vb = cv, cv + math.copysign(clear_d, in_v)
        side = "south" if in_v > 0 else "north"
        return (round(cu - clear_w * 0.5, 3), round(cu + clear_w * 0.5, 3), round(min(va, vb), 3), round(max(va, vb), 3)), side
    ua, ub = cu, cu + math.copysign(clear_d, in_u)
    side = "west" if in_u > 0 else "east"
    return (round(min(ua, ub), 3), round(max(ua, ub), 3), round(cv - clear_w * 0.5, 3), round(cv + clear_w * 0.5, 3)), side


def compute_area_based_core_counts(
    floor_area_m2: float,
    total_floors: int,
    total_height: float,
    L_u: float,
    building_type: str = "public",
    include_elevator: bool = True,
) -> Tuple[int, int]:
    """Size stairwell and elevator counts according to floor area & GB 50016 / GB 50352 guidance.
    - Stairwells: >= 2 for floor area >= 200 m² (or public/high-rise >= 21m with length >= 12m).
    - Elevators: 0 if disabled; >= 1 for >= 4F or >12m; 2 for >= 220 m² & >= 7F (or >21m);
                 3 for >= 320 m² & >= 40m (public/office).
    """
    if (floor_area_m2 >= 200.0 or total_height > 21.0 or total_floors >= 7) and L_u >= 12.0:
        req_stairs = 2
    else:
        req_stairs = 1

    if not include_elevator:
        return req_stairs, 0

    if total_floors >= 7 or total_height > 21.0:
        if building_type == "public" and floor_area_m2 >= 320.0 and total_height >= 40.0:
            req_elevs = 3
        elif floor_area_m2 >= 220.0:
            req_elevs = 2
        else:
            req_elevs = 1
    elif total_floors >= 4 or total_height > 12.0:
        req_elevs = 1
    else:
        req_elevs = 1 if floor_area_m2 >= 80.0 else 0

    return req_stairs, req_elevs


def _build_floor_perimeter_walls(
    tm: Dict[str, Any],
    f_idx: int,
    z_wall0: float,
    wall_h: float,
    cp_raw: Polygon,
    add_world_box: Callable[[Sequence[float], Sequence[float], float, float, Any, str], None],
    wall_mat: Any,
    frame_mat: Any,
    core_polys_2d: Sequence[Polygon] = (),
    skip_polys_2d: Sequence[Polygon] = (),
    inward_off: float = 0.30,
    wall_t: float = 0.10,
) -> Tuple[int, int]:
    """Build continuous interior lining walls along all exterior edges of a floor,
    precisely punching out recorded exterior window & door openings while keeping
    solid interior walls everywhere else (corners, piers, sills, headers, blank walls).

    Returns (wall_segments_built, window_cutouts_built).
    """
    walls_built = 0
    cutouts_built = 0
    clip_poly = cp_raw.buffer(-(inward_off - wall_t * 0.6), join_style=2)
    if clip_poly.is_empty:
        return 0, 0

    core_union_cuts = [p.buffer(0.06, join_style=2) for p in core_polys_2d if not p.is_empty]
    skip_cuts = [p.buffer(0.08, join_style=2) for p in skip_polys_2d if not p.is_empty]

    z_wall1 = z_wall0 + wall_h

    for e in tm.get("edges", []):
        p0 = np.asarray(e.get("wall_p0", e["p0"]), dtype=float)
        p1 = np.asarray(e.get("wall_p1", e["p1"]), dtype=float)
        edir = np.asarray(e["edir"], dtype=float)
        out_n = np.asarray(e["out_n"], dtype=float)
        yaw = float(e["yaw"])
        elen = float(np.linalg.norm(p1 - p0))
        if elen < 0.6:
            continue

        # Inward wall centerline
        q0 = p0 - out_n * inward_off
        q1 = p1 - out_n * inward_off
        line = LineString([(float(q0[0]), float(q0[1])), (float(q1[0]), float(q1[1]))])
        clipped = line.intersection(clip_poly)
        if clipped.is_empty:
            continue

        # Extract 1D s-intervals along edir from q0
        if clipped.geom_type == "LineString":
            lines = [clipped]
        elif clipped.geom_type == "MultiLineString":
            lines = list(clipped.geoms)
        else:
            lines = [g for g in getattr(clipped, "geoms", []) if g.geom_type == "LineString"]

        base_ivs: List[Tuple[float, float]] = []
        for ls in lines:
            c = list(ls.coords)
            if len(c) < 2:
                continue
            sa = float(np.dot(np.array(c[0]) - q0, edir))
            sb = float(np.dot(np.array(c[-1]) - q0, edir))
            if sb < sa:
                sa, sb = sb, sa
            if sb - sa >= 0.12:
                base_ivs.append((sa, sb))
        if not base_ivs:
            continue

        # Subtract core walls (stairwells/elevators already enclose their exterior edge) and skybridges
        exclude_1d: List[Tuple[float, float]] = []
        for poly_cut in core_union_cuts + skip_cuts:
            inter = line.intersection(poly_cut)
            if inter.is_empty:
                continue
            sub_ls = [inter] if inter.geom_type == "LineString" else (
                list(inter.geoms) if inter.geom_type == "MultiLineString"
                else [g for g in getattr(inter, "geoms", []) if g.geom_type == "LineString"]
            )
            for ls in sub_ls:
                c = list(ls.coords)
                if len(c) < 2:
                    continue
                sa = float(np.dot(np.array(c[0]) - q0, edir))
                sb = float(np.dot(np.array(c[-1]) - q0, edir))
                if sb < sa:
                    sa, sb = sb, sa
                if sb - sa >= 0.05:
                    exclude_1d.append((sa, sb))

        valid_spans = _subtract_intervals_1d(base_ivs, exclude_1d, min_len=0.10)
        if not valid_spans:
            continue

        # Collect floor openings on this edge
        raw_ops = list(e.get("floor_openings", {}).get(f_idx, []))
        raw_ops.sort(key=lambda o: float(o["s0"]))

        def _emit_wall(sa: float, sb: float, za: float, zb: float, mat: Any, tag: str, thick: float = wall_t) -> None:
            nonlocal walls_built
            w_s = sb - sa
            h_z = zb - za
            if w_s < 0.04 or h_z < 0.04:
                return
            mid_xy = q0 + edir * (0.5 * (sa + sb))
            add_world_box([w_s, thick, h_z], [float(mid_xy[0]), float(mid_xy[1]), 0.5 * (za + zb)], yaw, 0.0, mat, tag)
            if tag == "int_perim_wall":
                walls_built += 1

        for seg_a, seg_b in valid_spans:
            cursor = seg_a
            for op in raw_ops:
                os0 = max(seg_a, float(op["s0"]))
                os1 = min(seg_b, float(op["s1"]))
                if os1 - os0 < 0.12:
                    continue
                oz0 = max(z_wall0, min(z_wall1, float(op["z0"])))
                oz1 = max(z_wall0, min(z_wall1, float(op["z1"])))
                if oz1 - oz0 < 0.15:
                    continue
                # Full-height solid pier before this opening
                if os0 - cursor > 0.06:
                    _emit_wall(cursor, os0, z_wall0, z_wall1, wall_mat, "int_perim_wall")
                # Sill wall below opening
                if oz0 - z_wall0 > 0.06:
                    _emit_wall(os0, os1, z_wall0, oz0, wall_mat, "int_perim_wall")
                # Header wall above opening
                if z_wall1 - oz1 > 0.06:
                    _emit_wall(os0, os1, oz1, z_wall1, wall_mat, "int_perim_wall")
                # Subtle inner reveal casing around punched window openings (only on unclipped edges)
                if op.get("kind") == "window" and (os1 - os0) > 0.30 and (oz1 - oz0) > 0.30:
                    ft = 0.045
                    fd = wall_t + 0.025
                    if float(op["s0"]) >= seg_a - 0.02:
                        _emit_wall(os0, os0 + ft, oz0, oz1, frame_mat, "int_perim_wframe", thick=fd)
                    if float(op["s1"]) <= seg_b + 0.02:
                        _emit_wall(os1 - ft, os1, oz0, oz1, frame_mat, "int_perim_wframe", thick=fd)
                    _emit_wall(os0, os1, oz0, oz0 + ft, frame_mat, "int_perim_wframe", thick=fd)
                    _emit_wall(os0, os1, oz1 - ft, oz1, frame_mat, "int_perim_wframe", thick=fd)
                cutouts_built += 1
                cursor = max(cursor, os1)
            # Trailing solid pier after last opening
            if seg_b - cursor > 0.06:
                _emit_wall(cursor, seg_b, z_wall0, z_wall1, wall_mat, "int_perim_wall")

    return walls_built, cutouts_built


def build_building_interior(
    master_scene: trimesh.Scene,
    building_id: str,
    tiers_meta: Sequence[Dict[str, Any]],
    mat_bundle: Optional[Dict[str, Any]] = None,
    include_elevator: bool = True,
    slab_thickness: float = 0.22,
    wall_thickness: float = 0.14,
    glass_alpha: float = 0.17,
    interior_plan: Optional[Any] = None,
    building_type: str = "public",
    place_furniture: bool = False,
    zoned_volumes: Optional[Sequence[Dict[str, Any]]] = None,
    skip_slabs: bool = False,
    skip_top_ceiling: bool = False,
    skip_perimeter_walls: bool = False,
    allow_cores: bool = True,
    _out_holes: Optional[List[Tuple[Polygon, float]]] = None,
    _out_core_polys: Optional[List[Tuple[Polygon, float]]] = None,
) -> Dict[str, Any]:
    """Build realistic, high-efficiency, code-compliant architectural interior layouts:
    - Stairwells & elevator banks are integrated FLUSH into the room-corridor grid
      (sharing walls directly with adjacent rooms and opening cleanly onto the corridor
      or an integrated lift lobby — ZERO floating boxes or wasted moats!)
    - High space utilization across both sides of the corridor (including both sides
      of the 1F main-entrance lobby and full continuous bands on upper floors)
    - Continuous interior perimeter walls around every floor with exact exterior
      window & door cutouts punched open (solid walls everywhere outside windows)
    - 4-sided enclosed stairwells per GB 50016 §6.4.2 / GB 55037 §7.1.8 with exterior windows
    - Partition walls snapped to exterior solid piers/seams (avoiding hitting window centers)
    - Full zoned-height compatibility when zoned_volumes is provided
    """
    if zoned_volumes and len(zoned_volumes) >= 2:
        return _build_zoned_building_interior(
            master_scene, building_id, tiers_meta, zoned_volumes,
            mat_bundle=mat_bundle, include_elevator=include_elevator,
            slab_thickness=slab_thickness, wall_thickness=wall_thickness,
            glass_alpha=glass_alpha, interior_plan=interior_plan,
            building_type=building_type, place_furniture=place_furniture,
        )

    core_pos = str(getattr(interior_plan, "core_position", "west_end") or "west_end")
    corr_style = str(getattr(interior_plan, "corridor_style", "auto") or "auto")
    elev_pos = str(getattr(interior_plan, "elevator_position", "beside_stair") or "beside_stair")
    target_rw = float(getattr(interior_plan, "target_room_width_m", 3.8) or 3.8)
    want_stair_win = bool(getattr(interior_plan, "stair_window_on_exterior", True))
    snap_piers = bool(getattr(interior_plan, "auto_snap_walls_to_piers", True))

    if not include_elevator:
        elev_pos = "none"

    stats: Dict[str, Any] = {
        "floors_built": 0,
        "slabs_built": 0,
        "stair_flights_built": 0,
        "stair_windows_built": 0,
        "stair_win_area_m2_per_floor": 0.0,
        "stair_enclosed": True,
        "floor_area_m2": 0.0,
        "req_stairs": 1,
        "stairs_count": 0,
        "req_elevators": 0,
        "elevators_count": 0,
        "elevator_stops": 0,
        "main_entrance_blocked": False,
        "rooms_built": 0,
        "door_frames_built": 0,
        "walls_snapped_to_piers": 0,
        "wall_window_conflicts": 0,
        "perimeter_walls_built": 0,
        "perimeter_window_cutouts": 0,
        "core_integrated": True,
        "space_utilization_ratio": 0.0,
        "net_usable_ratio": 0.0,
        "core_position": core_pos,
        "elevator_position": elev_pos,
        "corridor_style": corr_style,
        "corridor_width_m": 0.0,
        "room_door_width_m": 1.0,
        "double_loaded": False,
        "furniture_items": 0,
        "empty_rooms": 0,
        "ac_units_interior": 0,
        "room_types": {},
    }
    if not tiers_meta:
        return stats

    furn_mats = make_furniture_materials() if place_furniture else {}

    # Interior neutral PBR materials
    m_slab = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.84, 0.82, 0.78, 1.0], metallicFactor=0.0, roughnessFactor=0.82)
    m_part = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.93, 0.91, 0.87, 1.0], metallicFactor=0.0, roughnessFactor=0.88)
    m_perim = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.90, 0.88, 0.84, 1.0], metallicFactor=0.0, roughnessFactor=0.86)
    m_shaft = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.66, 0.68, 0.72, 1.0], metallicFactor=0.05, roughnessFactor=0.80)
    m_frame = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.30, 0.22, 0.16, 1.0], metallicFactor=0.08, roughnessFactor=0.52)
    m_win_trim = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.34, 0.36, 0.40, 1.0], metallicFactor=0.25, roughnessFactor=0.45)
    m_elev_frame = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.24, 0.26, 0.30, 1.0], metallicFactor=0.55, roughnessFactor=0.36)
    m_elev_door = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.68, 0.72, 0.76, 1.0], metallicFactor=0.65, roughnessFactor=0.28)
    m_stair = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.58, 0.60, 0.64, 1.0], metallicFactor=0.10, roughnessFactor=0.68)
    m_rail = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.20, 0.22, 0.26, 1.0], metallicFactor=0.60, roughnessFactor=0.32)
    ga = max(0.05, min(1.0, float(glass_alpha)))
    m_st_glass = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[0.60, 0.80, 0.94, ga], metallicFactor=0.10, roughnessFactor=0.06,
        alphaMode="BLEND", doubleSided=True,
    )

    cnt = [0]
    active_safe_poly: List[Optional[Polygon]] = [None]

    def add_mesh(m: trimesh.Trimesh, mat: trimesh.visual.material.Material, tag: str = "int") -> None:
        uvs = recompute_world_box_uv(m, 1.0, 1.0, 1.0, uv_scale=2.0)
        m.visual = trimesh.visual.TextureVisuals(uv=uvs, material=mat)
        cnt[0] += 1
        k = f"{building_id}_{tag}_{cnt[0]}"
        master_scene.geometry[k] = m
        master_scene.graph.update(frame_to=f"{k}_n", matrix=np.eye(4), geometry=k)

    def add_local_box(
        ext: Sequence[float],
        local_center: Sequence[float],
        origin: np.ndarray,
        yaw: float,
        z0: float,
        mat: trimesh.visual.material.Material,
        tag: str = "int",
        rot_y_deg: float = 0.0,
        rot_x_deg: float = 0.0,
    ) -> None:
        sp = active_safe_poly[0]
        bm = trimesh.creation.box(extents=[float(x) for x in ext])
        if abs(rot_x_deg) > 1e-5:
            bm.apply_transform(trimesh.transformations.rotation_matrix(math.radians(rot_x_deg), [1, 0, 0]))
        if abs(rot_y_deg) > 1e-5:
            bm.apply_transform(trimesh.transformations.rotation_matrix(math.radians(rot_y_deg), [0, 1, 0]))
        bm.apply_translation([float(c) for c in local_center])
        if abs(yaw) > 1e-5:
            bm.apply_transform(trimesh.transformations.rotation_matrix(yaw, [0, 0, 1]))
        bm.apply_translation([float(origin[0]), float(origin[1]), float(z0)])
        if sp is not None:
            pts2 = bm.vertices[:, :2]
            if not sp.contains(MultiPoint(pts2).convex_hull):
                return
        add_mesh(bm, mat, tag=tag)

    def add_world_box(
        ext: Sequence[float],
        world_center: Sequence[float],
        yaw_rad: float,
        _unused: float,
        mat: trimesh.visual.material.Material,
        tag: str = "int_perim_wall",
    ) -> None:
        sp = active_safe_poly[0]
        bm = trimesh.creation.box(extents=[float(x) for x in ext])
        if abs(yaw_rad) > 1e-5:
            bm.apply_transform(trimesh.transformations.rotation_matrix(yaw_rad, [0, 0, 1]))
        bm.apply_translation([float(c) for c in world_center])
        if sp is not None:
            pts2 = bm.vertices[:, :2]
            if not sp.contains(MultiPoint(pts2).convex_hull):
                return
        add_mesh(bm, mat, tag=tag)

    def add_wall_with_door_u(
        u0: float, u1: float, v_center: float, z0: float, clear_h: float,
        door_u: float, door_w: float, door_h: float,
        origin: np.ndarray, yaw: float, wall_mat: Any, frame_mat: Any,
        wt: float = wall_thickness, tag_prefix: str = "int_room",
    ) -> None:
        span = u1 - u0
        if span <= 0.2:
            return
        dh = min(door_h, max(1.6, clear_h - 0.18))
        dw = min(door_w, max(0.75, span - 0.30))
        du_min = max(u0 + 0.12, min(u1 - 0.12 - dw, door_u - dw * 0.5))
        du_max = du_min + dw
        if du_min - u0 > 0.06:
            add_local_box([du_min - u0, wt, clear_h], [0.5 * (u0 + du_min), v_center, clear_h * 0.5], origin, yaw, z0, wall_mat, tag=f"{tag_prefix}_wall")
        if u1 - du_max > 0.06:
            add_local_box([u1 - du_max, wt, clear_h], [0.5 * (du_max + u1), v_center, clear_h * 0.5], origin, yaw, z0, wall_mat, tag=f"{tag_prefix}_wall")
        if clear_h - dh > 0.06:
            add_local_box([dw, wt, clear_h - dh], [0.5 * (du_min + du_max), v_center, dh + 0.5 * (clear_h - dh)], origin, yaw, z0, wall_mat, tag=f"{tag_prefix}_wall")
        jf_t, jf_d = 0.08, wt + 0.06
        add_local_box([jf_t, jf_d, dh], [du_min + jf_t * 0.5, v_center, dh * 0.5], origin, yaw, z0, frame_mat, tag=f"{tag_prefix}_dframe")
        add_local_box([jf_t, jf_d, dh], [du_max - jf_t * 0.5, v_center, dh * 0.5], origin, yaw, z0, frame_mat, tag=f"{tag_prefix}_dframe")
        add_local_box([dw, jf_d, jf_t], [0.5 * (du_min + du_max), v_center, dh - jf_t * 0.5], origin, yaw, z0, frame_mat, tag=f"{tag_prefix}_dframe")
        stats["door_frames_built"] += 1

    def add_wall_with_door_v(
        v0: float, v1: float, u_center: float, z0: float, clear_h: float,
        door_v: float, door_w: float, door_h: float,
        origin: np.ndarray, yaw: float, wall_mat: Any, frame_mat: Any,
        wt: float = wall_thickness, tag_prefix: str = "int_core",
    ) -> None:
        span = v1 - v0
        if span <= 0.2:
            return
        dh = min(door_h, max(1.6, clear_h - 0.18))
        dw = min(door_w, max(0.75, span - 0.30))
        dv_min = max(v0 + 0.12, min(v1 - 0.12 - dw, door_v - dw * 0.5))
        dv_max = dv_min + dw
        if dv_min - v0 > 0.06:
            add_local_box([wt, dv_min - v0, clear_h], [u_center, 0.5 * (v0 + dv_min), clear_h * 0.5], origin, yaw, z0, wall_mat, tag=f"{tag_prefix}_wall")
        if v1 - dv_max > 0.06:
            add_local_box([wt, v1 - dv_max, clear_h], [u_center, 0.5 * (dv_max + v1), clear_h * 0.5], origin, yaw, z0, wall_mat, tag=f"{tag_prefix}_wall")
        if clear_h - dh > 0.06:
            add_local_box([wt, dw, clear_h - dh], [u_center, 0.5 * (dv_min + dv_max), dh + 0.5 * (clear_h - dh)], origin, yaw, z0, wall_mat, tag=f"{tag_prefix}_wall")
        jf_t, jf_d = 0.08, wt + 0.06
        add_local_box([jf_d, jf_t, dh], [u_center, dv_min + jf_t * 0.5, dh * 0.5], origin, yaw, z0, frame_mat, tag=f"{tag_prefix}_dframe")
        add_local_box([jf_d, jf_t, dh], [u_center, dv_max - jf_t * 0.5, dh * 0.5], origin, yaw, z0, frame_mat, tag=f"{tag_prefix}_dframe")
        add_local_box([jf_d, dw, jf_t], [u_center, 0.5 * (dv_min + dv_max), dh - jf_t * 0.5], origin, yaw, z0, frame_mat, tag=f"{tag_prefix}_dframe")
        stats["door_frames_built"] += 1

    # Reference interior frame from top tier (smallest core_poly), inset 0.30m = exact interior perimeter centerline
    ref_core = tiers_meta[-1].get("core_poly", tiers_meta[-1]["poly"])
    inner_ref = ref_core.buffer(-0.30, join_style=2)
    if inner_ref.is_empty:
        inner_ref = ref_core
    if inner_ref.geom_type == "MultiPolygon":
        inner_ref = max(inner_ref.geoms, key=lambda g: g.area)
    u_dir, v_dir, yaw, L_u, W_v, origin = _obb_frame(inner_ref)
    hu, hv = L_u * 0.5, W_v * 0.5
    u_lo, u_hi = -hu, hu
    v_lo, v_hi = -hv, hv

    total_floors_count = sum(tm["n_floors"] for tm in tiers_meta)
    total_height = float(tiers_meta[-1]["z1"])
    floor_area = round(float(inner_ref.area), 1)

    north_piers, south_piers, north_wins, south_wins = _extract_exterior_u_piers_by_side(
        tiers_meta, origin, u_dir, v_dir
    )
    ent_clear, ent_side = _extract_main_entrance_info(tiers_meta, origin, u_dir, v_dir, hu, hv)

    # Corridor style & bounds (computed BEFORE cores so cores flush-align with corridor & outer walls!)
    if corr_style == "double_loaded":
        double_loaded = W_v >= 7.0
    elif corr_style in ("single_loaded_south", "single_loaded_north"):
        double_loaded = False
    else:
        double_loaded = W_v >= 7.4
        corr_style = "double_loaded" if double_loaded else "single_loaded_south"

    if building_type == "residential":
        corr_w = round(min(1.80, max(1.50, W_v * 0.15)), 2)
    else:
        corr_w = round(min(2.05, max(1.65, W_v * 0.17)), 2)

    if double_loaded:
        corr_v0, corr_v1 = round(-corr_w * 0.5, 3), round(corr_w * 0.5, 3)
    elif corr_style == "single_loaded_north":
        corr_v0, corr_v1 = round(v_hi - corr_w, 3), round(v_hi, 3)
    else:
        corr_v0, corr_v1 = round(v_lo, 3), round(v_lo + corr_w, 3)

    stats["corridor_style"] = corr_style
    stats["corridor_width_m"] = corr_w
    stats["double_loaded"] = double_loaded

    # On single-loaded buildings where the main entrance opens directly onto the corridor,
    # the corridor itself IS the entrance foyer — do not carve into rooms across the corridor!
    if (not double_loaded) and (
        (corr_style == "single_loaded_south" and ent_side == "south")
        or (corr_style == "single_loaded_north" and ent_side == "north")
    ):
        ent_clear = (ent_clear[0], ent_clear[1], corr_v0, corr_v1)

    # Size stairwells & elevators from floor area + height (GB 50016 / GB 50352)
    if allow_cores:
        req_stairs, req_elevs = compute_area_based_core_counts(
            floor_area, total_floors_count, total_height, L_u,
            building_type=building_type, include_elevator=(elev_pos != "none"),
        )
    else:
        req_stairs, req_elevs = 0, 0
    stats["floor_area_m2"] = floor_area
    stats["req_stairs"] = req_stairs
    stats["req_elevators"] = req_elevs

    # Choose which room band holds the vertical core(s):
    # - single_loaded_north -> core on south band [v_lo, corr_v0]
    # - double_loaded with north entrance -> core on south band [v_lo, corr_v0]
    # - otherwise -> core on north band [corr_v1, v_hi]
    core_on_north = True
    if corr_style == "single_loaded_north":
        core_on_north = False
    elif double_loaded and ent_side == "north":
        core_on_north = False

    if core_on_north:
        core_v_corr, core_v_ext = corr_v1, v_hi
        core_door_side = "-V"
        core_piers, core_wins = north_piers, north_wins
        opp_v_corr, opp_v_ext = corr_v0, v_lo
        opp_piers, opp_wins = south_piers, south_wins
    else:
        core_v_corr, core_v_ext = corr_v0, v_lo
        core_door_side = "+V"
        core_piers, core_wins = south_piers, south_wins
        opp_v_corr, opp_v_ext = corr_v1, v_hi
        opp_piers, opp_wins = north_piers, north_wins

    band_d = abs(core_v_ext - core_v_corr)
    band_v0 = min(core_v_corr, core_v_ext)
    band_v1 = max(core_v_corr, core_v_ext)

    # Integrated Stairwell sizing: ALWAYS spans FULL band depth [band_v0, band_v1] (flush corridor <-> exterior!)
    if band_d >= 3.25:
        st_u_w = round(min(2.85, max(2.40, band_d * 0.56)), 3)
        stair_orient = "V"
    else:
        st_u_w = round(min(4.0, max(3.2, L_u * 0.24)), 3)
        stair_orient = "U"

    # Integrated Elevator shaft sizing: shares side walls directly with stairwell & rooms,
    # with an integrated Lift Lobby in front opening directly onto the corridor!
    el_shaft_w_nom = 2.00
    el_shaft_d = round(min(2.05, max(1.65, band_d)), 3)
    mep_back_box_v: Optional[Tuple[float, float]] = None
    if band_d <= el_shaft_d + 0.85:
        # Shallow band: elevator spans full depth, doors flush on corridor wall
        el_v0, el_v1 = band_v0, band_v1
        has_lift_lobby = False
    elif band_d >= el_shaft_d + 2.95:
        # Very deep band (e.g. >= 5.0m single-loaded): cap lift lobby at 2.15m and put enclosed MEP/pipe shaft behind elevator
        lobby_cap = 2.15
        if core_on_north:
            el_v0 = round(corr_v1 + lobby_cap, 3)
            el_v1 = round(el_v0 + el_shaft_d, 3)
            mep_back_box_v = (el_v1, band_v1)
        else:
            el_v1 = round(corr_v0 - lobby_cap, 3)
            el_v0 = round(el_v1 - el_shaft_d, 3)
            mep_back_box_v = (band_v0, el_v0)
        has_lift_lobby = True
    elif core_on_north:
        # North band: shaft flush at exterior back [v_hi - el_d, v_hi], lift lobby in front [corr_v1, el_v0]
        el_v1 = band_v1
        el_v0 = round(band_v1 - el_shaft_d, 3)
        has_lift_lobby = True
    else:
        # South band: shaft flush at exterior south [v_lo, v_lo + el_d], lift lobby in front [el_v1, corr_v0]
        el_v0 = band_v0
        el_v1 = round(band_v0 + el_shaft_d, 3)
        has_lift_lobby = True

    # Build contiguous core intervals & exact complement room wings (ZERO gaps!)
    # Each stair: (u0, u1, v0, v1, door_side, orient)
    stair_boxes: List[Tuple[float, float, float, float, str, str]] = []
    # Each elev: (u0, u1, v0, v1, door_side)
    elev_boxes: List[Tuple[float, float, float, float, str]] = []
    # Each lift lobby (for space accounting & side wall framing): (u0, u1, v0, v1)
    lift_lobby_boxes: List[Tuple[float, float, float, float]] = []

    def _add_elev_bank(bank_u0: float, n_el: int, step_w: float) -> Tuple[float, float]:
        for k in range(n_el):
            eu0 = round(bank_u0 + k * step_w, 3)
            eu1 = round(eu0 + step_w, 3)
            elev_boxes.append((eu0, eu1, el_v0, el_v1, core_door_side))
        b_u1 = round(bank_u0 + n_el * step_w, 3)
        if has_lift_lobby:
            if core_on_north:
                lift_lobby_boxes.append((round(bank_u0, 3), b_u1, corr_v1, el_v0))
            else:
                lift_lobby_boxes.append((round(bank_u0, 3), b_u1, el_v1, corr_v0))
        return round(bank_u0, 3), b_u1

    if allow_cores and req_stairs >= 2:
        # Opposite-end dual evacuation stairwells flush against west & east walls
        s1_u0, s1_u1 = round(u_lo, 3), round(u_lo + st_u_w, 3)
        s2_u0, s2_u1 = round(u_hi - st_u_w, 3), round(u_hi, 3)
        stair_boxes.append((s1_u0, s1_u1, band_v0, band_v1, core_door_side, stair_orient))
        stair_boxes.append((s2_u0, s2_u1, band_v0, band_v1, core_door_side, stair_orient))
        stats["core_position"] = "dual_ends"

        if req_elevs > 0:
            mid_span = s2_u0 - s1_u1
            bank_total_u = min(req_elevs * el_shaft_w_nom, max(1.65 * req_elevs, mid_span))
            if mid_span < 1.65 * req_elevs:
                eff_n = max(1, int(mid_span // 1.65))
                bank_total_u = min(eff_n * el_shaft_w_nom, mid_span)
            else:
                eff_n = req_elevs
            el_step = bank_total_u / max(1, eff_n)
            # Center elevator bank aligned with main entrance ONLY if both flanking rooms are >= 2.35m;
            # otherwise group flush against Stair 1 so remaining space forms one full-size room wing!
            if (mid_span - bank_total_u) >= 4.70:
                raw_bu0 = -0.5 * bank_total_u
                # Gently snap bank_u0 to an exterior pier if within 0.55m and both wings remain >= 2.35m
                if snap_piers and core_piers:
                    cands = [
                        p for p in core_piers
                        if abs(p - raw_bu0) <= 0.55
                        and (p - s1_u1) >= 2.35
                        and (s2_u0 - (p + bank_total_u)) >= 2.35
                    ]
                    if cands:
                        raw_bu0 = min(cands, key=lambda p: abs(p - raw_bu0))
                _add_elev_bank(raw_bu0, eff_n, el_step)
            elif mid_span >= bank_total_u - 0.05:
                _add_elev_bank(s1_u1, eff_n, el_step)

    elif allow_cores and req_stairs == 1:
        bank_w = req_elevs * el_shaft_w_nom
        if L_u - st_u_w - bank_w < 2.3 and req_elevs > 0:
            el_step = max(1.65, min(el_shaft_w_nom, (L_u - st_u_w - 2.3) / req_elevs))
            bank_w = req_elevs * el_step
        else:
            el_step = el_shaft_w_nom

        if core_pos == "east_end":
            su0, su1 = round(u_hi - st_u_w, 3), round(u_hi, 3)
            stair_boxes.append((su0, su1, band_v0, band_v1, core_door_side, stair_orient))
            if req_elevs > 0 and su0 - bank_w >= u_lo:
                _add_elev_bank(su0 - bank_w, req_elevs, el_step)
        elif core_pos in ("north_center", "center_core") and (L_u - (st_u_w + bank_w)) >= 4.70:
            total_cw = st_u_w + bank_w
            su0 = round(-0.5 * total_cw, 3)
            su1 = round(su0 + st_u_w, 3)
            stair_boxes.append((su0, su1, band_v0, band_v1, core_door_side, stair_orient))
            if req_elevs > 0:
                _add_elev_bank(su1, req_elevs, el_step)
        else:
            # Default: west_end — Stair flush at west wall, Elevator flush beside Stair (ZERO gap!)
            su0, su1 = round(u_lo, 3), round(u_lo + st_u_w, 3)
            stair_boxes.append((su0, su1, band_v0, band_v1, core_door_side, stair_orient))
            if req_elevs > 0 and su1 + bank_w <= u_hi:
                _add_elev_bank(su1, req_elevs, el_step)

    # Validate core containment for non-rectangular footprints (L-shape, trapezoid, octagon)
    inner_safe = ref_core.buffer(-0.22, join_style=2)
    if inner_safe.is_empty:
        inner_safe = ref_core
    if inner_safe.geom_type == "MultiPolygon":
        inner_safe = max(inner_safe.geoms, key=lambda g: g.area)

    valid_stair_boxes: List[Tuple[float, float, float, float, str, str]] = []
    for sb in stair_boxes:
        s_box = (sb[0], sb[1], sb[2], sb[3])
        fitted = _find_box_inside_poly(
            sb[0], sb[2], sb[1] - sb[0], sb[3] - sb[2],
            inner_safe, origin, u_dir, v_dir, hu, hv,
            avoid_boxes=[ent_clear] + [x[:4] for x in valid_stair_boxes], pad=0.02,
        )
        if fitted is None and (sb[3] - sb[2]) > 2.6:
            # Compact fallback for tight L-shape/octagon corners
            comp_d = max(2.2, (sb[3] - sb[2]) * 0.72)
            comp_v0 = sb[3] - comp_d if core_on_north else sb[2]
            fitted = _find_box_inside_poly(
                sb[0], comp_v0, sb[1] - sb[0], comp_d,
                inner_safe, origin, u_dir, v_dir, hu, hv,
                avoid_boxes=[ent_clear] + [x[:4] for x in valid_stair_boxes], pad=0.02,
            )
        if fitted is not None:
            new_orient = "V" if (fitted[3] - fitted[2]) >= (fitted[1] - fitted[0]) else "U"
            valid_stair_boxes.append((fitted[0], fitted[1], fitted[2], fitted[3], sb[4], new_orient))
    stair_boxes = valid_stair_boxes

    valid_elev_boxes: List[Tuple[float, float, float, float, str]] = []
    valid_lift_lobbies: List[Tuple[float, float, float, float]] = []
    avoid_for_elev = [ent_clear] + [x[:4] for x in stair_boxes]
    for eb in elev_boxes:
        fitted = _find_box_inside_poly(
            eb[0], eb[2], eb[1] - eb[0], eb[3] - eb[2],
            inner_safe, origin, u_dir, v_dir, hu, hv,
            avoid_boxes=avoid_for_elev + [x[:4] for x in valid_elev_boxes], pad=0.0,
        )
        if fitted is not None:
            valid_elev_boxes.append((fitted[0], fitted[1], fitted[2], fitted[3], eb[4]))
            if core_on_north and fitted[2] > corr_v1 + 0.10:
                valid_lift_lobbies.append((fitted[0], fitted[1], corr_v1, fitted[2]))
            elif (not core_on_north) and fitted[3] < corr_v0 - 0.10:
                valid_lift_lobbies.append((fitted[0], fitted[1], fitted[3], corr_v0))
    elev_boxes = valid_elev_boxes
    lift_lobby_boxes = valid_lift_lobbies

    # Verify main entrance clearance strictly
    for sb in stair_boxes:
        if _rects_overlap(sb[:4], ent_clear, pad=0.0):
            stats["main_entrance_blocked"] = True
    for eb in elev_boxes:
        if _rects_overlap(eb[:4], ent_clear, pad=0.0):
            stats["main_entrance_blocked"] = True

    stats["stairs_count"] = len(stair_boxes)
    stats["elevators_count"] = len(elev_boxes)

    # Compute EXACT contiguous room wings as the complement of core U-spans (ZERO wasted gaps!)
    core_u_cuts: List[Tuple[float, float]] = []
    for sb in stair_boxes:
        if _rects_overlap((sb[0], sb[1], sb[2], sb[3]), (u_lo, u_hi, band_v0, band_v1), pad=-0.05):
            core_u_cuts.append((sb[0], sb[1]))
    for eb in elev_boxes:
        if _rects_overlap((eb[0], eb[1], eb[2], eb[3]), (u_lo, u_hi, band_v0, band_v1), pad=-0.05):
            core_u_cuts.append((eb[0], eb[1]))

    core_band_raw_wings = _subtract_intervals_1d([(u_lo, u_hi)], core_u_cuts, min_len=2.1)

    # Opposite band (when double_loaded): split neatly around 1F entrance lobby on 1F, continuous on 2F+!
    opp_v0 = min(opp_v_corr, opp_v_ext)
    opp_v1 = max(opp_v_corr, opp_v_ext)
    opp_band_raw_wings_upper: List[Tuple[float, float]] = [(u_lo, u_hi)] if double_loaded else []
    opp_band_raw_wings_1f: List[Tuple[float, float]] = []
    foyer_box_1f: Optional[Tuple[float, float, float, float]] = None

    if double_loaded:
        if _rects_overlap((u_lo, u_hi, opp_v0, opp_v1), ent_clear, pad=0.0):
            eu0, eu1 = max(u_lo, ent_clear[0]), min(u_hi, ent_clear[1])
            # Gently snap entrance lobby walls to exterior piers on the entrance facade while preserving >= 3.0m clear
            if snap_piers and opp_piers:
                c0 = [p for p in opp_piers if abs(p - eu0) <= 0.65 and p <= (ent_clear[0] + 0.35) and p >= u_lo + 2.2]
                if c0:
                    eu0 = min(c0, key=lambda p: abs(p - eu0))
                c1 = [p for p in opp_piers if abs(p - eu1) <= 0.65 and p >= (ent_clear[1] - 0.35) and p <= u_hi - 2.2]
                if c1:
                    eu1 = min(c1, key=lambda p: abs(p - eu1))
            foyer_box_1f = (round(eu0, 3), round(eu1, 3), opp_v0, opp_v1)
            opp_band_raw_wings_1f = _subtract_intervals_1d([(u_lo, u_hi)], [(eu0, eu1)], min_len=2.1)
        else:
            opp_band_raw_wings_1f = [(u_lo, u_hi)]

    # If a 1F entrance happens to overlap the core band (rare single_loaded_north/south edge case)
    core_band_raw_wings_1f = core_band_raw_wings
    if _rects_overlap((u_lo, u_hi, band_v0, band_v1), ent_clear, pad=0.0):
        core_band_raw_wings_1f = _subtract_intervals_1d(core_band_raw_wings, [(ent_clear[0], ent_clear[1])], min_len=2.1)

    def _build_snapped_wings(
        raw_wings: Sequence[Tuple[float, float]],
        pier_us: Sequence[float],
        win_ivs: Sequence[Tuple[float, float]],
    ) -> List[Tuple[float, float, List[float]]]:
        out: List[Tuple[float, float, List[float]]] = []
        for wu0, wu1 in raw_wings:
            if wu1 - wu0 < 2.1:
                continue
            sp, sc, cc = _compute_room_splits_snapped(
                wu0, wu1, target_rw, pier_us, win_ivs=win_ivs, snap_to_piers=snap_piers
            )
            out.append((round(wu0, 3), round(wu1, 3), sp))
            stats["walls_snapped_to_piers"] += sc
            stats["wall_window_conflicts"] += cc
        return out

    core_wings_upper = _build_snapped_wings(core_band_raw_wings, core_piers, core_wins)
    core_wings_1f = _build_snapped_wings(core_band_raw_wings_1f, core_piers, core_wins) if core_band_raw_wings_1f != core_band_raw_wings else core_wings_upper
    opp_wings_1f = _build_snapped_wings(opp_band_raw_wings_1f, opp_piers, opp_wins) if double_loaded else []
    opp_wings_upper = _build_snapped_wings(opp_band_raw_wings_upper, opp_piers, opp_wins) if double_loaded else []

    # Build hole polygons for upper-floor slab cutouts & core polygons for perimeter wall exclusion
    stair_holes = [_rect_poly_local(b[0], b[1], b[2], b[3], origin, u_dir, v_dir) for b in stair_boxes]
    elev_holes = [_rect_poly_local(b[0], b[1], b[2], b[3], origin, u_dir, v_dir) for b in elev_boxes]
    # Also record enclosed MEP/utility chase behind elevators when band_d is very deep
    mep_boxes: List[Tuple[float, float, float, float]] = []
    if mep_back_box_v is not None and elev_boxes:
        mv0, mv1 = mep_back_box_v
        if mv1 - mv0 >= 0.45:
            # Group contiguous elevator shafts into one clean MEP/pipe shaft behind them
            mep_boxes.append((elev_boxes[0][0], elev_boxes[-1][1], mv0, mv1))
    mep_polys = [_rect_poly_local(b[0], b[1], b[2], b[3], origin, u_dir, v_dir) for b in mep_boxes]
    if _out_holes is not None:
        for hpoly in stair_holes + elev_holes:
            _out_holes.append((hpoly, total_height))
    if _out_core_polys is not None:
        for cpoly in stair_holes + elev_holes + mep_polys:
            _out_core_polys.append((cpoly, total_height))

    # Space utilization accumulators
    tot_floor_area_all = 0.0
    tot_room_area_all = 0.0
    tot_core_area_all = 0.0
    tot_active_area_all = 0.0

    global_f = 0
    for tm in tiers_meta:
        cp_raw = tm.get("core_poly", tm["poly"])
        t_inner = cp_raw.buffer(-0.22, join_style=2)
        if t_inner.is_empty:
            t_inner = cp_raw
        if t_inner.geom_type == "MultiPolygon":
            t_inner = max(t_inner.geoms, key=lambda g: g.area)
        fh = tm["actual_fh"]

        t_safe = cp_raw.buffer(-0.18, join_style=2)
        if t_safe.is_empty:
            t_safe = cp_raw
        if t_safe.geom_type == "MultiPolygon":
            t_safe = max(t_safe.geoms, key=lambda g: g.area)
        active_safe_poly[0] = t_safe

        for f in range(tm["n_floors"]):
            zf = tm["z0"] + f * fh
            z_floor_top = zf + slab_thickness * 0.5 if global_f > 0 else zf + 0.18
            z_wall0 = z_floor_top
            wall_h = max(1.9, (zf + fh - slab_thickness * 0.5) - z_wall0)

            fl_area = float(t_inner.area)
            tot_floor_area_all += fl_area
            fl_room_area = 0.0
            fl_core_area = 0.0

            # 1. Floor slab with real cutouts for ALL stairwells & ALL elevators
            if not skip_slabs:
                slab_poly = t_inner
                if global_f > 0:
                    for sh in stair_holes:
                        slab_poly = slab_poly.difference(sh)
                    for eh in elev_holes:
                        slab_poly = slab_poly.difference(eh)
                if slab_poly.geom_type == "MultiPolygon":
                    slab_poly = max(slab_poly.geoms, key=lambda g: g.area)
                slab_h = 0.18 if global_f == 0 else slab_thickness
                slab_m = trimesh.creation.extrude_polygon(orient(slab_poly, sign=1.0), height=slab_h)
                slab_m.apply_translation([0, 0, zf if global_f == 0 else zf - slab_thickness * 0.5])
                add_mesh(slab_m, m_slab, tag="int_slab")
                stats["slabs_built"] += 1

            # 2. Continuous Interior Perimeter Walls with Exact Exterior Window & Door Cutouts
            if not skip_perimeter_walls:
                pw_cnt, pcut_cnt = _build_floor_perimeter_walls(
                    tm, f, z_wall0, wall_h, cp_raw, add_world_box,
                    wall_mat=m_perim, frame_mat=m_win_trim,
                    core_polys_2d=stair_holes + elev_holes + mep_polys,
                )
                stats["perimeter_walls_built"] += pw_cnt
                stats["perimeter_window_cutouts"] += pcut_cnt

            # 3. All 4-sided enclosed stairwells (GB 50016 §6.4.2 / GB 55037 §7.1.8)
            for st_u0, st_u1, sv0, sv1, st_door_side, st_orient in stair_boxes:
                sl_u = st_u1 - st_u0
                sl_v = sv1 - sv0
                st_mid_u = 0.5 * (st_u0 + st_u1)
                st_mid_v = 0.5 * (sv0 + sv1)
                fl_core_area += sl_u * sl_v

                # Left & right side walls (full band depth -> flush shared walls with adjacent elevator/rooms!)
                add_local_box([wall_thickness, sl_v, wall_h], [st_u0, st_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")
                add_local_box([wall_thickness, sl_v, wall_h], [st_u1, st_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")

                v_ext_wall = sv1 if st_door_side == "-V" else sv0
                v_door_wall = sv0 if st_door_side == "-V" else sv1

                # Exterior wall of stairwell with GB-compliant daylight/ventilation window (aligned to exterior window if present)
                if want_stair_win:
                    win_w = min(1.45, max(0.95, sl_u - 0.80))
                    win_sill = 0.95
                    win_h = min(1.50, max(1.05, wall_h - win_sill - 0.35))
                    win_uc = st_mid_u
                    # Try aligning stairwell window center with an overlapping exterior window on the core facade
                    for wa, wb in core_wins:
                        ov_a, ov_b = max(wa, st_u0 + 0.25), min(wb, st_u1 - 0.25)
                        if ov_b - ov_a >= 0.85:
                            win_uc = 0.5 * (ov_a + ov_b)
                            win_w = min(win_w, max(0.95, ov_b - ov_a))
                            break
                    wu0 = max(st_u0 + 0.18, win_uc - win_w * 0.5)
                    wu1 = min(st_u1 - 0.18, wu0 + win_w)
                    wu0 = max(st_u0 + 0.18, wu1 - win_w)
                    win_uc = 0.5 * (wu0 + wu1)
                    win_w = wu1 - wu0

                    if wu0 - st_u0 > 0.06:
                        add_local_box([wu0 - st_u0, wall_thickness, wall_h], [0.5 * (st_u0 + wu0), v_ext_wall, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")
                    if st_u1 - wu1 > 0.06:
                        add_local_box([st_u1 - wu1, wall_thickness, wall_h], [0.5 * (wu1 + st_u1), v_ext_wall, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")
                    add_local_box([win_w, wall_thickness, win_sill], [win_uc, v_ext_wall, win_sill * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")
                    if wall_h - (win_sill + win_h) > 0.06:
                        hh_w = wall_h - (win_sill + win_h)
                        add_local_box([win_w, wall_thickness, hh_w], [win_uc, v_ext_wall, win_sill + win_h + hh_w * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")
                    wft = 0.07
                    add_local_box([win_w, wall_thickness + 0.05, wft], [win_uc, v_ext_wall, win_sill + wft * 0.5], origin, yaw, z_wall0, m_elev_frame, tag="int_stair_win_frame")
                    add_local_box([win_w, wall_thickness + 0.05, wft], [win_uc, v_ext_wall, win_sill + win_h - wft * 0.5], origin, yaw, z_wall0, m_elev_frame, tag="int_stair_win_frame")
                    add_local_box([wft, wall_thickness + 0.05, win_h], [wu0 + wft * 0.5, v_ext_wall, win_sill + win_h * 0.5], origin, yaw, z_wall0, m_elev_frame, tag="int_stair_win_frame")
                    add_local_box([wft, wall_thickness + 0.05, win_h], [wu1 - wft * 0.5, v_ext_wall, win_sill + win_h * 0.5], origin, yaw, z_wall0, m_elev_frame, tag="int_stair_win_frame")
                    add_local_box([win_w - 2 * wft, 0.04, win_h - 2 * wft], [win_uc, v_ext_wall, win_sill + win_h * 0.5], origin, yaw, z_wall0, m_st_glass, tag="int_stair_win_glass")
                    stats["stair_windows_built"] += 1
                    stats["stair_win_area_m2_per_floor"] = max(stats["stair_win_area_m2_per_floor"], round(win_w * win_h, 2))
                else:
                    add_local_box([sl_u, wall_thickness, wall_h], [st_mid_u, v_ext_wall, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_stair_wall")

                # Corridor-side fire door wall (flush with corridor!)
                add_wall_with_door_u(
                    st_u0, st_u1, v_door_wall, z_wall0, wall_h,
                    door_u=st_mid_u, door_w=1.05, door_h=2.15,
                    origin=origin, yaw=yaw, wall_mat=m_shaft, frame_mat=m_frame, tag_prefix="int_stair",
                )

                # Double-run stairs (V-oriented when deep perpendicular to corridor, U-oriented when shallow)
                if global_f < total_floors_count - 1:
                    half_rh = fh * 0.5
                    n_steps = max(7, int(math.ceil(half_rh / 0.18)))
                    if st_orient == "V":
                        # Flights run along V from corridor door landing toward exterior window half-landing!
                        entry_land = min(0.95, sl_v * 0.24)
                        half_land = min(1.00, sl_v * 0.25)
                        run_len = max(1.30, sl_v - entry_land - half_land - 0.16)
                        lane_w = max(0.75, (sl_u - 0.30) * 0.5)
                        u_go = st_u1 - 0.14 - lane_w * 0.5
                        u_ret = st_u0 + 0.14 + lane_w * 0.5
                        step_dy = run_len / n_steps
                        dir_v = 1.0 if st_door_side == "-V" else -1.0
                        v_run_start = (sv0 + entry_land + 0.08) if dir_v > 0 else (sv1 - entry_land - 0.08)
                        v_land_c = (sv1 - half_land * 0.5 - 0.08) if dir_v > 0 else (sv0 + half_land * 0.5 + 0.08)
                        add_local_box([sl_u - 0.18, half_land, 0.14], [st_mid_u, v_land_c, half_rh - 0.07], origin, yaw, z_wall0, m_stair, tag="int_stair_land")
                        for s in range(n_steps):
                            t = (s + 0.5) / n_steps
                            add_local_box(
                                [lane_w, step_dy * 1.05, 0.08],
                                [u_go, v_run_start + dir_v * run_len * t, half_rh * ((s + 1) / n_steps) - 0.06],
                                origin, yaw, z_wall0, m_stair, tag="int_stair_step",
                            )
                            add_local_box(
                                [lane_w, step_dy * 1.05, 0.08],
                                [u_ret, v_run_start + dir_v * run_len * (1.0 - t), half_rh + half_rh * ((s + 1) / n_steps) - 0.06],
                                origin, yaw, z_wall0, m_stair, tag="int_stair_step",
                            )
                        diag = math.hypot(run_len, half_rh)
                        ang = math.degrees(math.atan2(half_rh, run_len)) * dir_v
                        v_mid_run = v_run_start + dir_v * run_len * 0.5
                        add_local_box([0.05, diag, 0.05], [st_mid_u, v_mid_run, half_rh * 0.5 + 0.90], origin, yaw, z_wall0, m_rail, tag="int_stair_rail", rot_x_deg=ang)
                        add_local_box([0.05, diag, 0.05], [st_mid_u, v_mid_run, half_rh * 1.5 + 0.90], origin, yaw, z_wall0, m_rail, tag="int_stair_rail", rot_x_deg=-ang)
                    else:
                        # U-oriented flights for narrow shallow bands
                        land_len = 0.95
                        run_len = max(1.5, sl_u - land_len - 0.28)
                        lane_w = max(0.75, (sl_v - 0.30) * 0.5)
                        v_go = sv0 + 0.14 + lane_w * 0.5
                        v_ret = sv1 - 0.14 - lane_w * 0.5
                        step_dx = run_len / n_steps
                        u_run_start = st_u1 - 0.15
                        u_land_c = st_u0 + 0.15 + land_len * 0.5
                        add_local_box([land_len, sl_v - 0.18, 0.14], [u_land_c, st_mid_v, half_rh - 0.07], origin, yaw, z_wall0, m_stair, tag="int_stair_land")
                        for s in range(n_steps):
                            t = (s + 0.5) / n_steps
                            add_local_box([step_dx * 1.05, lane_w, 0.08], [u_run_start - run_len * t, v_go, half_rh * ((s + 1) / n_steps) - 0.06], origin, yaw, z_wall0, m_stair, tag="int_stair_step")
                            add_local_box([step_dx * 1.05, lane_w, 0.08], [(u_run_start - run_len) + run_len * t, v_ret, half_rh + half_rh * ((s + 1) / n_steps) - 0.06], origin, yaw, z_wall0, m_stair, tag="int_stair_step")
                        diag = math.hypot(run_len, half_rh)
                        ang = math.degrees(math.atan2(half_rh, run_len))
                        add_local_box([diag, 0.05, 0.05], [u_run_start - run_len * 0.5, st_mid_v, half_rh * 0.5 + 0.90], origin, yaw, z_wall0, m_rail, tag="int_stair_rail", rot_y_deg=ang)
                        add_local_box([diag, 0.05, 0.05], [u_run_start - run_len * 0.5, st_mid_v, half_rh * 1.5 + 0.90], origin, yaw, z_wall0, m_rail, tag="int_stair_rail", rot_y_deg=-ang)
                    stats["stair_flights_built"] += 2

            # 4. Integrated Elevator Bank Shafts + Framed Sliding Doors (sharing walls seamlessly!)
            if elev_boxes:
                for e_idx, (el_u0, el_u1, ev0, ev1, elev_door_side) in enumerate(elev_boxes):
                    el_mid_u, el_mid_v = 0.5 * (el_u0 + el_u1), 0.5 * (ev0 + ev1)
                    el_w_v, el_len_u = ev1 - ev0, el_u1 - el_u0
                    fl_core_area += el_len_u * el_w_v

                    # Skip duplicate left wall if sharing wall with a stairwell or previous elevator in the bank
                    shares_left = any(abs(el_u0 - sb[1]) < 0.08 for sb in stair_boxes) or (
                        e_idx > 0 and abs(el_u0 - elev_boxes[e_idx - 1][1]) < 0.08
                    )
                    shares_right = any(abs(el_u1 - sb[0]) < 0.08 for sb in stair_boxes)

                    if elev_door_side in ("-V", "+V"):
                        ed_w, ed_h = min(1.15, el_len_u - 0.34), min(2.20, wall_h - 0.20)
                        if not shares_left:
                            add_local_box([wall_thickness, el_w_v, wall_h], [el_u0, el_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        if not shares_right:
                            add_local_box([wall_thickness, el_w_v, wall_h], [el_u1, el_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        v_back_el = ev1 if elev_door_side == "-V" else ev0
                        v_door_el = ev0 if elev_door_side == "-V" else ev1
                        door_in_sgn = 1.0 if elev_door_side == "-V" else -1.0
                        add_local_box([el_len_u, wall_thickness, wall_h], [el_mid_u, v_back_el, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        add_wall_with_door_u(el_u0, el_u1, v_door_el, z_wall0, wall_h, el_mid_u, ed_w, ed_h, origin, yaw, m_shaft, m_elev_frame, tag_prefix="int_elev")
                        leaf_w = (ed_w - 0.12) * 0.5 - 0.015
                        for sgn in (-1.0, 1.0):
                            add_local_box([leaf_w, 0.06, ed_h - 0.10], [el_mid_u + sgn * (leaf_w * 0.5 + 0.015), v_door_el + door_in_sgn * 0.05, (ed_h - 0.10) * 0.5], origin, yaw, z_wall0, m_elev_door, tag="int_elev_door")
                    elif elev_door_side == "-U":
                        ed_w, ed_h = min(1.15, el_w_v - 0.34), min(2.20, wall_h - 0.20)
                        add_local_box([wall_thickness, el_w_v, wall_h], [el_u1, el_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        add_local_box([el_len_u, wall_thickness, wall_h], [el_mid_u, ev0, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        add_local_box([el_len_u, wall_thickness, wall_h], [el_mid_u, ev1, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        add_wall_with_door_v(ev0, ev1, el_u0, z_wall0, wall_h, el_mid_v, ed_w, ed_h, origin, yaw, m_shaft, m_elev_frame, tag_prefix="int_elev")
                        leaf_w = (ed_w - 0.12) * 0.5 - 0.015
                        for sgn in (-1.0, 1.0):
                            add_local_box([0.06, leaf_w, ed_h - 0.10], [el_u0 + 0.05, el_mid_v + sgn * (leaf_w * 0.5 + 0.015), (ed_h - 0.10) * 0.5], origin, yaw, z_wall0, m_elev_door, tag="int_elev_door")
                    else:
                        ed_w, ed_h = min(1.15, el_w_v - 0.34), min(2.20, wall_h - 0.20)
                        add_local_box([wall_thickness, el_w_v, wall_h], [el_u0, el_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        add_local_box([el_len_u, wall_thickness, wall_h], [el_mid_u, ev0, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        add_local_box([el_len_u, wall_thickness, wall_h], [el_mid_u, ev1, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                        add_wall_with_door_v(ev0, ev1, el_u1, z_wall0, wall_h, el_mid_v, ed_w, ed_h, origin, yaw, m_shaft, m_elev_frame, tag_prefix="int_elev")
                        leaf_w = (ed_w - 0.12) * 0.5 - 0.015
                        for sgn in (-1.0, 1.0):
                            add_local_box([0.06, leaf_w, ed_h - 0.10], [el_u1 - 0.05, el_mid_v + sgn * (leaf_w * 0.5 + 0.015), (ed_h - 0.10) * 0.5], origin, yaw, z_wall0, m_elev_door, tag="int_elev_door")

                    if global_f == 0:
                        cab_h = min(2.35, wall_h - 0.15)
                        add_local_box([el_len_u - 0.34, el_w_v - 0.34, 0.12], [el_mid_u, el_mid_v, 0.06], origin, yaw, z_wall0, m_rail, tag="int_elev_cab")
                        add_local_box([el_len_u - 0.34, el_w_v - 0.34, 0.10], [el_mid_u, el_mid_v, cab_h], origin, yaw, z_wall0, m_rail, tag="int_elev_cab")
                # Enclosed MEP / service chase behind elevator bank when band is deep
                for mu0, mu1, mv0, mv1 in mep_boxes:
                    fl_core_area += (mu1 - mu0) * (mv1 - mv0)
                    m_mid_u, m_mid_v = 0.5 * (mu0 + mu1), 0.5 * (mv0 + mv1)
                    if not any(abs(mu0 - sb[1]) < 0.08 for sb in stair_boxes):
                        add_local_box([wall_thickness, mv1 - mv0, wall_h], [mu0, m_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                    if not any(abs(mu1 - sb[0]) < 0.08 for sb in stair_boxes):
                        add_local_box([wall_thickness, mv1 - mv0, wall_h], [mu1, m_mid_v, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                    v_ext_mep = mv1 if core_on_north else mv0
                    add_local_box([mu1 - mu0, wall_thickness, wall_h], [m_mid_u, v_ext_mep, wall_h * 0.5], origin, yaw, z_wall0, m_shaft, tag="int_elev_wall")
                stats["elevator_stops"] += 1

            # 5. Rooms flanking corridor (flush to outer perimeter wall, flush to core walls, ZERO gaps!)
            use_core_wings = core_wings_1f if global_f == 0 else core_wings_upper
            use_opp_wings = opp_wings_1f if global_f == 0 else opp_wings_upper
            total_rooms_fl = sum(len(sp) + 1 for _, _, sp in use_core_wings) + (
                sum(len(sp) + 1 for _, _, sp in use_opp_wings) if double_loaded else 0
            )
            fl_room_seq = [0]

            def _wing_end_wall_v_span(u_wall: float, sv0: float, sv1: float) -> Optional[Tuple[float, float]]:
                """Return the V-interval that needs an end-wall at u_wall, avoiding duplicating
                exterior perimeter walls, stairwell walls, or elevator shaft walls."""
                # Flush with outer west/east perimeter wall -> no interior end-wall needed!
                if abs(u_wall - u_lo) < 0.25 or abs(u_wall - u_hi) < 0.25:
                    return None
                cuts: List[Tuple[float, float]] = []
                for sb in stair_boxes:
                    if abs(u_wall - sb[0]) < 0.12 or abs(u_wall - sb[1]) < 0.12:
                        cuts.append((sb[2], sb[3]))
                for eb in elev_boxes:
                    if abs(u_wall - eb[0]) < 0.12 or abs(u_wall - eb[1]) < 0.12:
                        cuts.append((eb[2], eb[3]))
                for mb in mep_boxes:
                    if abs(u_wall - mb[0]) < 0.12 or abs(u_wall - mb[1]) < 0.12:
                        cuts.append((mb[2], mb[3]))
                rem = _subtract_intervals_1d([(sv0, sv1)], cuts, min_len=0.20)
                if not rem:
                    return None
                return rem[0]

            def _place_wing_rooms(
                wings_list: Sequence[Tuple[float, float, List[float]]],
                sv0: float,
                sv1: float,
                v_corr_wall: float,
                side_label: str,
            ) -> None:
                nonlocal fl_room_area
                if (sv1 - sv0) < 1.6:
                    return
                for wu0, wu1, splits in wings_list:
                    bounds = [wu0] + list(splits) + [wu1]
                    n_rm = len(bounds) - 1
                    placed_any = False
                    for r_idx in range(n_rm):
                        ru0, ru1 = bounds[r_idx], bounds[r_idx + 1]
                        use_ru0, use_ru1, use_sv0, use_sv1 = ru0, ru1, sv0, sv1
                        r_poly = _rect_poly_local(use_ru0, use_ru1, use_sv0, use_sv1, origin, u_dir, v_dir)
                        if not t_safe.contains(r_poly):
                            # Non-rectangular footprint: shrink depth inward from exterior edge toward corridor
                            fitted_room = False
                            for frac in (0.90, 0.78, 0.65, 0.52):
                                if abs(sv1 - v_corr_wall) > abs(sv0 - v_corr_wall):
                                    cand_v0, cand_v1 = sv0, sv0 + (sv1 - sv0) * frac
                                else:
                                    cand_v0, cand_v1 = sv1 - (sv1 - sv0) * frac, sv1
                                if (cand_v1 - cand_v0) < 1.8:
                                    break
                                if t_safe.contains(_rect_poly_local(use_ru0, use_ru1, cand_v0, cand_v1, origin, u_dir, v_dir)):
                                    use_sv0, use_sv1 = cand_v0, cand_v1
                                    fitted_room = True
                                    break
                            if not fitted_room:
                                continue
                        # Skip if overlapping a relocated core on non-rectangular shapes
                        r_box = (use_ru0, use_ru1, use_sv0, use_sv1)
                        if any(_rects_overlap(r_box, sb[:4], pad=-0.05) for sb in stair_boxes) or any(_rects_overlap(r_box, eb[:4], pad=-0.05) for eb in elev_boxes):
                            continue

                        placed_any = True
                        fl_room_area += (use_ru1 - use_ru0) * (use_sv1 - use_sv0)
                        add_wall_with_door_u(
                            use_ru0, use_ru1, v_corr_wall, z_wall0, wall_h,
                            door_u=0.5 * (use_ru0 + use_ru1), door_w=1.0, door_h=2.15,
                            origin=origin, yaw=yaw, wall_mat=m_part, frame_mat=m_frame, tag_prefix="int_room",
                        )
                        if r_idx < n_rm - 1:
                            # Partition extends FULL depth from corridor wall to interior perimeter wall (ZERO gap!)
                            add_local_box(
                                [wall_thickness, use_sv1 - use_sv0, wall_h],
                                [use_ru1, 0.5 * (use_sv0 + use_sv1), wall_h * 0.5],
                                origin, yaw, z_wall0, m_part, tag="int_room_div",
                            )
                        rtype = choose_room_type(building_type, fl_room_seq[0], side_label, total_rooms_fl)
                        fl_room_seq[0] += 1
                        stats["room_types"][rtype] = stats["room_types"].get(rtype, 0) + 1
                        if place_furniture:
                            fc = populate_room_furniture(
                                rtype, use_ru0, use_ru1, use_sv0, use_sv1, v_corr_wall, z_wall0, wall_h,
                                origin, yaw, add_local_box, furn_mats,
                            )
                            stats["furniture_items"] += fc["furniture_items"]
                            stats["ac_units_interior"] += fc["ac_units"]
                            if fc["furniture_items"] == 0:
                                stats["empty_rooms"] += 1
                        stats["rooms_built"] += 1

                    # Cleanly enclose wing ends facing lift lobbies or 1F entrance foyer (never duplicating core/outer walls)
                    if placed_any:
                        for u_end in (wu0, wu1):
                            v_seg = _wing_end_wall_v_span(u_end, sv0, sv1)
                            if v_seg is not None:
                                add_local_box(
                                    [wall_thickness, v_seg[1] - v_seg[0], wall_h],
                                    [u_end, 0.5 * (v_seg[0] + v_seg[1]), wall_h * 0.5],
                                    origin, yaw, z_wall0, m_part, tag="int_room_div",
                                )

            if double_loaded:
                _place_wing_rooms(use_core_wings, band_v0, band_v1, core_v_corr, "north" if core_on_north else "south")
                _place_wing_rooms(use_opp_wings, opp_v0, opp_v1, opp_v_corr, "south" if core_on_north else "north")
            else:
                _place_wing_rooms(use_core_wings, band_v0, band_v1, core_v_corr, "north" if core_on_north else "south")

            # Account active floor coverage (rooms + cores + lift lobbies + corridor + 1F foyer)
            lift_area = sum((b[1] - b[0]) * (b[3] - b[2]) for b in lift_lobby_boxes)
            foyer_area = ((foyer_box_1f[1] - foyer_box_1f[0]) * (foyer_box_1f[3] - foyer_box_1f[2])) if (global_f == 0 and foyer_box_1f is not None) else 0.0
            corr_area = L_u * corr_w
            tot_room_area_all += fl_room_area
            tot_core_area_all += fl_core_area
            tot_active_area_all += min(fl_area, fl_room_area + fl_core_area + lift_area + foyer_area + corr_area)

            stats["floors_built"] += 1
            global_f += 1

    if tot_floor_area_all > 1.0:
        stats["space_utilization_ratio"] = round(min(1.0, tot_active_area_all / tot_floor_area_all), 3)
        stats["net_usable_ratio"] = round(min(1.0, (tot_room_area_all + tot_core_area_all) / tot_floor_area_all), 3)

    # Top ceiling/roof slab
    if not skip_top_ceiling:
        top_tm = tiers_meta[-1]
        top_cp = top_tm.get("core_poly", top_tm["poly"]).buffer(-0.20, join_style=2)
        if top_cp.is_empty:
            top_cp = top_tm["poly"]
        if top_cp.geom_type == "MultiPolygon":
            top_cp = max(top_cp.geoms, key=lambda g: g.area)
        ceil_m = trimesh.creation.extrude_polygon(orient(top_cp, sign=1.0), height=slab_thickness)
        ceil_m.apply_translation([0, 0, top_tm["z1"] - slab_thickness])
        add_mesh(ceil_m, m_slab, tag="int_ceiling")
        stats["slabs_built"] += 1

    return stats


def _build_zoned_building_interior(
    master_scene: trimesh.Scene,
    building_id: str,
    tiers_meta: Sequence[Dict[str, Any]],
    zoned_volumes: Sequence[Dict[str, Any]],
    mat_bundle: Optional[Dict[str, Any]] = None,
    include_elevator: bool = True,
    slab_thickness: float = 0.22,
    wall_thickness: float = 0.14,
    glass_alpha: float = 0.17,
    interior_plan: Optional[Any] = None,
    building_type: str = "public",
    place_furniture: bool = False,
) -> Dict[str, Any]:
    """分区域不同高度建筑专用室内装配：
    1. 对每个互不重叠的等高子体量分别布局集成核心筒/走廊/房间/家具（高塔与独立次塔配核心筒，低区退台翼满铺房间）；
    2. 按建筑实际水平切片统一浇筑连续无缝楼板，并精准抠除所有子体量的楼梯井与电梯井洞口；
    3. 按整栋联合切片外边界统一构建内衬外墙（精准挖空外窗与门洞，交界处不生成多余内隔墙，悬空连廊保持通透）。
    """
    m_slab = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.84, 0.82, 0.78, 1.0], metallicFactor=0.0, roughnessFactor=0.82)
    m_perim = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.90, 0.88, 0.84, 1.0], metallicFactor=0.0, roughnessFactor=0.86)
    m_win_trim = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.34, 0.36, 0.40, 1.0], metallicFactor=0.25, roughnessFactor=0.45)

    all_holes: List[Tuple[Polygon, float]] = []
    all_core_polys: List[Tuple[Polygon, float]] = []
    skybridge_polys: List[Tuple[Polygon, float, float]] = []

    agg: Dict[str, Any] = {
        "floors_built": 0,
        "slabs_built": 0,
        "stair_flights_built": 0,
        "stair_windows_built": 0,
        "stair_win_area_m2_per_floor": 0.0,
        "stair_enclosed": True,
        "floor_area_m2": round(float(tiers_meta[0]["poly"].area), 1) if tiers_meta else 0.0,
        "req_stairs": 0,
        "stairs_count": 0,
        "req_elevators": 0,
        "elevators_count": 0,
        "elevator_stops": 0,
        "main_entrance_blocked": False,
        "rooms_built": 0,
        "door_frames_built": 0,
        "walls_snapped_to_piers": 0,
        "wall_window_conflicts": 0,
        "perimeter_walls_built": 0,
        "perimeter_window_cutouts": 0,
        "core_integrated": True,
        "space_utilization_ratio": 0.0,
        "net_usable_ratio": 0.0,
        "core_position": "zoned_multi_volume",
        "elevator_position": str(getattr(interior_plan, "elevator_position", "beside_stair") or "beside_stair") if include_elevator else "none",
        "corridor_style": "auto",
        "corridor_width_m": 0.0,
        "room_door_width_m": 1.0,
        "double_loaded": False,
        "furniture_items": 0,
        "empty_rooms": 0,
        "ac_units_interior": 0,
        "room_types": {},
        "zoned_sub_volumes_built": 0,
        "zoned_sub_volume_rooms": {},
        "expected_stair_windows": 0,
        "expected_stair_flights": 0,
    }

    sub_util_vals: List[float] = []
    sub_net_vals: List[float] = []

    # 1. 逐子体量构建室内集成核心筒、走廊、隔间与家具（跳过独立楼板与独立外墙，统一由 Step 2 & 3 构建）
    for vol in zoned_volumes:
        if vol.get("is_skybridge", False):
            agg["zoned_sub_volumes_built"] += 1
            agg["zoned_sub_volume_rooms"][vol["zone_id"]] = 0
            skybridge_polys.append((vol["poly"], float(vol.get("base_z_m", 0.0)), float(vol["height_m"])))
            continue
        v_poly: Polygon = vol["poly"]
        v_base_z = float(vol.get("base_z_m", 0.0))
        v_h = float(vol["height_m"])
        floor_map: Dict[float, Tuple[float, Dict[str, Any]]] = {}
        for tm in tiers_meta:
            if tm["z0"] >= v_h - 0.5 or tm["z1"] <= v_base_z + 0.5:
                continue
            if tm["poly"].intersection(v_poly).area < 2.0:
                continue
            fh = float(tm["actual_fh"])
            for f_i in range(tm["n_floors"]):
                zf = round(tm["z0"] + f_i * fh, 3)
                if zf >= v_base_z - 0.25 and zf + 0.5 < v_h and zf not in floor_map:
                    floor_map[zf] = (fh, tm)

        if not floor_map:
            continue

        sub_tiers: List[Dict[str, Any]] = []
        for s_idx, (zf, (fh, parent_tm)) in enumerate(sorted(floor_map.items())):
            inter_core = v_poly.intersection(parent_tm.get("core_poly", parent_tm["poly"]))
            if inter_core.is_empty:
                inter_core = v_poly
            if inter_core.geom_type == "MultiPolygon":
                inter_core = max(inter_core.geoms, key=lambda g: g.area)
            v_bnd = v_poly.boundary.buffer(0.35)
            rel_edges = [
                e for e in parent_tm.get("edges", [])
                if e.get("is_main") or v_bnd.contains(Polygon([e["p0"], e["p1"], e["p1"] + 0.01]).centroid)
            ]
            sub_tiers.append({
                "tier_idx": s_idx,
                "z0": zf,
                "z1": round(zf + fh, 3),
                "inset_m": 0.0,
                "poly": orient(v_poly, sign=1.0),
                "core_poly": orient(inter_core, sign=1.0),
                "n_floors": 1,
                "actual_fh": fh,
                "floor_zs": [zf, round(zf + fh, 3)],
                "edges": rel_edges or parent_tm.get("edges", []),
            })

        sub_stats = build_building_interior(
            master_scene,
            f"{building_id}_z{vol['vol_idx']}",
            sub_tiers,
            mat_bundle=mat_bundle,
            include_elevator=include_elevator and bool(vol["needs_core"]),
            slab_thickness=slab_thickness,
            wall_thickness=wall_thickness,
            glass_alpha=glass_alpha,
            interior_plan=interior_plan,
            building_type=building_type,
            place_furniture=place_furniture,
            zoned_volumes=None,
            skip_slabs=True,
            skip_top_ceiling=True,
            skip_perimeter_walls=True,
            allow_cores=bool(vol["needs_core"]),
            _out_holes=all_holes,
            _out_core_polys=all_core_polys,
        )

        agg["zoned_sub_volumes_built"] += 1
        agg["zoned_sub_volume_rooms"][vol["zone_id"]] = sub_stats["rooms_built"]
        sub_fl_n = int(sub_stats.get("floors_built", 0))
        sub_st_n = int(sub_stats.get("stairs_count", 0))
        if sub_st_n > 0:
            agg["expected_stair_windows"] += max(1, sub_fl_n) * sub_st_n
            agg["expected_stair_flights"] += max(0, sub_fl_n - 1) * 2 * sub_st_n
        if sub_stats.get("space_utilization_ratio", 0.0) > 0:
            sub_util_vals.append(float(sub_stats["space_utilization_ratio"]))
        if sub_stats.get("net_usable_ratio", 0.0) > 0:
            sub_net_vals.append(float(sub_stats["net_usable_ratio"]))
        for k in (
            "stair_flights_built", "stair_windows_built", "req_stairs", "stairs_count",
            "req_elevators", "elevators_count", "elevator_stops", "rooms_built",
            "door_frames_built", "walls_snapped_to_piers", "wall_window_conflicts",
            "furniture_items", "empty_rooms", "ac_units_interior",
        ):
            agg[k] += int(sub_stats.get(k, 0))
        if sub_stats.get("stair_win_area_m2_per_floor", 0.0) > agg["stair_win_area_m2_per_floor"]:
            agg["stair_win_area_m2_per_floor"] = sub_stats["stair_win_area_m2_per_floor"]
        if sub_stats.get("corridor_width_m", 0.0) > agg["corridor_width_m"]:
            agg["corridor_width_m"] = sub_stats["corridor_width_m"]
        if sub_stats.get("double_loaded"):
            agg["double_loaded"] = True
        if sub_stats.get("main_entrance_blocked"):
            agg["main_entrance_blocked"] = True
        for rt, rc in sub_stats.get("room_types", {}).items():
            agg["room_types"][rt] = agg["room_types"].get(rt, 0) + rc

    if sub_util_vals:
        agg["space_utilization_ratio"] = round(float(np.mean(sub_util_vals)), 3)
    if sub_net_vals:
        agg["net_usable_ratio"] = round(float(np.mean(sub_net_vals)), 3)

    # 2 & 3. 按整栋水平切片统一浇筑无缝楼板 + 统一构建挖空窗洞的室内外围护墙
    slab_cnt = 0
    perim_cnt = [0]
    unique_floor_zs = set()

    for tm in tiers_meta:
        cp_raw = tm.get("core_poly", tm["poly"])
        t_inner = cp_raw.buffer(-0.22, join_style=2)
        if t_inner.is_empty:
            t_inner = cp_raw
        if t_inner.geom_type == "MultiPolygon":
            t_inner = max(t_inner.geoms, key=lambda g: g.area)
        t_safe = cp_raw.buffer(-0.18, join_style=2)
        if t_safe.is_empty:
            t_safe = cp_raw
        if t_safe.geom_type == "MultiPolygon":
            t_safe = max(t_safe.geoms, key=lambda g: g.area)
        fh = float(tm["actual_fh"])

        def _add_zoned_world_box(
            ext: Sequence[float],
            world_center: Sequence[float],
            yaw_rad: float,
            _unused: float,
            mat: Any,
            tag: str = "int_perim_wall",
            _safe: Polygon = t_safe,
        ) -> None:
            bm = trimesh.creation.box(extents=[float(x) for x in ext])
            if abs(yaw_rad) > 1e-5:
                bm.apply_transform(trimesh.transformations.rotation_matrix(yaw_rad, [0, 0, 1]))
            bm.apply_translation([float(c) for c in world_center])
            if not _safe.contains(MultiPoint(bm.vertices[:, :2]).convex_hull):
                return
            uvs = recompute_world_box_uv(bm, 1.0, 1.0, 1.0, uv_scale=2.0)
            bm.visual = trimesh.visual.TextureVisuals(uv=uvs, material=mat)
            perim_cnt[0] += 1
            k = f"{building_id}_{tag}_{perim_cnt[0]}"
            master_scene.geometry[k] = bm
            master_scene.graph.update(frame_to=f"{k}_n", matrix=np.eye(4), geometry=k)

        for f in range(tm["n_floors"]):
            zf = round(tm["z0"] + f * fh, 3)
            unique_floor_zs.add(zf)
            slab_poly = t_inner
            if zf > 0.1:
                for hpoly, hz_max in all_holes:
                    if zf < hz_max - 0.2 and slab_poly.intersects(hpoly):
                        slab_poly = slab_poly.difference(hpoly)
            if not slab_poly.is_empty:
                polys_out = [slab_poly] if slab_poly.geom_type == "Polygon" else (
                    list(slab_poly.geoms) if slab_poly.geom_type == "MultiPolygon" else []
                )
                slab_h = 0.18 if zf < 0.1 else slab_thickness
                for sp in polys_out:
                    if sp.area < 1.0:
                        continue
                    sm = trimesh.creation.extrude_polygon(orient(sp, sign=1.0), height=slab_h)
                    sm.apply_translation([0, 0, zf if zf < 0.1 else zf - slab_thickness * 0.5])
                    uvs = recompute_world_box_uv(sm, 1.0, 1.0, 1.0, uv_scale=2.0)
                    sm.visual = trimesh.visual.TextureVisuals(uv=uvs, material=m_slab)
                    slab_cnt += 1
                    k = f"{building_id}_zint_slab_{slab_cnt}"
                    master_scene.geometry[k] = sm
                    master_scene.graph.update(frame_to=f"{k}_n", matrix=np.eye(4), geometry=k)

            # Unified exterior perimeter walls with window cutouts (skip skybridge glass spans & core walls)
            z_floor_top = zf + slab_thickness * 0.5 if zf > 0.1 else zf + 0.18
            z_wall0 = z_floor_top
            wall_h = max(1.9, (zf + fh - slab_thickness * 0.5) - z_wall0)
            active_cores = [p for p, hz_max in all_core_polys if zf < hz_max - 0.2]
            active_sb = [p for p, bz, hz in skybridge_polys if bz - 0.2 <= zf <= hz + 0.2]
            pw_c, pcut_c = _build_floor_perimeter_walls(
                tm, f, z_wall0, wall_h, cp_raw, _add_zoned_world_box,
                wall_mat=m_perim, frame_mat=m_win_trim,
                core_polys_2d=active_cores, skip_polys_2d=active_sb,
            )
            agg["perimeter_walls_built"] += pw_c
            agg["perimeter_window_cutouts"] += pcut_c

    agg["floors_built"] = len(unique_floor_zs)
    agg["slabs_built"] = slab_cnt
    return agg
