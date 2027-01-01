from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient

from archpcg_contract import (
    AnchorableZoneIR,
    BuildingContextIR,
    BuildingProfileIR,
    ColumnGridHintIR,
    EntranceIR,
    FacadeEdgeIR,
    FacadeOpeningIR,
    LightingMode,
    MaterialPaletteIR,
    NeighborContextIR,
    NeighborEdgeClearanceIR,
    OccupancyVolumeIR,
    PodiumApertureSpec,
    PodiumEdgeSlotIR,
    ReservedRangeIR,
    RoofZoneIR,
    SharedBlackboard,
    SpatialRefIR,
    TierIR,
    VerticalShaftPlanner,
    VerticalShaftRegistry,
    apply_lighting_mode_to_scene,
    load_overlay_glb_as_zup,
    poly_to_xy_list,
)
from archproto.assets.materials import MaterialLibrary
from archproto.geometry.exporter import export_tile_dual_lod


def _compute_obb_grid_hint(poly: Polygon, target_span: float = 7.8) -> ColumnGridHintIR:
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
    nu = max(1, int(round(L_u / target_span)))
    nv = max(1, int(round(W_v / target_span)))
    sp_u = round(L_u / nu, 3)
    sp_v = round(W_v / nv, 3)
    u_lines = [round(-L_u * 0.5 + k * sp_u, 3) for k in range(nu + 1)]
    v_lines = [round(-W_v * 0.5 + k * sp_v, 3) for k in range(nv + 1)]
    return ColumnGridHintIR(
        origin_xy=(round(float(c.x), 4), round(float(c.y), 4)),
        u_dir=(round(float(u_dir[0]), 5), round(float(u_dir[1]), 5)),
        v_dir=(round(float(v_dir[0]), 5), round(float(v_dir[1]), 5)),
        yaw_rad=round(float(yaw), 5),
        spacing_u_m=sp_u,
        spacing_v_m=sp_v,
        u_lines=u_lines,
        v_lines=v_lines,
    )


def _subtract_1d(base_s0: float, base_s1: float, cuts: Sequence[Tuple[float, float]], min_w: float = 0.14) -> List[Tuple[float, float]]:
    segs = [(base_s0, base_s1)]
    for ca, cb in sorted(cuts):
        if cb <= ca:
            continue
        nxt: List[Tuple[float, float]] = []
        for sa, sb in segs:
            if cb <= sa or ca >= sb:
                nxt.append((sa, sb))
            else:
                if ca - sa >= min_w:
                    nxt.append((sa, ca))
                if sb - cb >= min_w:
                    nxt.append((cb, sb))
        segs = nxt
    return [(round(a, 3), round(b, 3)) for a, b in segs if b - a >= min_w]


def _extract_anchorable_zones(
    edge_id: str,
    elen: float,
    corner_w: float,
    floor_zs: Sequence[float],
    openings: Sequence[FacadeOpeningIR],
    is_delegated_facade: bool = False,
) -> List[AnchorableZoneIR]:
    """Derive exact AnchorableZoneIR (corner piers, solid piers, spandrel beams, parapet) from real openings."""
    zones: List[AnchorableZoneIR] = []
    if len(floor_zs) < 2:
        return zones

    z_bot = float(floor_zs[0])
    z_top = float(floor_zs[-1])
    cw_half = min(elen * 0.20, max(0.28, corner_w * 0.5))

    # 1. Left & right structural corner piers span the entire tier height
    zones.append(
        AnchorableZoneIR(
            zone_id=f"{edge_id}_corner_L",
            zone_type="corner_pier",
            s0=0.0,
            s1=round(cw_half, 3),
            z0=round(z_bot, 3),
            z1=round(z_top, 3),
            max_load_class="heavy",
        )
    )
    zones.append(
        AnchorableZoneIR(
            zone_id=f"{edge_id}_corner_R",
            zone_type="corner_pier",
            s0=round(max(cw_half, elen - cw_half), 3),
            s1=round(elen, 3),
            z0=round(z_bot, 3),
            z1=round(z_top, 3),
            max_load_class="heavy",
        )
    )

    # 2. Horizontal spandrel / floor-slab structural beams at every floor slab elevation
    for fi, zf in enumerate(floor_zs):
        if fi == 0:
            continue
        zb0 = max(z_bot, float(zf) - 0.36)
        zb1 = min(z_top, float(zf) + 0.45)
        if zb1 - zb0 >= 0.16:
            zones.append(
                AnchorableZoneIR(
                    zone_id=f"{edge_id}_spandrel_{fi}",
                    zone_type="spandrel_beam",
                    s0=0.0,
                    s1=round(elen, 3),
                    z0=round(zb0, 3),
                    z1=round(zb1, 3),
                    max_load_class="heavy",
                )
            )

    # 3. Top parapet/fascia band
    if z_top - z_bot >= 2.2:
        zones.append(
            AnchorableZoneIR(
                zone_id=f"{edge_id}_parapet",
                zone_type="parapet_wall",
                s0=0.0,
                s1=round(elen, 3),
                z0=round(max(z_bot, z_top - 0.42), 3),
                z1=round(z_top + 0.90, 3),
                max_load_class="medium",
            )
        )

    if is_delegated_facade:
        # Podium facade is delegated to archpcg-podium; only corners + spandrels are solid before podium publishes storefront lintels.
        return zones

    # 4. Per-floor solid piers (complement of openings with 0.08m frame guard) & sill spandrel bands
    for f_idx in range(len(floor_zs) - 1):
        zf0 = float(floor_zs[f_idx])
        zf1 = float(floor_zs[f_idx + 1])
        f_ops = [op for op in openings if op.floor_idx == f_idx]
        if not f_ops:
            zones.append(
                AnchorableZoneIR(
                    zone_id=f"{edge_id}_f{f_idx}_blank",
                    zone_type="blank_wall",
                    s0=round(cw_half, 3),
                    s1=round(max(cw_half, elen - cw_half), 3),
                    z0=round(zf0, 3),
                    z1=round(zf1, 3),
                    max_load_class="heavy",
                )
            )
            continue

        cuts = [(op.s0 - 0.08, op.s1 + 0.08) for op in f_ops]
        piers = _subtract_1d(cw_half, elen - cw_half, cuts, min_w=0.18)
        for p_idx, (ps0, ps1) in enumerate(piers):
            zones.append(
                AnchorableZoneIR(
                    zone_id=f"{edge_id}_f{f_idx}_pier_{p_idx}",
                    zone_type="solid_pier",
                    s0=ps0,
                    s1=ps1,
                    z0=round(zf0, 3),
                    z1=round(zf1, 3),
                    max_load_class="heavy",
                )
            )

        # Sill band below windows & header band above windows
        min_op_z0 = min(op.z0 for op in f_ops)
        max_op_z1 = max(op.z1 for op in f_ops)
        if min_op_z0 - zf0 >= 0.35:
            zones.append(
                AnchorableZoneIR(
                    zone_id=f"{edge_id}_f{f_idx}_sill",
                    zone_type="spandrel_beam",
                    s0=round(cw_half, 3),
                    s1=round(max(cw_half, elen - cw_half), 3),
                    z0=round(zf0, 3),
                    z1=round(min_op_z0 - 0.06, 3),
                    max_load_class="medium",
                )
            )
        if zf1 - max_op_z1 >= 0.25:
            zones.append(
                AnchorableZoneIR(
                    zone_id=f"{edge_id}_f{f_idx}_header",
                    zone_type="spandrel_beam",
                    s0=round(cw_half, 3),
                    s1=round(max(cw_half, elen - cw_half), 3),
                    z0=round(max_op_z1 + 0.05, 3),
                    z1=round(zf1, 3),
                    max_load_class="heavy",
                )
            )

    return zones


def _compute_neighbor_clearances(
    facade_edges: Sequence[FacadeEdgeIR],
    neighbor_footprints: Optional[Dict[str, Sequence[Sequence[float]]]],
    ray_max_m: float = 40.0,
) -> NeighborContextIR:
    if not neighbor_footprints:
        return NeighborContextIR()

    n_polys: List[Tuple[str, Polygon]] = []
    for nid, coords in neighbor_footprints.items():
        if len(coords) >= 3:
            p = Polygon([(float(c[0]), float(c[1])) for c in coords]).buffer(0)
            if not p.is_empty:
                n_polys.append((str(nid), p))

    nc = NeighborContextIR(neighbor_ids=[nid for nid, _ in n_polys])
    for fe in facade_edges:
        mid = np.array([(fe.p0[0] + fe.p1[0]) * 0.5, (fe.p0[1] + fe.p1[1]) * 0.5], dtype=float)
        out_n = np.array(fe.out_n, dtype=float)
        ray = LineString([tuple(mid + out_n * 0.15), tuple(mid + out_n * ray_max_m)])
        best_nid: Optional[str] = None
        best_dist: Optional[float] = None
        for nid, npoly in n_polys:
            inter = ray.intersection(npoly)
            if inter.is_empty:
                continue
            d = float(LineString([tuple(mid), tuple(inter.representative_point().coords[0])]).length)
            if best_dist is None or d < best_dist:
                best_dist = round(d, 2)
                best_nid = nid
        nc.edge_clearances[fe.edge_id] = NeighborEdgeClearanceIR(
            edge_id=fe.edge_id,
            nearest_neighbor_id=best_nid,
            nearest_distance_m=best_dist,
            estimated_street_width_m=best_dist if (best_dist is not None and best_dist >= 5.0) else None,
            is_street_facing=(best_dist is None or best_dist >= 4.5),
        )
    return nc


def export_building_context(
    shell_meta: Dict[str, Any],
    building_id: str,
    footprint_xy: Sequence[Sequence[float]],
    grammar: Any,
    layout: Optional[Any] = None,
    spatial_ref: Optional[SpatialRefIR] = None,
    neighbor_footprints: Optional[Dict[str, Sequence[Sequence[float]]]] = None,
    tile_id: str = "tile_0",
    style_preset: str = "modern",
    zone_code: str = "DEFAULT",
    seed: int = 42,
    user_prompt: str = "",
    fixed_attrs: Optional[Dict[str, Any]] = None,
) -> BuildingContextIR:
    """Export a complete ArchIR v1.0 BuildingContextIR directly from ArchProto's shell_meta."""
    tiers_meta = shell_meta.get("tiers", [])
    occ = shell_meta.get("occupancy")
    audit = shell_meta.get("audit", {})
    corner_w = float(shell_meta.get("corner_w", 0.6))
    delegated = dict(shell_meta.get("delegated_slots") or {})
    ground_slots = shell_meta.get("ground_slots") or {}
    actual_h = float(shell_meta.get("actual_total_height", audit.get("height_m", 18.0)))
    eff_ga = float(shell_meta.get("eff_glass_alpha", 1.0))

    fp_list = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in footprint_xy]
    fp_poly = orient(Polygon(fp_list), sign=1.0)
    minx, miny, maxx, maxy = fp_poly.bounds

    sref = spatial_ref or SpatialRefIR(
        local_bounds_xy=(round(minx, 3), round(miny, 3), round(maxx, 3), round(maxy, 3))
    )

    mspec = grammar.material_spec
    mat_meta = audit.get("materials", {})
    palette = MaterialPaletteIR(
        wall_mat_id=str(mat_meta.get("wall_mat_id", getattr(mspec, "wall_mat_id", "auto"))),
        podium_mat_id=str(mat_meta.get("podium_mat_id", getattr(mspec, "podium_mat_id", "auto"))),
        accent_mat_id=str(mat_meta.get("accent_mat_id", getattr(mspec, "accent_mat_id", "auto"))),
        base_color_hex=str(getattr(mspec, "base_color_hex", "#DCD6CA")),
        secondary_color_hex=str(getattr(mspec, "secondary_color_hex", "#B5AEA2")),
        podium_color_hex=str(getattr(mspec, "podium_color_hex", "") or getattr(mspec, "base_color_hex", "#7A7670")),
        accent_color_hex=str(getattr(mspec, "accent_color_hex", "#383E48")),
        glass_tint_hex=str(getattr(mspec, "glass_tint_hex", "#6B92B0")),
        glass_alpha=eff_ga,
        wall_pattern=str(getattr(mspec, "wall_pattern", "stone_blocks")),
    )

    profile = BuildingProfileIR(
        building_type=getattr(grammar, "building_type", "public"),
        style_preset=style_preset,
        zone_code=zone_code,
        climate_zone=getattr(grammar, "climate_zone", "hot_summer_cold_winter"),
        total_height_m=round(actual_h, 3),
        is_high_rise=bool(audit.get("is_high_rise", False)),
        is_zoned_height=bool(shell_meta.get("is_zoned_height", False)),
        seed=int(seed),
        user_prompt=user_prompt,
        fixed_attrs=dict(fixed_attrs or {}),
    )

    # Index fire rescue windows from SpatialOccupancy3D so openings get tagged P0 fire_rescue_window
    rescue_wins = list(getattr(occ, "fire_rescue_windows", []) or []) if occ is not None else []
    refuge_set = shell_meta.get("refuge_floor_set") or set()
    slice_plan = shell_meta.get("slice_plan")
    skybridge_zone_ids = set()
    if slice_plan and slice_plan.get("disjoint_volumes"):
        for dv in slice_plan["disjoint_volumes"]:
            if dv.get("is_skybridge"):
                skybridge_zone_ids.add(dv.get("zone_id"))

    tiers_ir: List[TierIR] = []
    facade_edges_ir: List[FacadeEdgeIR] = []
    entrances_ir: List[EntranceIR] = []
    podium_edge_slots: List[PodiumEdgeSlotIR] = []

    delegate_podium_facade = bool(delegated.get("podium_facade"))
    delegate_podium_interior = bool(delegated.get("podium_interior"))

    global_floor_offset = 0
    for tm in tiers_meta:
        t_idx = int(tm["tier_idx"])
        is_podium = (t_idx == 0)
        is_skybridge = (tm.get("zone_id") in skybridge_zone_ids) or (float(tm["z0"]) > 0.5 and bool(shell_meta.get("is_zoned_height")) and len(tm["floor_zs"]) <= 3 and tm.get("zone_id", "").startswith("bridge"))
        t_poly = tm["poly"]
        c_poly = tm.get("core_poly", t_poly)
        t_floor_zs = [round(float(z), 4) for z in tm["floor_zs"]]
        tier_edge_ids: List[str] = []
        corr_edge_ids: List[str] = []

        for e in tm["edges"]:
            e_idx = int(e["edge_idx"])
            edge_id = f"t{t_idx}_e{e_idx}"
            tier_edge_ids.append(edge_id)
            if e.get("is_corridor"):
                corr_edge_ids.append(edge_id)

            p0 = (round(float(e["p0"][0]), 4), round(float(e["p0"][1]), 4))
            p1 = (round(float(e["p1"][0]), 4), round(float(e["p1"][1]), 4))
            wp0_raw = e.get("wall_p0", e["p0"])
            wp1_raw = e.get("wall_p1", e["p1"])
            wp0 = (round(float(wp0_raw[0]), 4), round(float(wp0_raw[1]), 4))
            wp1 = (round(float(wp1_raw[0]), 4), round(float(wp1_raw[1]), 4))
            edir = (round(float(e["edir"][0]), 6), round(float(e["edir"][1]), 6))
            out_n = (round(float(e["out_n"][0]), 6), round(float(e["out_n"][1]), 6))
            elen = round(float(e["elen"]), 4)
            yaw = round(float(e["yaw"]), 6)

            # Collect floor openings & upgrade fire rescue windows
            openings_ir: List[FacadeOpeningIR] = []
            f_ops_map = e.get("floor_openings", {}) or {}
            op_cnt = 0
            for f_local, op_list in sorted(f_ops_map.items()):
                f_global = global_floor_offset + int(f_local)
                for op in op_list:
                    op_cnt += 1
                    os0, os1 = float(op["s0"]), float(op["s1"])
                    oz0, oz1 = float(op["z0"]), float(op["z1"])
                    kind = str(op.get("kind", "window"))
                    if kind == "window":
                        # Check if this window matches a registered fire rescue window
                        for rw in rescue_wins:
                            if (
                                int(rw.get("edge_idx", -1)) == e_idx
                                and int(rw.get("floor_idx", -1)) == f_global
                                and (os0 - 0.35 <= float(rw["s_center"]) <= os1 + 0.35)
                            ):
                                kind = "fire_rescue_window"
                                break
                    openings_ir.append(
                        FacadeOpeningIR(
                            opening_id=f"{edge_id}_op{op_cnt}",
                            kind=kind,  # type: ignore[arg-type]
                            floor_idx=int(f_local),
                            s0=round(os0, 3),
                            s1=round(os1, 3),
                            z0=round(oz0, 3),
                            z1=round(oz1, 3),
                        )
                    )

            is_del_edge = delegate_podium_facade and is_podium
            anchor_zones = _extract_anchorable_zones(
                edge_id=edge_id,
                elen=elen,
                corner_w=corner_w,
                floor_zs=t_floor_zs,
                openings=openings_ir,
                is_delegated_facade=is_del_edge,
            )

            fe_ir = FacadeEdgeIR(
                edge_id=edge_id,
                tier_idx=t_idx,
                edge_idx=e_idx,
                p0=p0,
                p1=p1,
                wall_p0=wp0,
                wall_p1=wp1,
                edir=edir,
                out_n=out_n,
                yaw_rad=yaw,
                compass=e["compass"],
                elen=elen,
                z0=round(float(tm["z0"]), 4),
                z1=round(float(tm["z1"]), 4),
                floor_zs=t_floor_zs,
                is_main=bool(e.get("is_main", False)),
                is_street_facing=True,
                is_fire_rescue_side=bool(e.get("is_fire_rescue_side", False)),
                has_balcony=bool(e.get("has_balcony", False)),
                is_corridor=bool(e.get("is_corridor", False)),
                corridor_depth_m=round(float(e.get("corridor_depth_m", 0.0)), 3),
                is_podium=is_podium,
                is_delegated_facade=is_del_edge,
                solid_piers=[round(float(x), 3) for x in e.get("solid_piers", [])],
                bay_seams=[round(float(x), 3) for x in e.get("bay_seams", [])],
                openings=openings_ir,
                anchorable_zones=anchor_zones,
            )
            facade_edges_ir.append(fe_ir)

            # Export podium rigid aperture slots & ground entrances
            if is_podium:
                s_range = e.get("wall_s_range") or (corner_w * 0.5, max(corner_w * 0.5, elen - corner_w * 0.5))
                s_start, s_end = round(float(s_range[0]), 4), round(float(s_range[1]), 4)
                res_ranges: List[ReservedRangeIR] = []
                for g_idx, sl in enumerate(ground_slots.get(e_idx, [])):
                    sl_s0, sl_s1 = round(float(sl["s0"]), 4), round(float(sl["s1"]), 4)
                    sl_kind = str(sl["kind"])
                    sl_dh = round(float(sl.get("dh", tm["actual_fh"])), 3)
                    res_ranges.append(
                        ReservedRangeIR(
                            kind=sl_kind,
                            s0=sl_s0,
                            s1=sl_s1,
                            z0=round(float(tm["z0"]), 4),
                            z1=round(float(tm["z0"]) + float(tm["actual_fh"]), 4),
                        )
                    )
                    if sl_kind in ("main_entrance", "side_commercial_door", "office_secondary_lobby", "garage_loading_gate"):
                        sc = 0.5 * (sl_s0 + sl_s1)
                        cpt = np.array(wp0, dtype=float) + np.array(edir, dtype=float) * sc
                        entrances_ir.append(
                            EntranceIR(
                                entrance_id=f"{edge_id}_{sl_kind}_{g_idx}",
                                kind=sl_kind,  # type: ignore[arg-type]
                                edge_id=edge_id,
                                edge_idx=e_idx,
                                compass=e["compass"],
                                s0=sl_s0,
                                s1=sl_s1,
                                z0=round(float(tm["z0"]), 4),
                                z1=round(float(tm["z0"]) + sl_dh, 4),
                                width_m=round(sl_s1 - sl_s0, 3),
                                height_m=sl_dh,
                                center_xy=(round(float(cpt[0]), 4), round(float(cpt[1]), 4)),
                                out_n=out_n,
                                yaw_rad=yaw,
                            )
                        )

                # Derive structural column spacing suggestions along edge
                n_col_spans = max(1, int(round((s_end - s_start) / 6.0)))
                col_s = [round(s_start + (s_end - s_start) * (k / n_col_spans), 3) for k in range(n_col_spans + 1)]
                podium_edge_slots.append(
                    PodiumEdgeSlotIR(
                        edge_id=edge_id,
                        tier_idx=t_idx,
                        edge_idx=e_idx,
                        p0=wp0,
                        p1=wp1,
                        edir=edir,
                        out_n=out_n,
                        yaw_rad=yaw,
                        compass=e["compass"],
                        elen=elen,
                        is_main=bool(e.get("is_main", False)),
                        s_start=s_start,
                        s_end=s_end,
                        corner_overlap_m=0.04,
                        z_ground=round(float(tm["z0"]), 4),
                        floor_zs=t_floor_zs,
                        slab_thickness_m=0.24,
                        top_belt_bottom_z=round(float(tm["z1"]), 4),
                        slab_overlap_m=0.03,
                        reserved_s_ranges=res_ranges,
                        wall_plane_offset_m=round(float(e.get("corridor_depth_m", 0.0)), 3),
                        structural_column_s=col_s,
                    )
                )

        tiers_ir.append(
            TierIR(
                tier_idx=t_idx,
                orig_idx=int(tm.get("orig_idx", t_idx)),
                zone_id=tm.get("zone_id"),
                is_podium=is_podium,
                is_refuge=any((t_idx, fl) in refuge_set for fl in range(int(tm["n_floors"]))),
                is_skybridge=is_skybridge,
                z0=round(float(tm["z0"]), 4),
                z1=round(float(tm["z1"]), 4),
                inset_m=round(float(tm.get("inset_m", 0.0)), 3),
                n_floors=int(tm["n_floors"]),
                actual_fh=round(float(tm["actual_fh"]), 4),
                floor_zs=t_floor_zs,
                poly_xy=poly_to_xy_list(t_poly),
                core_poly_xy=poly_to_xy_list(c_poly),
                corridor_edge_ids=corr_edge_ids,
                edge_ids=tier_edge_ids,
            )
        )
        global_floor_offset += int(tm["n_floors"])

    # Ensure skybridge disjoint volumes from slice_plan are also exposed in BuildingContextIR.tiers
    existing_sb_zones = {t.zone_id for t in tiers_ir if t.is_skybridge and t.zone_id}
    if slice_plan and slice_plan.get("disjoint_volumes"):
        next_tidx = max((t.tier_idx for t in tiers_ir), default=-1) + 1
        for dv in slice_plan["disjoint_volumes"]:
            if not dv.get("is_skybridge"):
                continue
            zid = dv.get("zone_id")
            if zid in existing_sb_zones:
                continue
            dv_poly = dv.get("poly")
            if dv_poly is None:
                continue
            bz = round(float(dv.get("base_z_m", 0.0)), 4)
            hz = round(float(dv.get("height_m", bz + 3.6)), 4)
            tiers_ir.append(
                TierIR(
                    tier_idx=next_tidx,
                    orig_idx=next_tidx,
                    zone_id=zid,
                    is_podium=False,
                    is_refuge=False,
                    is_skybridge=True,
                    z0=bz,
                    z1=hz,
                    inset_m=0.0,
                    n_floors=1,
                    actual_fh=round(max(2.8, hz - bz), 4),
                    floor_zs=[bz],
                    poly_xy=poly_to_xy_list(dv_poly),
                    core_poly_xy=poly_to_xy_list(dv_poly),
                    corridor_edge_ids=[],
                    edge_ids=[],
                )
            )
            next_tidx += 1

    # Export roof zones
    roofs_ir: List[RoofZoneIR] = []
    zoned_roofs = shell_meta.get("zoned_roofs")
    default_rk = getattr(layout, "roof_type", "flat_modern") if layout is not None else "flat_modern"
    if zoned_roofs:
        for rf in zoned_roofs:
            roofs_ir.append(
                RoofZoneIR(
                    roof_idx=int(rf.get("roof_idx", len(roofs_ir))),
                    z=round(float(rf["z"]), 4),
                    is_top=bool(rf.get("is_top", True)),
                    roof_type=str(rf.get("roof_type") or default_rk),
                    area_m2=round(float(rf.get("area_m2", rf["poly"].area)), 2),
                    poly_xy=poly_to_xy_list(rf["poly"]),
                )
            )
    elif tiers_meta:
        top_tm = tiers_meta[-1]
        roofs_ir.append(
            RoofZoneIR(
                roof_idx=0,
                z=round(float(top_tm["z1"]), 4),
                is_top=True,
                roof_type=default_rk,
                area_m2=round(float(top_tm["poly"].area), 2),
                poly_xy=poly_to_xy_list(top_tm["poly"]),
            )
        )

    # Export podium rigid aperture envelope (use recessed core_poly when 1F has a porch/corridor/arcade!)
    podium_aperture: Optional[PodiumApertureSpec] = None
    if tiers_meta:
        t0 = tiers_meta[0]
        podium_env_poly = t0.get("core_poly", t0["poly"])
        podium_aperture = PodiumApertureSpec(
            podium_tier_indices=[0],
            podium_z0=round(float(t0["z0"]), 4),
            podium_z1=round(float(t0["z1"]), 4),
            floor_zs=[round(float(z), 4) for z in t0["floor_zs"]],
            slab_thickness_m=0.24,
            podium_poly_xy=poly_to_xy_list(podium_env_poly),
            podium_area_m2=round(float(podium_env_poly.area), 2),
            edge_slots=podium_edge_slots,
            is_delegated_facade=delegate_podium_facade,
            is_delegated_interior=delegate_podium_interior,
        )

    # Export initial 3D occupancy from SpatialOccupancy3D
    init_occ: List[OccupancyVolumeIR] = []
    if occ is not None:
        for idx_s, (sp, oz0, oz1, lbl) in enumerate(getattr(occ, "solids", [])):
            prio = 0 if lbl in ("main_entrance", "exterior_staircase", "garage_loading_gate") else 2
            init_occ.append(
                OccupancyVolumeIR(
                    volume_id=f"base_solid_{idx_s}",
                    owner_lib="archproto",
                    tag=str(lbl),
                    kind="solid",
                    priority=prio,
                    poly_xy=poly_to_xy_list(sp),
                    z0=round(float(oz0), 4),
                    z1=round(float(oz1), 4),
                )
            )
        for idx_c, (cp, oz0, oz1, lbl) in enumerate(getattr(occ, "clearances", [])):
            is_fr = str(lbl).startswith("fire_rescue")
            init_occ.append(
                OccupancyVolumeIR(
                    volume_id=f"base_clear_{idx_c}",
                    owner_lib="archproto",
                    tag=str(lbl),
                    kind="fire_rescue" if is_fr else "clearance",
                    priority=0,
                    poly_xy=poly_to_xy_list(cp),
                    z0=round(float(oz0), 4),
                    z1=round(float(oz1), 4),
                )
            )
        for idx_n, (zp, oz0, oz1, lbl) in enumerate(getattr(occ, "wall_no_opening_zones", [])):
            init_occ.append(
                OccupancyVolumeIR(
                    volume_id=f"base_noopen_{idx_n}",
                    owner_lib="archproto",
                    tag=str(lbl),
                    kind="no_opening",
                    priority=0,
                    poly_xy=poly_to_xy_list(zp),
                    z0=round(float(oz0), 4),
                    z1=round(float(oz1), 4),
                )
            )

    neighbor_ctx = _compute_neighbor_clearances(facade_edges_ir, neighbor_footprints)
    for fe in facade_edges_ir:
        ec = neighbor_ctx.edge_clearances.get(fe.edge_id)
        if ec is not None:
            fe.neighbor_clearance_m = ec.nearest_distance_m
            fe.is_street_facing = ec.is_street_facing

    return BuildingContextIR(
        building_id=building_id,
        tile_id=tile_id,
        spatial_ref=sref,
        footprint_xy=fp_list,
        neighbor_context=neighbor_ctx,
        profile=profile,
        palette=palette,
        corner_w=round(corner_w, 4),
        tiers=tiers_ir,
        roofs=roofs_ir,
        facade_edges=facade_edges_ir,
        entrances=entrances_ir,
        podium_aperture=podium_aperture,
        column_grid_hint=_compute_obb_grid_hint(fp_poly),
        refuge_floors_z=[float(z) for z in audit.get("refuge_floors_z", [])],
        delegated_slots=delegated,
        initial_occupancy=init_occ,
    )


def init_building_blackboard(
    ctx: BuildingContextIR,
    include_elevator: bool = True,
    include_wet_stack: bool = True,
) -> Tuple[VerticalShaftRegistry, SharedBlackboard]:
    """Run Phase 0.5 VerticalShaftPlanner and create a synchronized SharedBlackboard."""
    shafts = VerticalShaftPlanner.plan(
        ctx,
        include_elevator=include_elevator,
        include_wet_stack=include_wet_stack,
    )
    bb = SharedBlackboard.from_context(ctx, shafts=shafts)
    return shafts, bb


def merge_scenes_zup(
    base_scene_zup: trimesh.Scene,
    overlays: Sequence[trimesh.Scene | Path | str],
) -> trimesh.Scene:
    """Merge a base ArchProto Z-up scene with any number of extension overlay scenes/GLBs without drift."""
    merged = trimesh.Scene()

    def _copy_into(src: trimesh.Scene, prefix: str) -> None:
        g_rename: Dict[str, str] = {}
        for gname, geom in src.geometry.items():
            new_g = f"{prefix}_{gname}"
            g_copy = geom.copy()
            # Preserve exact shared material object (including Day/Night extras)
            orig_mat = getattr(geom.visual, "material", None)
            orig_uv = getattr(geom.visual, "uv", None)
            if orig_mat is not None:
                g_copy.visual = trimesh.visual.TextureVisuals(uv=orig_uv, material=orig_mat)
            merged.geometry[new_g] = g_copy
            g_rename[gname] = new_g
        for n_idx, node_name in enumerate(src.graph.nodes_geometry):
            M, gname = src.graph[node_name]
            if gname in g_rename:
                merged.graph.update(frame_to=f"{prefix}_n{n_idx}_{node_name}", matrix=M, geometry=g_rename[gname])

    _copy_into(base_scene_zup, "base")
    for idx, ov in enumerate(overlays):
        sc_ov = ov if isinstance(ov, trimesh.Scene) else load_overlay_glb_as_zup(ov)
        _copy_into(sc_ov, f"ext{idx}")
    return merged


def merge_overlays_and_export_dual_lod(
    base_scene_zup: trimesh.Scene,
    overlays: Sequence[trimesh.Scene | Path | str],
    out_dir: Path | str,
    tile_id: str,
    local_bounds_xy: Sequence[float],
    mat_lib: MaterialLibrary,
    lighting_mode: LightingMode = "both",
    add_ground: bool = True,
    use_gltfpack: bool = True,
) -> Dict[str, Any]:
    """Merge base shell + extension overlays and export Day/Night Dual-LOD batched GLB tiles."""
    out_p = Path(out_dir)
    merged_zup = merge_scenes_zup(base_scene_zup, overlays)
    modes = ("day", "night") if lighting_mode == "both" else (lighting_mode,)
    results: Dict[str, Any] = {"tile_id": tile_id, "modes": {}}

    for m in modes:
        sc_m = apply_lighting_mode_to_scene(merged_zup, mode=m)
        suffix = f"_{m}" if lighting_mode == "both" else ""
        hq_path = out_p / "tiles_hq" / f"{tile_id}{suffix}.glb"
        lite_path = out_p / "tiles_lite" / f"{tile_id}{suffix}.glb"
        hq_kb, lite_kb, hq_info, lite_info = export_tile_dual_lod(
            sc_m,
            hq_path,
            lite_path,
            local_bounds_xy,
            mat_lib,
            add_ground=add_ground,
            use_gltfpack=use_gltfpack,
        )
        results["modes"][m] = {
            "glb_hq": str(hq_path),
            "glb_lite": str(lite_path),
            "hq_size_kb": hq_kb,
            "lite_size_kb": lite_kb,
            "hq_info": hq_info,
            "lite_info": lite_info,
        }
    return results
