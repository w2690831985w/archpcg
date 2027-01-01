from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from archpcg_contract import (
    BuildingContextIR,
    SharedBlackboard,
    SlabVoidPatchIR,
    poly_to_xy_list,
    xy_list_to_poly,
)
from archpcg_podium.schemas import PodiumProgramPlan


class EscalatorFlightIR(BaseModel):
    flight_id: str
    from_floor: int
    to_floor: int
    z0: float
    z1: float
    start_xy: Tuple[float, float]
    end_xy: Tuple[float, float]
    yaw_rad: float
    width_m: float = 1.35
    run_len_m: float


class MallInlineShopIR(BaseModel):
    shop_id: str
    floor_idx: int
    side: str  # N | S | E | W | ISLAND
    u0: float
    u1: float
    v0: float
    v1: float
    front_v: float  # Corridor-facing glazed wall coordinate
    z0: float
    z1: float
    shop_type: str
    secondary_prop_type: str = ""  # Reused cross-shop props for denser modern mall display
    openness: str = "single_front"  # single_front | corner_two_sides | open_360
    open_corner_side: str = ""  # "" | "left" | "right" | "all"
    accent_hex: str


class SolvedMallPlan(BaseModel):
    """Complete multi-floor integrated shopping mall topology respecting VerticalShaftRegistry."""

    origin_xy: Tuple[float, float]
    u_dir: Tuple[float, float]
    v_dir: Tuple[float, float]
    yaw_rad: float
    L_u: float
    W_v: float
    floor_zs: List[float]
    atrium_uv: Tuple[float, float, float, float]  # (u0, u1, v0, v1)
    atrium_poly_xy: List[List[float]]
    concourse_uv: Tuple[float, float, float, float]
    escalators: List[EscalatorFlightIR] = Field(default_factory=list)
    inline_shops: List[MallInlineShopIR] = Field(default_factory=list)
    island_shops: List[MallInlineShopIR] = Field(default_factory=list)
    has_skylight: bool = True
    center_feature: str = "sculpture_plaza"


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


def solve_integrated_mall(
    ctx: BuildingContextIR,
    blackboard: SharedBlackboard,
    plan: PodiumProgramPlan,
    exterior_segments: Optional[List[Any]] = None,
) -> Optional[SolvedMallPlan]:
    """Solve central atrium, concourse loop, 30-degree escalators, and inline shops while avoiding VerticalShaftRegistry."""
    ap = ctx.podium_aperture
    if ap is None or len(ap.floor_zs) < 2:
        return None

    podium_poly = xy_list_to_poly(ap.podium_poly_xy)
    if podium_poly.is_empty or podium_poly.area < 180.0:
        return None

    u_dir, v_dir, yaw, L_u, W_v, origin = _obb_frame(podium_poly)
    hu, hv = L_u * 0.5, W_v * 0.5

    # Gather frozen VerticalShaftIR polygons (P1 structural redlines that mall atrium MUST avoid!)
    shaft_polys = [
        xy_list_to_poly(sh.poly_xy).buffer(0.35)
        for sh in (blackboard.vertical_shafts.shafts if blackboard.vertical_shafts else [])
        if sh.z_bottom <= ap.podium_z1 - 0.5
    ]

    ma = plan.mall_atrium
    # Compute candidate atrium dimensions (minimum 6m x 4.5m for dramatic multi-floor atrium + escalators)
    aw_base = max(6.0, min(L_u * 0.48, L_u * ma.atrium_width_ratio))
    ad_base = max(4.5, min(W_v * 0.46, W_v * ma.atrium_depth_ratio))
    conc_w = min(ma.concourse_width_m, max(2.2, min((L_u - aw_base) * 0.25, (W_v - ad_base) * 0.25)))

    chosen_uv: Optional[Tuple[float, float, float, float]] = None
    chosen_poly: Optional[Polygon] = None

    # Search centered then shifted positions & slightly shrunk sizes to stay 100% clear of all vertical shafts
    for scl in (1.0, 0.85, 0.70):
        aw, ad = aw_base * scl, ad_base * scl
        if aw < 5.0 or ad < 3.8:
            continue
        max_du = max(0.0, hu - aw * 0.5 - conc_w - 1.5)
        max_dv = max(0.0, hv - ad * 0.5 - conc_w - 1.5)
        offsets = [(0.0, 0.0)]
        if max_du > 0.5:
            offsets.extend([(max_du * 0.5, 0.0), (-max_du * 0.5, 0.0)])
        if max_dv > 0.5:
            offsets.extend([(0.0, -max_dv * 0.5), (0.0, max_dv * 0.5), (max_du * 0.4, -max_dv * 0.4), (-max_du * 0.4, -max_dv * 0.4)])
        for du, dv in offsets:
            u0, u1 = round(du - aw * 0.5, 3), round(du + aw * 0.5, 3)
            v0, v1 = round(dv - ad * 0.5, 3), round(dv + ad * 0.5, 3)
            apoly = _uv_rect_poly(u0, u1, v0, v1, origin, u_dir, v_dir)
            if not podium_poly.buffer(-2.2).contains(apoly):
                continue
            if any(apoly.intersects(sp) and apoly.intersection(sp).area > 0.05 for sp in shaft_polys):
                continue
            chosen_uv = (u0, u1, v0, v1)
            chosen_poly = apoly
            break
        if chosen_uv is not None:
            break

    if chosen_uv is None or chosen_poly is None:
        return None

    au0, au1, av0, av1 = chosen_uv
    atrium_poly_xy = poly_to_xy_list(chosen_poly)
    n_floors = len(ap.floor_zs) - 1

    # Emit ShellPatchIR.slab_voids to punch the atrium cleanly through upper podium slabs (floors 1..n_floors-1)!
    if n_floors >= 2:
        blackboard.shell_patch.slab_voids.append(
            SlabVoidPatchIR(
                void_id=f"{ctx.building_id}_mall_atrium_void",
                owner_lib="archpcg-podium",
                floor_indices=list(range(1, n_floors)),
                z_min=ap.floor_zs[1] - 0.15,
                z_max=ap.floor_zs[-1] - 0.15,
                poly_xy=atrium_poly_xy,
            )
        )

    # Register atrium as P1 occupied space on upper floors (so nothing else collides with the open void)
    occ = blackboard.build_occupancy_manager()
    occ.register_poly(chosen_poly, ap.floor_zs[0] + 0.5, ap.floor_zs[-1], "archpcg-podium", "mall_atrium", priority=1)
    blackboard.sync_occupancy_manager(occ)

    # Solve parametric 30-degree escalators spanning floor_zs[f] -> floor_zs[f+1] along the atrium!
    escalators: List[EscalatorFlightIR] = []
    if ma.add_escalators and n_floors >= 2:
        a_len = au1 - au0
        a_dep = av1 - av0
        v_lane_1 = av0 + min(1.05, a_dep * 0.28)
        v_lane_2 = av1 - min(1.05, a_dep * 0.28)
        for f_idx in range(n_floors - 1):
            z0 = float(ap.floor_zs[f_idx])
            z1 = float(ap.floor_zs[f_idx + 1])
            dz = z1 - z0
            # Standard 30-degree escalator run capped cleanly to atrium span
            run_len = min(a_len - 0.4, max(3.6, dz / math.tan(math.radians(32.0))))
            um = 0.5 * (au0 + au1)
            if ma.escalator_layout == "scissor" and f_idx % 2 == 1:
                us, ue = um + run_len * 0.5, um - run_len * 0.5
                vl = v_lane_2
                fyaw = yaw + math.pi
            else:
                us, ue = um - run_len * 0.5, um + run_len * 0.5
                vl = v_lane_1
                fyaw = yaw
            p_start = origin + u_dir * us + v_dir * vl
            p_end = origin + u_dir * ue + v_dir * vl
            escalators.append(
                EscalatorFlightIR(
                    flight_id=f"esc_f{f_idx}_to_f{f_idx + 1}",
                    from_floor=f_idx,
                    to_floor=f_idx + 1,
                    z0=round(z0, 4),
                    z1=round(z1, 4),
                    start_xy=(round(float(p_start[0]), 4), round(float(p_start[1]), 4)),
                    end_xy=(round(float(p_end[0]), 4), round(float(p_end[1]), 4)),
                    yaw_rad=round(float(fyaw), 5),
                    width_m=1.35,
                    run_len_m=round(run_len, 3),
                )
            )

    # Solve inline glass mall shops lining the outer perimeter of the concourse loop on EVERY floor
    cu0, cu1 = max(-hu + 0.5, au0 - conc_w), min(hu - 0.5, au1 + conc_w)
    cv0, cv1 = max(-hv + 0.5, av0 - conc_w), min(hv - 0.5, av1 + conc_w)
    inline_shops: List[MallInlineShopIR] = []
    island_shops: List[MallInlineShopIR] = []
    shop_types = ("fashion", "tech_store", "cosmetics", "bookstore", "cafe", "restaurant", "home_living")
    # Curated cross-shop prop reuse pairings so mall interiors look dense, modern & eclectic
    secondary_pairs = {
        "fashion": "cosmetics",
        "tech_store": "home_living",
        "cosmetics": "fashion",
        "bookstore": "cafe",
        "cafe": "bookstore",
        "restaurant": "cafe",
        "home_living": "bookstore",
    }
    shop_accents = ("#E5C287", "#38BDF8", "#F472B6", "#D9A86C", "#34D399", "#FB923C", "#A78BFA")
    s_cnt = 0

    for f_idx in range(n_floors):
        z0 = float(ap.floor_zs[f_idx])
        z1 = float(ap.floor_zs[f_idx + 1])
        # North & South bands extend full building width (-hu+0.45 .. hu-0.45) so corner bays sit at building corners!
        bands = [
            ("N", -hu + 0.45, hu - 0.45, cv1, hv - 0.45, cv1),
            ("S", -hu + 0.45, hu - 0.45, -hv + 0.45, cv0, cv0),
        ]
        for side_lbl, bu0, bu1, bv0, bv1, fv in bands:
            if (bv1 - bv0) < 2.2 or (bu1 - bu0) < 3.6:
                continue
            # Prefer exact 1-to-1 alignment with exterior curtain-wall bay partitions & shop types!
            aligned_bays: List[Tuple[float, float, str, str]] = []
            if exterior_segments:
                want_n = v_dir if side_lbl == "N" else -v_dir
                for eseg in exterior_segments:
                    if int(eseg.floor_idx) != f_idx:
                        continue
                    on_v = np.array(eseg.out_n, dtype=float)
                    if float(np.dot(on_v, want_n)) < 0.72:
                        continue
                    ep0 = np.array(eseg.p0, dtype=float)
                    eed = np.array(eseg.edir, dtype=float)
                    pa = ep0 + eed * float(eseg.s0)
                    pb = ep0 + eed * float(eseg.s1)
                    ua = float(np.dot(pa - origin, u_dir))
                    ub = float(np.dot(pb - origin, u_dir))
                    su0 = round(max(bu0, min(ua, ub)), 3)
                    su1 = round(min(bu1, max(ua, ub)), 3)
                    if su1 - su0 >= 2.2:
                        aligned_bays.append((su0, su1, str(eseg.spec.shop_type), str(eseg.spec.accent_color_hex)))
                aligned_bays.sort(key=lambda t: t[0])

            if not aligned_bays:
                n_sp = max(3, min(7, int(round((bu1 - bu0) / 4.8))))
                step = (bu1 - bu0) / n_sp
                for k in range(n_sp):
                    idx_t = (s_cnt + k + 1) % len(shop_types)
                    aligned_bays.append((round(bu0 + k * step, 3), round(bu0 + (k + 1) * step, 3), shop_types[idx_t], shop_accents[idx_t]))

            n_sp = len(aligned_bays)
            for k, (su0, su1, stype, acc_hex) in enumerate(aligned_bays):
                spoly = _uv_rect_poly(su0 + 0.1, su1 - 0.1, bv0 + 0.1, bv1 - 0.1, origin, u_dir, v_dir)
                if not podium_poly.buffer(0.1).contains(spoly):
                    continue
                if any(spoly.intersects(sp) and spoly.intersection(sp).area > 0.15 for sp in shaft_polys):
                    continue
                s_cnt += 1
                # Building-corner bays (k == 0 or k == n_sp - 1) open on TWO perpendicular sides!
                # Central flagship bay opens 360 degrees (no opaque partition walls)!
                if k == 0 and abs(su0 - bu0) < 1.2:
                    openness, corner_side = "corner_two_sides", "left"
                elif k == n_sp - 1 and abs(su1 - bu1) < 1.2:
                    openness, corner_side = "corner_two_sides", "right"
                elif k == n_sp // 2:
                    openness, corner_side = "open_360", "all"
                else:
                    openness, corner_side = "single_front", ""
                inline_shops.append(
                    MallInlineShopIR(
                        shop_id=f"MALL_F{f_idx}_{side_lbl}_{k + 1}",
                        floor_idx=f_idx,
                        side=side_lbl,
                        u0=su0,
                        u1=su1,
                        v0=round(bv0, 3),
                        v1=round(bv1, 3),
                        front_v=round(fv, 3),
                        z0=round(z0, 4),
                        z1=round(z1, 4),
                        shop_type=stype,
                        secondary_prop_type=secondary_pairs.get(stype, "fashion"),
                        openness=openness,
                        open_corner_side=corner_side,
                        accent_hex=acc_hex,
                    )
                )

        # East & West perimeter inline shops (between cv0 and cv1 along West & East exterior facades!)
        # Guarantees 100% full-perimeter shop allocation around ALL 4 sides of the mall!
        ew_perim_bands = [
            ("W", -hu + 0.45, cu0, cv0, cv1),
            ("E", cu1, hu - 0.45, cv0, cv1),
        ]
        for side_lbl, bu0, bu1, bv0, bv1 in ew_perim_bands:
            if (bu1 - bu0) < 2.2 or (bv1 - bv0) < 3.0:
                continue
            n_ew = max(2, min(4, int(round((bv1 - bv0) / 4.8))))
            v_step = (bv1 - bv0) / n_ew
            for k in range(n_ew):
                sv0, sv1 = round(bv0 + k * v_step, 3), round(bv0 + (k + 1) * v_step, 3)
                spoly = _uv_rect_poly(bu0 + 0.1, bu1 - 0.1, sv0 + 0.1, sv1 - 0.1, origin, u_dir, v_dir)
                if not podium_poly.buffer(0.1).contains(spoly):
                    continue
                if any(spoly.intersects(sp) and spoly.intersection(sp).area > 0.15 for sp in shaft_polys):
                    continue
                s_cnt += 1
                stype = shop_types[s_cnt % len(shop_types)]
                inline_shops.append(
                    MallInlineShopIR(
                        shop_id=f"MALL_F{f_idx}_{side_lbl}_{k + 1}",
                        floor_idx=f_idx,
                        side=side_lbl,
                        u0=round(bu0, 3),
                        u1=round(bu1, 3),
                        v0=sv0,
                        v1=sv1,
                        front_v=round(bu1 if side_lbl == "W" else bu0, 3),
                        z0=round(z0, 4),
                        z1=round(z1, 4),
                        shop_type=stype,
                        secondary_prop_type=secondary_pairs.get(stype, "fashion"),
                        openness="open_360" if (k == n_ew // 2) else "single_front",
                        open_corner_side="all" if (k == n_ew // 2) else "",
                        accent_hex=shop_accents[s_cnt % len(shop_accents)],
                    )
                )

        # 360-degree Open Island Pop-up Boutiques & Concourse Kiosks!
        # (a) 1F Atrium Center 360° Lifestyle/Cafe/Fashion Island Pavilion
        if f_idx == 0:
            iw_c = min(aw * 0.56, 6.2)
            id_c = min(ad * 0.54, 4.4)
            if iw_c >= 2.8 and id_c >= 2.2:
                uc_a, vc_a = 0.5 * (au0 + au1), 0.5 * (av0 + av1)
                island_shops.append(
                    MallInlineShopIR(
                        shop_id="MALL_F0_ATRIUM_ISLAND_360",
                        floor_idx=0,
                        side="ISLAND",
                        u0=round(uc_a - iw_c * 0.5, 3),
                        u1=round(uc_a + iw_c * 0.5, 3),
                        v0=round(vc_a - id_c * 0.5, 3),
                        v1=round(vc_a + id_c * 0.5, 3),
                        front_v=round(vc_a - id_c * 0.5, 3),
                        z0=round(z0, 4),
                        z1=round(z1, 4),
                        shop_type="cafe",
                        secondary_prop_type="fashion",
                        openness="open_360",
                        open_corner_side="all",
                        accent_hex="#E5C287",
                    )
                )

        # (b) East & West Concourse 360° Pop-up Kiosks (between atrium edge and concourse edge cu0/cu1!)
        ew_wings = [
            ("W", cu0 + 0.5, au0 - 0.5),
            ("E", au1 + 0.5, cu1 - 0.5),
        ]
        for w_lbl, wu0, wu1 in ew_wings:
            w_span = wu1 - wu0
            v_span = cv1 - cv0
            if w_span < 2.8 or v_span < 3.0:
                continue
            kw = min(4.2, w_span * 0.72)
            kd = min(4.4, v_span * 0.44)
            ku_c = 0.5 * (wu0 + wu1)
            kv_c = 0.5 * (cv0 + cv1)
            kpoly = _uv_rect_poly(ku_c - kw * 0.5, ku_c + kw * 0.5, kv_c - kd * 0.5, kv_c + kd * 0.5, origin, u_dir, v_dir)
            if not podium_poly.buffer(-0.6).contains(kpoly):
                continue
            if any(kpoly.intersects(sp) and kpoly.intersection(sp).area > 0.10 for sp in shaft_polys):
                continue
            s_cnt += 1
            ktype = ("cosmetics", "tech_store", "fashion", "bookstore", "cafe", "home_living")[s_cnt % 6]
            island_shops.append(
                MallInlineShopIR(
                    shop_id=f"MALL_F{f_idx}_ISLAND_{w_lbl}",
                    floor_idx=f_idx,
                    side="ISLAND",
                    u0=round(ku_c - kw * 0.5, 3),
                    u1=round(ku_c + kw * 0.5, 3),
                    v0=round(kv_c - kd * 0.5, 3),
                    v1=round(kv_c + kd * 0.5, 3),
                    front_v=round(kv_c - kd * 0.5, 3),
                    z0=round(z0, 4),
                    z1=round(z1, 4),
                    shop_type=ktype,
                    secondary_prop_type=secondary_pairs.get(ktype, "cosmetics"),
                    openness="open_360",
                    open_corner_side="all",
                    accent_hex=shop_accents[s_cnt % len(shop_accents)],
                )
            )

    return SolvedMallPlan(
        origin_xy=(round(float(origin[0]), 4), round(float(origin[1]), 4)),
        u_dir=(round(float(u_dir[0]), 5), round(float(u_dir[1]), 5)),
        v_dir=(round(float(v_dir[0]), 5), round(float(v_dir[1]), 5)),
        yaw_rad=round(float(yaw), 5),
        L_u=round(L_u, 3),
        W_v=round(W_v, 3),
        floor_zs=list(ap.floor_zs),
        atrium_uv=chosen_uv,
        atrium_poly_xy=atrium_poly_xy,
        concourse_uv=(round(cu0, 3), round(cu1, 3), round(cv0, 3), round(cv1, 3)),
        escalators=escalators,
        inline_shops=inline_shops,
        island_shops=island_shops,
        has_skylight=ma.add_skylight,
        center_feature=ma.center_feature,
    )
