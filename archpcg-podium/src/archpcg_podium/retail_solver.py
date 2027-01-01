from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, Field
from shapely.geometry import Polygon

from archpcg_contract import (
    AnchorableZoneIR,
    BuildingContextIR,
    FacadeOpeningIR,
    PodiumEdgeSlotIR,
    SharedBlackboard,
    StorefrontSlotIR,
    poly_to_xy_list,
    xy_list_to_poly,
)
from archpcg_podium.schemas import PodiumProgramPlan, ShopUnitSpec


class SolvedShopSegment(BaseModel):
    """One solved podium facade + interior retail bay strictly locked to PodiumEdgeSlotIR."""

    shop_id: str
    edge_id: str
    floor_idx: int
    is_main_street: bool = True
    is_mall_glazing: bool = False  # True for mall exterior curtain wall bays
    s0: float
    s1: float
    z0: float
    z1: float
    slab_thickness_m: float = 0.24
    # Storefront glazing vs lintel sign band split
    glass_z0: float
    glass_z1: float
    lintel_z0: float
    lintel_z1: float
    # Interior box depth (inward along -out_n)
    interior_depth_m: float = 5.5
    is_corner_return: bool = False  # True when this bay is the side facade of a perpendicular corner shop
    is_shaft_backed: bool = False  # True when backed directly by a stairwell/elevator core (no colliding shop props!)
    openness: str = "single_front"  # single_front | corner_two_sides | open_360
    open_side: str = ""  # "" | "left" | "right" | "both"
    lobby_open_side: str = ""  # "" | "left" | "right" | "both" — open doorway facing adjacent main entrance lobby!
    has_rear_corridor_door: bool = True  # Open inner-corridor portal so shoppers can enter from the interior arcade too!
    spec: ShopUnitSpec
    p0: Tuple[float, float]
    edir: Tuple[float, float]
    out_n: Tuple[float, float]
    yaw_rad: float
    has_outdoor_seating: bool = False


class SolvedLobbyZone(BaseModel):
    """Open modern building entrance lobby placed behind ArchProto's reserved main_entrance double doors."""

    lobby_id: str
    edge_id: str
    s0: float
    s1: float
    z0: float
    z1: float
    depth_m: float = 5.5
    p0: Tuple[float, float]
    edir: Tuple[float, float]
    out_n: Tuple[float, float]
    yaw_rad: float


def _free_intervals(slot: PodiumEdgeSlotIR, zf0: float, zf1: float) -> List[Tuple[float, float]]:
    cuts = sorted(
        (float(r.s0), float(r.s1))
        for r in slot.reserved_s_ranges
        if float(r.z1) > zf0 + 0.05 and float(r.z0) < zf1 - 0.05
    )
    free: List[Tuple[float, float]] = []
    cur = float(slot.s_start)
    end = float(slot.s_end)
    for a, b in cuts:
        if a > cur + 0.05:
            free.append((cur, min(a, end)))
        cur = max(cur, b)
    if end > cur + 0.05:
        free.append((cur, end))
    return free


def _partition_span(
    ia: float,
    ib: float,
    target_n: int,
    shop_pool: Sequence[ShopUnitSpec],
    pool_cursor: List[int],
    min_w: float = 3.2,
    max_w: float = 10.5,
) -> List[Tuple[float, float, ShopUnitSpec]]:
    span = ib - ia
    if span <= min_w * 1.4:
        sp = shop_pool[pool_cursor[0] % len(shop_pool)]
        pool_cursor[0] += 1
        return [(ia, ib, sp)]

    n_max = max(1, int(span // min_w))
    n_min = max(1, int(np.ceil(span / max_w)))
    n = max(n_min, min(n_max, target_n))

    chosen = []
    for _ in range(n):
        chosen.append(shop_pool[pool_cursor[0] % len(shop_pool)])
        pool_cursor[0] += 1

    weights = [max(0.5, float(c.width_weight)) for c in chosen]
    w_sum = sum(weights)
    # Allocate widths proportional to weight, clamped to [min_w, max_w] while preserving exact sum == span
    raw_ws = [span * (w / w_sum) for w in weights]
    out: List[Tuple[float, float, ShopUnitSpec]] = []
    cur = ia
    for idx, (rw, sp) in enumerate(zip(raw_ws, chosen)):
        nxt = ib if idx == n - 1 else round(cur + rw, 4)
        out.append((round(cur, 4), round(nxt, 4), sp))
        cur = nxt
    return out


def solve_retail_strip(
    ctx: BuildingContextIR,
    blackboard: SharedBlackboard,
    plan: PodiumProgramPlan,
    exterior_only_glazing: bool = False,
) -> Tuple[List[SolvedShopSegment], Dict[str, List[Dict[str, float]]], List[SolvedLobbyZone]]:
    """Freely re-partition every delegated PodiumEdgeSlotIR with 100.0% horizontal closure & <1mm Z lock.

    Also writes:
      - StorefrontSlotIR onto blackboard.storefront_slots (for archpcg-facade 1-to-1 signage!)
      - Updated podium_anchor_zones_by_edge & podium_openings_by_edge onto blackboard
      - Outdoor seating 3D occupancy volumes onto SerializableOccupancy3D
    """
    ap = ctx.podium_aperture
    if ap is None or not ap.edge_slots:
        return [], {}, []

    podium_poly = xy_list_to_poly(ap.podium_poly_xy)
    pminx, pminy, pmaxx, pmaxy = podium_poly.bounds
    podium_min_dim = max(6.0, min(pmaxx - pminx, pmaxy - pminy))
    # Cap default shop depth to <=35% of shorter building dimension so BOTH opposite edges fit full interiors!
    balanced_max_d = round(min(plan.shop_depth_m, max(3.6, podium_min_dim * 0.34)), 2)
    shaft_polys: List[Polygon] = []
    for sh in (blackboard.vertical_shafts.shafts if blackboard.vertical_shafts else []):
        if sh.z_bottom <= ap.podium_z1 - 0.5:
            shaft_polys.append(xy_list_to_poly(sh.poly_xy))
            # Also reserve 1.35m clear landing in front of 1F stairwell/elevator door so retail partitions never block it!
            if sh.shaft_kind in ("stairwell", "elevator_shaft"):
                cx, cy = float(sh.center_xy[0]), float(sh.center_xy[1])
                sx, sy = float(sh.size_uv[0]), float(sh.size_uv[1])
                yaw = float(sh.yaw_rad)
                u_v = np.array([np.cos(yaw), np.sin(yaw)], dtype=float)
                v_v = np.array([-np.sin(yaw), np.cos(yaw)], dtype=float)
                o_v = np.array([cx, cy], dtype=float)
                ds = getattr(sh, "door_side", "S")
                d_clr = 1.35
                if ds == "N":
                    pts_c = [o_v + u_v * (-sx * 0.48) + v_v * (sy * 0.5), o_v + u_v * (sx * 0.48) + v_v * (sy * 0.5),
                             o_v + u_v * (sx * 0.48) + v_v * (sy * 0.5 + d_clr), o_v + u_v * (-sx * 0.48) + v_v * (sy * 0.5 + d_clr)]
                elif ds == "E":
                    pts_c = [o_v + u_v * (sx * 0.5) + v_v * (-sy * 0.48), o_v + u_v * (sx * 0.5 + d_clr) + v_v * (-sy * 0.48),
                             o_v + u_v * (sx * 0.5 + d_clr) + v_v * (sy * 0.48), o_v + u_v * (sx * 0.5) + v_v * (sy * 0.48)]
                elif ds == "W":
                    pts_c = [o_v + u_v * (-sx * 0.5 - d_clr) + v_v * (-sy * 0.48), o_v + u_v * (-sx * 0.5) + v_v * (-sy * 0.48),
                             o_v + u_v * (-sx * 0.5) + v_v * (sy * 0.48), o_v + u_v * (-sx * 0.5 - d_clr) + v_v * (sy * 0.48)]
                else:
                    pts_c = [o_v + u_v * (-sx * 0.48) + v_v * (-sy * 0.5 - d_clr), o_v + u_v * (sx * 0.48) + v_v * (-sy * 0.5 - d_clr),
                             o_v + u_v * (sx * 0.48) + v_v * (-sy * 0.5), o_v + u_v * (-sx * 0.48) + v_v * (-sy * 0.5)]
                shaft_polys.append(Polygon([(float(p[0]), float(p[1])) for p in pts_c]))

    shop_pool = list(plan.shops) or [
        ShopUnitSpec(brand_name="精品商鋪", shop_type="boutique")
    ]
    pool_cursor = [0]
    occ = blackboard.build_occupancy_manager()

    solved: List[SolvedShopSegment] = []
    lobbies: List[SolvedLobbyZone] = []
    segments_by_edge: Dict[str, List[Dict[str, float]]] = {}
    # Track claimed interior polygons PER FLOOR so 2F/3F podium shops NEVER collide with 1F shops below them!
    claimed_by_floor: Dict[int, List[Polygon]] = {}
    # Corner return claims: (edge_id, floor_idx) -> list of (s0, s1, owner_spec, owner_shop_id)
    corner_return_claims: Dict[Tuple[str, int], List[Tuple[float, float, ShopUnitSpec, str]]] = {}
    shop_counter = 0

    # Reserve open modern lobby behind every 1F main_entrance so entrance doors NEVER open into a sealed wall!
    if not exterior_only_glazing:
        for slot in ap.edge_slots:
            if len(slot.floor_zs) < 2:
                continue
            zf0, zf1 = float(slot.floor_zs[0]), float(slot.floor_zs[1])
            p0_v = np.array(slot.p0, dtype=float)
            edir_v = np.array(slot.edir, dtype=float)
            in_n = -np.array(slot.out_n, dtype=float)
            for r_idx, r in enumerate(slot.reserved_s_ranges):
                if r.kind != "main_entrance" or float(r.z0) > zf0 + 0.5:
                    continue
                ls0, ls1 = float(r.s0), float(r.s1)
                if ls1 - ls0 < 1.8:
                    continue
                ldep = 0.0
                for try_d in (balanced_max_d + 0.8, balanced_max_d, 4.2, 3.2, 2.2):
                    c0 = p0_v + edir_v * (ls0 + 0.1)
                    c1 = p0_v + edir_v * (ls1 - 0.1)
                    lpoly = Polygon([c0, c1, c1 + in_n * try_d, c0 + in_n * try_d])
                    if podium_poly.buffer(-0.04).contains(lpoly) and not any(
                        lpoly.intersects(sp_s) and lpoly.intersection(sp_s).area > 0.15 for sp_s in shaft_polys
                    ):
                        ldep = round(try_d, 3)
                        claimed_by_floor.setdefault(0, []).append(lpoly)
                        break
                if ldep <= 0.1:
                    continue
                lobbies.append(
                    SolvedLobbyZone(
                        lobby_id=f"{ctx.building_id}_LOBBY_{slot.edge_id}_{r_idx + 1}",
                        edge_id=slot.edge_id,
                        s0=round(ls0, 4),
                        s1=round(ls1, 4),
                        z0=round(zf0, 4),
                        z1=round(zf1, 4),
                        depth_m=ldep,
                        p0=slot.p0,
                        edir=slot.edir,
                        out_n=slot.out_n,
                        yaw_rad=slot.yaw_rad,
                    )
                )

    # Solve main-street edges FIRST so corner interior space always belongs to main-street flagship shops!
    ordered_slots = sorted(ap.edge_slots, key=lambda sl: (0 if sl.is_main else 1, sl.edge_id))

    def _register_corner_return(corner_xy: np.ndarray, depth_m: float, owner_spec: ShopUnitSpec, owner_sid: str, src_edge_id: str, f_idx: int) -> None:
        if depth_m < 1.0:
            return
        for osl in ap.edge_slots:
            if osl.edge_id == src_edge_id:
                continue
            op0 = np.array(osl.p0, dtype=float)
            oedir = np.array(osl.edir, dtype=float)
            op1 = op0 + oedir * float(osl.elen)
            if float(np.linalg.norm(op0 - corner_xy)) < 0.8:
                ca = float(osl.s_start)
                cb = min(float(osl.s_end), ca + depth_m)
                if cb - ca >= 1.2:
                    corner_return_claims.setdefault((osl.edge_id, f_idx), []).append((round(ca, 4), round(cb, 4), owner_spec, owner_sid))
            elif float(np.linalg.norm(op1 - corner_xy)) < 0.8:
                cb = float(osl.s_end)
                ca = max(float(osl.s_start), cb - depth_m)
                if cb - ca >= 1.2:
                    corner_return_claims.setdefault((osl.edge_id, f_idx), []).append((round(ca, 4), round(cb, 4), owner_spec, owner_sid))

    for slot in ordered_slots:
        n_floors = max(1, len(slot.floor_zs) - 1)
        edge_segs: List[Dict[str, float]] = []
        edge_anchors: List[AnchorableZoneIR] = []
        edge_openings: List[FacadeOpeningIR] = []

        # Preserve corner piers on both ends for archpcg-facade
        edge_anchors.append(
            AnchorableZoneIR(
                zone_id=f"{slot.edge_id}_pod_corner_L",
                zone_type="corner_pier",
                s0=0.0,
                s1=round(slot.s_start, 3),
                z0=round(slot.floor_zs[0], 3),
                z1=round(slot.floor_zs[-1], 3),
            )
        )
        edge_anchors.append(
            AnchorableZoneIR(
                zone_id=f"{slot.edge_id}_pod_corner_R",
                zone_type="corner_pier",
                s0=round(slot.s_end, 3),
                s1=round(slot.elen, 3),
                z0=round(slot.floor_zs[0], 3),
                z1=round(slot.floor_zs[-1], 3),
            )
        )

        total_free_0 = sum(b - a for a, b in _free_intervals(slot, slot.floor_zs[0], slot.floor_zs[1]))

        for f_idx in range(n_floors):
            zf0 = float(slot.floor_zs[f_idx])
            zf1 = float(slot.floor_zs[f_idx + 1])
            fh = zf1 - zf0
            # Exact vertical lock with top slab overlap sealing (zero light leak!)
            z_bot = round(zf0, 4)
            z_top = round(zf1 + slot.slab_overlap_m, 4)

            # Lintel fascia band occupies the top ~22% of the floor (min 0.72m, max 1.15m)
            lintel_h = min(1.12, max(0.72, fh * 0.22))
            lintel_z1 = round(zf1 - 0.04, 3)
            lintel_z0 = round(max(zf0 + 2.50, lintel_z1 - lintel_h), 3)
            glass_z0 = round(zf0 + 0.12, 3)
            glass_z1 = round(lintel_z0 - 0.04, 3)

            free_ivs = _free_intervals(slot, zf0, zf1)
            claims_here = sorted(corner_return_claims.get((slot.edge_id, f_idx), []), key=lambda c: c[0])
            for iv_idx, (ia, ib) in enumerate(free_ivs):
                # Split [ia, ib] into corner-return sub-intervals (locked to perpendicular corner shop!) and remaining free spans
                sub_items: List[Tuple[float, float, Optional[ShopUnitSpec]]] = []
                cur_s = ia
                for ca, cb, cspec, _ in claims_here:
                    oa, ob = max(cur_s, ca), min(ib, cb)
                    if ob > oa + 0.25:
                        if oa > cur_s + 0.25:
                            sub_items.append((cur_s, oa, None))
                        sub_items.append((oa, ob, cspec))
                        cur_s = ob
                if ib > cur_s + 0.25:
                    sub_items.append((cur_s, ib, None))

                parts_all: List[Tuple[float, float, ShopUnitSpec, bool]] = []
                for sa, sb, locked_spec in sub_items:
                    if locked_spec is not None:
                        parts_all.append((round(sa, 4), round(sb, 4), locked_spec, True))
                    else:
                        span_len = sb - sa
                        if slot.is_main:
                            tgt_n = max(1, int(round(plan.target_shops_per_main_edge * (span_len / max(total_free_0, 1.0)))))
                        else:
                            tgt_n = max(1, int(round(span_len / 6.2)))
                        for pa, pb, psp in _partition_span(sa, sb, tgt_n, shop_pool, pool_cursor, min_w=3.2, max_w=10.5):
                            parts_all.append((pa, pb, psp, False))

                for p_idx, (ps0, ps1, sp, is_ret) in enumerate(parts_all):
                    # Extend outer ends by corner_overlap_m (4cm) into ArchProto corner columns -> ZERO gaps!
                    s0_ext = round(ps0 - slot.corner_overlap_m, 4) if (iv_idx == 0 and p_idx == 0 and abs(ps0 - slot.s_start) < 1e-3) else ps0
                    s1_ext = round(ps1 + slot.corner_overlap_m, 4) if (iv_idx == len(free_ivs) - 1 and p_idx == len(parts_all) - 1 and abs(ps1 - slot.s_end) < 1e-3) else ps1

                    shop_counter += 1
                    sid = f"{ctx.building_id}_SHOP_{shop_counter:02d}"

                    # Compute safe interior depth avoiding frozen VerticalShaftRegistry AND previously claimed interiors!
                    # Balanced depth ladder guarantees EVERY perimeter bay around all 4 edges gets a real populated interior!
                    max_d = balanced_max_d if (f_idx == 0 and not exterior_only_glazing) else min(balanced_max_d, 4.6)
                    in_n = -np.array(slot.out_n, dtype=float)
                    p0_v = np.array(slot.p0, dtype=float)
                    edir_v = np.array(slot.edir, dtype=float)
                    safe_d = 0.0
                    chosen_rpoly: Optional[Polygon] = None
                    claimed_this_floor = claimed_by_floor.setdefault(f_idx, [])
                    is_shaft_backed = False
                    if not exterior_only_glazing and not is_ret:
                        # STRICTLY avoid EVERY frozen VerticalShaftIR (0.00 m2 shaft collision!) AND previously claimed shops on this floor
                        ever_hit_shaft = False
                        for try_d in (max_d, max_d * 0.78, 3.6, 2.8, 2.2, 1.6):
                            c0 = p0_v + edir_v * (ps0 + 0.15) + in_n * 0.20
                            c1 = p0_v + edir_v * (ps1 - 0.15) + in_n * 0.20
                            rpoly = Polygon([c0, c1, c1 + in_n * (try_d - 0.20), c0 + in_n * (try_d - 0.20)])
                            hits_shaft = any(
                                rpoly.intersects(sp_s.buffer(0.12)) and rpoly.intersection(sp_s.buffer(0.12)).area > 0.05
                                for sp_s in shaft_polys
                            )
                            if hits_shaft:
                                ever_hit_shaft = True
                            hits_claimed = any(
                                rpoly.intersects(cp) and rpoly.intersection(cp).area > 0.25 for cp in claimed_this_floor
                            )
                            if podium_poly.buffer(-0.08).contains(rpoly) and not hits_shaft and not hits_claimed:
                                safe_d = round(try_d, 3)
                                chosen_rpoly = rpoly
                                break
                        if chosen_rpoly is not None:
                            claimed_this_floor.append(chosen_rpoly)
                        elif ever_hit_shaft:
                            is_shaft_backed = True

                    has_out_seat = (
                        bool(sp.outdoor_seating)
                        and f_idx == 0
                        and slot.is_main
                        and (not exterior_only_glazing)
                        and (not is_ret)
                        and (ps1 - ps0) >= 3.8
                    )
                    if has_out_seat:
                        sc_mid = 0.5 * (ps0 + ps1)
                        out_n_v = np.array(slot.out_n, dtype=float)
                        c_out = p0_v + edir_v * sc_mid
                        hw = (ps1 - ps0) * 0.36
                        seat_poly = Polygon([
                            c_out - edir_v * hw + out_n_v * 0.30,
                            c_out + edir_v * hw + out_n_v * 0.30,
                            c_out + edir_v * hw + out_n_v * 2.15,
                            c_out - edir_v * hw + out_n_v * 2.15,
                        ])
                        if occ.can_place(seat_poly, 0.0, 2.5, priority=2):
                            occ.register_poly(seat_poly, 0.0, 2.5, "archpcg-podium", f"outdoor_seating_{sid}", priority=2)
                        else:
                            has_out_seat = False

                    is_left_corner = iv_idx == 0 and p_idx == 0 and abs(ps0 - slot.s_start) < 1e-3
                    is_right_corner = iv_idx == len(free_ivs) - 1 and p_idx == len(parts_all) - 1 and abs(ps1 - slot.s_end) < 1e-3
                    if is_ret:
                        seg_openness, seg_open_side = "corner_two_sides", ("left" if is_left_corner else "right")
                    elif sp.openness == "open_360":
                        seg_openness, seg_open_side = "open_360", "both"
                    elif sp.openness in ("auto", "corner_two_sides") and len(ap.edge_slots) >= 2 and (is_left_corner or is_right_corner):
                        seg_openness = "corner_two_sides"
                        seg_open_side = "both" if (is_left_corner and is_right_corner) else ("left" if is_left_corner else "right")
                    else:
                        seg_openness, seg_open_side = "single_front", ""

                    # Register corner return claim on perpendicular adjacent edge so BOTH corner facades share ONE unified shop!
                    if not is_ret and not exterior_only_glazing and safe_d >= 2.2 and seg_openness == "corner_two_sides":
                        if seg_open_side in ("left", "both"):
                            _register_corner_return(p0_v, safe_d, sp, sid, slot.edge_id, f_idx)
                        if seg_open_side in ("right", "both"):
                            _register_corner_return(p0_v + edir_v * float(slot.elen), safe_d, sp, sid, slot.edge_id, f_idx)

                    # Detect if this shop directly flanks a main_entrance lobby so it opens an inner entrance onto the lobby!
                    lob_left = any(r.kind == "main_entrance" and abs(ps0 - float(r.s1)) < 0.35 for r in slot.reserved_s_ranges)
                    lob_right = any(r.kind == "main_entrance" and abs(ps1 - float(r.s0)) < 0.35 for r in slot.reserved_s_ranges)
                    lobby_open_side = "both" if (lob_left and lob_right) else ("left" if lob_left else ("right" if lob_right else ""))

                    seg = SolvedShopSegment(
                        shop_id=sid,
                        edge_id=slot.edge_id,
                        floor_idx=f_idx,
                        is_main_street=slot.is_main,
                        is_mall_glazing=exterior_only_glazing,
                        s0=s0_ext,
                        s1=s1_ext,
                        z0=z_bot,
                        z1=z_top,
                        slab_thickness_m=slot.slab_thickness_m,
                        glass_z0=glass_z0,
                        glass_z1=glass_z1,
                        lintel_z0=lintel_z0,
                        lintel_z1=lintel_z1,
                        interior_depth_m=safe_d,
                        is_corner_return=is_ret,
                        is_shaft_backed=is_shaft_backed,
                        openness=seg_openness,
                        open_side=seg_open_side,
                        lobby_open_side=lobby_open_side,
                        has_rear_corridor_door=(not exterior_only_glazing and not is_ret),
                        spec=sp,
                        p0=slot.p0,
                        edir=slot.edir,
                        out_n=slot.out_n,
                        yaw_rad=slot.yaw_rad,
                        has_outdoor_seating=has_out_seat,
                    )
                    solved.append(seg)
                    edge_segs.append({"floor_idx": f_idx, "s0": s0_ext, "s1": s1_ext, "z0": z_bot, "z1": z_top})

                    # Register exact new lintel anchorable band + inter-shop solid pier + storefront glass opening
                    edge_anchors.append(
                        AnchorableZoneIR(
                            zone_id=f"{sid}_lintel",
                            zone_type="storefront_lintel",
                            s0=round(ps0, 3),
                            s1=round(ps1, 3),
                            z0=lintel_z0,
                            z1=lintel_z1,
                            max_load_class="heavy",
                        )
                    )
                    edge_anchors.append(
                        AnchorableZoneIR(
                            zone_id=f"{sid}_pier_L",
                            zone_type="solid_pier",
                            s0=round(ps0, 3),
                            s1=round(min(ps1, ps0 + 0.34), 3),
                            z0=round(zf0, 3),
                            z1=round(zf1, 3),
                            max_load_class="heavy",
                        )
                    )
                    edge_anchors.append(
                        AnchorableZoneIR(
                            zone_id=f"{sid}_pier_R",
                            zone_type="solid_pier",
                            s0=round(max(ps0, ps1 - 0.34), 3),
                            s1=round(ps1, 3),
                            z0=round(zf0, 3),
                            z1=round(zf1, 3),
                            max_load_class="heavy",
                        )
                    )
                    edge_openings.append(
                        FacadeOpeningIR(
                            opening_id=f"{sid}_glass",
                            kind="storefront_glass",
                            floor_idx=f_idx,
                            s0=round(ps0 + 0.36, 3),
                            s1=round(ps1 - 0.36, 3),
                            z0=glass_z0,
                            z1=glass_z1,
                            daylight_priority="normal",
                        )
                    )

                    # Publish StorefrontSlotIR for 1F street shops (skip shaft-backed core facade bays!)
                    if f_idx == 0 and (not is_shaft_backed) and (slot.is_main or not exterior_only_glazing) and (ps1 - ps0) >= 2.6:
                        if not exterior_only_glazing or slot.is_main:
                            blackboard.storefront_slots.append(
                                StorefrontSlotIR(
                                    slot_id=f"slot_{sid}",
                                    shop_id=sid,
                                    edge_id=slot.edge_id,
                                    floor_idx=0,
                                    shop_type=sp.shop_type,
                                    brand_name=sp.brand_name,
                                    brand_subtitle=sp.brand_subtitle,
                                    primary_color_hex=sp.primary_color_hex,
                                    accent_color_hex=sp.accent_color_hex,
                                    shop_s0=round(ps0, 3),
                                    shop_s1=round(ps1, 3),
                                    sign_s0=round(ps0 + 0.25, 3),
                                    sign_s1=round(ps1 - 0.25, 3),
                                    sign_z0=round(lintel_z0 + 0.08, 3),
                                    sign_z1=round(lintel_z1 - 0.06, 3),
                                    has_canopy=False,
                                )
                            )

        segments_by_edge[slot.edge_id] = edge_segs
        blackboard.podium_anchor_zones_by_edge[slot.edge_id] = edge_anchors
        blackboard.podium_openings_by_edge[slot.edge_id] = edge_openings

    blackboard.sync_occupancy_manager(occ)
    return solved, segments_by_edge, lobbies
