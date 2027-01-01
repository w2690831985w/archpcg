from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from archpcg_contract.ir import (
    AnchorableZoneIR,
    BuildingContextIR,
    FacadeOpeningIR,
    PodiumEdgeSlotIR,
)
from archpcg_contract.occupancy import xy_list_to_poly
from archpcg_contract.shafts import VerticalShaftRegistry


WindowOverlapPolicy = Literal["forbidden", "span_only_non_anchor", "avoid_critical_window"]


class ValidationResult(BaseModel):
    ok: bool = True
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    metrics: Dict[str, Any] = Field(default_factory=dict)


def validate_facade_anchor_and_overlap(
    anchorable_zones: Sequence[AnchorableZoneIR],
    openings: Sequence[FacadeOpeningIR],
    mount_points: Sequence[Tuple[float, float]],
    body_rect_sz: Tuple[float, float, float, float],
    window_overlap_policy: WindowOverlapPolicy = "span_only_non_anchor",
    anchor_tol_m: float = 0.03,
    opening_guard_m: float = 0.02,
) -> ValidationResult:
    """Validate the separation between structural mount points and body window coverage.

    Rules enforced:
      1. EVERY mount point (s, z) MUST lie inside an AnchorableZoneIR and strictly OUTSIDE all openings.
         (Signs & brackets can NEVER be anchored onto glass windows or doors!)
      2. Body rectangle (s0, s1, z0, z1) MUST have 0 overlap with any fire_rescue_window (P0 hard ban).
      3. Window coverage follows `window_overlap_policy`:
         - "forbidden": body cannot overlap any window/door/balcony/storefront_glass opening.
         - "avoid_critical_window": body cannot overlap any opening with daylight_priority == "critical".
         - "span_only_non_anchor": body may span across normal/low windows while brackets remain anchored on piers/spandrels.
    """
    res = ValidationResult()
    bs0, bs1, bz0, bz1 = [float(x) for x in body_rect_sz]
    bad_mounts = 0

    for idx, (ms, mz) in enumerate(mount_points):
        in_opening = any(op.contains_point(ms, mz, pad=opening_guard_m) for op in openings)
        in_anchor = any(az.contains_point(ms, mz, tol=anchor_tol_m) for az in anchorable_zones)
        if in_opening:
            bad_mounts += 1
            res.errors.append(f"mount_point[{idx}](s={ms:.2f}, z={mz:.2f}) falls inside a glass/door opening.")
        elif not in_anchor:
            bad_mounts += 1
            res.errors.append(f"mount_point[{idx}](s={ms:.2f}, z={mz:.2f}) is not on any solid AnchorableZoneIR.")

    rescue_hits = 0
    critical_hits = 0
    window_hits = 0
    for op in openings:
        if not op.overlaps_rect(bs0, bs1, bz0, bz1):
            continue
        if op.kind == "fire_rescue_window":
            rescue_hits += 1
            res.errors.append(
                f"body overlaps P0 fire_rescue_window (floor={op.floor_idx}, s=[{op.s0:.2f},{op.s1:.2f}])."
            )
            continue
        window_hits += 1
        if op.daylight_priority == "critical":
            critical_hits += 1
            if window_overlap_policy in ("forbidden", "avoid_critical_window"):
                res.errors.append(
                    f"body overlaps critical daylight opening (floor={op.floor_idx}, s=[{op.s0:.2f},{op.s1:.2f}])."
                )
        elif window_overlap_policy == "forbidden":
            res.errors.append(
                f"body overlaps opening under forbidden policy (kind={op.kind}, s=[{op.s0:.2f},{op.s1:.2f}])."
            )

    res.ok = len(res.errors) == 0
    res.metrics = {
        "mount_points_checked": len(mount_points),
        "bad_mounts": bad_mounts,
        "rescue_hits": rescue_hits,
        "critical_hits": critical_hits,
        "window_hits": window_hits,
    }
    return res


def validate_podium_seam_closure(
    slot: PodiumEdgeSlotIR,
    placed_segments: Sequence[Dict[str, float]],
    gap_tol_m: float = 0.005,
    z_tol_m: float = 0.002,
    include_reserved_as_filled: bool = True,
) -> ValidationResult:
    """Validate seam-free 100% horizontal closure and <1-2mm vertical alignment on a podium edge.

    Each item in `placed_segments` should provide {"s0", "s1", "z0", "z1"} (plus optional "floor_idx").
    """
    res = ValidationResult()
    if len(slot.floor_zs) < 2:
        res.ok = False
        res.errors.append(f"PodiumEdgeSlotIR {slot.edge_id} has fewer than 2 floor_zs entries.")
        return res

    n_floors = len(slot.floor_zs) - 1
    total_gap_m = 0.0
    max_z_err_m = 0.0

    for f_idx in range(n_floors):
        zf0 = float(slot.floor_zs[f_idx])
        zf1 = float(slot.floor_zs[f_idx + 1])
        # Collect segments belonging to this floor (or spanning across it)
        f_segs = [
            seg for seg in placed_segments
            if (int(seg.get("floor_idx", -1)) == f_idx)
            or (
                "floor_idx" not in seg
                and float(seg["z1"]) > zf0 + 0.05
                and float(seg["z0"]) < zf1 - 0.05
            )
        ]

        ivs: List[Tuple[float, float]] = []
        for seg in f_segs:
            s0, s1 = float(seg["s0"]), float(seg["s1"])
            z0, z1 = float(seg["z0"]), float(seg["z1"])
            if s1 <= s0:
                continue
            ivs.append((s0, s1))

            # Vertical alignment check (allowing exact floor_zs or floor_zs expanded by slab_overlap_m)
            err_bot = min(abs(z0 - zf0), abs(z0 - (zf0 - slot.slab_overlap_m)))
            # Top may span single floor or multi-floor double-height storefront up to top_belt_bottom_z
            top_targets = [float(z) for z in slot.floor_zs[f_idx + 1 :]] + [float(slot.top_belt_bottom_z)]
            err_top = min(
                min(abs(z1 - tz), abs(z1 - (tz + slot.slab_overlap_m)), abs(z1 - (tz - slot.slab_thickness_m)))
                for tz in top_targets
            )
            max_z_err_m = max(max_z_err_m, err_bot, err_top)
            if err_bot > z_tol_m:
                res.errors.append(
                    f"Edge {slot.edge_id} floor {f_idx}: segment bottom z0={z0:.4f} deviates from {zf0:.4f} by {err_bot*1000:.1f}mm."
                )
            if err_top > z_tol_m:
                res.errors.append(
                    f"Edge {slot.edge_id} floor {f_idx}: segment top z1={z1:.4f} deviates from target floor_zs by {err_top*1000:.1f}mm."
                )

        if include_reserved_as_filled:
            for r in slot.reserved_s_ranges:
                if r.z1 > zf0 + 0.05 and r.z0 < zf1 - 0.05:
                    ivs.append((float(r.s0), float(r.s1)))

        # Check 1D coverage of [slot.s_start, slot.s_end]
        ivs.sort()
        cur = float(slot.s_start)
        end = float(slot.s_end)
        for a, b in ivs:
            if b <= cur:
                continue
            if a > cur + gap_tol_m:
                gap = min(a, end) - cur
                if gap > gap_tol_m:
                    total_gap_m += gap
                    res.errors.append(
                        f"Edge {slot.edge_id} floor {f_idx}: horizontal seam gap [{cur:.3f}, {min(a, end):.3f}] ({gap*1000:.1f}mm)."
                    )
            cur = max(cur, b)
            if cur >= end - gap_tol_m:
                break
        if cur < end - gap_tol_m:
            gap = end - cur
            total_gap_m += gap
            res.errors.append(
                f"Edge {slot.edge_id} floor {f_idx}: trailing horizontal seam gap [{cur:.3f}, {end:.3f}] ({gap*1000:.1f}mm)."
            )

    usable_len = max(1e-6, (slot.s_end - slot.s_start) * n_floors)
    coverage_pct = max(0.0, min(100.0, (1.0 - total_gap_m / usable_len) * 100.0))
    res.ok = len(res.errors) == 0
    res.metrics = {
        "edge_id": slot.edge_id,
        "coverage_pct": round(coverage_pct, 3),
        "total_gap_mm": round(total_gap_m * 1000.0, 2),
        "max_z_err_mm": round(max_z_err_m * 1000.0, 2),
    }
    return res


def validate_vertical_shaft_alignment(
    ctx: BuildingContextIR,
    registry: VerticalShaftRegistry,
    floor_instances: Optional[Sequence[Dict[str, Any]]] = None,
    drift_tol_m: float = 0.001,
) -> ValidationResult:
    """Validate building-wide vertical shaft containment and zero inter-floor drift.

    Checks:
      1. Every VerticalShaftIR polygon lies inside every tier polygon it vertically intersects.
      2. No two shafts in the same tower group overlap each other.
      3. If `floor_instances` (list of {"shaft_id", "floor_idx", "center_xy"}) are provided by an interior/podium run,
         inter-floor center drift for every shaft_id MUST be <= drift_tol_m (0.000m target).
    """
    res = ValidationResult()
    shaft_polys = [(sh, xy_list_to_poly(sh.poly_xy)) for sh in registry.shafts]

    # 1. Check floor polygon containment across all vertically intersected tiers
    for sh, spoly in shaft_polys:
        if spoly.is_empty:
            res.errors.append(f"Shaft {sh.shaft_id} has empty polygon.")
            continue
        for t in ctx.tiers:
            if t.is_skybridge:
                continue
            if t.z1 <= sh.z_bottom + 0.1 or t.z0 >= sh.z_top - 0.1:
                continue
            tpoly = xy_list_to_poly(t.core_poly_xy or t.poly_xy)
            if tpoly.is_empty:
                continue
            # Only check tiers that belong to the shaft's footprint (handles multi-tower disconnected upper tiers)
            if not tpoly.intersects(spoly):
                continue
            overflow = spoly.difference(tpoly.buffer(0.05)).area
            if overflow > 0.02:
                res.errors.append(
                    f"Shaft {sh.shaft_id} protrudes outside tier {t.tier_idx} (z=[{t.z0:.1f},{t.z1:.1f}]) by {overflow:.3f}m2."
                )

    # 2. Check mutual non-overlap among shafts
    for i in range(len(shaft_polys)):
        s_a, p_a = shaft_polys[i]
        for j in range(i + 1, len(shaft_polys)):
            s_b, p_b = shaft_polys[j]
            if s_a.z_top <= s_b.z_bottom + 0.05 or s_a.z_bottom >= s_b.z_top - 0.05:
                continue
            if p_a.intersects(p_b) and p_a.intersection(p_b).area > 0.01:
                res.errors.append(f"Shafts {s_a.shaft_id} and {s_b.shaft_id} overlap in 3D.")

    # 3. Check inter-floor instance drift if floor instances are provided
    max_drift_m = 0.0
    if floor_instances:
        by_id: Dict[str, List[Dict[str, Any]]] = {}
        for inst in floor_instances:
            by_id.setdefault(str(inst["shaft_id"]), []).append(inst)
        for sid, items in by_id.items():
            ref = registry.get_shaft(sid)
            items.sort(key=lambda x: int(x.get("floor_idx", 0)))
            ref_c = ref.center_xy if ref is not None else tuple(items[0]["center_xy"])
            for it in items:
                cx, cy = float(it["center_xy"][0]), float(it["center_xy"][1])
                drift = math.hypot(cx - ref_c[0], cy - ref_c[1])
                max_drift_m = max(max_drift_m, drift)
                if drift > drift_tol_m:
                    res.errors.append(
                        f"Shaft {sid} floor {it.get('floor_idx')} drifted by {drift*1000:.2f}mm from frozen center."
                    )

    res.ok = len(res.errors) == 0
    res.metrics = {
        "shaft_count": len(registry.shafts),
        "max_interfloor_drift_mm": round(max_drift_m * 1000.0, 3),
    }
    return res
