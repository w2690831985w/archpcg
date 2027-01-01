from __future__ import annotations

from typing import Any, Dict, List


def review_interior_layout(
    stats: Dict[str, Any],
    total_height: float,
    total_floors: int,
    building_type: str = "public",
) -> Dict[str, Any]:
    """Scoped compliance review for interior cores: ONLY checks stairwell & elevator counts.

    Other interior layout details (partition-to-window alignment, corridor/door widths,
    empty rooms, enclosure/window area, etc.) are intentionally NOT penalized per user policy.
    """
    score = 100.0
    issues: List[str] = []
    checks: Dict[str, bool] = {}

    # 1. Stairwell count sized by floor area
    req_stairs = int(stats.get("req_stairs", 1))
    stairs_cnt = int(stats.get("stairs_count", 1 if stats.get("stair_flights_built", 0) > 0 else 0))
    stairs_cnt_ok = stairs_cnt >= req_stairs
    checks["stair_count_code_ok"] = stairs_cnt_ok
    if not stairs_cnt_ok:
        score -= 15.0
        issues.append(f"疏散楼梯间数量不足（当前 {stairs_cnt} 部，按面积 {stats.get('floor_area_m2', 0)}㎡ 要求 ≥ {req_stairs} 部）")

    # 2. Elevator count sized by floor area & height
    req_elevs = int(stats.get("req_elevators", 1 if (total_floors >= 7 or total_height > 21.0) else 0))
    elev_cnt = int(stats.get("elevators_count", 1 if stats.get("elevator_stops", 0) > 0 else 0))
    elev_ok = elev_cnt >= req_elevs
    checks["elevator_code_ok"] = elev_ok
    if not elev_ok:
        score -= 15.0
        issues.append(f"电梯数量不足（当前 {elev_cnt} 部，按面积与高度要求 ≥ {req_elevs} 部）")

    conflicts = int(stats.get("wall_window_conflicts", 0))
    snapped_walls = int(stats.get("walls_snapped_to_piers", 0))
    ent_blocked = bool(stats.get("main_entrance_blocked", False))

    final_score = max(0.0, round(score, 1))
    return {
        "interior_score": final_score,
        "passed": len(issues) == 0,
        "checks": checks,
        "issues": issues,
        "floor_area_m2": stats.get("floor_area_m2", 0.0),
        "stairs_count": stairs_cnt,
        "req_stairs": req_stairs,
        "elevators_count": elev_cnt,
        "req_elevators": req_elevs,
        "main_entrance_blocked": ent_blocked,
        "wall_window_conflicts": conflicts,
        "walls_snapped_to_piers": snapped_walls,
        "perimeter_walls_built": int(stats.get("perimeter_walls_built", 0)),
        "perimeter_window_cutouts": int(stats.get("perimeter_window_cutouts", 0)),
        "space_utilization_ratio": float(stats.get("space_utilization_ratio", 0.0)),
        "net_usable_ratio": float(stats.get("net_usable_ratio", 0.0)),
        "core_integrated": bool(stats.get("core_integrated", False)),
        "core_position": stats.get("core_position", "west_end"),
        "elevator_position": stats.get("elevator_position", "beside_stair"),
        "corridor_style": stats.get("corridor_style", "double_loaded"),
    }
