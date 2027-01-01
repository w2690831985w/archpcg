from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from shapely.geometry import Polygon
from shapely.ops import unary_union

from archpcg_contract import LLMConfig
from archpcg_orchestrator import ArchPCGOrchestrator, BuildingTaskSpec, DistrictOrchestratorConfig
from archproto.geometry.height_zones import HeightZoneSpec

OX, OY = 352100.0, 3456200.0
GJ_PATH = Path(r"d:\archpcg\hillside_extracted\input\buildings.geojson")
WORK_DIR = Path(r"d:\archpcg\.archproto_work")
OUT_DIR = Path(r"d:\archpcg\hillside_extracted\exported_full_23_ecosystem")


def _to_local_ring(geom_dict: Dict[str, Any]) -> List[List[float]]:
    ring = geom_dict["coordinates"][0]
    return [[round(pt[0] - OX, 3), round(pt[1] - OY, 3)] for pt in ring[:-1]]


def build_tasks() -> List[BuildingTaskSpec]:
    fc = json.loads(GJ_PATH.read_text(encoding="utf-8"))
    by_bid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for feat in fc["features"]:
        by_bid[feat["properties"]["building_id"]].append(feat)

    tasks: List[BuildingTaskSpec] = []
    for idx, (bid, feats) in enumerate(by_bid.items()):
        p0 = feats[0]["properties"]
        da = p0.get("design_attrs") or {}
        pod_fl = int(p0.get("podium_floors", 0))
        is_zoned = len(feats) > 1 or bool(p0.get("zone_id"))

        height_zones_dump = None
        if is_zoned:
            hz_specs: List[HeightZoneSpec] = []
            polys_solid: List[Polygon] = []
            for f in feats:
                pr = f["properties"]
                fp_loc = _to_local_ring(f["geometry"])
                zk = pr.get("zone_kind", "solid")
                hz_specs.append(
                    HeightZoneSpec(
                        zone_id=pr["zone_id"],
                        polygon=fp_loc,
                        height_m=float(pr["height"]),
                        base_z_m=float(pr.get("base_z", 0.0)),
                        zone_kind=zk,
                        roof_type=pr.get("roof_type"),
                    )
                )
                if zk != "skybridge":
                    polys_solid.append(Polygon(fp_loc))
            u = unary_union(polys_solid)
            main_poly = max(u.geoms, key=lambda g: g.area) if u.geom_type == "MultiPolygon" else u
            main_fp = [[round(x, 3), round(y, 3)] for x, y in list(main_poly.exterior.coords)[:-1]]
            height_m = max(z.height_m for z in hz_specs)
            height_zones_dump = [z.model_dump() for z in hz_specs]
        else:
            main_fp = _to_local_ring(feats[0]["geometry"])
            height_m = float(p0["height"])

        tasks.append(
            BuildingTaskSpec(
                id=bid,
                footprint=main_fp,
                height=height_m,
                building_type=p0.get("building_type", "public"),
                style_preset=p0.get("style_preset", "sunny_modern_cbd"),
                podium_floors=pod_fl,
                preferred_entrance_side=p0.get("entrance_side", "S"),
                seed=5000 + idx * 17,
                height_zones=height_zones_dump,
                corridor_depth_m=float(da.get("corridor_depth_m", 0.0) or 0.0),
                corridor_sides=list(da["corridor_sides"]) if da.get("corridor_sides") else None,
                corridor_column_spacing_m=float(da.get("corridor_column_spacing_m", 3.6) or 3.6),
                corridor_railing=bool(da.get("corridor_railing", True)),
                corridor_open_ends=bool(da.get("corridor_open_ends", True)),
                enable_podium=bool(p0.get("enable_podium", pod_fl > 0)) and pod_fl > 0,
                podium_mode=p0.get("podium_mode", "retail_strip"),
                enable_interior=True,
                interior_typology=p0.get("interior_typology", "auto"),
                glass_alpha_override=0.18,
                enable_facade=True,
                facade_preset=p0.get("facade_preset", "commercial_mall"),
                facade_density=p0.get("facade_density", "low"),
                custom_sign_texts=p0.get("custom_sign_texts"),
                custom_crown_text=p0.get("custom_crown_text"),
            )
        )
    return tasks


def main() -> None:
    tasks = build_tasks()
    orch = ArchPCGOrchestrator(work_dir=WORK_DIR, llm_config=LLMConfig(mode="cpu_only"))
    cfg = DistrictOrchestratorConfig(
        tile_id="hillside_full_23_diverse",
        lighting_mode="both",
        add_ground=True,
        buildings=tasks,
    )
    rep = orch.run_district(cfg, out_dir=OUT_DIR)
    print(f"\n=== FULL 23-BUILDING DIVERSE HILLSIDE ORCHESTRATOR: passed={rep.passed} ===")
    for b in rep.buildings:
        pm = b.metrics_by_stage.get("archpcg-podium", {})
        im = b.metrics_by_stage.get("archpcg-interior", {})
        fm = b.metrics_by_stage.get("archpcg-facade", {})
        ctx_p = OUT_DIR / "context" / f"{b.building_id}.json"
        sb = False
        ce = 0
        if ctx_p.exists():
            c = json.loads(ctx_p.read_text(encoding="utf-8"))
            sb = any(t.get("is_skybridge") for t in c.get("tiers", []))
            ce = sum(len(t.get("corridor_edge_ids", [])) for t in c.get("tiers", []))
        print(
            f"  [{b.building_id:24s}] OK={b.passed} | sb={int(sb)} corr={ce} | "
            f"pod={pm.get('min_edge_coverage_pct')} z={pm.get('max_z_err_mm')} | "
            f"int_fl={im.get('floors_solved')} rooms={im.get('total_rooms')} drift={im.get('max_shaft_drift_m')} | "
            f"fac={fm.get('attachments_placed')} bad={fm.get('bad_mount_points')} | err={b.errors}"
        )
    print("Merged outputs:", json.dumps(rep.merged_outputs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
