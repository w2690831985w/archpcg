from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import trimesh
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union

from archpcg_contract import LLMConfig
from archpcg_facade import FacadePipeline
from archpcg_interior import InteriorPipeline
from archpcg_orchestrator import ArchPCGOrchestrator, BuildingTaskSpec, DistrictOrchestratorConfig
from archpcg_podium import PodiumPipeline
from archproto.assets.library import AssetLibrary
from archproto.assets.materials import MaterialLibrary
from archproto.compliance.reviewer import plan_building_bundle, run_dual_review_pipeline_v6
from archproto.config import ArchProtoConfig
from archproto.exchange import (
    export_building_context,
    init_building_blackboard,
    merge_overlays_and_export_dual_lod,
)
from archproto.geometry.assembler import assemble_building_shell
from archproto.geometry.height_zones import HeightZoneSpec
from archproto.llm.heuristic import HeuristicBackend

OX, OY = 352100.0, 3456200.0
GJ_PATH = Path(r"d:\archpcg\hillside_extracted\input\buildings.geojson")
WORK_DIR = Path(r"d:\archpcg\.archproto_work")
OUT_ORCH = Path(r"d:\archpcg\hillside_extracted\exported_diverse_orchestrator")
OUT_SPECIAL = Path(r"d:\archpcg\hillside_extracted\exported_diverse_special_tests")


def _to_local_ring(geom_dict: Dict[str, Any]) -> List[List[float]]:
    ring = geom_dict["coordinates"][0]
    return [[round(pt[0] - OX, 3), round(pt[1] - OY, 3)] for pt in ring[:-1]]


def run_orchestrator_on_single_buildings() -> Dict[str, Any]:
    fc = json.loads(GJ_PATH.read_text(encoding="utf-8"))
    by_bid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for feat in fc["features"]:
        by_bid[feat["properties"]["building_id"]].append(feat)

    single_tasks: List[BuildingTaskSpec] = []
    skipped_zoned: List[str] = []

    for idx, (bid, feats) in enumerate(by_bid.items()):
        if len(feats) > 1 or feats[0]["properties"].get("zone_id"):
            skipped_zoned.append(bid)
            continue
        p = feats[0]["properties"]
        fp = _to_local_ring(feats[0]["geometry"])
        single_tasks.append(
            BuildingTaskSpec(
                id=bid,
                footprint=fp,
                height=float(p["height"]),
                building_type=p.get("building_type", "public"),
                style_preset=p.get("style_preset", "sunny_modern_cbd"),
                podium_floors=int(p.get("podium_floors", 0)),
                preferred_entrance_side=p.get("entrance_side", "S"),
                seed=2000 + idx * 13,
                enable_podium=bool(p.get("enable_podium", int(p.get("podium_floors", 0)) > 0)) and int(p.get("podium_floors", 0)) > 0,
                podium_mode=p.get("podium_mode", "retail_strip"),
                enable_interior=True,
                interior_typology=p.get("interior_typology", "auto"),
                glass_alpha_override=0.18,
                enable_facade=True,
                facade_preset=p.get("facade_preset", "commercial_mall"),
                facade_density=p.get("facade_density", "low"),
                custom_sign_texts=p.get("custom_sign_texts"),
                custom_crown_text=p.get("custom_crown_text"),
            )
        )

    orch = ArchPCGOrchestrator(work_dir=WORK_DIR, llm_config=LLMConfig(mode="cpu_only"))
    per_bldg_results: List[Dict[str, Any]] = []
    passed_count = 0
    for task in single_tasks:
        try:
            rep = orch.run_building(task, out_dir=OUT_ORCH / task.id, lighting_mode="both")
            b = rep.buildings[0]
            pm = b.metrics_by_stage.get("archpcg-podium", {})
            im = b.metrics_by_stage.get("archpcg-interior", {})
            fm = b.metrics_by_stage.get("archpcg-facade", {})
            if b.passed:
                passed_count += 1
            print(
                f"  [{b.building_id:24s}] OK={b.passed} | "
                f"pod_cov={pm.get('min_edge_coverage_pct')} z={pm.get('max_z_err_mm')} | "
                f"int_fl={im.get('floors_solved')} rooms={im.get('total_rooms')} drift={im.get('max_shaft_drift_m')} | "
                f"fac_att={fm.get('attachments_placed')} bad={fm.get('bad_mount_points')} | err={b.errors}"
            )
            per_bldg_results.append({
                "building_id": b.building_id,
                "passed": b.passed,
                "podium_floors": task.podium_floors,
                "enable_podium": task.enable_podium,
                "interior_typology": task.interior_typology,
                "facade_preset": task.facade_preset,
                "metrics_by_stage": b.metrics_by_stage,
                "errors": b.errors,
            })
        except Exception as exc:
            print(f"  [{task.id:24s}] CRASH: {type(exc).__name__}: {exc}")
            per_bldg_results.append({
                "building_id": task.id,
                "passed": False,
                "podium_floors": task.podium_floors,
                "enable_podium": task.enable_podium,
                "interior_typology": task.interior_typology,
                "facade_preset": task.facade_preset,
                "crash": f"{type(exc).__name__}: {exc}",
            })
    print(f"\n=== ORCHESTRATOR 18 SINGLE-FOOTPRINT BUILDINGS: {passed_count}/{len(single_tasks)} passed ===")
    print(f"Skipped zoned/skybridge (not supported directly by BuildingTaskSpec): {skipped_zoned}")
    OUT_ORCH.mkdir(parents=True, exist_ok=True)
    (OUT_ORCH / "orchestrator_18_summary.json").write_text(
        json.dumps({"passed_count": passed_count, "total": len(single_tasks), "skipped_zoned": skipped_zoned, "buildings": per_bldg_results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {"passed": passed_count == len(single_tasks), "passed_count": passed_count, "total": len(single_tasks), "skipped_zoned": skipped_zoned, "buildings": per_bldg_results}


def run_special_zoned_and_corridor_tests() -> Dict[str, Any]:
    """Directly test zoned-height / skybridge and corridor/porch buildings with the 4 extension modules."""
    fc = json.loads(GJ_PATH.read_text(encoding="utf-8"))
    by_bid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for feat in fc["features"]:
        by_bid[feat["properties"]["building_id"]].append(feat)

    cfg = ArchProtoConfig(work_dir=WORK_DIR)
    al = AssetLibrary(cfg.assets_dir, cfg.staging_dir)
    al.init_or_sync(force_rebuild=False)
    ml = MaterialLibrary(cfg.materials_dir, dedup_textures=True)
    ml.init_library()
    base_backend = HeuristicBackend()

    llm_cfg = LLMConfig(mode="cpu_only")
    pod_pipe = PodiumPipeline(llm_config=llm_cfg)
    int_pipe = InteriorPipeline(llm_config=llm_cfg)
    fac_pipe = FacadePipeline(llm_config=llm_cfg)

    OUT_SPECIAL.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {"zoned_and_skybridge": [], "corridor_porch": []}
    special_scene = trimesh.Scene()
    special_overlays: List[trimesh.Scene] = []
    xs: List[float] = []
    ys: List[float] = []

    # 1. Zoned / Skybridge buildings
    for bid, feats in by_bid.items():
        if not (len(feats) > 1 or feats[0]["properties"].get("zone_id")):
            continue
        p0 = feats[0]["properties"]
        hz_specs: List[HeightZoneSpec] = []
        polys_solid: List[Polygon] = []
        for f in feats:
            fp_loc = _to_local_ring(f["geometry"])
            pr = f["properties"]
            z_kind = pr.get("zone_kind", "solid")
            hz_specs.append(
                HeightZoneSpec(
                    zone_id=pr["zone_id"],
                    polygon=fp_loc,
                    height_m=float(pr["height"]),
                    base_z_m=float(pr.get("base_z", 0.0)),
                    zone_kind=z_kind,
                    roof_type=pr.get("roof_type"),
                )
            )
            if z_kind != "skybridge":
                polys_solid.append(Polygon(fp_loc))
            for x, y in fp_loc:
                xs.append(x); ys.append(y)

        u = unary_union(polys_solid)
        if u.geom_type == "MultiPolygon":
            # Keep union convex hull or largest for shell primary footprint, height_zones carry actual parts
            main_poly = max(u.geoms, key=lambda g: g.area)
        else:
            main_poly = u
        main_fp = [[round(x, 3), round(y, 3)] for x, y in list(main_poly.exterior.coords)[:-1]]
        max_h = max(z.height_m for z in hz_specs)
        pod_fl = int(p0.get("podium_floors", 1))
        delegated = {"facade_decor": "archpcg-facade", "upper_interior": "archpcg-interior"}
        if pod_fl > 0:
            delegated["podium_facade"] = "archpcg-podium"
            delegated["podium_interior"] = "archpcg-podium"

        entry: Dict[str, Any] = {
            "building_id": bid,
            "zones": len(hz_specs),
            "has_skybridge": any(z.zone_kind == "skybridge" for z in hz_specs),
            "stages": {},
            "errors": [],
        }
        try:
            case = {
                "id": bid,
                "footprint": main_fp,
                "height": max_h,
                "building_type": p0.get("building_type", "public"),
                "climate_zone": "hot_summer_cold_winter",
                "style_preset": p0.get("style_preset", "sunny_modern_cbd"),
            }
            g_raw, l_raw, _ = plan_building_bundle(case, base_backend, al, ml, fixed_attrs={"podium_floors": pod_fl})
            g_fin, l_fin, cctx, _ = run_dual_review_pipeline_v6(
                g_raw, l_raw, main_fp, max_h,
                building_type=case["building_type"],
                climate_zone=case["climate_zone"],
                fixed_attrs={"podium_floors": pod_fl},
                mat_catalog_map=ml.catalog_map,
            )
            meta = assemble_building_shell(
                special_scene, bid, main_fp, max_h, g_fin, al, ml,
                seed=3001, layout=l_fin, compliance_ctx=cctx,
                height_zones=[z.model_dump() for z in hz_specs],
                delegated_slots=delegated,
            )
            ctx = export_building_context(meta, bid, main_fp, g_fin, l_fin, style_preset=case["style_preset"], seed=3001)
            _, bb = init_building_blackboard(ctx)
            entry["is_zoned_height_ir"] = ctx.profile.is_zoned_height
            entry["skybridge_in_ir"] = any(tm.is_skybridge for tm in ctx.tiers)

            # Test podium
            if pod_fl > 0:
                try:
                    sc_p, pb, bb, _, _ = pod_pipe.run(ctx=ctx, blackboard=bb, mode=p0.get("podium_mode", "retail_strip"), lighting_mode="both")
                    special_overlays.append(sc_p)
                    entry["stages"]["podium"] = {"passed": pb.audit.passed, "metrics": dict(pb.audit.metrics), "errors": pb.audit.errors}
                except Exception as exc:
                    entry["stages"]["podium"] = {"passed": False, "exception": repr(exc)}
                    entry["errors"].append(f"podium:{exc}")

            # Test interior
            try:
                sc_i, ib, bb, _ = int_pipe.run(ctx=ctx, blackboard=bb, typology=p0.get("interior_typology", "auto"), skip_podium_floors=(pod_fl > 0), lighting_mode="both")
                special_overlays.append(sc_i)
                entry["stages"]["interior"] = {"passed": ib.audit.passed, "metrics": dict(ib.audit.metrics), "errors": ib.audit.errors}
            except Exception as exc:
                entry["stages"]["interior"] = {"passed": False, "exception": repr(exc)}
                entry["errors"].append(f"interior:{exc}")

            # Test facade
            try:
                sc_f, fb, bb, _ = fac_pipe.run(ctx=ctx, blackboard=bb, preset=p0.get("facade_preset", "commercial_mall"), density=p0.get("facade_density", "low"), lighting_mode="both")
                special_overlays.append(sc_f)
                entry["stages"]["facade"] = {"passed": fb.audit.passed, "metrics": dict(fb.audit.metrics), "errors": fb.audit.errors}
            except Exception as exc:
                entry["stages"]["facade"] = {"passed": False, "exception": repr(exc)}
                entry["errors"].append(f"facade:{exc}")
        except Exception as exc:
            entry["errors"].append(f"shell:{exc}")

        results["zoned_and_skybridge"].append(entry)
        print(f"  [ZONED {bid:24s}] ir_zoned={entry.get('is_zoned_height_ir')} sb={entry.get('skybridge_in_ir')} errs={entry['errors']} stages={{k: v.get('passed') for k, v in entry['stages'].items()}}".replace("{k: v.get('passed') for k, v in entry['stages'].items()}", str({k: v.get("passed") for k, v in entry["stages"].items()})))

    # 2. Corridor / Porch buildings (directly injecting corridor_depth_m / corridor_sides onto tier 0)
    for bid, feats in by_bid.items():
        if len(feats) != 1:
            continue
        p = feats[0]["properties"]
        da = p.get("design_attrs") or {}
        if float(da.get("corridor_depth_m", 0.0)) <= 0.0:
            continue
        fp = _to_local_ring(feats[0]["geometry"])
        for x, y in fp:
            xs.append(x); ys.append(y)
        h = float(p["height"])
        pod_fl = int(p.get("podium_floors", 0))
        entry_c: Dict[str, Any] = {
            "building_id": bid,
            "corridor_depth_m": da["corridor_depth_m"],
            "corridor_sides": da["corridor_sides"],
            "stages": {},
            "errors": [],
        }
        try:
            case = {
                "id": bid, "footprint": fp, "height": h,
                "building_type": p.get("building_type", "public"),
                "climate_zone": "hot_summer_cold_winter",
                "style_preset": p.get("style_preset", "warm_sunlit_brick"),
            }
            g_raw, l_raw, _ = plan_building_bundle(case, base_backend, al, ml, fixed_attrs={"podium_floors": pod_fl, "roof_type": p.get("roof_type")})
            g_fin, l_fin, cctx, _ = run_dual_review_pipeline_v6(
                g_raw, l_raw, fp, h,
                building_type=case["building_type"],
                climate_zone=case["climate_zone"],
                fixed_attrs={"podium_floors": pod_fl, "roof_type": p.get("roof_type")},
                mat_catalog_map=ml.catalog_map,
            )
            # Inject corridor parameters onto base tier
            if g_fin.tiers:
                t0 = g_fin.tiers[0]
                t0.corridor_depth_m = float(da["corridor_depth_m"])
                t0.corridor_sides = list(da["corridor_sides"])
                t0.corridor_column_spacing_m = float(da.get("corridor_column_spacing_m", 3.6))
                t0.corridor_railing = bool(da.get("corridor_railing", True))
                t0.corridor_open_ends = bool(da.get("corridor_open_ends", True))

            delegated = {"facade_decor": "archpcg-facade", "upper_interior": "archpcg-interior"}
            meta = assemble_building_shell(
                special_scene, bid, fp, h, g_fin, al, ml,
                seed=4001, layout=l_fin, compliance_ctx=cctx,
                delegated_slots=delegated,
            )
            ctx = export_building_context(meta, bid, fp, g_fin, l_fin, style_preset=case["style_preset"], seed=4001)
            _, bb = init_building_blackboard(ctx)
            corr_edges = [eid for t in ctx.tiers for eid in t.corridor_edge_ids]
            entry_c["corridor_edges_in_ir"] = len(corr_edges)

            # Test interior
            try:
                sc_i, ib, bb, _ = int_pipe.run(ctx=ctx, blackboard=bb, typology=p.get("interior_typology", "auto"), skip_podium_floors=False, lighting_mode="both")
                special_overlays.append(sc_i)
                entry_c["stages"]["interior"] = {"passed": ib.audit.passed, "metrics": dict(ib.audit.metrics), "errors": ib.audit.errors}
            except Exception as exc:
                entry_c["stages"]["interior"] = {"passed": False, "exception": repr(exc)}
                entry_c["errors"].append(f"interior:{exc}")

            # Test facade
            try:
                sc_f, fb, bb, _ = fac_pipe.run(ctx=ctx, blackboard=bb, preset=p.get("facade_preset", "historic_street"), density=p.get("facade_density", "low"), lighting_mode="both")
                special_overlays.append(sc_f)
                entry_c["stages"]["facade"] = {"passed": fb.audit.passed, "metrics": dict(fb.audit.metrics), "errors": fb.audit.errors}
            except Exception as exc:
                entry_c["stages"]["facade"] = {"passed": False, "exception": repr(exc)}
                entry_c["errors"].append(f"facade:{exc}")
        except Exception as exc:
            entry_c["errors"].append(f"shell:{exc}")

        results["corridor_porch"].append(entry_c)
        print(f"  [CORR  {bid:24s}] corr_edges={entry_c.get('corridor_edges_in_ir')} errs={entry_c['errors']} stages={ {k: v.get('passed') for k, v in entry_c['stages'].items()} }")

    if xs:
        bounds = [min(xs), min(ys), max(xs), max(ys)]
        merged = merge_overlays_and_export_dual_lod(
            special_scene, special_overlays,
            out_dir=OUT_SPECIAL,
            tile_id="hillside_special_zoned_corridor",
            local_bounds_xy=bounds,
            mat_lib=ml,
            lighting_mode="both",
            add_ground=True,
            use_gltfpack=False,
        )
        results["merged_outputs"] = merged

    (OUT_SPECIAL / "special_test_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


if __name__ == "__main__":
    r1 = run_orchestrator_on_single_buildings()
    r2 = run_special_zoned_and_corridor_tests()
    summary = {
        "orchestrator_single_passed": r1["passed"],
        "skipped_zoned_by_orchestrator": r1["skipped_zoned"],
        "zoned_count": len(r2["zoned_and_skybridge"]),
        "corridor_count": len(r2["corridor_porch"]),
    }
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
