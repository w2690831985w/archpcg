from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import trimesh
import yaml
from shapely.geometry import Polygon

from archpcg_contract import (
    EnhancedModuleSDK,
    ShellPatchIR,
    SlabVoidPatchIR,
    export_overlay_glb,
    load_blackboard,
    load_building_context,
    load_overlay_glb_as_zup,
    make_emissive_sign_material,
    make_led_strip_material,
    save_blackboard,
    save_building_context,
    validate_facade_anchor_and_overlap,
    validate_podium_seam_closure,
    validate_vertical_shaft_alignment,
)
from archproto.assets.library import AssetLibrary
from archproto.assets.materials import MaterialLibrary
from archproto.compliance.reviewer import plan_building_bundle, run_dual_review_pipeline_v6
from archproto.config import ArchProtoConfig
from archproto.district.pipeline import ArchDistrictPipeline
from archproto.exchange import (
    export_building_context,
    init_building_blackboard,
    merge_overlays_and_export_dual_lod,
)
from archproto.geometry.assembler import apply_functional_layout, assemble_building_shell
from archproto.geometry.height_zones import HeightZoningPlan, resolve_height_zones
from archproto.llm.heuristic import HeuristicBackend


def _setup_libs(tmp_path: Path):
    cfg = ArchProtoConfig(work_dir=tmp_path / ".work")
    cfg.ensure_dirs()
    al = AssetLibrary(cfg.assets_dir, cfg.staging_dir)
    al.init_or_sync(force_rebuild=False)
    ml = MaterialLibrary(cfg.materials_dir, dedup_textures=True)
    ml.init_library()
    return cfg, al, ml


def test_context_export_vertical_shafts_and_mock_facade_mountback(tmp_path: Path):
    _, al, ml = _setup_libs(tmp_path)
    backend = HeuristicBackend()
    fp = [[0.0, 0.0], [26.0, 0.0], [26.0, 15.0], [0.0, 15.0]]
    # Neighbor building directly south across a 10m street (y from -22 to -10)
    neighbors = {
        "B_SOUTH_NEIGHBOR": [[0.0, -22.0], [26.0, -22.0], [26.0, -10.0], [0.0, -10.0]],
    }

    case = {
        "id": "B_M1_01",
        "footprint": fp,
        "height": 28.0,
        "building_type": "public",
        "climate_zone": "hot_summer_cold_winter",
        "style_preset": "sunny_modern_cbd",
    }
    g_raw, l_raw, _ = plan_building_bundle(case, backend, al, ml)
    g_fin, l_fin, cctx, pctx = run_dual_review_pipeline_v6(
        g_raw, l_raw, fp, 28.0, building_type="public", climate_zone="hot_summer_cold_winter",
        mat_catalog_map=ml.catalog_map,
    )

    base_scene = trimesh.Scene()
    delegated = {"facade_decor": "archpcg-facade"}
    meta = assemble_building_shell(
        base_scene, "B_M1_01", fp, 28.0, g_fin, al, ml, seed=42,
        layout=l_fin, compliance_ctx=cctx, preferred_entrance_side="S",
        delegated_slots=delegated,
    )
    apply_functional_layout(
        base_scene, "B_M1_01", fp, 28.0, g_fin, l_fin, ml, shell_meta=meta, plausibility_ctx=pctx,
    )

    ctx = export_building_context(
        meta, building_id="B_M1_01", footprint_xy=fp, grammar=g_fin, layout=l_fin,
        neighbor_footprints=neighbors, style_preset="stone_classic",
    )
    shafts, bb = init_building_blackboard(ctx, include_elevator=True, include_wet_stack=True)

    # 1. Verify neighbor street clearance detected (~10m south street)
    south_edges = [e for e in ctx.facade_edges if e.compass == "S"]
    assert south_edges
    assert any(
        e.neighbor_clearance_m is not None and 9.5 <= e.neighbor_clearance_m <= 12.5
        for e in south_edges
    )

    # 2. Verify vertical shaft registry has zero inter-floor drift and full containment
    assert len(shafts.shafts) >= 2
    floor_insts = [
        {"shaft_id": sh.shaft_id, "floor_idx": f, "center_xy": sh.center_xy}
        for sh in shafts.shafts
        for f in sh.served_floors
    ]
    v_shaft = validate_vertical_shaft_alignment(ctx, shafts, floor_instances=floor_insts)
    assert v_shaft.ok, v_shaft.errors
    assert v_shaft.metrics["max_interfloor_drift_mm"] == 0.0

    # 3. Mock Facade Extension: place a billboard anchored strictly on a real spandrel_beam / solid_pier
    target_edge = next((e for e in ctx.facade_edges if not e.is_podium and e.compass == "S"), ctx.facade_edges[0])
    anchors, openings = bb.effective_facade_zones(ctx, target_edge.edge_id)
    spandrels = [az for az in anchors if az.zone_type == "spandrel_beam" and (az.s1 - az.s0) >= 4.0]
    assert spandrels, "Expected real spandrel beams exported from ArchProto shell"
    sp = spandrels[0]
    ms_l = sp.s0 + 1.0
    ms_r = min(sp.s1 - 1.0, ms_l + 3.6)
    mz = 0.5 * (sp.z0 + sp.z1)
    # Verify mount points pass hard anchor validator
    v_anc = validate_facade_anchor_and_overlap(
        anchors, openings,
        mount_points=[(ms_l, mz), (ms_r, mz)],
        body_rect_sz=(ms_l - 0.2, ms_r + 0.2, mz - 0.2, mz + 0.2),
        window_overlap_policy="span_only_non_anchor",
    )
    assert v_anc.ok, v_anc.errors

    # Build Day/Night emissive billboard + LED strip using EnhancedModuleSDK
    sdk = EnhancedModuleSDK(lighting_mode="day")
    bw = ms_r - ms_l + 0.4
    sdk.add_box("metal_dark", [bw, 0.14, 1.1], [0.0, -0.45, 0.0])
    sdk.add_box("sign_emissive", [bw - 0.16, 0.06, 0.94], [0.0, -0.53, 0.0], material=make_emissive_sign_material(mode="day"))
    sdk.add_box("led_strip", [bw, 0.06, 0.06], [0.0, -0.56, 0.60], material=make_led_strip_material(mode="day"))

    sc_mid = 0.5 * (ms_l + ms_r)
    pt = np.array(target_edge.wall_p0) + np.array(target_edge.edir) * sc_mid
    overlay_zup = trimesh.Scene()
    sdk.append_to_scene(overlay_zup, prefix="mock_facade", pos_xyz=[float(pt[0]), float(pt[1]), float(mz)], yaw_rad=target_edge.yaw_rad)
    orig_ov_bounds = np.asarray(overlay_zup.bounds)

    # Export layered overlay GLBs (day & night) and verify < 1mm roundtrip drift
    ov_paths = export_overlay_glb(overlay_zup, tmp_path / "overlays", stem="B_M1_01_facade", lighting_mode="both")
    reloaded = load_overlay_glb_as_zup(ov_paths["night"])
    assert float(np.max(np.abs(np.asarray(reloaded.bounds) - orig_ov_bounds))) < 0.001

    # Merge base shell + overlay and export Dual-LOD in Day & Night modes
    merged_res = merge_overlays_and_export_dual_lod(
        base_scene,
        [overlay_zup],
        out_dir=tmp_path / "merged_out",
        tile_id="tile_m1",
        local_bounds_xy=[0.0, 0.0, 26.0, 15.0],
        mat_lib=ml,
        lighting_mode="both",
        add_ground=True,
        use_gltfpack=False,
    )
    assert Path(merged_res["modes"]["day"]["glb_hq"]).exists()
    assert Path(merged_res["modes"]["night"]["glb_hq"]).exists()
    assert Path(merged_res["modes"]["night"]["glb_lite"]).exists()

    # Confirm night GLB preserves emissive material through Dual-LOD batching
    night_loaded = trimesh.load(merged_res["modes"]["night"]["glb_hq"], force="scene")
    em_max = max(
        float(np.max(getattr(g.visual.material, "emissiveFactor", [0.0])))
        if getattr(g.visual.material, "emissiveFactor", None) is not None
        else 0.0
        for g in night_loaded.geometry.values()
    )
    assert em_max > 0.5

    # Roundtrip save/load Context & Blackboard JSON
    ctx_p = save_building_context(ctx, tmp_path / "B_M1_01_ctx.json")
    bb_p = save_blackboard(bb, tmp_path / "B_M1_01_bb.json")
    assert load_building_context(ctx_p).building_id == "B_M1_01"
    assert load_blackboard(bb_p).building_id == "B_M1_01"


def test_podium_delegation_seam_closure_and_shell_patch_atrium(tmp_path: Path):
    _, al, ml = _setup_libs(tmp_path)
    backend = HeuristicBackend()
    fp = [[0.0, 0.0], [28.0, 0.0], [28.0, 18.0], [0.0, 18.0]]

    case = {
        "id": "B_POD_01",
        "footprint": fp,
        "height": 24.0,
        "building_type": "public",
        "climate_zone": "hot_summer_cold_winter",
        "style_preset": "sunny_modern_cbd",
    }
    g_raw, l_raw, _ = plan_building_bundle(case, backend, al, ml, fixed_attrs={"podium_floors": 2})
    g_fin, l_fin, cctx, pctx = run_dual_review_pipeline_v6(
        g_raw, l_raw, fp, 24.0, building_type="public", climate_zone="hot_summer_cold_winter",
        fixed_attrs={"podium_floors": 2}, mat_catalog_map=ml.catalog_map,
    )

    # Phase 0: delegated podium facade + interior
    delegated = {"podium_facade": "archpcg-podium", "podium_interior": "archpcg-podium"}
    sc0 = trimesh.Scene()
    meta0 = assemble_building_shell(
        sc0, "B_POD_01", fp, 24.0, g_fin, al, ml, seed=7,
        layout=l_fin, compliance_ctx=cctx, preferred_entrance_side="S",
        delegated_slots=delegated,
    )
    ctx = export_building_context(meta0, "B_POD_01", fp, g_fin, l_fin)
    shafts, bb = init_building_blackboard(ctx)

    assert ctx.podium_aperture is not None
    assert ctx.podium_aperture.is_delegated_facade is True
    assert len(ctx.podium_aperture.edge_slots) == 4

    # Mock Podium Extension: freely re-partition every edge slot into custom shop count while locking floor_zs
    for slot in ctx.podium_aperture.edge_slots:
        n_f = len(slot.floor_zs) - 1
        placed_segs = []
        for f_idx in range(n_f):
            zf0, zf1 = slot.floor_zs[f_idx], slot.floor_zs[f_idx + 1]
            # Subtract reserved intervals (only on floors they cover)
            cuts = sorted(
                (r.s0, r.s1) for r in slot.reserved_s_ranges
                if r.z1 > zf0 + 0.05 and r.z0 < zf1 - 0.05
            )
            free_ivs = []
            cur = slot.s_start
            for a, b in cuts:
                if a > cur + 0.05:
                    free_ivs.append((cur, a))
                cur = max(cur, b)
            if slot.s_end > cur + 0.05:
                free_ivs.append((cur, slot.s_end))
            # Re-divide each free interval into 2 custom shops with corner & slab overlap sealing
            for ia, ib in free_ivs:
                mid = 0.5 * (ia + ib)
                a_ext = ia - slot.corner_overlap_m if abs(ia - slot.s_start) < 1e-3 else ia
                b_ext = ib + slot.corner_overlap_m if abs(ib - slot.s_end) < 1e-3 else ib
                placed_segs.append({"floor_idx": f_idx, "s0": a_ext, "s1": mid, "z0": zf0, "z1": zf1 + slot.slab_overlap_m})
                placed_segs.append({"floor_idx": f_idx, "s0": mid, "s1": b_ext, "z0": zf0, "z1": zf1 + slot.slab_overlap_m})
        vres = validate_podium_seam_closure(slot, placed_segs)
        assert vres.ok, f"{slot.edge_id}: {vres.errors}"
        assert vres.metrics["coverage_pct"] == 100.0
        assert vres.metrics["max_z_err_mm"] < 1.0

    # Test ShellPatchIR: punch a central mall atrium slab void on floor 1 + anchor rooftop penthouse to vertical shaft
    atrium_poly = [[10.0, 5.0], [18.0, 5.0], [18.0, 13.0], [10.0, 13.0]]
    patch = ShellPatchIR(
        slab_voids=[SlabVoidPatchIR(void_id="mall_atrium", owner_lib="archpcg-podium", floor_indices=[1], poly_xy=atrium_poly)],
        penthouse_anchor_xy=bb.shell_patch.penthouse_anchor_xy,
    )
    sc_patched = trimesh.Scene()
    meta_p = assemble_building_shell(
        sc_patched, "B_POD_01", fp, 24.0, g_fin, al, ml, seed=7,
        layout=l_fin, compliance_ctx=cctx, preferred_entrance_side="S",
        delegated_slots=delegated, shell_patch=patch,
    )
    apply_functional_layout(
        sc_patched, "B_POD_01", fp, 24.0, g_fin, l_fin, ml, shell_meta=meta_p, plausibility_ctx=pctx,
    )
    assert len(sc_patched.geometry) > 0


def test_zoned_twin_towers_vertical_shaft_groups(tmp_path: Path):
    _, al, ml = _setup_libs(tmp_path)
    backend = HeuristicBackend()
    fp = [[0.0, 0.0], [34.0, 0.0], [34.0, 14.0], [0.0, 14.0]]
    hz_plan = HeightZoningPlan(
        mode="twin_towers_skybridge",
        left_height_m=28.0,
        right_height_m=24.0,
        bridge_base_z_m=14.0,
        bridge_height_m=20.0,
        tower_width_ratio=0.36,
    )
    zones, fp = resolve_height_zones(hz_plan, fp)
    case = {
        "id": "B_TWIN_01",
        "footprint": fp,
        "height": 28.0,
        "building_type": "public",
        "climate_zone": "hot_summer_cold_winter",
        "style_preset": "sunny_modern_cbd",
    }
    g_raw, l_raw, _ = plan_building_bundle(case, backend, al, ml)
    g_fin, l_fin, cctx, _ = run_dual_review_pipeline_v6(
        g_raw, l_raw, fp, 28.0, building_type="public", climate_zone="hot_summer_cold_winter",
        mat_catalog_map=ml.catalog_map,
    )
    sc = trimesh.Scene()
    meta = assemble_building_shell(
        sc, "B_TWIN_01", fp, 28.0, g_fin, al, ml, seed=11, layout=l_fin, compliance_ctx=cctx,
        height_zones=zones,
    )
    ctx = export_building_context(meta, "B_TWIN_01", fp, g_fin, l_fin)
    shafts, _ = init_building_blackboard(ctx)

    # Disconnected twin towers must yield 2 independent tower groups, each strictly contained!
    assert len(shafts.tower_groups) >= 2
    val = validate_vertical_shaft_alignment(ctx, shafts)
    assert val.ok, val.errors


def test_district_pipeline_exports_context_and_blackboard(tmp_path: Path):
    cfg = ArchProtoConfig(work_dir=tmp_path / ".work")
    in_dir = tmp_path / "in"
    in_dir.mkdir(parents=True)
    gdf = gpd.GeoDataFrame(
        [
            {"bldg_id": "D_01", "height": 22.0, "landuse": "C2", "geometry": Polygon([(0, 0), (22, 0), (22, 14), (0, 14)])},
            {"bldg_id": "D_02", "height": 18.0, "landuse": "C2", "geometry": Polygon([(0, -24), (22, -24), (22, -10), (0, -10)])},
        ],
        crs="EPSG:32650",
    )
    gis_path = in_dir / "bldgs.geojson"
    gdf.to_file(gis_path, driver="GeoJSON")

    yaml_doc = {
        "project": {"name": "m1_ext_test", "climate_zone": "hot_summer_cold_winter", "plan_granularity": "prototype"},
        "inputs": {"buildings_gis": str(gis_path), "origin_mode": "recenter"},
        "archetypes": {
            "comm": {"building_type": "public", "style_preset": "sunny_modern_cbd", "variants": 1},
        },
        "rules": [{"match": {"default": True}, "archetype": "comm"}],
        "export": {"out_dir": str(tmp_path / "out"), "split_strategy": "by_count", "max_buildings_per_glb": 10},
        "extensions": {
            "export_context": True,
            "delegated_slots": {"facade_decor": "archpcg-facade"},
        },
    }
    yp = in_dir / "district.yaml"
    yp.write_text(yaml.safe_dump(yaml_doc, allow_unicode=True), encoding="utf-8")

    pipe = ArchDistrictPipeline(config=cfg)
    res = pipe.run(yp, llm_mode="cpu_only", workers=1)
    out_dir = Path(res["out_dir"])
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["context_dir"] == "context"
    assert manifest["blackboard_dir"] == "blackboard"
    assert (out_dir / "context" / "D_01.json").exists()
    assert (out_dir / "blackboard" / "D_01.json").exists()
    ctx1 = load_building_context(out_dir / "context" / "D_01.json")
    assert "D_02" in ctx1.neighbor_context.neighbor_ids
