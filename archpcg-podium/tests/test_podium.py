from __future__ import annotations

from pathlib import Path

import trimesh

from archpcg_contract import LLMConfig, xy_list_to_poly
from archpcg_facade import FacadePipeline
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
from archproto.geometry.assembler import apply_functional_layout, assemble_building_shell
from archproto.llm.heuristic import HeuristicBackend


def _build_delegated_base(tmp_path: Path, bid: str, fp, height: float, podium_floors: int = 1):
    cfg = ArchProtoConfig(work_dir=tmp_path / ".work")
    cfg.ensure_dirs()
    al = AssetLibrary(cfg.assets_dir, cfg.staging_dir)
    al.init_or_sync(force_rebuild=False)
    ml = MaterialLibrary(cfg.materials_dir, dedup_textures=True)
    ml.init_library()
    backend = HeuristicBackend()

    case = {
        "id": bid,
        "footprint": fp,
        "height": height,
        "building_type": "public",
        "climate_zone": "hot_summer_cold_winter",
        "style_preset": "sunny_modern_cbd",
    }
    fixed = {"podium_floors": podium_floors}
    g_raw, l_raw, _ = plan_building_bundle(case, backend, al, ml, fixed_attrs=fixed)
    g_fin, l_fin, cctx, pctx = run_dual_review_pipeline_v6(
        g_raw, l_raw, fp, height, building_type="public", climate_zone="hot_summer_cold_winter",
        fixed_attrs=fixed, mat_catalog_map=ml.catalog_map,
    )
    delegated = {"podium_facade": "archpcg-podium", "podium_interior": "archpcg-podium", "facade_decor": "archpcg-facade"}
    sc = trimesh.Scene()
    meta = assemble_building_shell(
        sc, bid, fp, height, g_fin, al, ml, seed=42,
        layout=l_fin, compliance_ctx=cctx, preferred_entrance_side="S",
        delegated_slots=delegated,
    )
    apply_functional_layout(sc, bid, fp, height, g_fin, l_fin, ml, shell_meta=meta, plausibility_ctx=pctx)
    ctx = export_building_context(meta, bid, fp, g_fin, l_fin, style_preset="sunny_modern_cbd")
    shafts, bb = init_building_blackboard(ctx)
    return sc, ctx, bb, g_fin, l_fin, cctx, pctx, al, ml, delegated


def test_retail_strip_repartitioning_seam_closure_and_facade_linkage(tmp_path: Path):
    fp = [[0.0, 0.0], [28.0, 0.0], [28.0, 15.0], [0.0, 15.0]]
    sc_base, ctx, bb, _, _, _, _, _, ml, _ = _build_delegated_base(tmp_path, "B_STRIP_01", fp, 18.0, podium_floors=1)

    pod_pipe = PodiumPipeline(llm_config=LLMConfig(mode="cpu_only"))
    custom_shops = [
        {"brand_name": "星辰咖啡館", "shop_type": "cafe", "outdoor_seating": True, "width_weight": 1.3},
        {"brand_name": "一蘭拉麵", "shop_type": "restaurant", "width_weight": 1.1},
        {"brand_name": "24H便利店", "shop_type": "convenience", "width_weight": 1.0},
        {"brand_name": "法式烘焙坊", "shop_type": "bakery", "outdoor_seating": True, "width_weight": 1.1},
    ]
    sc_pod, pod_bundle, bb, segs, mall = pod_pipe.run(
        ctx, blackboard=bb, mode="retail_strip", custom_shops=custom_shops,
        lighting_mode="both", out_dir=tmp_path / "ov_pod",
    )

    assert pod_bundle.audit.passed, pod_bundle.audit.errors
    assert pod_bundle.audit.metrics["min_edge_coverage_pct"] == 100.0
    assert pod_bundle.audit.metrics["max_z_err_mm"] < 1.0
    assert mall is None
    assert len(bb.storefront_slots) >= 4

    # Verify 100% perimeter allocation for all non-shaft, non-corner-return bays (ZERO shaft collisions!)
    empty_shops = [
        s for s in segs
        if not s.is_corner_return and not s.is_mall_glazing and not s.is_shaft_backed and s.interior_depth_m < 1.5
    ]
    assert len(empty_shops) == 0, f"Unallocated empty perimeter shops: {[s.shop_id for s in empty_shops]}"
    # Verify shops flanking main_entrance open onto the interior lobby (no sealed dead-end!)
    assert any(s.lobby_open_side in ("left", "right", "both") for s in segs)

    # Verify corner return bays are synchronized with main-street corner shops (zero brand/interior conflict!)
    corner_returns = [s for s in segs if s.is_corner_return]
    assert len(corner_returns) >= 2
    main_brands = {s.spec.brand_name for s in segs if s.is_main_street}
    for cr in corner_returns:
        assert cr.spec.brand_name in main_brands
        assert cr.interior_depth_m == 0.0

    # Cross-library collaboration: archpcg-facade reads blackboard.storefront_slots & updated lintels!
    fac_pipe = FacadePipeline(llm_config=LLMConfig(mode="cpu_only"))
    sc_fac, fac_bundle, bb_final, atts = fac_pipe.run(
        ctx, blackboard=bb, preset="commercial_mall", density="medium", lighting_mode="both"
    )
    assert fac_bundle.audit.passed, fac_bundle.audit.errors
    assert fac_bundle.audit.metrics["bad_mount_points"] == 0

    # Verify 1-to-1 aligned shop signs generated from podium's StorefrontSlotIRs!
    fascia_titles = {a.sign_copy.title for a in atts if a.kind == "fascia_sign" and a.sign_copy}
    assert any(name in fascia_titles for name in ("星辰咖啡館", "一蘭拉麵", "24H便利店", "法式烘焙坊"))

    # Merge base + podium + facade into Dual-LOD Day & Night GLBs
    merged = merge_overlays_and_export_dual_lod(
        sc_base, [sc_pod, sc_fac], tmp_path / "merged_strip", tile_id="strip_tile",
        local_bounds_xy=[0, 0, 28, 15], mat_lib=ml, lighting_mode="both", use_gltfpack=False,
    )
    assert Path(merged["modes"]["day"]["glb_hq"]).exists()
    assert Path(merged["modes"]["night"]["glb_hq"]).exists()


def test_integrated_mall_atrium_escalators_and_shaft_avoidance(tmp_path: Path):
    # Large 36m x 24m 3-floor shopping mall podium under a 26m building
    fp = [[0.0, 0.0], [36.0, 0.0], [36.0, 24.0], [0.0, 24.0]]
    _, ctx, bb, g_fin, l_fin, cctx, pctx, al, ml, delegated = _build_delegated_base(
        tmp_path, "B_MALL_01", fp, 26.0, podium_floors=3
    )

    pod_pipe = PodiumPipeline(llm_config=LLMConfig(mode="cpu_only"))
    sc_pod, pod_bundle, bb, segs, mall = pod_pipe.run(
        ctx, blackboard=bb, mode="integrated_mall", lighting_mode="both", out_dir=tmp_path / "ov_mall"
    )

    assert pod_bundle.audit.passed, pod_bundle.audit.errors
    assert pod_bundle.audit.metrics["min_edge_coverage_pct"] == 100.0
    assert pod_bundle.audit.metrics["max_z_err_mm"] < 1.0
    assert mall is not None
    assert len(mall.escalators) >= 2
    assert len(mall.inline_shops) >= 6
    assert len(mall.island_shops) >= 1
    assert pod_bundle.audit.metrics["open_360_shops"] >= 3
    assert pod_bundle.audit.metrics["corner_two_side_shops"] >= 4
    assert any(sv.void_id.endswith("mall_atrium_void") for sv in bb.shell_patch.slab_voids)

    # Verify atrium strictly avoids every frozen VerticalShaftIR!
    atrium_poly = xy_list_to_poly(mall.atrium_poly_xy)
    for sh in bb.vertical_shafts.shafts:
        sh_poly = xy_list_to_poly(sh.poly_xy)
        assert atrium_poly.intersection(sh_poly).area < 0.05, f"Atrium collided with frozen shaft {sh.shaft_id}!"

    # Re-assemble base shell with bb.shell_patch so real slab voids are punched cleanly!
    sc_patched = trimesh.Scene()
    meta_p = assemble_building_shell(
        sc_patched, "B_MALL_01", fp, 26.0, g_fin, al, ml, seed=42,
        layout=l_fin, compliance_ctx=cctx, preferred_entrance_side="S",
        delegated_slots=delegated, shell_patch=bb.shell_patch,
    )
    apply_functional_layout(sc_patched, "B_MALL_01", fp, 26.0, g_fin, l_fin, ml, shell_meta=meta_p, plausibility_ctx=pctx)
    assert len(sc_patched.geometry) > 0
