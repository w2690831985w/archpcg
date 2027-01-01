from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from archpcg_contract import LLMConfig, StorefrontSlotIR
from archpcg_facade import FacadePipeline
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


def _build_base_building(tmp_path: Path, bid: str, fp, height: float, style: str, neighbors=None):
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
        "style_preset": style,
    }
    g_raw, l_raw, _ = plan_building_bundle(case, backend, al, ml)
    g_fin, l_fin, cctx, pctx = run_dual_review_pipeline_v6(
        g_raw, l_raw, fp, height, building_type="public", climate_zone="hot_summer_cold_winter",
        mat_catalog_map=ml.catalog_map,
    )
    sc = trimesh.Scene()
    meta = assemble_building_shell(
        sc, bid, fp, height, g_fin, al, ml, seed=42,
        layout=l_fin, compliance_ctx=cctx, preferred_entrance_side="S",
        delegated_slots={"facade_decor": "archpcg-facade"},
    )
    apply_functional_layout(sc, bid, fp, height, g_fin, l_fin, ml, shell_meta=meta, plausibility_ctx=pctx)
    ctx = export_building_context(
        meta, bid, fp, g_fin, l_fin, neighbor_footprints=neighbors, style_preset=style
    )
    _, bb = init_building_blackboard(ctx)
    return sc, ctx, bb, ml


@pytest.mark.parametrize(
    "preset",
    ["hk_neon_street", "commercial_mall", "historic_street", "corporate_landmark", "festive_luxury"],
)
def test_all_four_facade_presets_zero_bad_mounts_and_zero_rescue_overlap(tmp_path: Path, preset: str):
    fp = [[0.0, 0.0], [24.0, 0.0], [24.0, 14.0], [0.0, 14.0]]
    sc_base, ctx, bb, ml = _build_base_building(tmp_path, f"B_{preset}", fp, 24.0, "sunny_modern_cbd")
    pipe = FacadePipeline(llm_config=LLMConfig(mode="cpu_only"))

    sc_fac, bundle, bb_out, atts = pipe.run(
        ctx, blackboard=bb, preset=preset, density="high", lighting_mode="both", out_dir=tmp_path / f"ov_{preset}"
    )

    assert bundle.audit.passed, bundle.audit.errors
    assert bundle.audit.metrics["bad_mount_points"] == 0
    assert bundle.audit.metrics["fire_rescue_overlaps"] == 0
    assert bundle.audit.metrics["attachments_placed"] >= 4
    assert bundle.overlay_day_glb and Path(bundle.overlay_day_glb).exists()
    assert bundle.overlay_night_glb and Path(bundle.overlay_night_glb).exists()

    if preset == "hk_neon_street":
        kinds = {a.kind for a in atts}
        assert "cantilever_vertical_sign" in kinds or "cantilever_horizontal_sign" in kinds
    if preset == "commercial_mall":
        kinds = {a.kind for a in atts}
        assert "corner_l_screen" in kinds or "flat_media_screen" in kinds
        assert any(k.startswith("led_") for k in kinds)

    # Verify seamless merged Dual-LOD Day + Night export preserves emissive signage
    merged = merge_overlays_and_export_dual_lod(
        sc_base, [sc_fac], tmp_path / f"merged_{preset}", tile_id=f"t_{preset}",
        local_bounds_xy=[0, 0, 24, 14], mat_lib=ml, lighting_mode="both", use_gltfpack=False,
    )
    assert Path(merged["modes"]["day"]["glb_hq"]).exists()
    assert Path(merged["modes"]["night"]["glb_hq"]).exists()


def test_hk_neighbor_clearance_caps_cantilever_depth(tmp_path: Path):
    fp = [[0.0, 0.0], [22.0, 0.0], [22.0, 12.0], [0.0, 12.0]]
    # Narrow 5.5m HK lane directly south of main facade
    neighbors = {"OPP_BLDG": [[0.0, -17.5], [22.0, -17.5], [22.0, -5.5], [0.0, -5.5]]}
    _, ctx, bb, _ = _build_base_building(tmp_path, "B_HK_NARROW", fp, 22.0, "historic_brick", neighbors=neighbors)

    pipe = FacadePipeline(llm_config=LLMConfig(mode="cpu_only"))
    _, bundle, _, atts = pipe.run(ctx, blackboard=bb, preset="hk_neon_street", density="extreme", lighting_mode="night")
    assert bundle.audit.passed, bundle.audit.errors

    # Every cantilevered sign on South edge must respect 42% of 5.5m clearance (<= 2.31m)
    south_ids = {e.edge_id for e in ctx.facade_edges if e.compass == "S"}
    cantilevers = [a for a in atts if a.edge_id in south_ids and a.cantilever_depth_m > 0.0]
    assert len(cantilevers) >= 2
    for a in cantilevers:
        assert a.cantilever_depth_m <= 2.35, f"Cantilever {a.att_id} exceeded narrow-lane safety cap: {a.cantilever_depth_m}m"


def test_storefront_slot_upstream_collaboration(tmp_path: Path):
    fp = [[0.0, 0.0], [24.0, 0.0], [24.0, 14.0], [0.0, 14.0]]
    _, ctx, bb, _ = _build_base_building(tmp_path, "B_COLLAB", fp, 20.0, "sunny_modern_cbd")

    # Simulate upstream archpcg-podium publishing 2 explicit shop storefront slots on main podium edge
    main_podium = next(e for e in ctx.facade_edges if e.is_podium and e.is_main)
    bb.storefront_slots = [
        StorefrontSlotIR(
            slot_id="sf_1", shop_id="SHOP_A", edge_id=main_podium.edge_id,
            shop_type="cafe", brand_name="蘭芳園茶餐廳", brand_subtitle="SILK STOCKING TEA",
            primary_color_hex="#9E1218", accent_color_hex="#FFE066",
            shop_s0=1.0, shop_s1=7.5, sign_s0=1.2, sign_s1=7.3, sign_z0=3.4, sign_z1=4.2,
        ),
        StorefrontSlotIR(
            slot_id="sf_2", shop_id="SHOP_B", edge_id=main_podium.edge_id,
            shop_type="pharmacy", brand_name="永安堂藥行", brand_subtitle="HERBAL MEDICINE",
            primary_color_hex="#0A2A1E", accent_color_hex="#00E676",
            shop_s0=16.5, shop_s1=23.0, sign_s0=16.7, sign_s1=22.8, sign_z0=3.4, sign_z1=4.2,
        ),
    ]

    pipe = FacadePipeline(llm_config=LLMConfig(mode="cpu_only"))
    _, bundle, _, atts = pipe.run(ctx, blackboard=bb, preset="hk_neon_street", density="medium", lighting_mode="day")
    assert bundle.audit.passed, bundle.audit.errors
    fascia_atts = [a for a in atts if a.kind == "fascia_sign"]
    shop_ids = {a.meta.get("shop_id") for a in fascia_atts}
    assert {"SHOP_A", "SHOP_B"}.issubset(shop_ids)


def test_custom_sign_text_and_prompt_text_overrides(tmp_path: Path):
    fp = [[0.0, 0.0], [22.0, 0.0], [22.0, 14.0], [0.0, 14.0]]
    _, ctx, bb, _ = _build_base_building(tmp_path, "B_CUSTOM_TXT", fp, 20.0, "historic_brick")
    pipe = FacadePipeline(llm_config=LLMConfig(mode="cpu_only"))

    # 1. Explicit list override
    _, bundle1, _, atts1 = pipe.run(
        ctx,
        blackboard=bb.model_copy(deep=True),
        preset="commercial_mall",
        density="medium",
        custom_sign_texts=["星河書店", "翠華冰室"],
        custom_screen_headlines=["2026 新年狂歡"],
        custom_crown_text="我的地標",
        lighting_mode="day",
    )
    assert bundle1.audit.passed, bundle1.audit.errors
    sign_titles = {a.sign_copy.title for a in atts1 if a.sign_copy is not None and a.kind != "crown_logo"}
    assert sign_titles.issubset({"星河書店", "翠華冰室"})
    assert len(sign_titles) >= 1
    screen_hls = {a.media_screen.headline for a in atts1 if a.media_screen is not None}
    assert "2026 新年狂歡" in screen_hls
    crown_titles = {a.sign_copy.title for a in atts1 if a.kind == "crown_logo" and a.sign_copy}
    assert "我的地標" in crown_titles

    # 2. Natural-language prompt text extraction ("招牌写：...")
    _, bundle2, _, atts2 = pipe.run(
        ctx,
        blackboard=bb.model_copy(deep=True),
        preset="auto",
        density="medium",
        user_prompt="香港旺角霓虹街道，招牌写：九龍城冰室、百老匯戲院",
        lighting_mode="night",
    )
    assert bundle2.audit.passed, bundle2.audit.errors
    assert bundle2.audit.metrics["preset"] == "hk_neon_street"
    sign_titles2 = {a.sign_copy.title for a in atts2 if a.sign_copy is not None and a.kind != "crown_logo"}
    assert sign_titles2.issubset({"九龍城冰室", "百老匯戲院"})
    assert len(sign_titles2) >= 1


def test_festive_luxury_new_ornament_types_placed(tmp_path: Path):
    fp = [[0.0, 0.0], [22.0, 0.0], [22.0, 14.0], [0.0, 14.0]]
    _, ctx, bb, _ = _build_base_building(tmp_path, "B_FESTIVE", fp, 18.0, "historic_brick")
    pipe = FacadePipeline(llm_config=LLMConfig(mode="cpu_only"))
    _, bundle, _, atts = pipe.run(
        ctx, blackboard=bb, preset="festive_luxury", density="high",
        custom_sign_texts=["星空旗艦店", "法式精品館"], custom_crown_text="STAR MAISON",
        lighting_mode="both",
    )
    assert bundle.audit.passed, bundle.audit.errors
    assert bundle.audit.metrics["bad_mount_points"] == 0
    assert bundle.audit.metrics["fire_rescue_overlaps"] == 0
    kinds = {a.kind for a in atts}
    assert "facade_medallion_sculpture" in kinds
    assert "window_planter_box" in kinds
    assert "icicle_light_curtain" in kinds
    assert "vertical_banner_flag" in kinds


def test_flexible_placement_modes_and_positions(tmp_path: Path):
    fp = [[0.0, 0.0], [26.0, 0.0], [26.0, 15.0], [0.0, 15.0]]
    _, ctx, bb, _ = _build_base_building(tmp_path, "B_MODES", fp, 22.0, "sunny_modern_cbd")
    pipe = FacadePipeline(llm_config=LLMConfig(mode="cpu_only"))

    custom_items = [
        {"title": "雨棚立招", "placement_mode": "canopy_top", "style": "modern_sleek_dark"},
        {"title": "斜角迎街", "placement_mode": "angled_45", "angle_deg": 42.0, "style": "modern_gradient_pill"},
        {"title": "屋頂巨招", "placement_mode": "roof_standing", "horizontal_align": "left", "style": "modern_glass_gold"},
        {"title": "騎樓吊牌", "placement_mode": "arcade_hanging", "along_ratio": 0.25, "style": "modern_sleek_dark"},
        {"title": "高區居中", "placement_mode": "wall_flat", "zone_band": "upper_body", "horizontal_align": "center", "style": "modern_gradient_pill"},
    ]
    _, bundle, _, atts = pipe.run(
        ctx, blackboard=bb, preset="commercial_mall", density="medium",
        custom_sign_texts=custom_items, lighting_mode="both",
    )
    assert bundle.audit.passed, bundle.audit.errors
    assert bundle.audit.metrics["bad_mount_points"] == 0
    kinds = {a.kind for a in atts}
    assert "canopy_top_sign" in kinds
    assert "angled_sign" in kinds
    assert "roof_standing_sign" in kinds
    assert "arcade_hanging_sign" in kinds
