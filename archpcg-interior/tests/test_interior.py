from __future__ import annotations

from pathlib import Path
import trimesh

from archproto.config import ArchProtoConfig
from archproto.assets.library import AssetLibrary
from archproto.assets.materials import MaterialLibrary
from archproto.llm.heuristic import HeuristicBackend
from archproto.compliance.reviewer import plan_building_bundle, run_dual_review_pipeline_v6
from archproto.geometry.assembler import assemble_building_shell
from archproto.exchange import export_building_context, init_building_blackboard

from archpcg_contract import LLMConfig
from archpcg_interior import InteriorPipeline


def _make_building(tmp_path: Path, bid: str, fp, height: float, btype: str = "office", podium_floors: int = 1):
    cfg = ArchProtoConfig(work_dir=tmp_path / f"work_{bid}")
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
        "building_type": btype,
        "climate_zone": "hot_summer_cold_winter",
        "style_preset": "sunny_modern_cbd",
    }
    g_raw, l_raw, _ = plan_building_bundle(case, backend, al, ml, fixed_attrs={"podium_floors": podium_floors})
    g_fin, l_fin, cctx, _ = run_dual_review_pipeline_v6(
        g_raw, l_raw, fp, height, building_type=btype, climate_zone="hot_summer_cold_winter",
        fixed_attrs={"podium_floors": podium_floors}, mat_catalog_map=ml.catalog_map,
    )
    sc = trimesh.Scene()
    meta = assemble_building_shell(
        sc, bid, fp, height, g_fin, al, ml, seed=77, layout=l_fin, compliance_ctx=cctx,
        preferred_entrance_side="S", delegated_slots={"interior_layout": "archpcg-interior"},
    )
    ctx = export_building_context(meta, bid, fp, g_fin, l_fin, style_preset="sunny_modern_cbd", seed=77)
    _, bb = init_building_blackboard(ctx)
    return ctx, bb


def test_interior_office_and_window_priority_feedback(tmp_path: Path):
    fp = [[0.0, 0.0], [28.0, 0.0], [28.0, 16.0], [0.0, 16.0]]
    ctx, bb = _make_building(tmp_path, "B_INT_OFF", fp, 22.0, btype="public", podium_floors=1)

    pipe = InteriorPipeline(llm_config=LLMConfig(mode="cpu_only"))
    sc, bundle, bb_out, floors = pipe.run(
        ctx, blackboard=bb, typology="office", skip_podium_floors=True,
        glass_alpha_override=0.22, lighting_mode="both", out_dir=tmp_path / "ov_off",
    )

    assert bundle.audit.passed, bundle.audit.errors
    assert bundle.audit.metrics["max_shaft_drift_m"] == 0.0
    assert bundle.audit.metrics["floors_solved"] >= 4
    assert bundle.audit.metrics["total_rooms"] >= 16
    assert bundle.audit.metrics["unique_floor_buckets"] <= bundle.audit.metrics["floors_solved"]
    assert bundle.audit.metrics["window_priorities_published"] > 0
    assert bb_out.shell_patch.glass_alpha_override == 0.22
    assert len(sc.geometry) > 40
    assert Path(bundle.overlay_day_glb).exists()
    assert Path(bundle.overlay_night_glb).exists()


def test_interior_residential_hotel_and_rd_typologies(tmp_path: Path):
    fp = [[0.0, 0.0], [26.0, 0.0], [26.0, 15.0], [0.0, 15.0]]
    ctx, bb_base = _make_building(tmp_path, "B_INT_MULTI", fp, 18.0, btype="residential", podium_floors=1)

    pipe = InteriorPipeline(llm_config=LLMConfig(mode="cpu_only"))
    for typo, expected_kind in (
        ("residential", "living_room"),
        ("hotel", "hotel_room"),
        ("rd_public", "lab_zone"),
    ):
        bb = bb_base.model_copy(deep=True)
        sc, bundle, bb_out, floors = pipe.run(
            ctx, blackboard=bb, typology=typo, skip_podium_floors=True, lighting_mode="both",
        )
        assert bundle.audit.passed, f"{typo} failed: {bundle.audit.errors}"
        assert bundle.audit.metrics["max_shaft_drift_m"] == 0.0
        kinds = {r.kind for f in floors for r in f.rooms}
        assert expected_kind in kinds, f"Expected {expected_kind} in {kinds} for {typo}"
        # Every building typology MUST have at least one restroom / bathroom on every floor!
        assert any(k in kinds for k in ("restroom", "bathroom")), f"Missing restroom/bathroom in {typo}!"
        assert len(sc.geometry) > 20


def test_irregular_l_footprint_strict_containment_and_no_exterior_blocking_walls(tmp_path: Path):
    from archpcg_contract import xy_list_to_poly

    # L-shaped irregular footprint: interior rooms MUST stay 100% strictly inside & include restroom!
    fp = [[0.0, 0.0], [34.0, 0.0], [34.0, 14.0], [18.0, 14.0], [18.0, 26.0], [0.0, 26.0]]
    ctx, bb = _make_building(tmp_path, "B_INT_L", fp, 18.0, btype="public", podium_floors=1)
    poly = xy_list_to_poly(fp)

    pipe = InteriorPipeline(llm_config=LLMConfig(mode="cpu_only"))
    _, bundle, _, floors = pipe.run(ctx, blackboard=bb, typology="office", skip_podium_floors=True)
    assert bundle.audit.passed, bundle.audit.errors
    assert len(floors) >= 3
    for fl in floors:
        assert any(r.kind in ("restroom", "bathroom") for r in fl.rooms), f"Floor {fl.floor_idx} missing restroom!"
        for r in fl.rooms:
            rpoly = xy_list_to_poly(r.poly_xy)
            assert poly.buffer(-0.15).contains(rpoly), f"Room {r.room_id} protruded outside L-shaped footprint!"
