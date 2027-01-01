from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh
from shapely.geometry import box as sbox

from archpcg_contract import (
    AnchorableZoneIR,
    BuildingContextIR,
    BuildingProfileIR,
    EnhancedModuleSDK,
    EntranceIR,
    FacadeEdgeIR,
    FacadeOpeningIR,
    PodiumEdgeSlotIR,
    ReservedRangeIR,
    SerializableOccupancy3D,
    SharedBlackboard,
    TierIR,
    VerticalShaftPlanner,
    apply_lighting_mode_to_scene,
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


def _sample_context() -> BuildingContextIR:
    # 24m x 14m podium (2F, 9m) + 20m x 12m setback tower (6F, 9m..27m)
    podium_poly = [[0.0, 0.0], [24.0, 0.0], [24.0, 14.0], [0.0, 14.0]]
    tower_poly = [[2.0, 1.0], [22.0, 1.0], [22.0, 13.0], [2.0, 13.0]]
    return BuildingContextIR(
        building_id="B_TEST_01",
        footprint_xy=podium_poly,
        profile=BuildingProfileIR(
            building_type="public",
            style_preset="stone_classic",
            total_height_m=27.0,
            is_high_rise=True,
        ),
        tiers=[
            TierIR(
                tier_idx=0,
                is_podium=True,
                z0=0.0,
                z1=9.0,
                n_floors=2,
                actual_fh=4.5,
                floor_zs=[0.0, 4.5, 9.0],
                poly_xy=podium_poly,
                core_poly_xy=podium_poly,
            ),
            TierIR(
                tier_idx=1,
                is_podium=False,
                z0=9.0,
                z1=27.0,
                inset_m=1.0,
                n_floors=5,
                actual_fh=3.6,
                floor_zs=[9.0, 12.6, 16.2, 19.8, 23.4, 27.0],
                poly_xy=tower_poly,
                core_poly_xy=tower_poly,
            ),
        ],
        facade_edges=[
            FacadeEdgeIR(
                edge_id="t1_e0",
                tier_idx=1,
                edge_idx=0,
                p0=(2.0, 1.0),
                p1=(22.0, 1.0),
                wall_p0=(2.0, 1.0),
                wall_p1=(22.0, 1.0),
                edir=(1.0, 0.0),
                out_n=(0.0, -1.0),
                yaw_rad=0.0,
                compass="S",
                elen=20.0,
                z0=9.0,
                z1=27.0,
                floor_zs=[9.0, 12.6, 16.2, 19.8, 23.4, 27.0],
                is_main=True,
                is_fire_rescue_side=True,
                solid_piers=[0.5, 4.5, 8.5, 12.5, 16.5, 19.5],
                anchorable_zones=[
                    AnchorableZoneIR(zone_type="solid_pier", s0=0.0, s1=1.0, z0=9.0, z1=27.0),
                    AnchorableZoneIR(zone_type="solid_pier", s0=4.0, s1=5.0, z0=9.0, z1=27.0),
                    AnchorableZoneIR(zone_type="solid_pier", s0=8.0, s1=9.0, z0=9.0, z1=27.0),
                    AnchorableZoneIR(zone_type="solid_pier", s0=12.0, s1=13.0, z0=9.0, z1=27.0),
                    AnchorableZoneIR(zone_type="spandrel_beam", s0=0.0, s1=20.0, z0=12.2, z1=13.4),
                ],
                openings=[
                    FacadeOpeningIR(
                        opening_id="w_1",
                        kind="window",
                        floor_idx=1,
                        s0=1.2,
                        s1=3.8,
                        z0=13.5,
                        z1=15.6,
                        daylight_priority="normal",
                    ),
                    FacadeOpeningIR(
                        opening_id="w_2",
                        kind="window",
                        floor_idx=1,
                        s0=5.2,
                        s1=7.8,
                        z0=13.5,
                        z1=15.6,
                        daylight_priority="critical",
                    ),
                    FacadeOpeningIR(
                        opening_id="r_1",
                        kind="fire_rescue_window",
                        floor_idx=2,
                        s0=9.2,
                        s1=11.8,
                        z0=17.1,
                        z1=19.2,
                    ),
                ],
            )
        ],
        entrances=[
            EntranceIR(
                entrance_id="ent_main",
                kind="main_entrance",
                edge_id="t0_e0",
                edge_idx=0,
                compass="S",
                s0=10.2,
                s1=13.8,
                z0=0.0,
                z1=4.2,
                width_m=3.6,
                height_m=4.2,
                center_xy=(12.0, 0.0),
                out_n=(0.0, -1.0),
                yaw_rad=0.0,
            )
        ],
    )


def test_facade_anchor_vs_window_overlap_separation():
    ctx = _sample_context()
    edge = ctx.get_edge("t1_e0")
    assert edge is not None

    # 1. Valid horizontal billboard spanning across window w_1, anchored strictly on solid piers (0.5 and 4.5)
    r_ok = validate_facade_anchor_and_overlap(
        edge.anchorable_zones,
        edge.openings,
        mount_points=[(0.5, 14.0), (0.5, 15.2), (4.5, 14.0), (4.5, 15.2)],
        body_rect_sz=(0.4, 4.6, 13.8, 15.4),
        window_overlap_policy="span_only_non_anchor",
    )
    assert r_ok.ok, r_ok.errors
    assert r_ok.metrics["bad_mounts"] == 0
    assert r_ok.metrics["window_hits"] == 1

    # 2. Invalid: bracket anchored inside glass window w_1!
    r_bad_mount = validate_facade_anchor_and_overlap(
        edge.anchorable_zones,
        edge.openings,
        mount_points=[(2.5, 14.5), (4.5, 14.5)],
        body_rect_sz=(2.0, 4.8, 13.8, 15.4),
        window_overlap_policy="span_only_non_anchor",
    )
    assert not r_bad_mount.ok
    assert r_bad_mount.metrics["bad_mounts"] == 1

    # 3. Invalid: body covers fire rescue window r_1 even if anchored on piers (P0 hard ban!)
    r_rescue = validate_facade_anchor_and_overlap(
        edge.anchorable_zones,
        edge.openings,
        mount_points=[(8.5, 18.0), (12.5, 18.0)],
        body_rect_sz=(8.4, 12.6, 17.5, 19.0),
        window_overlap_policy="span_only_non_anchor",
    )
    assert not r_rescue.ok
    assert r_rescue.metrics["rescue_hits"] == 1

    # 4. Invalid under avoid_critical_window when spanning critical window w_2
    r_crit = validate_facade_anchor_and_overlap(
        edge.anchorable_zones,
        edge.openings,
        mount_points=[(4.5, 14.5), (8.5, 14.5)],
        body_rect_sz=(4.4, 8.6, 13.8, 15.2),
        window_overlap_policy="avoid_critical_window",
    )
    assert not r_crit.ok
    assert r_crit.metrics["critical_hits"] == 1


def test_podium_seam_closure_validation():
    slot = PodiumEdgeSlotIR(
        edge_id="t0_e0",
        tier_idx=0,
        edge_idx=0,
        p0=(0.0, 0.0),
        p1=(24.0, 0.0),
        edir=(1.0, 0.0),
        out_n=(0.0, -1.0),
        yaw_rad=0.0,
        compass="S",
        elen=24.0,
        is_main=True,
        s_start=0.4,
        s_end=23.6,
        corner_overlap_m=0.04,
        z_ground=0.0,
        floor_zs=[0.0, 4.5, 9.0],
        slab_thickness_m=0.24,
        top_belt_bottom_z=9.0,
        slab_overlap_m=0.03,
        reserved_s_ranges=[ReservedRangeIR(kind="main_entrance", s0=10.2, s1=13.8, z0=0.0, z1=4.5)],
    )

    # Redesign freely into 4 shops on F0 (around reserved main entrance) + 2 wide double-bay shops on F1
    good_segs = [
        {"floor_idx": 0, "s0": 0.36, "s1": 5.2, "z0": 0.0, "z1": 4.53},
        {"floor_idx": 0, "s0": 5.2, "s1": 10.2, "z0": 0.0, "z1": 4.53},
        {"floor_idx": 0, "s0": 13.8, "s1": 18.6, "z0": 0.0, "z1": 4.53},
        {"floor_idx": 0, "s0": 18.6, "s1": 23.64, "z0": 0.0, "z1": 4.53},
        {"floor_idx": 1, "s0": 0.36, "s1": 12.0, "z0": 4.47, "z1": 9.03},
        {"floor_idx": 1, "s0": 12.0, "s1": 23.64, "z0": 4.47, "z1": 9.03},
    ]
    res_ok = validate_podium_seam_closure(slot, good_segs)
    assert res_ok.ok, res_ok.errors
    assert res_ok.metrics["coverage_pct"] == 100.0
    assert res_ok.metrics["max_z_err_mm"] <= 1.0

    # Introduce a 0.20m gap and a 0.15m vertical mismatch -> must fail!
    bad_segs = list(good_segs)
    bad_segs[0] = {"floor_idx": 0, "s0": 0.36, "s1": 5.0, "z0": 0.0, "z1": 4.35}
    res_bad = validate_podium_seam_closure(slot, bad_segs)
    assert not res_bad.ok
    assert res_bad.metrics["total_gap_mm"] >= 190.0


def test_vertical_shaft_planner_and_zero_drift_alignment():
    ctx = _sample_context()
    reg = VerticalShaftPlanner.plan(ctx, include_elevator=True, include_wet_stack=True)
    assert len(reg.shafts) >= 2  # stairwell(s) + elevator bank + wet stack
    kinds = {s.shaft_kind for s in reg.shafts}
    assert "stairwell" in kinds
    assert "elevator_shaft" in kinds

    # Simulate every served floor inheriting the exact frozen center -> 0.000m drift
    floor_insts = [
        {"shaft_id": sh.shaft_id, "floor_idx": f, "center_xy": sh.center_xy}
        for sh in reg.shafts
        for f in sh.served_floors
    ]
    val = validate_vertical_shaft_alignment(ctx, reg, floor_instances=floor_insts)
    assert val.ok, val.errors
    assert val.metrics["max_interfloor_drift_mm"] == 0.0

    # Verify a 5cm drift on one floor is immediately caught
    drifted = list(floor_insts)
    drifted[1] = {
        "shaft_id": drifted[1]["shaft_id"],
        "floor_idx": drifted[1]["floor_idx"],
        "center_xy": (drifted[1]["center_xy"][0] + 0.05, drifted[1]["center_xy"][1]),
    }
    val_bad = validate_vertical_shaft_alignment(ctx, reg, floor_instances=drifted)
    assert not val_bad.ok
    assert val_bad.metrics["max_interfloor_drift_mm"] >= 49.0


def test_blackboard_occupancy_roundtrip_and_day_night_export(tmp_path: Path):
    ctx = _sample_context()
    reg = VerticalShaftPlanner.plan(ctx)
    bb = SharedBlackboard.from_context(ctx, shafts=reg)

    # Save & reload JSON roundtrip
    ctx_p = save_building_context(ctx, tmp_path / "ctx.json")
    bb_p = save_blackboard(bb, tmp_path / "bb.json")
    ctx2 = load_building_context(ctx_p)
    bb2 = load_blackboard(bb_p)
    assert ctx2.building_id == ctx.building_id
    assert len(bb2.vertical_shafts.shafts) == len(reg.shafts)

    # Occupancy priority check
    occ = bb2.build_occupancy_manager()
    p0_box = sbox(0.0, 0.0, 2.0, 2.0)
    occ.register_poly(p0_box, 0.0, 4.0, owner_lib="archproto", tag="fire_rescue", kind="fire_rescue", priority=0)
    assert not occ.can_place(sbox(0.5, 0.5, 1.5, 1.5), 1.0, 3.0, priority=3)
    assert occ.can_place(sbox(5.0, 5.0, 6.0, 6.0), 1.0, 3.0, priority=3)

    # EnhancedModuleSDK + Day/Night overlay export & reload roundtrip (zero coordinate drift)
    sdk = EnhancedModuleSDK(lighting_mode="day")
    sdk.add_box("metal_dark", [2.4, 0.12, 1.2], [0.0, 0.0, 0.0])
    sdk.add_box("sign_emissive", [2.2, 0.14, 1.0], [0.0, -0.02, 0.0], material=make_emissive_sign_material(mode="day"))
    sdk.add_box("led_strip", [2.4, 0.06, 0.06], [0.0, -0.08, 0.65], material=make_led_strip_material(mode="day"))

    sc_zup = trimesh.Scene()
    sdk.append_to_scene(sc_zup, prefix="mock_sign", pos_xyz=[10.0, 0.5, 14.0], yaw_rad=0.0)
    orig_bounds = np.asarray(sc_zup.bounds)

    # Switch to night and verify emissive is active
    sc_night = apply_lighting_mode_to_scene(sc_zup, mode="night")
    em_vals = []
    for g in sc_night.geometry.values():
        ef = getattr(g.visual.material, "emissiveFactor", None)
        em_vals.append(float(np.max(ef)) if ef is not None else 0.0)
    assert max(em_vals) > 0.5

    exported = export_overlay_glb(sc_zup, tmp_path / "overlays", stem="B_TEST_01_facade", lighting_mode="both")
    assert Path(exported["day"]).exists()
    assert Path(exported["night"]).exists()

    # Reload exported Y-up GLB back to Z-up and verify < 1mm spatial drift
    reloaded = load_overlay_glb_as_zup(exported["night"])
    err_m = float(np.max(np.abs(np.asarray(reloaded.bounds) - orig_bounds)))
    assert err_m < 0.001, f"Roundtrip coordinate drift too large: {err_m}m"
