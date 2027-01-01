from __future__ import annotations

from pathlib import Path
import trimesh

from archproto.assets.library import AssetLibrary
from archproto.assets.materials import MaterialLibrary
from archproto.compliance.schemas import FunctionalLayoutPlan, build_dynamic_grammar_cls
from archproto.geometry.assembler import apply_functional_layout, assemble_building_shell


def _rect(x0: float, y0: float, w: float, d: float):
    return [(x0, y0), (x0 + w, y0), (x0 + w, y0 + d), (x0, y0 + d)]


def _make_libs(tmp_path: Path):
    asset_lib = AssetLibrary(tmp_path / "assets", tmp_path / "staging")
    asset_lib.init_or_sync(force_rebuild=True)
    mat_lib = MaterialLibrary(tmp_path / "materials")
    mat_lib.init_library()
    return asset_lib, mat_lib


def test_interior_layout_and_transparent_glass(tmp_path: Path):
    asset_lib, mat_lib = _make_libs(tmp_path)
    DynGrammar = build_dynamic_grammar_cls(asset_lib, mat_lib)

    g = DynGrammar.model_validate({
        "building_id": "bldg_int_01",
        "building_type": "public",
        "climate_zone": "hot_summer_cold_winter",
        "design_concept": "3-story glass building with stairwell, elevator and rooms",
        "material_spec": {
            "wall_pattern": "metal_panel",
            "wall_mat_id": "mat_metal_panel",
            "base_color_hex": "#DCE2E8",
            "secondary_color_hex": "#B8C2CC",
            "accent_color_hex": "#45505C",
            "glass_tint_hex": "#9CC8E2",
            "pattern_scale": 1.0,
            "mottle_strength": 0.14,
            "metallic": 0.22,
            "roughness_base": 0.40,
        },
        "trims": {
            "entrance_door": "door_grand_canopy_01",
            "pilaster": "pilaster_metal_fin_01",
            "belt_course": "belt_ledge_modern_01",
            "corner": "corner_metal_dark_01",
            "filler": "wall_filler_solid_01",
            "roof_edge": "roof_parapet_modern_01",
        },
        "tiers": [
            {
                "tier_name": "podium",
                "fixed_height_m": 4.2,
                "height_ratio": 0.36,
                "inset_m": 0.0,
                "floor_height_m": 4.2,
                "place_entrance": True,
                "pilaster_every_n": 0,
                "add_top_belt": True,
                "main_rhythm": ["ground_lobby_glass_01"],
                "side_rhythm": ["bay_modern_glass_01"],
            },
            {
                "tier_name": "upper",
                "fixed_height_m": 0.0,
                "height_ratio": 0.64,
                "inset_m": 0.0,
                "floor_height_m": 3.6,
                "place_entrance": False,
                "pilaster_every_n": 0,
                "add_top_belt": False,
                "main_rhythm": ["bay_modern_glass_01"],
                "side_rhythm": ["bay_modern_glass_01"],
            },
        ],
    })
    layout = FunctionalLayoutPlan.model_validate({
        "layout_concept": "flat roof",
        "roof_type": "flat_modern",
        "roof_color_hex": "#5C6670",
        "roof_mat_id": "auto",
        "extra_entrances": [],
        "facade_attachments": [],
        "rooftop_features": [],
    })

    scene = trimesh.Scene()
    fp = _rect(0.0, 0.0, 16.0, 11.0)
    shell = assemble_building_shell(
        scene, "bldg_int_01", fp, 11.4, g, asset_lib, mat_lib,
        seed=11, layout=layout,
        build_interior=True, include_elevator=True,
    )
    apply_functional_layout(scene, "bldg_int_01", fp, 11.4, g, layout, mat_lib, shell_meta=shell)

    # 1. No opaque core box allowed when build_interior=True
    assert not any("_core_" in name for name in scene.geometry.keys()), "Opaque core box should be skipped in interior mode!"

    # 2. High-transparency glass check (default lowered by 5% -> 0.17)
    glass_mat = shell["mat_bundle"]["glass"][0]
    assert getattr(glass_mat, "alphaMode", None) == "BLEND"
    ga = float(glass_mat.baseColorFactor[3])
    ga = ga / 255.0 if ga > 1.5 else ga
    assert abs(ga - 0.17) < 0.02

    # 3. Interior elements created (floors, enclosed stairwell + exterior windows, elevator stops, rooms, door frames)
    istats = shell["audit"]["interior"]
    assert istats["floors_built"] == 3
    assert istats["slabs_built"] == 4  # 3 floors + top ceiling
    assert istats["stairs_count"] == 1
    assert istats["stair_flights_built"] == 4  # 2 inter-floor transitions * 2 flights
    assert istats["stair_windows_built"] == 3  # 1 exterior window per floor in enclosed stairwell
    assert istats["elevator_stops"] == 3
    assert istats["main_entrance_blocked"] is False
    assert istats["rooms_built"] >= 4
    assert istats["door_frames_built"] >= 10  # rooms + stairwell doors + elevator doors

    # 4. Verify stairwell, exterior stairwell window, elevator, and room geometry names exist
    gnames = list(scene.geometry.keys())
    assert any("int_stair_step" in n for n in gnames)
    assert any("int_stair_win_glass" in n for n in gnames)
    assert any("int_elev_door" in n for n in gnames)
    assert any("int_room_dframe" in n for n in gnames)

    # 5. Export via Dual-LOD exporter and verify upright Y-up orientation for Blender
    from archproto.geometry.exporter import export_tile_dual_lod
    hq_p = tmp_path / "hq.glb"
    lite_p = tmp_path / "lite.glb"
    export_tile_dual_lod(scene, hq_p, lite_p, [0.0, 0.0, 16.0, 11.0], mat_lib, add_ground=False, use_gltfpack=False)
    loaded = trimesh.load(hq_p)
    ext = loaded.bounds[1] - loaded.bounds[0]
    assert 11.0 <= ext[1] <= 14.0, f"Expected Y-up height ~12m, got Y={ext[1]:.2f}m"
    assert abs(ext[0] - 16.0) < 2.5, f"Expected X span ~16m, got X={ext[0]:.2f}m"

    # 6. Interior review automatically computed & healthy (scoped to stair/elevator counts only)
    irev = shell["audit"]["interior_review"]
    assert irev["checks"]["stair_count_code_ok"] is True
    assert irev["checks"]["elevator_code_ok"] is True
    assert irev["interior_score"] >= 80.0


def test_flexible_cores_and_interior_review_catches_issues(tmp_path: Path):
    from archproto.compliance.interior_review import review_interior_layout
    from archproto.compliance.schemas import InteriorLayoutPlan
    from archproto.llm.heuristic import HeuristicBackend

    # Heuristic backend produces varied flexible interior layouts by building type & height
    hb = HeuristicBackend()
    _, l_cbd = hb.build_plan_dict({"id": "c1", "building_type": "public", "height": 46.8, "style_preset": "sunny_modern_cbd"})
    _, l_res = hb.build_plan_dict({"id": "r1", "building_type": "residential", "height": 33.0, "style_preset": "warm_limestone_culture"})
    _, l_brk = hb.build_plan_dict({"id": "b1", "building_type": "public", "height": 30.4, "style_preset": "warm_sunlit_brick"})
    assert l_cbd["interior_layout"]["core_position"] == "center_core"
    assert l_res["interior_layout"]["core_position"] == "north_center"
    assert l_brk["interior_layout"]["core_position"] == "east_end"

    # Review catches missing elevator/stairs on 8F building (other interior details are not penalized)
    bad = review_interior_layout(
        {
            "req_stairs": 2,
            "stairs_count": 1,
            "wall_window_conflicts": 2,
            "stair_enclosed": False,
            "stair_windows_built": 0,
            "stair_win_area_m2_per_floor": 0.0,
            "elevator_stops": 0,
            "corridor_width_m": 1.1,
            "double_loaded": True,
            "room_door_width_m": 0.8,
            "rooms_built": 8,
            "stair_flights_built": 10,
        },
        total_height=28.0,
        total_floors=8,
    )
    assert bad["passed"] is False
    assert bad["checks"]["stair_count_code_ok"] is False
    assert bad["checks"]["elevator_code_ok"] is False
    assert bad["interior_score"] == 70.0
    assert len(bad["issues"]) == 2

    # Verify center_core builds cleanly with walls snapped to exterior piers
    asset_lib, mat_lib = _make_libs(tmp_path)
    DynGrammar = build_dynamic_grammar_cls(asset_lib, mat_lib)
    g = DynGrammar.model_validate({
        "building_id": "bldg_center",
        "building_type": "public",
        "climate_zone": "hot_summer_cold_winter",
        "design_concept": "center core test",
        "material_spec": {
            "wall_pattern": "metal_panel", "wall_mat_id": "mat_metal_panel",
            "base_color_hex": "#DCE2E8", "secondary_color_hex": "#B8C2CC",
            "accent_color_hex": "#45505C", "glass_tint_hex": "#9CC8E2",
            "pattern_scale": 1.0, "mottle_strength": 0.14, "metallic": 0.22, "roughness_base": 0.40,
        },
        "trims": {
            "entrance_door": "door_grand_canopy_01", "pilaster": "pilaster_metal_fin_01",
            "belt_course": "belt_ledge_modern_01", "corner": "corner_metal_dark_01",
            "filler": "wall_filler_solid_01", "roof_edge": "roof_parapet_modern_01",
        },
        "tiers": [
            {"tier_name": "podium", "fixed_height_m": 4.2, "height_ratio": 0.5, "inset_m": 0.0, "floor_height_m": 4.2,
             "place_entrance": True, "pilaster_every_n": 0, "add_top_belt": True,
             "main_rhythm": ["ground_lobby_glass_01"], "side_rhythm": ["bay_modern_glass_01"]},
            {"tier_name": "upper", "fixed_height_m": 0.0, "height_ratio": 0.5, "inset_m": 0.0, "floor_height_m": 3.6,
             "place_entrance": False, "pilaster_every_n": 0, "add_top_belt": False,
             "main_rhythm": ["bay_modern_glass_01"], "side_rhythm": ["bay_modern_glass_01"]},
        ],
    })
    layout = FunctionalLayoutPlan(
        layout_concept="center core",
        roof_type="flat_modern",
        extra_entrances=[],
        facade_attachments=[],
        rooftop_features=[],
        interior_layout=InteriorLayoutPlan(
            core_position="center_core",
            corridor_style="double_loaded",
            elevator_position="opposite_stair",
            auto_snap_walls_to_piers=True,
        ),
    )
    sc = trimesh.Scene()
    sh = assemble_building_shell(sc, "bldg_center", _rect(0, 0, 22.0, 14.0), 11.4, g, asset_lib, mat_lib, layout=layout, build_interior=True)
    assert sh["audit"]["interior"]["stairs_count"] == 2  # area >= 200 m² triggers dual opposite-end stairs
    assert sh["audit"]["interior"]["main_entrance_blocked"] is False
    assert sh["audit"]["interior"]["walls_snapped_to_piers"] >= 1
    assert sh["audit"]["interior_review"]["checks"]["stair_count_code_ok"] is True
    assert sh["audit"]["interior_review"]["checks"]["elevator_code_ok"] is True


def test_furniture_matches_building_type_and_has_ac(tmp_path: Path):
    from archproto.geometry.furniture import choose_room_type

    # Room type matching by building type
    res_types = {choose_room_type("residential", i, "north", 4) for i in range(4)}
    pub_types = {choose_room_type("public", i, "north", 4) for i in range(4)}
    ind_types = {choose_room_type("industrial", i, "north", 3) for i in range(3)}
    assert res_types == {"living", "bedroom", "bathroom"}
    assert pub_types == {"studio", "bathroom"}
    assert ind_types == {"studio", "bathroom"}

    asset_lib, mat_lib = _make_libs(tmp_path)
    DynGrammar = build_dynamic_grammar_cls(asset_lib, mat_lib)
    g_res = DynGrammar.model_validate({
        "building_id": "bldg_res_furn",
        "building_type": "residential",
        "climate_zone": "hot_summer_cold_winter",
        "design_concept": "residential with furniture and ac",
        "material_spec": {
            "wall_pattern": "stone_blocks", "wall_mat_id": "mat_stone_limestone",
            "base_color_hex": "#E4DDD0", "secondary_color_hex": "#C8BFA8",
            "accent_color_hex": "#525860", "glass_tint_hex": "#9CC8E2",
            "pattern_scale": 1.0, "mottle_strength": 0.14, "metallic": 0.10, "roughness_base": 0.68,
        },
        "trims": {
            "entrance_door": "door_classic_arch_01", "pilaster": "pilaster_stone_column_01",
            "belt_course": "belt_cornice_classic_01", "corner": "corner_stone_classic_01",
            "filler": "wall_filler_solid_01", "roof_edge": "roof_cornice_classic_01",
        },
        "tiers": [
            {"tier_name": "base", "fixed_height_m": 3.6, "height_ratio": 0.5, "inset_m": 0.0, "floor_height_m": 3.6,
             "place_entrance": True, "pilaster_every_n": 0, "add_top_belt": True,
             "main_rhythm": ["bay_residential_std_01"], "side_rhythm": ["bay_residential_std_01"]},
            {"tier_name": "upper", "fixed_height_m": 0.0, "height_ratio": 0.5, "inset_m": 0.0, "floor_height_m": 3.2,
             "place_entrance": False, "pilaster_every_n": 0, "add_top_belt": False,
             "main_rhythm": ["bay_residential_std_01"], "side_rhythm": ["bay_residential_std_01"]},
        ],
    })
    sc = trimesh.Scene()
    sh = assemble_building_shell(
        sc, "bldg_res_furn", _rect(0, 0, 20.0, 12.0), 6.8, g_res, asset_lib, mat_lib,
        build_interior=True, place_furniture=True, glass_alpha=0.13,
    )
    istats = sh["audit"]["interior"]
    assert istats["furniture_items"] > 0
    assert istats["ac_units_interior"] > 0
    gnames = list(sc.geometry.keys())
    assert any("int_furn_ac" in n for n in gnames)
    assert any("int_furn_living" in n or "int_furn_bedroom" in n for n in gnames)
    assert not any("int_furn_studio" in n for n in gnames)  # residential shouldn't put office studios by default


def test_interior_non_rectangular_shapes_stay_inside(tmp_path: Path):
    from shapely.geometry import Point, Polygon

    asset_lib, mat_lib = _make_libs(tmp_path)
    DynGrammar = build_dynamic_grammar_cls(asset_lib, mat_lib)

    shapes = {
        "l_shape": [(0, 0), (20, 0), (20, 7), (10, 7), (10, 16), (0, 16)],
        "trapezoid": [(0, 0), (20, 0), (17, 13), (3, 13)],
        "octagon": [(5, 0), (15, 0), (20, 5), (20, 13), (15, 18), (5, 18), (0, 13), (0, 5)],
    }

    for shape_name, fp in shapes.items():
        base_poly = Polygon(fp)
        allowed = base_poly.buffer(0.05)
        g = DynGrammar.model_validate({
            "building_id": f"b_{shape_name}",
            "building_type": "public",
            "climate_zone": "hot_summer_cold_winter",
            "design_concept": f"{shape_name} interior containment test",
            "material_spec": {
                "wall_pattern": "metal_panel", "wall_mat_id": "mat_metal_panel",
                "base_color_hex": "#DCE2E8", "secondary_color_hex": "#B8C2CC",
                "accent_color_hex": "#45505C", "glass_tint_hex": "#9CC8E2",
                "pattern_scale": 1.0, "mottle_strength": 0.14, "metallic": 0.22, "roughness_base": 0.40,
            },
            "trims": {
                "entrance_door": "door_grand_canopy_01", "pilaster": "pilaster_metal_fin_01",
                "belt_course": "belt_ledge_modern_01", "corner": "corner_metal_dark_01",
                "filler": "wall_filler_solid_01", "roof_edge": "roof_parapet_modern_01",
            },
            "tiers": [
                {"tier_name": "base", "fixed_height_m": 4.0, "height_ratio": 0.5, "inset_m": 0.0, "floor_height_m": 4.0,
                 "place_entrance": True, "pilaster_every_n": 0, "add_top_belt": True,
                 "main_rhythm": ["ground_lobby_glass_01"], "side_rhythm": ["bay_modern_glass_01"]},
                {"tier_name": "upper", "fixed_height_m": 0.0, "height_ratio": 0.5, "inset_m": 0.0, "floor_height_m": 3.6,
                 "place_entrance": False, "pilaster_every_n": 0, "add_top_belt": False,
                 "main_rhythm": ["bay_modern_glass_01"], "side_rhythm": ["bay_modern_glass_01"]},
            ],
        })
        sc = trimesh.Scene()
        sh = assemble_building_shell(
            sc, f"b_{shape_name}", fp, 7.6, g, asset_lib, mat_lib,
            build_interior=True, place_furniture=True, glass_alpha=0.13,
        )
        assert sh["audit"]["interior"]["floors_built"] == 2

        outside_hits = []
        for node_name in sc.graph.nodes_geometry:
            T, gname = sc.graph[node_name]
            if "_int_" not in gname:
                continue
            pts = trimesh.transformations.transform_points(sc.geometry[gname].vertices, T)
            for x, y in pts[:, :2]:
                if not allowed.contains(Point(float(x), float(y))):
                    outside_hits.append((gname, round(float(x), 2), round(float(y), 2)))
                    break
        assert not outside_hits, f"{shape_name} interior leaked outside footprint: {outside_hits[:5]}"


def test_facade_display_and_signboard_thin_scaled_opaque(tmp_path: Path):
    asset_lib, mat_lib = _make_libs(tmp_path)
    DynGrammar = build_dynamic_grammar_cls(asset_lib, mat_lib)
    g = DynGrammar.model_validate({
        "building_id": "b_disp",
        "building_type": "public",
        "climate_zone": "hot_summer_cold_winter",
        "design_concept": "opaque thin display screen test",
        "material_spec": {
            "wall_pattern": "metal_panel", "wall_mat_id": "mat_metal_panel",
            "base_color_hex": "#DCE2E8", "secondary_color_hex": "#B8C2CC",
            "accent_color_hex": "#45505C", "glass_tint_hex": "#9CC8E2",
            "pattern_scale": 1.0, "mottle_strength": 0.14, "metallic": 0.22, "roughness_base": 0.40,
        },
        "trims": {
            "entrance_door": "door_grand_canopy_01", "pilaster": "pilaster_metal_fin_01",
            "belt_course": "belt_ledge_modern_01", "corner": "corner_metal_dark_01",
            "filler": "wall_filler_solid_01", "roof_edge": "roof_parapet_modern_01",
        },
        "tiers": [
            {"tier_name": "podium", "fixed_height_m": 4.5, "height_ratio": 0.4, "inset_m": 0.0, "floor_height_m": 4.5,
             "place_entrance": True, "pilaster_every_n": 0, "add_top_belt": True,
             "main_rhythm": ["ground_lobby_glass_01"], "side_rhythm": ["bay_modern_glass_01"]},
            {"tier_name": "upper", "fixed_height_m": 0.0, "height_ratio": 0.6, "inset_m": 0.0, "floor_height_m": 3.8,
             "place_entrance": False, "pilaster_every_n": 0, "add_top_belt": False,
             "main_rhythm": ["bay_modern_glass_01"], "side_rhythm": ["bay_modern_glass_01"]},
        ],
    })
    layout = FunctionalLayoutPlan.model_validate({
        "layout_concept": "display screen test",
        "roof_type": "flat_modern",
        "extra_entrances": [],
        "facade_attachments": [
            {"attachment_type": "facade_display_screen", "edge_dir": "S", "along_ratio": 0.5, "height_ratio": 0.65},
            {"attachment_type": "vertical_signboard", "edge_dir": "S", "along_ratio": 0.85, "height_ratio": 0.55},
        ],
        "rooftop_features": [],
    })
    sc = trimesh.Scene()
    sh = assemble_building_shell(sc, "b_disp", _rect(0, 0, 18.0, 12.0), 12.1, g, asset_lib, mat_lib, layout=layout, build_interior=True, glass_alpha=0.13)
    apply_functional_layout(sc, "b_disp", _rect(0, 0, 18.0, 12.0), 12.1, g, layout, mat_lib, shell_meta=sh)

    # Confirm display screen & signboard use OPAQUE material (NOT BLEND window glass!)
    glass_mat = sh["mat_bundle"]["glass"][0]
    found_screen = False
    for k, geom in sc.geometry.items():
        if "_func_" not in k:
            continue
        mat = geom.visual.material
        em = getattr(mat, "emissiveFactor", None)
        if em is not None and any(float(x) > 0.01 for x in em):
            found_screen = True
            assert mat is not glass_mat, "Display screen must NOT share window glass material!"
            assert getattr(mat, "alphaMode", "OPAQUE") == "OPAQUE", "Display screen must remain OPAQUE!"
            ext = geom.bounds[1] - geom.bounds[0]
            assert min(ext[0], ext[1]) <= 0.14, f"Display screen should be thin (<=0.14m), got {ext}"
    assert found_screen, "Expected emissive OPAQUE display screen / signboard mesh to be created!"


def test_integrated_core_high_utilization_and_punched_perimeter_walls(tmp_path: Path):
    """Verify integrated core (flush with corridor & rooms), high space utilization,
    and continuous interior perimeter walls with exact window cutouts (solid elsewhere)."""
    from archproto.llm.heuristic import HeuristicBackend

    asset_lib, mat_lib = _make_libs(tmp_path)
    DynGrammar = build_dynamic_grammar_cls(asset_lib, mat_lib)
    hb = HeuristicBackend()

    # 1. Dual-stair + twin-elevator brick office (22m x 16m, 7F)
    gd, ld = hb.build_plan_dict({
        "id": "bldg_int_dual_punched",
        "building_type": "public",
        "height": 28.0,
        "style_preset": "warm_sunlit_brick",
    })
    sc = trimesh.Scene()
    fp = _rect(0.0, 0.0, 22.0, 16.0)
    sh = assemble_building_shell(
        sc, "bldg_int_dual_punched", fp, 28.0,
        DynGrammar.model_validate(gd), asset_lib, mat_lib,
        layout=FunctionalLayoutPlan.model_validate(ld),
        build_interior=True, include_elevator=True, place_furniture=True, glass_alpha=0.13,
    )
    ist = sh["audit"]["interior"]
    irev = sh["audit"]["interior_review"]

    assert ist["core_integrated"] is True
    assert ist["stairs_count"] == 2
    assert ist["elevators_count"] == 2
    assert ist["wall_window_conflicts"] == 0
    assert ist["empty_rooms"] == 0
    assert ist["space_utilization_ratio"] >= 0.92, f"Expected >= 0.92 utilization, got {ist['space_utilization_ratio']}"
    assert ist["perimeter_walls_built"] >= 100
    assert ist["perimeter_window_cutouts"] >= 40
    assert irev["passed"] is True and irev["interior_score"] == 100.0

    # Verify interior perimeter walls exist AND do not block window opening centers at mid-window height
    perim_boxes = []
    for node_name in sc.graph.nodes_geometry:
        T, gname = sc.graph[node_name]
        if "int_perim_wall" not in gname:
            continue
        pts = trimesh.transformations.transform_points(sc.geometry[gname].vertices, T)
        perim_boxes.append((pts.min(axis=0), pts.max(axis=0)))
    assert len(perim_boxes) >= 100

    # Check every recorded window opening on upper tier is actually punched open in interior perimeter walls
    checked_windows = 0
    for tm in sh["tiers"]:
        for f_idx in range(tm["n_floors"]):
            for e in tm["edges"]:
                p0 = e.get("wall_p0", e["p0"])
                edir, out_n = e["edir"], e["out_n"]
                for op in e.get("floor_openings", {}).get(f_idx, []):
                    if op.get("kind") != "window":
                        continue
                    s_mid = 0.5 * (op["s0"] + op["s1"])
                    z_mid = 0.5 * (op["z0"] + op["z1"])
                    if (op["s1"] - op["s0"]) < 0.5 or (op["z1"] - op["z0"]) < 0.5:
                        continue
                    pt_in = p0 + edir * s_mid - out_n * 0.30
                    checked_windows += 1
                    blocked = any(
                        (bmin[0] + 0.02 < pt_in[0] < bmax[0] - 0.02)
                        and (bmin[1] + 0.02 < pt_in[1] < bmax[1] - 0.02)
                        and (bmin[2] + 0.02 < z_mid < bmax[2] - 0.02)
                        for bmin, bmax in perim_boxes
                    )
                    assert not blocked, f"Exterior window center ({pt_in}, z={z_mid}) was blocked by int_perim_wall!"
    assert checked_windows >= 40

