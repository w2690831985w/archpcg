from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml
from shapely.affinity import scale as shp_scale
from shapely.geometry import Polygon, mapping, shape

ORIGIN_X = 352100.0
ORIGIN_Y = 3456200.0
SCALE_FACTOR = 1.8

BACKUP_GJ = Path(r"d:\archpcg\hillside_extracted\input_orig_backup\buildings.geojson")
OUT_DIR = Path(r"d:\archpcg\hillside_extracted\input")
OUT_GJ = OUT_DIR / "buildings.geojson"
OUT_YAML = OUT_DIR / "district.yaml"


def _scale_ring(ring: List[List[float]], sf: float = SCALE_FACTOR) -> List[List[float]]:
    out = [
        [
            round(ORIGIN_X + (x - ORIGIN_X) * sf, 2),
            round(ORIGIN_Y + (y - ORIGIN_Y) * sf, 2),
        ]
        for x, y in ring
    ]
    if out[0] != out[-1]:
        out.append(out[0])
    return out


def _rect_poly(x0: float, y0: float, x1: float, y1: float) -> Dict[str, Any]:
    return {
        "type": "Polygon",
        "coordinates": [[[round(x0, 2), round(y0, 2)], [round(x1, 2), round(y0, 2)], [round(x1, 2), round(y1, 2)], [round(x0, 2), round(y1, 2)], [round(x0, 2), round(y0, 2)]]],
    }


def _make_feature(props: Dict[str, Any], geom: Dict[str, Any]) -> Dict[str, Any]:
    return {"type": "Feature", "properties": props, "geometry": geom}


def build_inputs() -> None:
    orig = json.loads(BACKUP_GJ.read_text(encoding="utf-8"))
    new_features: List[Dict[str, Any]] = []

    # Per-building diversity overrides
    # Categories: R1 (villa/brick), R2 (modern apt/residential), B1 (mall+office),
    #             C1 (hotel+HK neon), C2 (festive flagship+rd_public), H1 (historic arcade)
    overrides: Dict[str, Dict[str, Any]] = {
        # --- Magenta (originally R2 2-3F residential) -> diverse R2 apartments, C1 hotels, C2 flagship, zoned & skybridge ---
        "mag_m1_2f": {
            "building_id": "mag_m1_apt_3f",
            "height": 10.5, "floors": 3, "podium_floors": 0, "landuse": "R2",
            "building_type": "residential", "style_preset": "warm_limestone_culture",
            "roof_type": "flat_modern", "enable_podium": False,
            "interior_typology": "residential", "facade_preset": "historic_street", "facade_density": "low",
        },
        "mag_m2_2f": {
            "building_id": "mag_m2_hotel_4f",
            "height": 15.2, "floors": 4, "podium_floors": 1, "landuse": "C1",
            "building_type": "public", "style_preset": "historic_brick",
            "roof_type": "pitched_gable", "podium_mode": "retail_strip",
            "interior_typology": "hotel", "facade_preset": "hk_neon_street", "facade_density": "high",
            "custom_sign_texts": ["山城茶居", "霓虹冰室", "半島旅館", "夜市老街"],
        },
        "mag_m3_2f": {
            "building_id": "mag_m3_villa_dormer_3f",
            "height": 9.9, "floors": 3, "podium_floors": 0, "landuse": "R1",
            "building_type": "residential", "style_preset": "warm_sunlit_brick",
            "roof_type": "pitched_dormer", "enable_podium": False,
            "interior_typology": "residential", "facade_preset": "historic_street", "facade_density": "low",
        },
        "mag_m4_2f": {
            "building_id": "mag_m4_festive_rd_4f",
            "height": 16.0, "floors": 4, "podium_floors": 1, "landuse": "C2",
            "building_type": "public", "style_preset": "warm_limestone_culture",
            "roof_type": "villa_open_terrace", "podium_mode": "retail_strip",
            "interior_typology": "rd_public", "facade_preset": "festive_luxury", "facade_density": "medium",
            "custom_crown_text": "HILLSIDE ATELIER",
        },
        "mag_m5_2f": {
            "building_id": "mag_m5_gallery_3f",
            "height": 11.4, "floors": 3, "podium_floors": 1, "landuse": "H1",
            "building_type": "public", "style_preset": "warm_sunlit_brick",
            "roof_type": "hipped_classic", "podium_mode": "retail_strip",
            "interior_typology": "hotel", "facade_preset": "historic_street", "facade_density": "medium",
            "corridor": {"corridor_depth_m": 2.2, "corridor_sides": ["S", "E"], "corridor_column_spacing_m": 3.6, "corridor_railing": True, "corridor_open_ends": True},
            "prompt": "3层退进式双侧回廊历史商业建筑，一层骑楼外廊与二层观景廊道",
        },
        "mag_m6_2f": {
            "building_id": "mag_m6_res_retail_5f",
            "height": 17.5, "floors": 5, "podium_floors": 1, "landuse": "R2",
            "building_type": "residential", "style_preset": "warm_limestone_culture",
            "roof_type": "flat_modern", "podium_mode": "retail_strip",
            "interior_typology": "residential", "facade_preset": "commercial_mall", "facade_density": "low",
        },
        "mag_m8_2f": {
            "building_id": "mag_m8_office_corp_5f",
            "height": 20.0, "floors": 5, "podium_floors": 1, "landuse": "B1",
            "building_type": "public", "style_preset": "sunny_modern_cbd",
            "roof_type": "flat_modern", "podium_mode": "retail_strip",
            "interior_typology": "office", "facade_preset": "corporate_landmark", "facade_density": "medium",
            "custom_crown_text": "SUMMIT CORP",
        },
        "mag_m9_2f": {
            "building_id": "mag_m9_cafe_house_2f",
            "height": 7.6, "floors": 2, "podium_floors": 1, "landuse": "H1",
            "building_type": "public", "style_preset": "warm_sunlit_brick",
            "roof_type": "pitched_gable", "podium_mode": "retail_strip",
            "interior_typology": "rd_public", "facade_preset": "historic_street", "facade_density": "low",
        },
        # --- Blue (originally R1 2F residential) -> villas, porches, verandas, courtyard zoned ---
        "blu_b1_2f": {
            "building_id": "blu_b1_porch_villa_2f",
            "height": 7.2, "floors": 2, "podium_floors": 0, "landuse": "R1",
            "building_type": "residential", "style_preset": "warm_sunlit_brick",
            "roof_type": "pitched_gable", "enable_podium": False,
            "interior_typology": "residential", "facade_preset": "historic_street", "facade_density": "low",
            "corridor": {"corridor_depth_m": 2.0, "corridor_sides": ["main"], "corridor_column_spacing_m": 3.4, "corridor_railing": True, "corridor_open_ends": True},
            "prompt": "2层带前门廊砖石坡屋顶别墅，南向开敞门廊与木质栏杆",
        },
        "blu_b2_2f": {
            "building_id": "blu_b2_villa_hip_2f",
            "height": 7.2, "floors": 2, "podium_floors": 0, "landuse": "R1",
            "building_type": "residential", "style_preset": "warm_sunlit_brick",
            "roof_type": "hipped_classic", "enable_podium": False,
            "interior_typology": "residential", "facade_preset": "historic_street", "facade_density": "low",
        },
        "blu_b3_2f": {
            "building_id": "blu_b3_villa_terrace_3f",
            "height": 10.5, "floors": 3, "podium_floors": 0, "landuse": "R1",
            "building_type": "residential", "style_preset": "warm_limestone_culture",
            "roof_type": "villa_open_terrace", "enable_podium": False,
            "interior_typology": "residential", "facade_preset": "festive_luxury", "facade_density": "low",
        },
        "blu_b5_2f": {
            "building_id": "blu_b5_apt_4f",
            "height": 13.8, "floors": 4, "podium_floors": 1, "landuse": "R2",
            "building_type": "residential", "style_preset": "warm_limestone_culture",
            "roof_type": "flat_modern", "podium_mode": "retail_strip",
            "interior_typology": "residential", "facade_preset": "commercial_mall", "facade_density": "low",
        },
        "blu_b6_2f": {
            "building_id": "blu_b6_veranda_3f",
            "height": 10.2, "floors": 3, "podium_floors": 0, "landuse": "R1",
            "building_type": "residential", "style_preset": "warm_sunlit_brick",
            "roof_type": "pitched_dormer", "enable_podium": False,
            "interior_typology": "residential", "facade_preset": "historic_street", "facade_density": "low",
            "corridor": {"corridor_depth_m": 2.1, "corridor_sides": ["S", "N"], "corridor_column_spacing_m": 3.5, "corridor_railing": True, "corridor_open_ends": True},
            "prompt": "3层南北双侧外廊山地住宅，退进式开敞外廊与老虎窗坡屋顶",
        },
        "blu_b7_2f": {
            "building_id": "blu_b7_boutique_hotel_3f",
            "height": 11.6, "floors": 3, "podium_floors": 1, "landuse": "C1",
            "building_type": "public", "style_preset": "clean_industrial",
            "roof_type": "flat_modern", "podium_mode": "retail_strip",
            "interior_typology": "hotel", "facade_preset": "hk_neon_street", "facade_density": "medium",
            "custom_sign_texts": ["半山別院", "雲端珈琲"],
        },
        "blu_b8_2f": {
            "building_id": "blu_b8_rd_pavilion_3f",
            "height": 12.0, "floors": 3, "podium_floors": 1, "landuse": "C2",
            "building_type": "public", "style_preset": "sunny_modern_cbd",
            "roof_type": "villa_open_terrace", "podium_mode": "retail_strip",
            "interior_typology": "rd_public", "facade_preset": "corporate_landmark", "facade_density": "low",
            "custom_crown_text": "LAB PAVILION",
        },
        "blu_b9_2f": {
            "building_id": "blu_b9_villa_gable_2f",
            "height": 7.0, "floors": 2, "podium_floors": 0, "landuse": "R1",
            "building_type": "residential", "style_preset": "warm_sunlit_brick",
            "roof_type": "pitched_gable", "enable_podium": False,
            "interior_typology": "residential", "facade_preset": "historic_street", "facade_density": "low",
        },
        "blu_b10_2f": {
            "building_id": "blu_b10_res_tower_6f",
            "height": 20.5, "floors": 6, "podium_floors": 1, "landuse": "R2",
            "building_type": "residential", "style_preset": "warm_limestone_culture",
            "roof_type": "flat_modern", "podium_mode": "retail_strip",
            "interior_typology": "residential", "facade_preset": "commercial_mall", "facade_density": "low",
        },
        # --- Yellow (originally B1 2-3F public) -> arcade, zoned L, skybridge twins ---
        "yel_y2_2f": {
            "building_id": "yel_y2_arcade_3f",
            "height": 12.0, "floors": 3, "podium_floors": 1, "landuse": "H1",
            "building_type": "public", "style_preset": "historic_brick",
            "roof_type": "hipped_classic", "podium_mode": "retail_strip",
            "interior_typology": "rd_public", "facade_preset": "hk_neon_street", "facade_density": "medium",
            "custom_sign_texts": ["騎樓老字號", "山谷百貨"],
            "corridor": {"corridor_depth_m": 2.4, "corridor_sides": ["S"], "corridor_column_spacing_m": 3.8, "corridor_railing": False, "corridor_open_ends": True},
            "prompt": "3层南向骑楼连廊公共商业建筑，首层退进式开敞柱廊",
        },
    }

    zoned_ids = {"yel_y1_3f", "mag_m7_3f", "blu_b4_2f", "yel_y3_2f", "mag_m10_3f"}

    for feat in orig["features"]:
        bid = feat["properties"]["building_id"]
        ring_scaled = _scale_ring(feat["geometry"]["coordinates"][0], SCALE_FACTOR)
        poly_s = Polygon(ring_scaled)
        minx, miny, maxx, maxy = poly_s.bounds
        w = maxx - minx
        d = maxy - miny

        if bid in zoned_ids:
            if bid == "yel_y1_3f":
                # L-shaped zoned height: low south wing + taller north-west tower
                new_features.append(_make_feature({
                    "building_id": "yel_y1_zoned_l", "bldg_id": "yel_y1_zoned_l",
                    "zone_id": "south_mall_wing", "zone_kind": "solid", "base_z": 0.0,
                    "height": 11.4, "floors": 3, "podium_floors": 2, "landuse": "B1",
                    "building_type": "public", "style_preset": "sunny_modern_cbd",
                    "entrance_side": "S", "roof_type": "flat_modern",
                    "podium_mode": "integrated_mall", "interior_typology": "office",
                    "facade_preset": "commercial_mall", "facade_density": "medium",
                    "custom_crown_text": "VALLEY PLAZA",
                }, _rect_poly(minx, miny, maxx, miny + d * 0.48)))
                new_features.append(_make_feature({
                    "building_id": "yel_y1_zoned_l", "bldg_id": "yel_y1_zoned_l",
                    "zone_id": "west_office_tower", "zone_kind": "solid", "base_z": 0.0,
                    "height": 22.8, "floors": 6, "podium_floors": 2, "landuse": "B1",
                    "building_type": "public", "style_preset": "sunny_modern_cbd",
                    "entrance_side": "S", "roof_type": "flat_modern",
                }, _rect_poly(minx, miny, minx + w * 0.52, maxy)))
            elif bid == "mag_m7_3f":
                # Stepped podium + upper tower (overlapping zone heights)
                new_features.append(_make_feature({
                    "building_id": "mag_m7_zoned_step", "bldg_id": "mag_m7_zoned_step",
                    "zone_id": "low_podium_zone", "zone_kind": "solid", "base_z": 0.0,
                    "height": 10.5, "floors": 3, "podium_floors": 2, "landuse": "C2",
                    "building_type": "public", "style_preset": "warm_limestone_culture",
                    "entrance_side": "S", "roof_type": "villa_open_terrace",
                    "podium_mode": "retail_strip", "interior_typology": "rd_public",
                    "facade_preset": "festive_luxury", "facade_density": "medium",
                    "custom_crown_text": "TERRACE HALL",
                }, _rect_poly(minx, miny, maxx, miny + d * 0.60)))
                new_features.append(_make_feature({
                    "building_id": "mag_m7_zoned_step", "bldg_id": "mag_m7_zoned_step",
                    "zone_id": "high_wing_zone", "zone_kind": "solid", "base_z": 0.0,
                    "height": 18.0, "floors": 5, "podium_floors": 2, "landuse": "C2",
                    "building_type": "public", "style_preset": "warm_limestone_culture",
                    "entrance_side": "S", "roof_type": "flat_modern",
                }, _rect_poly(minx + w * 0.30, miny + d * 0.35, maxx, maxy)))
            elif bid == "blu_b4_2f":
                # U-shaped courtyard: left wing + low middle connector + taller right wing
                w3 = w / 3.0
                new_features.append(_make_feature({
                    "building_id": "blu_b4_zoned_courtyard", "bldg_id": "blu_b4_zoned_courtyard",
                    "zone_id": "left_wing", "zone_kind": "solid", "base_z": 0.0,
                    "height": 14.0, "floors": 4, "podium_floors": 1, "landuse": "R2",
                    "building_type": "residential", "style_preset": "warm_sunlit_brick",
                    "entrance_side": "S", "roof_type": "pitched_gable",
                    "podium_mode": "retail_strip", "interior_typology": "residential",
                    "facade_preset": "historic_street", "facade_density": "low",
                }, _rect_poly(minx, miny, minx + w3, maxy)))
                new_features.append(_make_feature({
                    "building_id": "blu_b4_zoned_courtyard", "bldg_id": "blu_b4_zoned_courtyard",
                    "zone_id": "mid_corridor", "zone_kind": "solid", "base_z": 0.0,
                    "height": 7.6, "floors": 2, "podium_floors": 1, "landuse": "R2",
                    "building_type": "residential", "style_preset": "warm_sunlit_brick",
                    "entrance_side": "S", "roof_type": "flat_modern",
                }, _rect_poly(minx + w3, miny, minx + 2 * w3, miny + d * 0.45)))
                new_features.append(_make_feature({
                    "building_id": "blu_b4_zoned_courtyard", "bldg_id": "blu_b4_zoned_courtyard",
                    "zone_id": "right_wing", "zone_kind": "solid", "base_z": 0.0,
                    "height": 17.5, "floors": 5, "podium_floors": 1, "landuse": "R2",
                    "building_type": "residential", "style_preset": "warm_sunlit_brick",
                    "entrance_side": "S", "roof_type": "hipped_classic",
                }, _rect_poly(minx + 2 * w3, miny, maxx, maxy)))
            elif bid == "yel_y3_2f":
                # Twin towers + high-level skybridge (空中连廊)
                tw = w * 0.36
                new_features.append(_make_feature({
                    "building_id": "yel_y3_skybridge_twins", "bldg_id": "yel_y3_skybridge_twins",
                    "zone_id": "west_tower", "zone_kind": "solid", "base_z": 0.0,
                    "height": 24.0, "floors": 6, "podium_floors": 2, "landuse": "B1",
                    "building_type": "public", "style_preset": "sunny_modern_cbd",
                    "entrance_side": "S", "roof_type": "flat_modern",
                    "podium_mode": "integrated_mall", "interior_typology": "office",
                    "facade_preset": "corporate_landmark", "facade_density": "medium",
                    "custom_crown_text": "SKYBRIDGE TWIN",
                }, _rect_poly(minx, miny, minx + tw, maxy)))
                new_features.append(_make_feature({
                    "building_id": "yel_y3_skybridge_twins", "bldg_id": "yel_y3_skybridge_twins",
                    "zone_id": "east_tower", "zone_kind": "solid", "base_z": 0.0,
                    "height": 20.0, "floors": 5, "podium_floors": 2, "landuse": "B1",
                    "building_type": "public", "style_preset": "sunny_modern_cbd",
                    "entrance_side": "S", "roof_type": "flat_modern",
                }, _rect_poly(maxx - tw, miny, maxx, maxy)))
                new_features.append(_make_feature({
                    "building_id": "yel_y3_skybridge_twins", "bldg_id": "yel_y3_skybridge_twins",
                    "zone_id": "skybridge_link", "zone_kind": "skybridge", "base_z": 12.0,
                    "height": 16.4, "floors": 1, "landuse": "B1",
                    "building_type": "public", "style_preset": "sunny_modern_cbd",
                    "entrance_side": "S", "roof_type": "flat_modern",
                    "zone_color": "#9CC0D8",
                }, _rect_poly(minx + tw - 0.5, miny + d * 0.25, maxx - tw + 0.5, miny + d * 0.72)))
            elif bid == "mag_m10_3f":
                # Staggered pair + skybridge corridor
                tw = w * 0.37
                new_features.append(_make_feature({
                    "building_id": "mag_m10_skybridge_pair", "bldg_id": "mag_m10_skybridge_pair",
                    "zone_id": "west_hotel", "zone_kind": "solid", "base_z": 0.0,
                    "height": 19.0, "floors": 5, "podium_floors": 1, "landuse": "C1",
                    "building_type": "public", "style_preset": "clean_industrial",
                    "entrance_side": "S", "roof_type": "flat_modern",
                    "podium_mode": "retail_strip", "interior_typology": "hotel",
                    "facade_preset": "hk_neon_street", "facade_density": "medium",
                    "custom_sign_texts": ["天橋酒家", "雲廊軒"],
                }, _rect_poly(minx, miny, minx + tw, maxy)))
                new_features.append(_make_feature({
                    "building_id": "mag_m10_skybridge_pair", "bldg_id": "mag_m10_skybridge_pair",
                    "zone_id": "east_hotel", "zone_kind": "solid", "base_z": 0.0,
                    "height": 15.2, "floors": 4, "podium_floors": 1, "landuse": "C1",
                    "building_type": "public", "style_preset": "clean_industrial",
                    "entrance_side": "S", "roof_type": "flat_modern",
                }, _rect_poly(maxx - tw, miny, maxx, maxy)))
                new_features.append(_make_feature({
                    "building_id": "mag_m10_skybridge_pair", "bldg_id": "mag_m10_skybridge_pair",
                    "zone_id": "hotel_skybridge", "zone_kind": "skybridge", "base_z": 7.6,
                    "height": 11.4, "floors": 1, "landuse": "C1",
                    "building_type": "public", "style_preset": "clean_industrial",
                    "entrance_side": "S", "roof_type": "flat_modern",
                    "zone_color": "#B8CFE0",
                }, _rect_poly(minx + tw - 0.5, miny + d * 0.28, maxx - tw + 0.5, miny + d * 0.68)))
            continue

        ov = overrides.get(bid, {})
        design_attrs: Dict[str, Any] = dict(feat["properties"].get("design_attrs") or {})
        if "corridor" in ov:
            design_attrs.update(ov["corridor"])

        props: Dict[str, Any] = {
            "building_id": ov.get("building_id", bid),
            "height": ov.get("height", feat["properties"]["height"]),
            "floors": ov.get("floors", feat["properties"]["floors"]),
            "podium_floors": ov.get("podium_floors", 0),
            "landuse": ov.get("landuse", feat["properties"]["landuse"]),
            "building_type": ov.get("building_type", feat["properties"]["building_type"]),
            "style_preset": ov.get("style_preset", "warm_limestone_culture"),
            "entrance_side": feat["properties"].get("entrance_side", "S"),
            "roof_type": ov.get("roof_type", "flat_modern"),
            "enable_podium": ov.get("enable_podium", True),
            "podium_mode": ov.get("podium_mode", "retail_strip"),
            "interior_typology": ov.get("interior_typology", "auto"),
            "facade_preset": ov.get("facade_preset", "commercial_mall"),
            "facade_density": ov.get("facade_density", "low"),
            "design_attrs": design_attrs,
        }
        if "custom_sign_texts" in ov:
            props["custom_sign_texts"] = ov["custom_sign_texts"]
        if "custom_crown_text" in ov:
            props["custom_crown_text"] = ov["custom_crown_text"]
        if "prompt" in ov:
            props["prompt"] = ov["prompt"]

        new_features.append(_make_feature(props, {"type": "Polygon", "coordinates": [ring_scaled]}))

    fc = {
        "type": "FeatureCollection",
        "name": "hillside_scaled_diverse_buildings",
        "crs": orig.get("crs", {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::32650"}}),
        "features": new_features,
    }
    OUT_GJ.write_text(json.dumps(fc, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build updated district.yaml with diverse archetypes + extensions enabled
    district_cfg: Dict[str, Any] = {
        "spec_version": "1.0",
        "project": {
            "name": "hillside_scaled_diverse",
            "climate_zone": "hot_summer_cold_winter",
            "plan_granularity": "hybrid",
        },
        "inputs": {
            "buildings_gis": "./buildings.geojson",
            "origin_mode": "auto",
        },
        "archetypes": {
            "res_villa_brick": {
                "building_type": "residential",
                "style_preset": "warm_sunlit_brick",
                "variants": 1,
                "prompt": "2-3层等比例放大山地砖石别墅，坡屋顶/老虎窗/四坡顶，部分带开敞前门廊与双侧外廊",
                "need_new": "",
            },
            "res_apt_modern": {
                "building_type": "residential",
                "style_preset": "warm_limestone_culture",
                "variants": 1,
                "prompt": "3-6层现代多层住宅公寓，暖米石材立面，可带社区底商与U形围合高低分区",
                "need_new": "",
            },
            "pub_mall_office": {
                "building_type": "public",
                "style_preset": "sunny_modern_cbd",
                "variants": 1,
                "prompt": "4-6层商业综合体与甲级写字楼，2层贯通中庭大商场裙房，含L形分区高度与双塔空中连廊",
                "need_new": "",
            },
            "pub_hotel_hk": {
                "building_type": "public",
                "style_preset": "historic_brick",
                "variants": 1,
                "prompt": "3-5层精品酒店+沿街底商，港式霓虹悬挑招牌，含双栋空中连廊",
                "need_new": "",
            },
            "pub_festive_rd": {
                "building_type": "public",
                "style_preset": "warm_limestone_culture",
                "variants": 1,
                "prompt": "3-5层研发文化公共建筑，露台退台分区，节庆精品立面装饰",
                "need_new": "",
            },
            "pub_historic_arcade": {
                "building_type": "public",
                "style_preset": "warm_sunlit_brick",
                "variants": 1,
                "prompt": "2-3层历史街区骑楼/双侧回廊商业建筑，首层开敞退进式柱廊",
                "need_new": "",
            },
        },
        "rules": [
            {"match": {"landuse": ["R1"]}, "archetype": "res_villa_brick"},
            {"match": {"landuse": ["R2"]}, "archetype": "res_apt_modern"},
            {"match": {"landuse": ["B1"]}, "archetype": "pub_mall_office"},
            {"match": {"landuse": ["C1"]}, "archetype": "pub_hotel_hk"},
            {"match": {"landuse": ["C2"]}, "archetype": "pub_festive_rd"},
            {"match": {"landuse": ["H1"]}, "archetype": "pub_historic_arcade"},
            {"match": {"default": True}, "archetype": "res_apt_modern"},
        ],
        "extensions": {
            "export_context": True,
            "delegated_slots": {},
        },
        "export": {
            "out_dir": r"D:\archpcg\hillside_extracted\exported_diverse_archproto",
            "split_strategy": "single",
            "add_ground": True,
            "dedup_textures": True,
            "run_acceptance": True,
            "export_both_variants": True,
            "include_elevator": True,
            "place_furniture": True,
            "glass_alpha": 0.18,
        },
    }
    OUT_YAML.write_text(yaml.safe_dump(district_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # Summary
    unique_bids = {f["properties"]["building_id"] for f in new_features}
    print(f"Wrote {len(new_features)} features ({len(unique_bids)} unique buildings) to {OUT_GJ}")
    print(f"Scale factor: {SCALE_FACTOR}x linear ({SCALE_FACTOR**2:.2f}x area)")
    print(f"Zoned/Skybridge features: {sum(1 for f in new_features if f['properties'].get('zone_id'))}")
    print(f"Skybridge links: {sum(1 for f in new_features if f['properties'].get('zone_kind') == 'skybridge')}")
    print(f"Corridor/Porch buildings: {sum(1 for f in new_features if (f['properties'].get('design_attrs') or {}).get('corridor_depth_m', 0) > 0)}")
    print(f"Wrote {OUT_YAML}")


if __name__ == "__main__":
    build_inputs()
