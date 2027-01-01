"""ArchPCG-Podium Milestone 3 Showcase Demo.

Demonstrates both core podium modes seamlessly mounted back onto ArchProto buildings AND linked with archpcg-facade:
  1. B_STRIP_01 (Left): Street-Front Retail Strip (custom 4-shop repartition: Cafe, Ramen, 24H Mart, Bakery)
     with outdoor seating, warm shop interiors, 100% seam-sealed storefront replacement & 1-to-1 archpcg-facade signage!
  2. B_MALL_02 (Right): 3-Floor Integrated Shopping Mall with punched multi-story atrium, 30-degree scissor escalators,
     central sculpture plaza, glass balustrades, inline glass shops, skylight & commercial facade LED strips!
"""
from __future__ import annotations

import http.server
import json
import socketserver
import subprocess
import threading
from pathlib import Path

import httpx
import trimesh

from archpcg_contract import LLMConfig, save_blackboard, save_building_context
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


def _rect(x0: float, y0: float, w: float, d: float):
    return [[x0, y0], [x0 + w, y0], [x0 + w, y0 + d], [x0, y0 + d]]


_VIEWER_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: __BG__; }
  #hud {
    position: fixed; top: 14px; left: 16px; padding: 8px 14px;
    background: rgba(12, 16, 26, 0.80); color: #f8fafc; font: 600 15px/1.4 "Microsoft YaHei", sans-serif;
    border-radius: 8px; border: 1px solid rgba(255,255,255,0.16); z-index: 10;
  }
</style>
<script type="importmap">
{
  "imports": {
    "three": "/_three/three.module.js",
    "three/addons/loaders/": "/_three/"
  }
}
</script>
</head>
<body>
<div id="hud">__TITLE__</div>
<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const isNight = __IS_NIGHT__;
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = isNight ? 1.22 : 1.05;
renderer.outputColorSpace = THREE.SRGBColorSpace;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(isNight ? 0x0a0f1d : 0xd4e6f6);
const camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.2, 800);

if (isNight) {
  scene.add(new THREE.HemisphereLight(0x304478, 0x1a1e2c, 0.80));
  const moon = new THREE.DirectionalLight(0x88b0ff, 0.72);
  moon.position.set(-40, 80, 50);
  scene.add(moon);
  const warm = new THREE.DirectionalLight(0xffb878, 0.55);
  warm.position.set(50, 20, 60);
  scene.add(warm);
} else {
  scene.add(new THREE.HemisphereLight(0xf2f7ff, 0x707885, 1.08));
  const sun = new THREE.DirectionalLight(0xfff5e4, 1.95);
  sun.position.set(-45, 85, 65);
  scene.add(sun);
  const fill = new THREE.DirectionalLight(0xc2dcff, 0.55);
  fill.position.set(60, 40, -40);
  scene.add(fill);
}

const loader = new GLTFLoader();
loader.load('__GLB_URL__', (gltf) => {
  const root = gltf.scene;
  root.traverse((obj) => {
    if (obj.isMesh && obj.material) {
      const m = obj.material;
      if (isNight && m.emissive && (m.emissive.r + m.emissive.g + m.emissive.b > 0.05)) {
        m.emissiveIntensity = 1.60;
      }
    }
  });
  scene.add(root);
  const camPos = __CAM_POS__;
  const lookAt = __LOOK_AT__;
  camera.position.set(camPos[0], camPos[1], camPos[2]);
  camera.lookAt(lookAt[0], lookAt[1], lookAt[2]);
  renderer.render(scene, camera);
  document.title = 'RENDER_DONE';
});
</script>
</body>
</html>
"""


def _ensure_local_threejs(serve_dir: Path) -> None:
    t_dir = serve_dir / "_three"
    t_dir.mkdir(parents=True, exist_ok=True)
    # Reuse cached three.js from facade_showcase_out if already downloaded
    cached_src = Path(r"d:\archpcg\facade_showcase_out\_three")
    files = {
        "three.module.js": "https://unpkg.com/three@0.164.1/build/three.module.js",
        "GLTFLoader.js": "https://unpkg.com/three@0.164.1/examples/jsm/loaders/GLTFLoader.js",
        "BufferGeometryUtils.js": "https://unpkg.com/three@0.164.1/examples/jsm/utils/BufferGeometryUtils.js",
    }
    for fname, url in files.items():
        fp = t_dir / fname
        if fp.exists() and fp.stat().st_size > 2000:
            continue
        if (cached_src / fname).exists():
            fp.write_text((cached_src / fname).read_text(encoding="utf-8"), encoding="utf-8")
            continue
        r = httpx.get(url, follow_redirects=True, timeout=20.0)
        r.raise_for_status()
        txt = r.text
        if fname == "GLTFLoader.js":
            txt = txt.replace("../utils/BufferGeometryUtils.js", "./BufferGeometryUtils.js")
        fp.write_text(txt, encoding="utf-8")


def _render_chrome(serve_dir: Path, glb_rel: str, out_png: Path, title: str, is_night: bool, cam: list[float], tgt: list[float]) -> bool:
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if not chrome.exists():
        return False
    _ensure_local_threejs(serve_dir)
    html_name = f"_v_{out_png.stem}.html"
    html_path = serve_dir / html_name
    html = (
        _VIEWER_HTML
        .replace("__BG__", "#0a0f1d" if is_night else "#d4e6f6")
        .replace("__TITLE__", title)
        .replace("__IS_NIGHT__", "true" if is_night else "false")
        .replace("__GLB_URL__", f"/{glb_rel.replace(chr(92), '/')}")
        .replace("__CAM_POS__", json.dumps(cam))
        .replace("__LOOK_AT__", json.dumps(tgt))
    )
    html_path.write_text(html, encoding="utf-8")

    class _H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(serve_dir), **kwargs)

        def log_message(self, format, *args):
            pass

    httpd = socketserver.TCPServer(("127.0.0.1", 0), _H)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        for budget in (20000, 32000):
            cmd = [
                str(chrome), "--headless=new", "--disable-gpu-sandbox", "--enable-webgl",
                "--ignore-gpu-blocklist", f"--virtual-time-budget={budget}",
                "--window-size=1600,900", f"--screenshot={out_png}",
                f"http://127.0.0.1:{port}/{html_name}",
            ]
            res = subprocess.run(cmd, capture_output=True, timeout=60)
            if res.returncode == 0 and out_png.exists() and out_png.stat().st_size > 45_000:
                return True
        return out_png.exists() and out_png.stat().st_size > 10_000
    finally:
        httpd.shutdown()
        httpd.server_close()
        html_path.unlink(missing_ok=True)


def main() -> None:
    workspace = Path(r"d:\archpcg")
    out_dir = workspace / "podium_showcase_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = ArchProtoConfig(work_dir=workspace / ".archproto_work")
    cfg.ensure_dirs()
    al = AssetLibrary(cfg.assets_dir, cfg.staging_dir)
    al.init_or_sync(force_rebuild=False)
    ml = MaterialLibrary(cfg.materials_dir, dedup_textures=True)
    ml.init_library()
    backend = HeuristicBackend()

    pod_pipe = PodiumPipeline(llm_config=LLMConfig(mode="cpu_only"))
    fac_pipe = FacadePipeline(llm_config=LLMConfig(mode="cpu_only"))

    delegated = {"podium_facade": "archpcg-podium", "podium_interior": "archpcg-podium", "facade_decor": "archpcg-facade"}
    base_scene = trimesh.Scene()
    overlays = []

    # 1. Building 1: Street-Front Retail Strip + 1-to-1 Facade Signage Linkage
    fp1 = _rect(0.0, 0.0, 28.0, 15.0)
    case1 = {"id": "B_STRIP_01", "footprint": fp1, "height": 18.0, "building_type": "public", "climate_zone": "hot_summer_cold_winter", "style_preset": "historic_brick"}
    g1_raw, l1_raw, _ = plan_building_bundle(case1, backend, al, ml, fixed_attrs={"podium_floors": 1})
    g1, l1, cctx1, pctx1 = run_dual_review_pipeline_v6(
        g1_raw, l1_raw, fp1, 18.0, building_type="public", climate_zone="hot_summer_cold_winter",
        fixed_attrs={"podium_floors": 1}, mat_catalog_map=ml.catalog_map,
    )
    meta1 = assemble_building_shell(
        base_scene, "B_STRIP_01", fp1, 18.0, g1, al, ml, seed=101, layout=l1, compliance_ctx=cctx1,
        preferred_entrance_side="S", delegated_slots=delegated,
    )
    apply_functional_layout(base_scene, "B_STRIP_01", fp1, 18.0, g1, l1, ml, shell_meta=meta1, plausibility_ctx=pctx1)
    ctx1 = export_building_context(meta1, "B_STRIP_01", fp1, g1, l1, style_preset="historic_brick", seed=101)
    _, bb1 = init_building_blackboard(ctx1)
    save_building_context(ctx1, out_dir / "context" / "B_STRIP_01.json")

    custom_shops = [
        {"brand_name": "ATELIER 服飾", "brand_subtitle": "MODERN FASHION", "shop_type": "fashion", "primary_color_hex": "#18181B", "accent_color_hex": "#E5C287", "width_weight": 1.25},
        {"brand_name": "一蘭拉麵館", "brand_subtitle": "OPEN KITCHEN", "shop_type": "restaurant", "primary_color_hex": "#3B1518", "accent_color_hex": "#F59E0B", "width_weight": 1.20},
        {"brand_name": "NOVA 數碼館", "brand_subtitle": "TECH FLAGSHIP", "shop_type": "tech_store", "primary_color_hex": "#0F172A", "accent_color_hex": "#38BDF8", "width_weight": 1.10},
        {"brand_name": "星辰咖啡館", "brand_subtitle": "ARTISAN COFFEE", "shop_type": "cafe", "primary_color_hex": "#1B2E26", "accent_color_hex": "#E6C78A", "outdoor_seating": True, "width_weight": 1.15},
    ]
    sc_pod1, pod_b1, bb1, _, _ = pod_pipe.run(
        ctx1, blackboard=bb1, mode="retail_strip", custom_shops=custom_shops, lighting_mode="both", out_dir=out_dir / "overlays",
    )
    sc_fac1, fac_b1, bb1, _ = fac_pipe.run(
        ctx1, blackboard=bb1, preset="commercial_mall", density="low", lighting_mode="both", out_dir=out_dir / "overlays",
        save_updated_blackboard=out_dir / "blackboard" / "B_STRIP_01.json",
    )
    overlays.extend([sc_pod1, sc_fac1])
    print(f"  [STRIP] podium OK={pod_b1.audit.passed} cov={pod_b1.audit.metrics['min_edge_coverage_pct']}% z_err={pod_b1.audit.metrics['max_z_err_mm']}mm | facade OK={fac_b1.audit.passed} bad_mounts={fac_b1.audit.metrics['bad_mount_points']}")

    # 2. Building 2: 3-Floor Integrated Shopping Mall with Punched Atrium + Escalators!
    fp2 = _rect(36.0, 0.0, 34.0, 22.0)
    case2 = {"id": "B_MALL_02", "footprint": fp2, "height": 15.0, "building_type": "public", "climate_zone": "hot_summer_cold_winter", "style_preset": "sunny_modern_cbd"}
    g2_raw, l2_raw, _ = plan_building_bundle(case2, backend, al, ml, fixed_attrs={"podium_floors": 3})
    g2, l2, cctx2, pctx2 = run_dual_review_pipeline_v6(
        g2_raw, l2_raw, fp2, 15.0, building_type="public", climate_zone="hot_summer_cold_winter",
        fixed_attrs={"podium_floors": 3}, mat_catalog_map=ml.catalog_map,
    )
    # First pass to extract context & plan mall atrium slab_voids
    tmp_sc2 = trimesh.Scene()
    meta2_pre = assemble_building_shell(
        tmp_sc2, "B_MALL_02", fp2, 15.0, g2, al, ml, seed=202, layout=l2, compliance_ctx=cctx2,
        preferred_entrance_side="S", delegated_slots=delegated,
    )
    ctx2 = export_building_context(meta2_pre, "B_MALL_02", fp2, g2, l2, style_preset="sunny_modern_cbd", seed=202)
    _, bb2 = init_building_blackboard(ctx2)
    save_building_context(ctx2, out_dir / "context" / "B_MALL_02.json")

    sc_pod2, pod_b2, bb2, _, mall2 = pod_pipe.run(
        ctx2, blackboard=bb2, mode="integrated_mall", lighting_mode="both", out_dir=out_dir / "overlays",
    )
    # Re-assemble B_MALL_02 base shell WITH bb2.shell_patch so real 2F & 3F atrium voids are punched in the slabs!
    meta2 = assemble_building_shell(
        base_scene, "B_MALL_02", fp2, 15.0, g2, al, ml, seed=202, layout=l2, compliance_ctx=cctx2,
        preferred_entrance_side="S", delegated_slots=delegated, shell_patch=bb2.shell_patch,
    )
    apply_functional_layout(base_scene, "B_MALL_02", fp2, 15.0, g2, l2, ml, shell_meta=meta2, plausibility_ctx=pctx2)
    sc_fac2, fac_b2, bb2, _ = fac_pipe.run(
        ctx2, blackboard=bb2, preset="commercial_mall", density="low",
        custom_crown_text="GRAND MALL", lighting_mode="both", out_dir=out_dir / "overlays",
        save_updated_blackboard=out_dir / "blackboard" / "B_MALL_02.json",
    )
    overlays.extend([sc_pod2, sc_fac2])
    print(
        f"  [MALL ] podium OK={pod_b2.audit.passed} cov={pod_b2.audit.metrics['min_edge_coverage_pct']}% "
        f"escalators={pod_b2.audit.metrics['escalators_placed']} inline={pod_b2.audit.metrics['mall_inline_shops']} "
        f"islands_360={pod_b2.audit.metrics['mall_island_shops_360']} open_360={pod_b2.audit.metrics['open_360_shops']} "
        f"corner_2side={pod_b2.audit.metrics['corner_two_side_shops']} | facade OK={fac_b2.audit.passed}"
    )

    merge_overlays_and_export_dual_lod(
        base_scene, overlays, out_dir=out_dir, tile_id="podium_showcase",
        local_bounds_xy=[0.0, 0.0, 70.0, 22.0], mat_lib=ml, lighting_mode="both", add_ground=True, use_gltfpack=False,
    )

    renders = [
        (
            "tiles_hq/podium_showcase_day.glb",
            out_dir / "showcase_podium_overview_day.png",
            "ArchPCG-Podium M3 (DAY) — Left: Retail Strip + 1-to-1 Facade Signs | Right: 3F Integrated Mall + Atrium",
            False,
            [35.0, 22.0, 68.0],
            [35.0, 7.5, -8.0],
        ),
        (
            "tiles_hq/podium_showcase_night.glb",
            out_dir / "showcase_podium_strip_closeup_night.png",
            "Close-up (NIGHT): Street-Front Retail Strip — Seamless Storefronts + Corner 2-Side Open + Modern Props",
            True,
            [14.0, 5.2, 22.0],
            [14.0, 3.2, -4.0],
        ),
        (
            "tiles_hq/podium_showcase_day.glb",
            out_dir / "showcase_podium_mall_closeup_day.png",
            "Close-up (DAY): 3F Shopping Mall — Dense Mixed Props, 360° Open Islands & 2-Side Corner Shops",
            False,
            [53.0, 14.0, 26.0],
            [53.0, 6.5, -10.0],
        ),
        (
            "tiles_hq/podium_showcase_night.glb",
            out_dir / "showcase_podium_mall_closeup_night.png",
            "Close-up (NIGHT): 3F Shopping Mall — Dense Mixed Props, 360° Open Islands & 2-Side Corner Shops",
            True,
            [53.0, 14.0, 26.0],
            [53.0, 6.5, -10.0],
        ),
        (
            "tiles_hq/podium_showcase_night.glb",
            out_dir / "showcase_podium_mall_corner_night.png",
            "Corner Oblique (NIGHT): 2-Side Open Building Corner Shops + 360° Concourse & Atrium Island Boutiques",
            True,
            [79.0, 10.5, 19.0],
            [57.0, 4.8, -8.0],
        ),
    ]
    for glb_rel, png_p, title, is_night, cam, tgt in renders:
        ok = _render_chrome(out_dir, glb_rel, png_p, title, is_night, cam, tgt)
        print(f"  Render {png_p.name}: {'OK' if ok else 'FAILED'}")


if __name__ == "__main__":
    main()
