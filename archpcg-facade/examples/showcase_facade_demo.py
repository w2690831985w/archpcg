"""ArchPCG-Facade Milestone 2 Showcase Demo.

Generates a 4-building streetscape demonstrating all core facade presets:
  1. B_HK_01 (Left): Hong Kong high-density neon street (extreme density, vertical + horizontal cantilevers, trusses, AC stacks)
  2. B_HK_02 (Right, across narrow HK street / side-by-side): Second HK neon building with neighbor clearance enforcement
  3. B_MALL_03: Modern Commercial Mall with 90-degree L-corner 3D LED mega-screen, LED contour strips & parametric wave fins
  4. B_HIST_04: Historic commercial arcade with dark wood/gold fascia plaques & warm hanging red lanterns

Exports merged Day & Night Dual-LOD GLBs AND renders Chrome WebGL showcase PNGs.
"""
from __future__ import annotations

import http.server
import json
import socketserver
import subprocess
import threading
import time
from pathlib import Path

import trimesh

from archpcg_contract import LLMConfig, save_blackboard, save_building_context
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


def _rect(x0: float, y0: float, w: float, d: float):
    return [[x0, y0], [x0 + w, y0], [x0 + w, y0 + d], [x0, y0 + d]]


_THREE_VIEWER_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: __BG__; }
  #hud {
    position: fixed; top: 14px; left: 16px; padding: 8px 14px;
    background: rgba(12, 16, 26, 0.78); color: #f8fafc; font: 600 15px/1.4 "Microsoft YaHei", sans-serif;
    border-radius: 8px; border: 1px solid rgba(255,255,255,0.16); z-index: 10;
  }
</style>
<script type="importmap">
{
  "imports": {
    "three": "https://unpkg.com/three@0.164.1/build/three.module.js",
    "three/addons/": "https://unpkg.com/three@0.164.1/examples/jsm/"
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
renderer.toneMappingExposure = isNight ? 1.18 : 1.05;
renderer.outputColorSpace = THREE.SRGBColorSpace;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(isNight ? 0x090d1a : 0xcfe2f3);
scene.fog = new THREE.FogExp2(isNight ? 0x090d1a : 0xcfe2f3, isNight ? 0.0022 : 0.0012);

const camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.2, 800);

if (isNight) {
  scene.add(new THREE.HemisphereLight(0x283a68, 0x161926, 0.72));
  const moon = new THREE.DirectionalLight(0x7aa2ff, 0.75);
  moon.position.set(-40, 80, 50);
  scene.add(moon);
  const streetWarm = new THREE.DirectionalLight(0xff9e64, 0.45);
  streetWarm.position.set(50, 22, 60);
  scene.add(streetWarm);
} else {
  scene.add(new THREE.HemisphereLight(0xf0f6ff, 0x6b7280, 1.05));
  const sun = new THREE.DirectionalLight(0xfff5e4, 1.95);
  sun.position.set(-45, 85, 65);
  scene.add(sun);
  const fill = new THREE.DirectionalLight(0xbcd8ff, 0.55);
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
        m.emissiveIntensity = 1.65;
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


import httpx


def _ensure_local_threejs(cache_dir: Path) -> bool:
    """Download Three.js + GLTFLoader once locally so Chrome headless renders 100% reliably without CDN flakes."""
    t_dir = cache_dir / "_three"
    t_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "three.module.js": "https://unpkg.com/three@0.164.1/build/three.module.js",
        "GLTFLoader.js": "https://unpkg.com/three@0.164.1/examples/jsm/loaders/GLTFLoader.js",
        "BufferGeometryUtils.js": "https://unpkg.com/three@0.164.1/examples/jsm/utils/BufferGeometryUtils.js",
    }
    for fname, url in files.items():
        fp = t_dir / fname
        if fp.exists() and fp.stat().st_size > 2000:
            continue
        try:
            r = httpx.get(url, follow_redirects=True, timeout=20.0)
            r.raise_for_status()
            txt = r.text
            # Patch relative import in GLTFLoader so it resolves locally
            if fname == "GLTFLoader.js":
                txt = txt.replace("../utils/BufferGeometryUtils.js", "./BufferGeometryUtils.js")
            fp.write_text(txt, encoding="utf-8")
        except Exception:
            return False
    return True


def _render_glb_chrome(
    serve_dir: Path,
    glb_rel: str,
    out_png: Path,
    title: str,
    is_night: bool,
    cam_pos: list[float],
    look_at: list[float],
    width: int = 1600,
    height: int = 900,
) -> bool:
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if not chrome.exists():
        return False

    use_local = _ensure_local_threejs(serve_dir)
    html_name = f"_viewer_{out_png.stem}.html"
    html_path = serve_dir / html_name
    html = (
        _THREE_VIEWER_HTML
        .replace("__BG__", "#090d1a" if is_night else "#cfe2f3")
        .replace("__TITLE__", title)
        .replace("__IS_NIGHT__", "true" if is_night else "false")
        .replace("__GLB_URL__", f"/{glb_rel.replace(chr(92), '/')}")
        .replace("__CAM_POS__", json.dumps(cam_pos))
        .replace("__LOOK_AT__", json.dumps(look_at))
    )
    if use_local:
        html = html.replace(
            '"three": "https://unpkg.com/three@0.164.1/build/three.module.js",\n    "three/addons/": "https://unpkg.com/three@0.164.1/examples/jsm/"',
            '"three": "/_three/three.module.js",\n    "three/addons/loaders/": "/_three/"',
        )
    html_path.write_text(html, encoding="utf-8")

    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(serve_dir), **kwargs)

        def log_message(self, format, *args):
            pass

    httpd = socketserver.TCPServer(("127.0.0.1", 0), _QuietHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/{html_name}"
        cmd = [
            str(chrome),
            "--headless=new",
            "--disable-gpu-sandbox",
            "--enable-webgl",
            "--ignore-gpu-blocklist",
            "--virtual-time-budget=12000",
            f"--window-size={width},{height}",
            f"--screenshot={out_png}",
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=40)
        return res.returncode == 0 and out_png.exists() and out_png.stat().st_size > 10_000
    finally:
        httpd.shutdown()
        httpd.server_close()
        html_path.unlink(missing_ok=True)


def main() -> None:
    workspace = Path(r"d:\archpcg")
    out_dir = workspace / "facade_showcase_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = ArchProtoConfig(work_dir=workspace / ".archproto_work")
    cfg.ensure_dirs()
    al = AssetLibrary(cfg.assets_dir, cfg.staging_dir)
    al.init_or_sync(force_rebuild=False)
    ml = MaterialLibrary(cfg.materials_dir, dedup_textures=True)
    ml.init_library()
    backend = HeuristicBackend()

    # 4 buildings along a commercial street (all facing South toward viewer at +Z in glTF Y-up)
    # Note: local Z-up -> glTF Y-up maps (X, Y, Z) -> (X, Z, -Y), so local -Y (South) faces glTF +Z!
    specs = [
        {
            "id": "B_HK_01",
            "fp": _rect(0.0, 0.0, 20.0, 14.0),
            "height": 24.0,
            "style": "historic_brick",
            "preset": "hk_neon_street",
            "density": "extreme",
            "seed": 101,
        },
        {
            "id": "B_HK_02",
            "fp": _rect(24.0, 0.0, 18.0, 14.0),
            "height": 20.0,
            "style": "warm_residential",
            "preset": "hk_neon_street",
            "density": "high",
            "seed": 202,
        },
        {
            "id": "B_MALL_03",
            "fp": _rect(48.0, 0.0, 26.0, 16.0),
            "height": 26.0,
            "style": "sunny_modern_cbd",
            "preset": "commercial_mall",
            "density": "high",
            "seed": 303,
        },
        {
            "id": "B_HIST_04",
            "fp": _rect(80.0, 0.0, 18.0, 13.0),
            "height": 14.0,
            "style": "historic_brick",
            "preset": "historic_street",
            "density": "high",
            "seed": 404,
            "custom_signs": None,
            "custom_crown": None,
        },
        {
            "id": "B_FESTIVE_05",
            "fp": _rect(104.0, 0.0, 22.0, 14.0),
            "height": 18.0,
            "style": "historic_brick",
            "preset": "festive_luxury",
            "density": "high",
            "seed": 505,
            "custom_signs": ["星空旗艦店", "法式精品館", "冬日盛典"],
            "custom_crown": "STAR MAISON",
        },
    ]

    all_fps = {s["id"]: s["fp"] for s in specs}
    # Add an opposite street edge across a 10m road south of B_HK_01/02 so neighbor clearance is realistic
    all_fps["OPP_STREET_BLOCK"] = _rect(0.0, -22.0, 42.0, 12.0)

    base_scene = trimesh.Scene()
    overlay_scenes = []
    facade_pipe = FacadePipeline(llm_config=LLMConfig(mode="cpu_only"))
    summaries = []

    for s in specs:
        case = {
            "id": s["id"],
            "footprint": s["fp"],
            "height": s["height"],
            "building_type": "public",
            "climate_zone": "hot_summer_cold_winter",
            "style_preset": s["style"],
        }
        g_raw, l_raw, _ = plan_building_bundle(case, backend, al, ml)
        g_fin, l_fin, cctx, pctx = run_dual_review_pipeline_v6(
            g_raw, l_raw, s["fp"], s["height"],
            building_type="public", climate_zone="hot_summer_cold_winter",
            mat_catalog_map=ml.catalog_map,
        )
        meta = assemble_building_shell(
            base_scene, s["id"], s["fp"], s["height"], g_fin, al, ml,
            seed=s["seed"], layout=l_fin, compliance_ctx=cctx,
            preferred_entrance_side="S",
            delegated_slots={"facade_decor": "archpcg-facade"},
        )
        apply_functional_layout(
            base_scene, s["id"], s["fp"], s["height"], g_fin, l_fin, ml,
            shell_meta=meta, plausibility_ctx=pctx,
        )
        neighbors = {k: v for k, v in all_fps.items() if k != s["id"]}
        ctx = export_building_context(
            meta, s["id"], s["fp"], g_fin, l_fin,
            neighbor_footprints=neighbors, style_preset=s["style"], seed=s["seed"],
        )
        _, bb = init_building_blackboard(ctx)
        save_building_context(ctx, out_dir / "context" / f"{s['id']}.json")

        sc_fac, bundle, bb_out, _ = facade_pipe.run(
            ctx,
            blackboard=bb,
            preset=s["preset"],
            density=s["density"],
            custom_sign_texts=s.get("custom_signs"),
            custom_crown_text=s.get("custom_crown"),
            lighting_mode="both",
            out_dir=out_dir / "overlays",
            save_updated_blackboard=out_dir / "blackboard" / f"{s['id']}.json",
        )
        overlay_scenes.append(sc_fac)
        summaries.append(bundle.audit.model_dump())
        print(
            f"  [OK={bundle.audit.passed}] {s['id']} ({s['preset']}): "
            f"placed={bundle.audit.metrics['attachments_placed']}, "
            f"mounts={bundle.audit.metrics['total_mount_points_checked']} (bad={bundle.audit.metrics['bad_mount_points']}), "
            f"rescue_overlaps={bundle.audit.metrics['fire_rescue_overlaps']}"
        )

    merged_res = merge_overlays_and_export_dual_lod(
        base_scene,
        overlay_scenes,
        out_dir=out_dir,
        tile_id="facade_showcase",
        local_bounds_xy=[0.0, 0.0, 126.0, 16.0],
        mat_lib=ml,
        lighting_mode="both",
        add_ground=True,
        use_gltfpack=False,
    )
    (out_dir / "facade_summary.json").write_text(
        json.dumps({"buildings": summaries, "export": merged_res}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Render Day + Night full 5-building streetscape + Festive Luxury Close-up (Day & Night)
    renders = [
        (
            "tiles_hq/facade_showcase_day.glb",
            out_dir / "showcase_facade_day.png",
            "ArchPCG-Facade M2 (DAY) — HK Neon | Commercial Mall | Historic | Festive Luxury Flagship",
            False,
            [63.0, 30.0, 108.0],
            [63.0, 11.0, -4.0],
        ),
        (
            "tiles_hq/facade_showcase_night.glb",
            out_dir / "showcase_facade_night.png",
            "ArchPCG-Facade M2 (NIGHT) — HK Neon | 3D LED Screens | Lanterns | Star Medallion & Icicle Lights",
            True,
            [63.0, 30.0, 108.0],
            [63.0, 11.0, -4.0],
        ),
        (
            "tiles_hq/facade_showcase_night.glb",
            out_dir / "showcase_festive_luxury_night.png",
            "Close-up (NIGHT): Festive Luxury — Star Medallion + Window Bauble Planters + Icicle Curtain + Custom Text",
            True,
            [118.0, 13.0, 26.0],
            [115.0, 9.5, -4.0],
        ),
        (
            "tiles_hq/facade_showcase_day.glb",
            out_dir / "showcase_festive_luxury_day.png",
            "Close-up (DAY): Festive Luxury — Window Planters (Greenery + Red Baubles) + Medallion + Custom Text Banners",
            False,
            [118.0, 13.0, 26.0],
            [115.0, 9.5, -4.0],
        ),
    ]
    for glb_rel, png_p, title, is_night, cam, tgt in renders:
        ok = _render_glb_chrome(out_dir, glb_rel, png_p, title, is_night, cam, tgt)
        print(f"  Render {png_p.name}: {'OK' if ok else 'FAILED'}")


if __name__ == "__main__":
    main()
