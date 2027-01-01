from __future__ import annotations

import http.server
import json
import socketserver
import subprocess
import threading
from pathlib import Path

import httpx

from archpcg_contract import LLMConfig
from archpcg_orchestrator import ArchPCGOrchestrator, BuildingTaskSpec, DistrictOrchestratorConfig


_VIEWER_HTML = r"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><style>
body { margin: 0; overflow: hidden; background: __BG__; }
#lbl { position: fixed; top: 14px; left: 16px; padding: 7px 14px; border-radius: 8px;
       background: rgba(12,16,26,0.82); color: #fff; font: 600 15px/1.3 "Segoe UI", sans-serif; z-index: 10; }
</style></head>
<body>
<div id="lbl">__TITLE__</div>
<script type="importmap">
{ "imports": { "three": "/_three/three.module.js" } }
</script>
<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from '/_three/GLTFLoader.js';

const W = 1600, H = 900;
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setSize(W, H);
renderer.setPixelRatio(1);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = __IS_NIGHT__ ? 1.18 : 1.06;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color('__BG__');

const isNight = __IS_NIGHT__;
scene.add(new THREE.HemisphereLight(isNight ? 0x263452 : 0xddeeff, isNight ? 0x10131e : 0x5c6470, isNight ? 0.55 : 1.15));
const sun = new THREE.DirectionalLight(isNight ? 0x7aa2f7 : 0xfff8eb, isNight ? 0.45 : 1.85);
sun.position.set(55, 85, 70);
scene.add(sun);
const fill = new THREE.DirectionalLight(isNight ? 0x3b4d7a : 0xb8d4f4, isNight ? 0.35 : 0.60);
fill.position.set(-45, 35, -35);
scene.add(fill);

const cam = new THREE.PerspectiveCamera(40, W / H, 0.2, 600);
cam.position.set(...__CAM_POS__);
cam.lookAt(...__LOOK_AT__);

const loader = new GLTFLoader();
loader.load('__GLB_URL__', (gltf) => {
  scene.add(gltf.scene);
  renderer.render(scene, cam);
  setTimeout(() => renderer.render(scene, cam), 300);
});
</script>
</body>
</html>
"""


def _ensure_local_threejs(serve_dir: Path) -> None:
    tdir = serve_dir / "_three"
    tdir.mkdir(parents=True, exist_ok=True)
    # Reuse cached three.js from podium_showcase_out if present
    src_cache = Path(r"d:\archpcg\podium_showcase_out\_three")
    for fname in ("three.module.js", "GLTFLoader.js", "BufferGeometryUtils.js"):
        fp = tdir / fname
        if fp.exists() and fp.stat().st_size > 1000:
            continue
        if (src_cache / fname).exists():
            fp.write_bytes((src_cache / fname).read_bytes())
            continue
        urls = {
            "three.module.js": "https://unpkg.com/three@0.160.0/build/three.module.js",
            "GLTFLoader.js": "https://unpkg.com/three@0.160.0/examples/jsm/loaders/GLTFLoader.js",
            "BufferGeometryUtils.js": "https://unpkg.com/three@0.160.0/examples/jsm/utils/BufferGeometryUtils.js",
        }
        r = httpx.get(urls[fname], follow_redirects=True, timeout=20.0)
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
        .replace("__BG__", "#090d1a" if is_night else "#d6e7f7")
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
        for budget in (24000, 38000):
            cmd = [
                str(chrome), "--headless=new", "--disable-gpu-sandbox", "--enable-webgl",
                "--ignore-gpu-blocklist", f"--virtual-time-budget={budget}",
                "--window-size=1600,900", f"--screenshot={out_png}",
                f"http://127.0.0.1:{port}/{html_name}",
            ]
            res = subprocess.run(cmd, capture_output=True, timeout=70)
            if res.returncode == 0 and out_png.exists() and out_png.stat().st_size > 50_000:
                return True
        return out_png.exists() and out_png.stat().st_size > 15_000
    finally:
        httpd.shutdown()
        httpd.server_close()
        html_path.unlink(missing_ok=True)


def main() -> None:
    workspace = Path(r"d:\archpcg")
    out_dir = workspace / "ecosystem_showcase_out"
    orch = ArchPCGOrchestrator(work_dir=workspace / ".archproto_work", llm_config=LLMConfig(mode="cpu_only"))

    cfg = DistrictOrchestratorConfig(
        tile_id="ecosystem_flagship",
        lighting_mode="both",
        add_ground=True,
        buildings=[
            BuildingTaskSpec(
                id="B_OFFICE_TOWER",
                footprint=[[0.0, 0.0], [28.0, 0.0], [28.0, 16.0], [0.0, 16.0]],
                height=24.0,
                building_type="public",
                style_preset="sunny_modern_cbd",
                podium_floors=1,
                podium_mode="retail_strip",
                custom_shops=[
                    {"brand_name": "ATELIER 服飾", "brand_subtitle": "MODERN FASHION", "shop_type": "fashion", "primary_color_hex": "#18181B", "accent_color_hex": "#E5C287", "width_weight": 1.25},
                    {"brand_name": "一蘭拉麵館", "brand_subtitle": "OPEN KITCHEN", "shop_type": "restaurant", "primary_color_hex": "#3B1518", "accent_color_hex": "#F59E0B", "width_weight": 1.20},
                    {"brand_name": "NOVA 數碼館", "brand_subtitle": "TECH FLAGSHIP", "shop_type": "tech_store", "primary_color_hex": "#0F172A", "accent_color_hex": "#38BDF8", "width_weight": 1.15},
                    {"brand_name": "星辰咖啡館", "brand_subtitle": "ARTISAN COFFEE", "shop_type": "cafe", "primary_color_hex": "#1B2E26", "accent_color_hex": "#E6C78A", "outdoor_seating": True, "width_weight": 1.15},
                ],
                interior_typology="office",
                glass_alpha_override=0.20,
                facade_preset="commercial_mall",
                facade_density="low",
                custom_crown_text="SKYLINE HQ",
                seed=101,
            ),
            BuildingTaskSpec(
                id="B_MALL_RESIDENCE",
                footprint=[[36.0, 0.0], [70.0, 0.0], [70.0, 22.0], [36.0, 22.0]],
                height=24.0,
                building_type="public",
                style_preset="sunny_modern_cbd",
                podium_floors=2,
                podium_mode="integrated_mall",
                interior_typology="residential",
                glass_alpha_override=0.20,
                facade_preset="commercial_mall",
                facade_density="low",
                custom_crown_text="GRAND PLAZA",
                seed=202,
            ),
        ],
    )

    rep = orch.run_district(cfg, out_dir=out_dir)
    print(f"Ecosystem DAG passed={rep.passed}")
    for b in rep.buildings:
        print(f"  [{b.building_id}] passed={b.passed} podium={b.metrics_by_stage['archpcg-podium']['min_edge_coverage_pct']}% interior_floors={b.metrics_by_stage['archpcg-interior']['floors_solved']} rooms={b.metrics_by_stage['archpcg-interior']['total_rooms']} shaft_drift={b.metrics_by_stage['archpcg-interior']['max_shaft_drift_m']}m facade_bad={b.metrics_by_stage['archpcg-facade']['bad_mount_points']}")

    renders = [
        (
            "tiles_hq/ecosystem_flagship_day.glb",
            out_dir / "showcase_eco_overview_day.png",
            "Full ArchPCG Ecosystem (DAY) - Left: 6F Office Tower + Retail | Right: 2F Mall + 4F Apartments",
            False,
            [35.0, 24.0, 74.0],
            [35.0, 11.0, -8.0],
        ),
        (
            "tiles_hq/ecosystem_flagship_night.glb",
            out_dir / "showcase_eco_overview_night.png",
            "Full ArchPCG Ecosystem (NIGHT) - Randomized Lit Rooms, Retail Glow, Mall Atrium & Facade Signs",
            True,
            [35.0, 24.0, 74.0],
            [35.0, 11.0, -8.0],
        ),
        (
            "tiles_hq/ecosystem_flagship_night.glb",
            out_dir / "showcase_eco_office_closeup_night.png",
            "Close-up (NIGHT): 6F Office Interiors (Desks, Glass Meeting Rooms) + 1F Retail Strip + Facade",
            True,
            [14.0, 13.5, 29.0],
            [14.0, 10.5, -4.0],
        ),
        (
            "tiles_hq/ecosystem_flagship_day.glb",
            out_dir / "showcase_eco_mall_res_day.png",
            "Close-up (DAY): 2F Integrated Mall (Atrium/Escalators) + Upper Residential Units + Aligned Cores",
            False,
            [53.0, 15.0, 32.0],
            [53.0, 10.5, -8.0],
        ),
    ]
    for glb_rel, png_p, title, is_night, cam, tgt in renders:
        ok = _render_chrome(out_dir, glb_rel, png_p, title, is_night, cam, tgt)
        print(f"  Render {png_p.name}: {'OK' if ok else 'FAILED'} ({png_p.stat().st_size if png_p.exists() else 0} bytes)")


if __name__ == "__main__":
    main()
