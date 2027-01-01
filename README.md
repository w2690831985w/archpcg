# ArchPCG — Full-Stack Procedural Architecture Ecosystem

[English](#archpcg--full-stack-procedural-architecture-ecosystem) | [中文](#archpcg--全栈程序化建筑生态)

Unified monorepo combining **ArchProto V6.5** with four modular extension packages and a unified DAG orchestrator for end-to-end procedural buildings (base shell, zoned heights, elevated skybridges, recessed porches/verandas/arcades, commercial podiums, per-floor interiors, facade decorations, and Dual-LOD Day/Night glTF export).

> Detailed architecture, IR contracts, and integration guide live in [`docs/EXTENSION_ARCHITECTURE_PLAN.md`](docs/EXTENSION_ARCHITECTURE_PLAN.md).

## Showcase Gallery

All images below are rendered from exported HQ Dual-LOD GLBs in headless Chrome WebGL (`1600×900`).

### 1. 23-Building Diverse Hillside District (`examples/hillside_diverse`)

End-to-end run of `hillside_full_23_diverse` across **6 building archetypes**, **5 roof types**, **zoned heights**, **elevated skybridges**, and **recessed porches / verandas / arcades** (`23/23` passed, `71,897` raw nodes → `164` HQ / `156` Lite meshes Day, `209` HQ / `200` Lite meshes Night; `1,028,762` HQ tris / `662,082` Lite tris).

| Daytime Overview (23 Buildings) | Nighttime Overview (Dual-LOD Emissive) |
| :---: | :---: |
| ![Hillside 23-Building Overview Day](docs/images/hillside_overview_day.png) | ![Hillside 23-Building Overview Night](docs/images/hillside_overview_night.png) |
| *Full 23-building district (`hillside_full_23_diverse_day.glb`, `59.72 MB` HQ / `30.96 MB` Lite).* | *Night mode (`hillside_full_23_diverse_night.glb`, `59.80 MB` HQ / `31.04 MB` Lite) with lit rooms, neon signs & festive lighting.* |

| Zoned Heights, Stepped Terraces & Courtyard | Wrap-Around Galleries, Porches & Festive Ornaments |
| :---: | :---: |
| ![Zoned Heights and Courtyard](docs/images/hillside_zoned_courtyard_day.png) | ![Recessed Porches and Galleries](docs/images/hillside_villas_porch_day.png) |
| *Stepped podium terrace with wooden deck & pergola, rooftop MEP units, pitched-roof brick building, and transparent interiors.* | *Brick wrap-around colonnade gallery, festive star emblem facade, corporate vertical sunshade fins, and HK neon side signage.* |

| Elevated Skybridge, Cafe & Office Tower (`APEX TOWER`) | Festive Icicle Lights, Hotel Signage & Arcade (Night) |
| :---: | :---: |
| ![Skybridge Cluster Day](docs/images/hillside_skybridge_cluster_day.png) | ![Street Night View](docs/images/hillside_street_night.png) |
| *Twin-wing skybridge building alongside low-rise cafe house and transparent-glass corporate office with furnished interiors.* | *Night close-up showing glowing icicle trims, star emblem, `AURORA` lit hotel sign, and recessed colonnade storefronts.* |

### 2. Modular Capabilities: Facade, Podium & Full Ecosystem

| HK Dense Cantilevered Neon (`archpcg-facade`) | Commercial 3D LED Mega-Screen (`archpcg-facade`) |
| :---: | :---: |
| ![HK Neon Street Close-up](docs/images/showcase_hk_neon_closeup.png) | ![Commercial Mall LED Screen](docs/images/showcase_mall_screen_closeup.png) |
| *High-density double-sided cantilevered neon signs with strict anchor-vs-span solving (**0 window-anchored mounts**).* | *Corner/flat 3D LED screens, vertical wave fins, spandrel light strips, and procedural Day/Night sign atlas.* |

| 3F Shopping Mall Atrium & Escalators (`archpcg-podium`) | Full Ecosystem Flagship (`archpcg-orchestrator`) |
| :---: | :---: |
| ![Shopping Mall Atrium Night](docs/images/showcase_podium_mall_closeup_night.png) | ![Full Ecosystem Overview Day](docs/images/showcase_eco_overview_day.png) |
| *Free storefront re-partitioning (`100%` seam closure, `<1mm` Z lock), punched multi-story atrium, open islands & 2-side corner shops.* | *`ecosystem_flagship` (`2/2` passed, `7,836` raw nodes → `85` HQ meshes): 6F office + retail strip next to 2F mall + 4F apartments.* |

### 3. Irregular Footprints Stress Test (6 Non-Rectangular Buildings)

L-shape, U-shape, chamfered corner, T-shape, trapezoid, and 25°-rotated buildings (`irregular_6_district`: `6/6` passed, `23,403` raw nodes → `128` HQ / `120` Lite meshes Day; HQ `21.73 MB` / Lite `10.66 MB`).

| Irregular Footprints (Day) | Irregular Footprints (Night) |
| :---: | :---: |
| ![Irregular Footprints Day](docs/images/showcase_irregular_overview_day.png) | ![Irregular Footprints Night](docs/images/showcase_irregular_overview_night.png) |

## Packages

| Package | Role |
|---|---|
| [`archproto/`](archproto) | **V6.5 Base Shell** — massing, compliance engine (scoped to exterior items & shaft counts), zoned heights, skybridges, recessed corridors/porches/arcades, `exchange.py` IR export, and Dual-LOD Day/Night merging |
| [`archpcg-contract/`](archpcg-contract) | **Shared Protocol (`ArchIR v1.0`)** — `BuildingContextIR`, `VerticalShaftPlanner` (corridor-aware, clear door facing), `SharedBlackboard`, `Occupancy3D`, `EnhancedModuleSDK`, Day/Night materials, and `export_overlay_glb` |
| [`archpcg-facade/`](archpcg-facade) | **Facade Extensions** — HK neon signs, LED mega-screens, contour light strips, canopies, festive/luxury ornaments, and strict anchor-vs-span solving |
| [`archpcg-podium/`](archpcg-podium) | **Commercial Podiums** — free storefront re-partitioning (`100%` seam closure, `<1mm` Z lock), mall atriums with slab voids & escalators, recessed porch alignment, and shaft-door clearance |
| [`archpcg-interior/`](archpcg-interior) | **Per-Floor Interiors** — office/residential/hotel/rd_public floor plans inheriting frozen vertical shafts (`0.000m` drift), clear shaft door landings, small-room skip / large-room enrichment, and daylight priority feedback |
| [`archpcg-orchestrator/`](archpcg-orchestrator) | **Unified DAG & CLI (`archpcg-run`)** — 6-stage orchestration supporting `height_zones`, skybridges, and `corridor_*` parameters end-to-end |

## Examples

- [`examples/hillside_diverse/`](examples/hillside_diverse): 1.8× scaled, 23-building diverse hillside district (`buildings.geojson`, `district.yaml`, `build_diverse_inputs.py`, `run_full_23_pipeline.py`) covering 6 building archetypes, 5 roof types, zoned heights, skybridge twins, and recessed porches/verandas/arcades.

## Quick Start (Editable Install)

```bash
pip install -e ./archpcg-contract
pip install -e ./archproto
pip install -e ./archpcg-facade
pip install -e ./archpcg-podium
pip install -e ./archpcg-interior
pip install -e ./archpcg-orchestrator
```

### Run All Unit Tests

```bash
pytest archpcg-contract/tests archpcg-facade/tests archpcg-podium/tests archpcg-interior/tests archpcg-orchestrator/tests archproto/tests -q
```

### Run via Orchestrator CLI

```bash
archpcg-run --config your_district.yaml --out-dir ./out --work-dir .archproto_work
```

### Run the 23-Building Diverse Hillside Pipeline

```bash
python examples/hillside_diverse/run_full_23_pipeline.py
```

## Two Entrypoints

1. **Legacy 2-File `archproto` Pipeline**: `district.yaml` + `buildings.geojson` (supports `height_zones`, `skybridge`, `corridor_*`, and optional `extensions.export_context: true`).
2. **Unified `archpcg-orchestrator` (`archpcg-run`)**: single YAML/JSON `DistrictOrchestratorConfig` coordinating all 6 stages and outputting merged Day/Night HQ + Lite GLBs.

---

# ArchPCG — 全栈程序化建筑生态

[English](#archpcg--full-stack-procedural-architecture-ecosystem) | [中文](#archpcg--全栈程序化建筑生态)

统一的 Monorepo 仓库，整合 **ArchProto V6.5** 主体壳体引擎、四个模块化扩展包以及统一的 DAG 编排器，支持从底层壳体、分区域高度、悬空连廊、退进式门廊/外廊/骑楼、商业裙房、逐层室内、立面装饰到 Dual-LOD 昼夜双模式 glTF 导出的全链路程序化建筑生成。

> 详细架构设计、IR 契约与集成指南见 [`docs/EXTENSION_ARCHITECTURE_PLAN.md`](docs/EXTENSION_ARCHITECTURE_PLAN.md)。

## 效果图展示

以下图片均由导出的 HQ Dual-LOD GLB 在无头 Chrome WebGL 中直接渲染生成（`1600×900`）。

### 1. 23 栋多样化山地片区（`examples/hillside_diverse`）

完整运行 `hillside_full_23_diverse`，涵盖 **6 类建筑原型**、**5 类屋顶**、**分区域高度**、**悬空连廊**以及 **退进式门廊 / 外廊 / 骑楼**（`23/23` 全部通过；`71,897` 原始节点合并为白天 `164` HQ / `156` Lite Mesh、夜晚 `209` HQ / `200` Lite Mesh；HQ `1,028,762` 三角面 / Lite `662,082` 三角面）。

| 白天全景总览（23 栋） | 夜晚全景总览（Dual-LOD 自发光） |
| :---: | :---: |
| ![山地 23 栋白天总览](docs/images/hillside_overview_day.png) | ![山地 23 栋夜晚总览](docs/images/hillside_overview_night.png) |
| *完整 23 栋片区（`hillside_full_23_diverse_day.glb`，HQ `59.72 MB` / Lite `30.96 MB`）。* | *夜景模式（`hillside_full_23_diverse_night.glb`，HQ `59.80 MB` / Lite `31.04 MB`），含随机亮灯室内、霓虹招牌与节日灯饰。* |

| 分区域高度、退台露台与合院 | 环廊、退进式门廊与节日外立面装饰 |
| :---: | :---: |
| ![分区域高度与合院](docs/images/hillside_zoned_courtyard_day.png) | ![环廊与门廊](docs/images/hillside_villas_porch_day.png) |
| *退台裙房木质露台与廊架、屋顶机电设备、坡屋顶红砖建筑及高透玻璃室内。* | *红砖双面环廊、节日星标立面、公建竖向遮阳百叶及港风霓虹侧招。* |

| 悬空连廊、咖啡小屋与写字楼（`APEX TOWER`） | 夜景冰条灯、酒店标识与骑楼商铺 |
| :---: | :---: |
| ![悬空连廊建筑群](docs/images/hillside_skybridge_cluster_day.png) | ![夜景街景](docs/images/hillside_street_night.png) |
| *双翼悬空连廊建筑与低层咖啡屋、高透玻璃带家具办公塔楼同框。* | *夜景特写：发光冰条灯串、星标装置、`AURORA` 酒店招牌与底层骑楼亮灯商铺。* |

### 2. 核心扩展模块展示：立面、裙房与全生态联调

| 港风高密度悬挑霓虹（`archpcg-facade`） | 商业综合体 3D LED 大屏（`archpcg-facade`） |
| :---: | :---: |
| ![港风霓虹特写](docs/images/showcase_hk_neon_closeup.png) | ![商业大屏特写](docs/images/showcase_mall_screen_closeup.png) |
| *高密度双面悬挑霓虹灯牌，严格分离锚固点与跨越区（**零窗面锚固**）。* | *转角/平面 3D LED 大屏、波浪格栅双皮层、层间灯带及程序化昼夜招牌图集。* |

| 3F 购物中心中庭与扶梯（`archpcg-podium`） | 全生态旗舰演示（`archpcg-orchestrator`） |
| :---: | :---: |
| ![购物中心中庭夜景](docs/images/showcase_podium_mall_closeup_night.png) | ![全生态总览白天](docs/images/showcase_eco_overview_day.png) |
| *自由商铺重划分（`100%` 接缝闭合、`<1mm` Z 锁）、挑空中庭、开放岛台与双面转角商铺。* | *`ecosystem_flagship`（`2/2` 通过，`7,836` 节点 → `85` HQ Mesh）：6F 办公+沿街商铺 与 2F 商场+4F 公寓并列。* |

### 3. 异形基底压力测试（6 栋非矩形建筑）

涵盖 L 型、U 型、切角转角、T 型、梯形以及 25° 旋转建筑（`irregular_6_district`：`6/6` 通过，`23,403` 原始节点 → 白天 `128` HQ / `120` Lite Mesh；HQ `21.73 MB` / Lite `10.66 MB`）。

| 异形基底总览（白天） | 异形基底总览（夜晚） |
| :---: | :---: |
| ![异形基底白天](docs/images/showcase_irregular_overview_day.png) | ![异形基底夜晚](docs/images/showcase_irregular_overview_night.png) |

## 模块结构

| 包名 | 职责 |
|---|---|
| [`archproto/`](archproto) | **V6.5 基础壳体引擎** — 体量生成、合规检查（聚焦外立面与井道数量）、分区域高度、悬空连廊、退进式连廊/门廊/骑楼、`exchange.py` IR 导出与 Dual-LOD 昼夜合并 |
| [`archpcg-contract/`](archpcg-contract) | **共享协议（`ArchIR v1.0`）** — `BuildingContextIR`、`VerticalShaftPlanner`（连廊感知与净空开门朝向）、`SharedBlackboard`、`Occupancy3D`、`EnhancedModuleSDK`、昼夜材质与 `export_overlay_glb` |
| [`archpcg-facade/`](archpcg-facade) | **立面装饰扩展** — 港风霓虹招牌、LED 大屏、轮廓灯带、雨棚、节日/奢华装饰以及严格的锚点/跨越分离求解 |
| [`archpcg-podium/`](archpcg-podium) | **商业裙房扩展** — 自由商铺重划分（`100%` 接缝闭合、`<1mm` Z 锁）、含楼板开洞与扶梯的商场中庭、退进门廊对齐与井道门净空避让 |
| [`archpcg-interior/`](archpcg-interior) | **逐层室内扩展** — 办公/住宅/酒店/研发公建平面布局，继承冻结竖向井道（`0.000m` 漂移）、清晰候梯/疏散门厅、小房间跳过/大房间加密布置及采光优先级反馈 |
| [`archpcg-orchestrator/`](archpcg-orchestrator) | **统一 DAG 编排与 CLI（`archpcg-run`）** — 6 阶段全链路编排，端到端支持 `height_zones`、悬空连廊与 `corridor_*` 参数 |

## 示例工程

- [`examples/hillside_diverse/`](examples/hillside_diverse)：1.8× 缩放、23 栋多样化山地片区（`buildings.geojson`、`district.yaml`、`build_diverse_inputs.py`、`run_full_23_pipeline.py`），涵盖 6 类建筑原型、5 类屋顶、分区域高度、悬空连廊双塔以及退进式门廊/外廊/骑楼。

## 快速开始（可编辑安装）

```bash
pip install -e ./archpcg-contract
pip install -e ./archproto
pip install -e ./archpcg-facade
pip install -e ./archpcg-podium
pip install -e ./archpcg-interior
pip install -e ./archpcg-orchestrator
```

### 运行全部单元测试

```bash
pytest archpcg-contract/tests archpcg-facade/tests archpcg-podium/tests archpcg-interior/tests archpcg-orchestrator/tests archproto/tests -q
```

### 通过统一编排器 CLI 运行

```bash
archpcg-run --config your_district.yaml --out-dir ./out --work-dir .archproto_work
```

### 运行 23 栋多样化山地片区管线

```bash
python examples/hillside_diverse/run_full_23_pipeline.py
```

## 两种入口模式

1. **传统双文件 `archproto` 管线**：`district.yaml` + `buildings.geojson`（支持 `height_zones`、`skybridge`、`corridor_*` 及可选的 `extensions.export_context: true`）。
2. **统一 `archpcg-orchestrator`（`archpcg-run`）**：单个 YAML/JSON 格式的 `DistrictOrchestratorConfig`，协调全部 6 个阶段并输出合并后的昼夜双模式 HQ + Lite GLB。
