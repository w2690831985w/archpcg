# ArchPCG Ecosystem Architecture & Integration Guide (`ArchIR v1.0`)

[English](#archpcg-ecosystem-architecture--integration-guide-archir-v10) | [中文](#archpcg-生态架构与集成指南archir-v10)

This guide defines the sibling-package architecture, shared `ArchIR v1.0` contracts, Day/Night procedural material standards, and integration workflow built on **ArchProto V6.5** (`archproto/`), covering facade ornament refinement, commercial podium generation, and per-floor interior layout.

---

## 1. Core Architectural Principles

| Dimension | Design |
|---|---|
| **Package Layout** | Sibling standalone packages at the repository root alongside `archproto/`, each with its own `pyproject.toml` and sharing `archpcg-contract` |
| **Pipeline Flow** | `Base Pass-1` → `VerticalShafts` → `Podium` → `Interior` → `Base Pass-2 (ShellPatchIR)` → `Facade` → `Dual-LOD Day/Night Merge` |
| **Assets & Details** | Procedural geometry and procedural textures first (zero external copyright dependencies, built on `EnhancedModuleSDK` and offline 2D sign atlas synthesis), with an external GLB asset registry hook reserved |
| **Day/Night Dual Mode** | Native Day/Night material specification in `ArchIR v1.0` (`emissiveTexture` / `emissiveFactor` + emissive group tags) supporting `day`, `night`, or `both` export |

---

## 2. Ecosystem Package Structure

```text
archpcg/
├── docs/
│   └── EXTENSION_ARCHITECTURE_PLAN.md  # Architecture & integration guide
├── archproto/                  # Base shell engine: massing, compliance, conditional export, slot delegation & Dual-LOD merging
├── archpcg-contract/           # Shared protocol: ArchIR v1.0, VerticalShaftPlanner, SharedBlackboard, Occupancy3D, LLMBackend, EnhancedModuleSDK & Day/Night materials
├── archpcg-facade/             # Facade extension: HK neon signs, LED mega-screens, light strips, double-skins & anchor-vs-span solving
├── archpcg-podium/             # Podium extension: free storefront re-partitioning, mall atriums with escalators & rigid seam closure
├── archpcg-interior/           # Interior extension: office/residential/hotel/rd_public floor plans inheriting frozen shafts & daylight feedback
├── archpcg-orchestrator/       # Unified DAG orchestrator & CLI (archpcg-run) for single-building and district-scale runs
└── (reserved extension slots)
    ├── archpcg-street/         # Street furniture, arcade plazas & wayfinding
    └── archpcg-roof/           # Rooftop terraces & sky gardens
```

---

## 3. Core Contracts (`ArchIR v1.0`)

`archpcg-contract` enforces three hard geometric contracts with automated validators to prevent facade anchor conflicts, podium seam gaps, and cross-floor shaft drift.

### 3.1 Facade Mount-Point vs. Span-Coverage Separation (`archpcg-facade`)

> Some facade attachments may span across windows (mega-screens, large horizontal signs, perforated double-skins, continuous LED strips), but **structural brackets and mount points must never anchor onto glass**, and fire rescue windows allow zero occlusion.

1. **Base Export (`FacadeSurfaceMapIR`)**:
   - `AnchorableZoneIR` (load-bearing anchorable surfaces): `solid_pier` (with 0.08 m window-frame safety margin), `spandrel_beam`, `corner_pier`, `parapet_wall`, and `blank_wall`, tagged with `max_load_class: light | medium | heavy`.
   - `FacadeOpeningIR` (non-load-bearing openings): `window | door | balcony_opening | fire_rescue_window | storefront_glass`, annotated with `daylight_priority: critical | normal | low` written back by `archpcg-interior`.
   - After `archpcg-podium` re-partitions storefronts, updated `storefront_lintel` and storefront glass intervals are published to `SharedBlackboard` to refresh facade zones.
2. **Two-Layer Constraints (`mount_points` vs `body_footprint`)**:
   - **Cantilevered vertical/side signs**: Brackets land 100% on `solid_pier` / `corner_pier`; sign body cantilevers clear of windows.
   - **Spanning horizontal signs / screens / double-skins**: Bodies may span windows (`span_only_non_anchor`), while **all structural mounts bridge across openings to adjacent `solid_pier` or `spandrel_beam` zones**, avoiding `critical` daylight windows where possible.
   - **LED contour / spandrel strips**: Run continuously along corner piers, spandrel beams, and parapets.
   - **Fire rescue window rule**: 0% occlusion by either sign bodies or brackets.
3. **Built-in Style Presets**:
   - `hk_neon_street`: High-density double-sided cantilevered HK neon signs, truss brackets, arcade hanging signs, and AC pipe stacks.
   - `commercial_mall`: Corner L-shaped / flat 3D LED mega-screens, continuous LED strips, parametric wave fins, canopies, and illuminated crown signage.
   - `historic_street`: Carved wooden fascia plaques, street lanterns, wrought-iron planters, and warm uplights.
   - `corporate_landmark`: Vertical sunshade fins, sleek corner LED lines, and illuminated crown logos.
   - `festive_luxury`: Star-ring illuminated sculptures, windowsill floral light boxes, eaves icicle light strings, and vertical banners.

### 3.2 Podium Free Re-Partitioning & Seamless Closure (`archpcg-podium`)

> Podium storefronts can freely re-partition shop counts, widths, and facade styles, while **floor elevations and envelope boundaries stay tightly locked** so the refined podium snaps back cleanly without gaps, misalignment, or Z-fighting.

1. **Rigid Structural Envelope (`PodiumApertureSpec`)**:
   - Each delegated facade edge locks `s_start, s_end` (excluding reserved corner piers), `corner_overlap_m = 0.04m`, `z_ground`, `floor_zs` (single authoritative elevation table), `slab_thickness_m = 0.24m`, `top_belt_bottom_z`, `slab_overlap_m = 0.03m`, `reserved_s_ranges` (entrance lobbies, ramps, fire walls), and `structural_column_s`.
2. **Seamless Re-Attachment Guarantees**:
   - **Single elevation authority**: `floor_zs` is locked early and obeyed strictly along Z.
   - **100% horizontal closure**: Re-partitioned shops + piers exactly cover `[s_start - 0.04, s_end + 0.04]`.
   - **Physical overlap**: Storefront frames tuck 3 cm into slabs/belts and 4 cm into corner piers to eliminate hairline gaps.
   - **Slab ownership (no Z-fighting)**: `retail_strip` places structural slabs in the base shell and finish flooring in the podium; `integrated_mall` punches atrium openings via `ShellPatchIR.slab_voids` with edge trims and glass balustrades.
   - **Automated validation**: Enforces `100%` 1D coverage, `< 1 mm` Z error, and zero column-through-door conflicts.
3. **Supported Modes**: `retail_strip`, `integrated_mall`, and `hybrid_podium`.

### 3.3 Building-Wide Vertical Shaft Registry (`VerticalShaftRegistry`)

> Stairwells, elevator banks, and main risers spanning a building must be **globally unified** across the base shell, podium, typical floors, setbacks, and roof with zero drift.

1. **Plan Shafts First (`VerticalShaftPlanner`)**:
   - Computes the cross-floor safe intersection `Intersection(floor_poly[f])` per tower so shafts run straight vertically without protruding past stepped upper walls.
   - Sizes elevator and stair counts by building height, floor count, and floor area, and selects an unobstructed `door_side` using four-side clearance scoring (reserving door landings so rooms and partitions never block exits).
   - Freezes exact `poly_xy`, `z_bottom..z_top`, `served_floors`, `door_side`, `exterior_window_edge_id`, `needs_ground_egress`, and `needs_roof_penthouse`.
2. **Consistent Consumption**:
   - **`archpcg-podium`**: Treats shafts as exclusion zones, builds full-height enclosures for shafts traversing the podium, and provides ground-level egress.
   - **`archpcg-interior`**: Inherits frozen `poly_xy` directly with zero drift to build U-return staircases, elevator banks, and lift lobbies.
   - **`archproto`**: Punches shaft openings in slabs and aligns rooftop `penthouse_core` directly above shafts marked `needs_roof_penthouse=True`.

---

## 4. Day/Night Dual-Mode & Procedural Materials

- `EnhancedModuleSDK` provides standardized material slots including `sign_emissive` (`baseColorTexture` + `emissiveTexture`), `led_strip`, `interior_lit_ceiling`, `interior_warm_glow`, `retail_wood`, `retail_tile`, `fabric`, `ceramic`, and `metal_brushed`.
- Unified export flag `lighting_mode: "day" | "night" | "both"`:
  - `day`: Crisp daytime textures, low emissive factor (`0.05–0.15`), contour strips and interior lights off.
  - `night`: High-contrast `emissiveTexture` (with `KHR_materials_emissive_strength`), glowing neon/screens/strips, and randomized warm interior lighting.
  - `both`: Single geometry assembly exported with dual materials as `*_day.glb` and `*_night.glb`.
- `archproto/geometry/exporter.py` preserves `emissiveFactor` and `emissiveTexture` through Dual-LOD batching and Lite compression.

---

## 5. Interiors & Advanced Massing Support

- **`archpcg-interior` Typologies**: Supports `office`, `residential`, `hotel`, and `rd_public` with a `FurnitureAssetRegistry` hook for external GLB furniture. Small rooms skip furniture to prevent crowding; large rooms add secondary zones (dining sets, extra workstations, lounge seating).
- **Advanced Massing**: Both `archpcg-orchestrator` (`BuildingTaskSpec`) and `archproto` support end-to-end:
  - **Zoned heights (`height_zones`)**: Multi-height stepped volumes and rooftop terraces.
  - **Elevated skybridges (`is_skybridge`)**: Exported as dedicated `TierIR` volumes and kept open as glazed walkways without furniture.
  - **Recessed porches / verandas / arcades (`corridor_*`)**: Ground-floor podiums and interiors align strictly inside `core_poly_xy` without spilling into open colonnades.
- **Compliance Scope**: `archproto/compliance/interior_review.py` focuses on stair and elevator count checks (`stair_count_code_ok`, `elevator_code_ok`).

---

## 6. Common Commands & Entrypoints

### Editable Install

```bash
pip install -e ./archpcg-contract
pip install -e ./archproto
pip install -e ./archpcg-facade
pip install -e ./archpcg-podium
pip install -e ./archpcg-interior
pip install -e ./archpcg-orchestrator
```

### Run Unit Tests

```bash
pytest archpcg-contract/tests archpcg-facade/tests archpcg-podium/tests archpcg-interior/tests archpcg-orchestrator/tests archproto/tests -q
```

### Unified Orchestrator CLI

```bash
archpcg-run --config your_district.yaml --out-dir ./out --work-dir ./.archproto_work
```

### Legacy 2-File `archproto` Entrypoint

Enable `extensions.export_context: true` (and optional `extensions.delegated_slots`) in `district.yaml` to export `context/*.json` and `blackboard/*.json` for standalone use by any extension package.

---

# ArchPCG 生态架构与集成指南（`ArchIR v1.0`）

[English](#archpcg-ecosystem-architecture--integration-guide-archir-v10) | [中文](#archpcg-生态架构与集成指南archir-v10)

本指南基于 **ArchProto V6.5**（`archproto/`），面向“外墙外挂装饰”“低层裙房商业”“每层室内布局”及后续扩展，确立**平级独立建包、统一协议底座、纯程序化几何与贴图为主、原生支持日夜双态、无缝回接基础模型**的架构设计与集成规范。

---

## 1. 核心架构原则

| 设计维度 | 说明 |
|---|---|
| **包与目录组织** | 平级独立建包（均位于仓库根目录，与 `archproto/` 平级，各自提供独立 `pyproject.toml`，可单独安装运行，共享 `archpcg-contract` 协议包） |
| **协作流水线** | `基础壳体导出（Base Pass-1）` → `竖向井道冻结（VerticalShafts）` → `裙房商业（Podium）` → `每层室内（Interior）` → `壳体回接开洞（Base Pass-2）` → `立面外挂（Facade）` → `Dual-LOD 昼夜合并导出` |
| **资产与细节路线** | 以纯程序化几何 + 程序化贴图为主（零外部素材版权依赖，基于 `EnhancedModuleSDK` 与离线 2D 贴图/文字合成器），同时预留外部 GLB 资产挂载注册表接口 |
| **日夜双态与材质** | 从 `ArchIR v1.0` 和导出层原生支持 **日景 / 夜景双模式材质规范**（统一 `emissiveTexture` / `emissiveFactor` 与发光分组标签，支持一键切换日景、夜景或同时导出双态 GLB） |

---

## 2. 总体生态与平级包结构

```text
archpcg/
├── docs/
│   └── EXTENSION_ARCHITECTURE_PLAN.md  # 总体架构与集成指南
├── archproto/                  # 基础壳体引擎：体量壳体、规范引擎、条件导出器、槽位预留、回接融合器
├── archpcg-contract/           # 公共协议底座：ArchIR v1.0、竖向井道规划器、共享黑板、序列化 Occupancy3D、通用 LLMBackend、增强 SDK 与日夜材质规范
├── archpcg-facade/             # 外墙外挂扩展：港式霓虹招牌、商业巨幕、灯带、造型表皮、锚固/跨窗双策略
├── archpcg-podium/             # 低层裙房扩展：自由重划沿街底商门面/餐饮店铺、购物中心中庭与扶梯、刚性无缝回接
├── archpcg-interior/           # 室内布局扩展：办公/住宅/酒店/研发公建平面、严格继承整楼竖井、硬软装与采光优先级回写
├── archpcg-orchestrator/       # 统一 DAG 编排器与 CLI（archpcg-run），支持单栋与片区级批量调度
└── (预留平级扩展位)
    ├── archpcg-street/         # 街道外摆、骑楼下空间、导视与城市家具
    └── archpcg-roof/           # 第五立面、屋顶商业露台与空中花园
```

---

## 3. 核心工程契约：`ArchIR v1.0` 与三大硬约束

`archpcg-contract` 在协议层将外墙锚固冲突、裙房重划漏缝、跨层楼梯/电梯错位三类问题固化为强类型契约与自动化校验规则。

### 3.1 外墙“锚固面 vs 跨窗覆盖面”分离契约（`archpcg-facade`）

> 外墙上部分物体可以跨窗覆盖（如跨开间巨幕、大型横招本体、穿孔铝板表皮、连续轮廓灯带），但**招牌支架与承重挂件绝不能固定在玻璃窗上**；消防救援窗则禁止任何遮挡。

1. **基础模型导出结构（`FacadeSurfaceMapIR`）**：
   - `AnchorableZoneIR`（实体承重/可锚固区）：`solid_pier`（窗间柱，左右扣除 0.08m 窗框安全边距）、`spandrel_beam`（楼板梁/窗下实墙带）、`corner_pier`（转角实墙）、`parapet_wall`（女儿墙带）、`blank_wall`（无窗实墙），附带 `max_load_class: light | medium | heavy`。
   - `FacadeOpeningIR`（非承重开洞区）：`window | door | balcony_opening | fire_rescue_window | storefront_glass`，附带由 `archpcg-interior` 回写的 `daylight_priority: critical | normal | low`。
   - 当 `archpcg-podium` 重划底商门面后，将新的 `storefront_lintel` 门头实墙带与橱窗玻璃区间回写黑板，自动刷新裙房立面分区。
2. **外挂构件双层约束（`mount_points` vs `body_footprint`）**：
   - **悬挑竖招/侧招**：支架 100% 落 `solid_pier` / `corner_pier`，本体在柱外侧悬挑不压窗。
   - **跨开间横招 / 巨幕 / 二层表皮**：本体允许跨窗覆盖（`span_only_non_anchor`），但**所有受力支座强制跨过窗洞并锚固在两侧 `solid_pier` 或上下 `spandrel_beam`**，并优先避让 `critical` 采光窗。
   - **LED 轮廓/腰线灯带**：沿转角柱/楼板梁/女儿墙连续布设，不挡窗。
   - **消防救援窗红线**：本体与支架均保持 0% 遮挡。
3. **内置风格预设**：
   - `hk_neon_street`：高密度双面悬挑港式霓虹招牌、钢架斜拉索、骑楼吊招与空调管线。
   - `commercial_mall`：转角 L 型 / 平面 3D LED 巨幕、连续轮廓灯带、参数化波浪遮阳格栅、雨棚与楼顶发光大字。
   - `historic_street`：木雕金字匾额、传统灯笼串、窗台铁艺花箱与暖色洗墙灯。
   - `corporate_landmark`：竖向遮阳百叶、转角线条灯与企业屋顶发光标识。
   - `festive_luxury`：星环发光雕塑、窗台松枝微灯花箱、檐口冰条灯串与竖向吊旗。

### 3.2 裙房“自由重划间数 + 刚性包络无缝回接”契约（`archpcg-podium`）

> 裙房商铺可按商业需求**重新划定铺位间数、宽窄与门面形式**，同时**层高尺寸与边界必须严丝合缝协作**，接回基础建筑后自然替代原裙房，避免错层、漏缝与 Z-fighting。

1. **基础库导出 `PodiumApertureSpec`（刚性结构包络）**：
   - 每条委托立面边锁定：`s_start, s_end`（扣除转角包角柱宽度）、`corner_overlap_m = 0.04m`、`z_ground`、`floor_zs`（单一权威层高表）、`slab_thickness_m = 0.24m`、`top_belt_bottom_z`、`slab_overlap_m = 0.03m`、`reserved_s_ranges`（入口大堂/车库/楼梯防火墙）以及 `structural_column_s`。
2. **无缝回接约束**：
   - **单一权威层高**：裙房层数与 `floor_zs` 在初始阶段确定，裙房库 Z 向严格遵从；
   - **水平 100% 满铺闭环**：在 `[s_start, s_end]` 内自由重划间数后，铺位+隔柱区间并集精确覆盖 `[s_start - 0.04, s_end + 0.04]`；
   - **物理咬合防漏缝**：门面框体上下吃进楼板/腰线 3cm、左右吃进转角柱 4cm，杜绝浮点误差透光缝；
   - **楼板权威归属防 Z-fighting**：底商模式由基础库铺结构楼板、裙房库铺精装地坪；大商场模式通过 `ShellPatchIR.slab_voids` 挖洞并配封边与玻璃栏板；
   - **自动验收**：校验 1D 覆盖率 `== 100%`、Z 误差 `< 1mm`、结构柱不穿门洞。
3. **支持模式**：`retail_strip`（沿街底商）、`integrated_mall`（多楼层挑空中庭+自动扶梯商场）、`hybrid_podium`（外侧沿街商铺 + 内部商场中庭）。

### 3.3 整栋楼竖向贯通井道全局统一契约（`VerticalShaftRegistry`）

> 同一栋楼的楼梯间、电梯井（及主管道井）在基础层、裙房层、每层标准层、退台层和屋顶之间**全局统一协作，保持零漂移**。

1. **先定竖井，再分每层（`VerticalShaftPlanner`）**：
   - 按塔体计算所有被服务楼层内缩多边形的**跨层安全交集** `Intersection(floor_poly[f])`，确保贯通楼梯井、电梯井垂直落位且不穿出退台外墙；
   - 按楼高/层数/面积分级配置电梯与楼梯数量，并结合四面净空自动选择不面向实墙的 `door_side`（预留门前净空区，防止房间或隔墙堵门）；
   - 统一确定每座竖井的精确 `poly_xy`、`z_bottom..z_top`、`served_floors`、`door_side`、`exterior_window_edge_id`、`needs_ground_egress` 与 `needs_roof_penthouse`。
2. **三端强一致消费**：
   - **`archpcg-podium`**：将 `VerticalShaftRegistry` 视为禁区，对穿过裙房的竖井全高封闭围护，并为塔楼井道提供直达室外的疏散通道；
   - **`archpcg-interior`**：禁止逐层重算核心筒，所有楼层零偏移继承 `poly_xy` 生成双跑折返楼梯、电梯井与候梯厅；
   - **`archproto`**：楼板在竖井处精确开洞，屋顶 `penthouse_core` 对位 `needs_roof_penthouse=True` 的井道正上方。

---

## 4. 日夜双态与程序化材质规范

- `EnhancedModuleSDK` 提供标准化材质槽：`sign_emissive`（`baseColorTexture` + `emissiveTexture`）、`led_strip`、`interior_lit_ceiling`、`interior_warm_glow`、`retail_wood`、`retail_tile`、`fabric`、`ceramic`、`metal_brushed` 等。
- 统一导出开关 `lighting_mode: "day" | "night" | "both"`：
  - `day`：清晰日间贴图，低自发光因子（`0.05–0.15`），关闭轮廓灯带与室内灯；
  - `night`：高对比 `emissiveTexture`（配合 `KHR_materials_emissive_strength`），点亮霓虹/巨幕/轮廓灯带与室内随机化暖光；
  - `both`：同套几何一次装配，双材质导出 `*_day.glb` 与 `*_night.glb`。
- `archproto/geometry/exporter.py` 在 Dual-LOD 合批与 Lite 压缩过程中原生保留 `emissiveFactor` 与 `emissiveTexture`。

---

## 5. 室内与高级体量支持

- **`archpcg-interior` 业态**：支持 `office`、`residential`、`hotel`、`rd_public` 四类业态平面求解，提供 `FurnitureAssetRegistry` 外部 GLB 家具资产挂钩；小房间自动跳过家具避免拥挤，大房间按业态扩充工位/餐桌/会客区。
- **高级体量特性**：`archpcg-orchestrator`（`BuildingTaskSpec`）与 `archproto` 端到端支持：
  - **分区域高度（`height_zones`）**：单栋多高度退台组合及屋顶露台；
  - **悬空连廊（`is_skybridge`）**：自动导出独立 `TierIR` 并保持通透玻璃通道（不摆设家具）；
  - **退进式门廊/外廊/骑楼（`corridor_*`）**：首层裙房与内构严格沿内退核心轮廓（`core_poly_xy`）对齐，不越界进入连廊。
- **合规范围**：`archproto/compliance/interior_review.py` 聚焦于楼梯与电梯数量校验（`stair_count_code_ok`、`elevator_code_ok`），避免对内部软装或装饰细节误报。

---

## 6. 常用命令与入口

### 可编辑安装

```bash
pip install -e ./archpcg-contract
pip install -e ./archproto
pip install -e ./archpcg-facade
pip install -e ./archpcg-podium
pip install -e ./archpcg-interior
pip install -e ./archpcg-orchestrator
```

### 运行单元测试

```bash
pytest archpcg-contract/tests archpcg-facade/tests archpcg-podium/tests archpcg-interior/tests archpcg-orchestrator/tests archproto/tests -q
```

### 统一编排器 CLI

```bash
archpcg-run --config your_district.yaml --out-dir ./out --work-dir ./.archproto_work
```

### 传统双文件 `archproto` 入口

在 `district.yaml` 中配置 `extensions.export_context: true`（及可选的 `extensions.delegated_slots`）即可自动输出 `context/*.json` 与 `blackboard/*.json`，供各个扩展库独立读取或二次加工。
