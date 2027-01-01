from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence

import numpy as np
import trimesh

from archpcg_contract import (
    BuildingContextIR,
    DayNightMaterialSpec,
    EnhancedModuleSDK,
    VerticalShaftRegistry,
    build_pbr_from_spec,
    make_interior_glow_material,
    make_led_strip_material,
)
from archpcg_contract.materials import hex_to_rgb01
from archpcg_interior.schemas import InteriorProgramPlan, RoomIR, SolvedFloorPlanIR


class FurnitureAssetRegistry:
    """Optional external GLB furniture asset registry hook (pre-reserved for v2 asset packs; defaults to pure procedural)."""

    def __init__(self) -> None:
        self._registry: Dict[str, Path] = {}

    def register(self, key: str, glb_path: Path | str) -> None:
        p = Path(glb_path)
        if p.exists():
            self._registry[key] = p

    def get(self, key: str) -> Optional[Path]:
        return self._registry.get(key)


class InteriorGeometryBuilder:
    """Procedural 3D builder for per-floor interior partitions, continuous vertical cores, and modern furniture."""

    def __init__(
        self,
        ctx: BuildingContextIR,
        plan: InteriorProgramPlan,
        lighting_mode: Literal["day", "night"] = "day",
        asset_registry: Optional[FurnitureAssetRegistry] = None,
    ) -> None:
        self.ctx = ctx
        self.plan = plan
        self.lighting_mode: Literal["day", "night"] = lighting_mode
        self.asset_registry = asset_registry or FurnitureAssetRegistry()
        self._mat_cache: Dict[str, trimesh.visual.material.PBRMaterial] = {}

    def _mat(
        self,
        key: str,
        hex_str: str,
        metallic: float = 0.05,
        roughness: float = 0.68,
        alpha: float = 1.0,
    ) -> trimesh.visual.material.PBRMaterial:
        if key not in self._mat_cache:
            r, g, b = hex_to_rgb01(hex_str)
            spec = DayNightMaterialSpec(
                slot="primary" if alpha >= 0.99 else "glass",
                day_base_rgba=(r, g, b, alpha),
                metallic=metallic,
                roughness=roughness,
                alpha_mode="BLEND" if alpha < 0.99 else "OPAQUE",
            )
            self._mat_cache[key] = build_pbr_from_spec(spec, mode=self.lighting_mode)
        return self._mat_cache[key]

    def _glow_mat(self, key: str, hex_str: str, lit: bool = True, strength: float = 1.8) -> trimesh.visual.material.PBRMaterial:
        ck = f"{key}_{int(lit)}"
        if ck not in self._mat_cache:
            self._mat_cache[ck] = make_interior_glow_material(
                color_hex=hex_str, lit=lit, night_strength=strength if lit else 0.0, mode=self.lighting_mode
            )
        return self._mat_cache[ck]

    def _led_mat(self, key: str, hex_str: str, strength: float = 2.1) -> trimesh.visual.material.PBRMaterial:
        if key not in self._mat_cache:
            self._mat_cache[key] = make_led_strip_material(
                color_hex=hex_str, night_strength=strength, mode=self.lighting_mode
            )
        return self._mat_cache[key]

    def build_scene(
        self,
        floors: Sequence[SolvedFloorPlanIR],
        vertical_shafts: Optional[VerticalShaftRegistry] = None,
    ) -> trimesh.Scene:
        scene = trimesh.Scene()
        if not floors:
            return scene

        # 1. Continuous building-wide vertical cores (stairwells with switchback flights + elevator banks + risers)
        if vertical_shafts is not None:
            self._build_vertical_cores(scene, floors, vertical_shafts)

        # 2. Per-floor partitions, doors, lit ceilings & modern hard/soft furniture fit-out
        for fp in floors:
            self._build_floor(scene, fp)

        return scene

    def _build_vertical_cores(
        self,
        scene: trimesh.Scene,
        floors: Sequence[SolvedFloorPlanIR],
        vertical_shafts: VerticalShaftRegistry,
    ) -> None:
        m_wall = self._mat("int_core_wall", "#E8E5DE", metallic=0.04, roughness=0.78)
        m_steel = self._mat("int_core_steel", "#B2BAC4", metallic=0.76, roughness=0.26)
        m_dark = self._mat("int_core_dark", "#262C36", metallic=0.65, roughness=0.34)
        m_step = self._mat("int_stair_conc", "#C9C6BE", metallic=0.02, roughness=0.80)
        m_exit = self._led_mat("int_exit_green", "#22C55E", strength=2.1)
        m_ind = self._led_mat("int_elev_amber", "#F59E0B", strength=2.0)

        z_min_f = min(f.z0 for f in floors)
        z_max_f = max(f.z1 for f in floors)

        for sh in vertical_shafts.shafts:
            zb = max(z_min_f, float(sh.z_bottom))
            zt = min(z_max_f, float(sh.z_top))
            if zt - zb < 2.0:
                continue
            cx, cy = float(sh.center_xy[0]), float(sh.center_xy[1])
            raw_sx, raw_sy = float(sh.size_uv[0]), float(sh.size_uv[1])
            # Rotate shaft assembly so local -Y door face aligns with sh.door_side (NEVER facing a wall!)
            ds = getattr(sh, "door_side", "S")
            if ds == "N":
                door_yaw_off, sx, sy = math.pi, raw_sx, raw_sy
            elif ds == "E":
                door_yaw_off, sx, sy = math.pi * 0.5, raw_sy, raw_sx
            elif ds == "W":
                door_yaw_off, sx, sy = -math.pi * 0.5, raw_sy, raw_sx
            else:
                door_yaw_off, sx, sy = 0.0, raw_sx, raw_sy
            wt = 0.16
            h_tot = zt - zb
            sdk = EnhancedModuleSDK(lighting_mode=self.lighting_mode)

            # 4-sided continuous shaft enclosure (0.000m drift across all stories!)
            sdk.add_box("primary", [sx, wt, h_tot], [0.0, sy * 0.5 - wt * 0.5, h_tot * 0.5], material=m_wall)
            sdk.add_box("primary", [sx, wt, h_tot], [0.0, -sy * 0.5 + wt * 0.5, h_tot * 0.5], material=m_wall)
            sdk.add_box("primary", [wt, sy, h_tot], [-sx * 0.5 + wt * 0.5, 0.0, h_tot * 0.5], material=m_wall)
            sdk.add_box("primary", [wt, sy, h_tot], [sx * 0.5 - wt * 0.5, 0.0, h_tot * 0.5], material=m_wall)

            for fp in floors:
                if fp.z0 < zb - 0.1 or fp.z0 >= zt - 0.2:
                    continue
                fz = fp.z0 - zb
                fh = fp.z1 - fp.z0
                if sh.shaft_kind == "elevator_shaft":
                    n_cabs = 1 if sx <= 2.8 else (2 if sx <= 4.4 else 3)
                    for dx in (np.linspace(-sx * 0.26, sx * 0.26, n_cabs) if n_cabs > 1 else [0.0]):
                        sdk.add_box("metal_dark", [1.14, 0.08, 2.20], [float(dx), -sy * 0.5 - 0.01, fz + 1.10], material=m_dark)
                        sdk.add_box("metal_brushed", [1.00, 0.10, 2.08], [float(dx), -sy * 0.5 - 0.02, fz + 1.04], material=m_steel)
                        sdk.add_box("led_strip", [0.38, 0.05, 0.10], [float(dx), -sy * 0.5 - 0.04, fz + 2.34], material=m_ind)
                elif sh.shaft_kind == "stairwell":
                    # Fire egress door on corridor side + ArchProto-style stepped double-run staircase!
                    sdk.add_box("metal_dark", [1.18, 0.08, 2.18], [0.0, -sy * 0.5 - 0.01, fz + 1.09], material=m_dark)
                    sdk.add_box("metal_brushed", [1.02, 0.10, 2.06], [0.0, -sy * 0.5 - 0.02, fz + 1.03], material=m_steel)
                    sdk.add_box("led_strip", [0.44, 0.05, 0.14], [0.0, -sy * 0.5 - 0.04, fz + 2.34], material=m_exit)
                    entry_land = min(1.05, sy * 0.26)
                    # Floor-level entry landing slab inside stairwell door (fills door-side slab void cleanly!)
                    sdk.add_box("primary", [sx - 0.24, entry_land + 0.14, 0.18], [0.0, -sy * 0.5 + entry_land * 0.5 + 0.06, fz - 0.09], material=m_step)
                    # Only build flights & handrails BELOW the top floor (NEVER poke through top-floor roof ceiling!)
                    is_top_floor = (fp.z1 >= zt - 0.25)
                    if not is_top_floor:
                        half_rh = fh * 0.5
                        n_steps = max(7, int(math.ceil(half_rh / 0.18)))
                        half_land = min(1.00, sy * 0.25)
                        run_len = max(1.20, sy - entry_land - half_land - 0.24)
                        lane_w = max(0.70, (sx - 0.44) * 0.5)
                        u_go = sx * 0.5 - 0.20 - lane_w * 0.5
                        u_ret = -sx * 0.5 + 0.20 + lane_w * 0.5
                        step_dy = run_len / n_steps
                        v_run_start = -sy * 0.5 + entry_land + 0.12
                        v_land_c = sy * 0.5 - half_land * 0.5 - 0.14
                        sdk.add_box("primary", [sx - 0.28, half_land, 0.14], [0.0, v_land_c, fz + half_rh - 0.07], material=m_step)
                        for s_i in range(n_steps):
                            t = (s_i + 0.5) / n_steps
                            sdk.add_box("primary", [lane_w, step_dy * 1.05, 0.08], [u_go, v_run_start + run_len * t, fz + half_rh * ((s_i + 1) / n_steps) - 0.05], material=m_step)
                            sdk.add_box("primary", [lane_w, step_dy * 1.05, 0.08], [u_ret, v_run_start + run_len * (1.0 - t), fz + half_rh + half_rh * ((s_i + 1) / n_steps) - 0.05], material=m_step)
                        diag = math.hypot(run_len, half_rh)
                        ang = math.degrees(math.atan2(half_rh, run_len))
                        sdk.add_box("metal_dark", [0.05, diag, 0.05], [0.0, v_run_start + run_len * 0.5, fz + half_rh * 0.5 + 0.78], rot_deg_xyz=(ang, 0.0, 0.0), material=m_dark)
                        sdk.add_box("metal_dark", [0.05, diag, 0.05], [0.0, v_run_start + run_len * 0.5, fz + half_rh * 1.5 + 0.78], rot_deg_xyz=(-ang, 0.0, 0.0), material=m_dark)
                    else:
                        # Top floor: protective horizontal guardrail bar around the stairwell landing edge (never penetrates roof!)
                        sdk.add_box("metal_dark", [sx - 0.36, 0.05, 0.05], [0.0, -sy * 0.5 + entry_land + 0.12, fz + 1.05], material=m_dark)

            sdk.append_to_scene(
                scene,
                prefix=f"{self.ctx.building_id}_intcore_{sh.shaft_id}",
                pos_xyz=[cx, cy, zb],
                yaw_rad=float(sh.yaw_rad) + door_yaw_off,
            )

    def _build_floor(self, scene: trimesh.Scene, fp: SolvedFloorPlanIR) -> None:
        origin = np.array(fp.origin_xy, dtype=float)
        u_dir = np.array(fp.u_dir, dtype=float)
        v_dir = np.array(fp.v_dir, dtype=float)

        m_wall = self._mat("int_wall", self.plan.wall_hex, metallic=0.0, roughness=0.84)
        m_wood = self._mat("int_wood", self.plan.floor_wood_hex, metallic=0.0, roughness=0.62)
        m_wood_dk = self._mat("int_wood_dk", "#614228", metallic=0.0, roughness=0.58)
        m_tile = self._mat("int_tile", self.plan.floor_tile_hex, metallic=0.04, roughness=0.36)
        m_dark = self._mat("int_dark", "#252B36", metallic=0.55, roughness=0.36)
        m_steel = self._mat("int_steel", "#B5BDC6", metallic=0.72, roughness=0.26)
        m_glass = self._mat("int_part_glass", "#BBE1F8", metallic=0.10, roughness=0.06, alpha=0.24)
        m_acc = self._mat("int_acc", self.plan.accent_hex, metallic=0.10, roughness=0.48)
        m_sofa = self._mat("int_sofa", "#8C6D56", metallic=0.0, roughness=0.88)
        m_bed = self._mat("int_bed_linen", "#EDEAE4", metallic=0.0, roughness=0.90)
        m_pillow = self._mat("int_pillow", "#5C7A6B", metallic=0.0, roughness=0.88)
        m_plant = self._mat("int_plant", "#2D6A4F", metallic=0.0, roughness=0.86)
        m_desk = self._mat("int_desk_white", "#F4F5F7", metallic=0.05, roughness=0.42)
        m_led_off = self._led_mat("int_office_led", self.plan.office_light_hex, strength=2.0)
        m_led_warm = self._led_mat("int_warm_led", self.plan.warm_light_hex, strength=2.1)

        for room in fp.rooms:
            rw = room.u1 - room.u0
            rd = room.v1 - room.v0
            rh = max(2.2, room.z1 - room.z0 - 0.24)
            if rw < 1.0 or rd < 1.0:
                continue

            uc, vc = 0.5 * (room.u0 + room.u1), 0.5 * (room.v0 + room.v1)
            pt = origin + u_dir * uc + v_dir * vc
            sdk = EnhancedModuleSDK(lighting_mode=self.lighting_mode)

            # 1. Finished floor (+0.02m above structural slab -> zero Z-fighting)
            is_wet = room.kind in ("bathroom", "restroom", "kitchen", "pantry", "corridor", "reception")
            sdk.add_box("retail_tile", [rw - 0.04, rd - 0.04, 0.03], [0.0, 0.0, 0.015], material=m_tile if is_wet else m_wood)

            # 2. Ceiling light panel (Day/Night randomized room illumination!)
            is_warm_room = room.kind in ("living_room", "bedroom", "hotel_room", "kitchen", "reception")
            ceil_hex = self.plan.warm_light_hex if is_warm_room else self.plan.office_light_hex
            m_ceil = self._glow_mat(f"int_ceil_{'w' if is_warm_room else 'c'}", ceil_hex, lit=room.lit_at_night, strength=1.85)
            sdk.add_box("interior_lit_ceiling", [rw * 0.68, rd * 0.68, 0.05], [0.0, 0.0, rh - 0.08], material=m_ceil)

            if room.kind == "corridor":
                # Corridor linear ceiling light strips
                for ux in np.linspace(-rw * 0.42, rw * 0.42, max(2, int(rw // 4.5))):
                    sdk.add_box("led_strip", [1.4, 0.16, 0.05], [float(ux), 0.0, rh - 0.10], material=m_led_warm)
                sdk.append_to_scene(scene, prefix=f"{self.ctx.building_id}_{room.room_id}", pos_xyz=[float(pt[0]), float(pt[1]), float(room.z0)], yaw_rad=fp.yaw_rad)
                continue

            # 3. Left & right partition walls ONLY where interior (NEVER blocking exterior facade windows!)
            wt = 0.12
            if room.build_left_wall:
                sdk.add_box("primary", [wt, rd - 0.06, rh], [-rw * 0.5 + wt * 0.5, 0.0, rh * 0.5], material=m_wall)
            if room.build_right_wall:
                sdk.add_box("primary", [wt, rd - 0.06, rh], [rw * 0.5 - wt * 0.5, 0.0, rh * 0.5], material=m_wall)

            # 4. Corridor-facing wall ONLY when not against exterior facade
            if room.build_corridor_wall and room.corridor_side in ("N", "S"):
                cy_wall = rd * 0.5 - wt * 0.5 if room.corridor_side == "N" else -rd * 0.5 + wt * 0.5
                door_w = min(1.05, rw * 0.34)
                flank_w = max(0.20, (rw - door_w) * 0.5)
                if room.glass_corridor_wall:
                    sdk.add_box("metal_dark", [rw, 0.08, 0.10], [0.0, cy_wall, rh - 0.06], material=m_dark)
                    sdk.add_box("glass", [flank_w, 0.04, rh - 0.12], [-door_w * 0.5 - flank_w * 0.5, cy_wall, (rh - 0.12) * 0.5], material=m_glass)
                    sdk.add_box("glass", [flank_w, 0.04, rh - 0.12], [door_w * 0.5 + flank_w * 0.5, cy_wall, (rh - 0.12) * 0.5], material=m_glass)
                else:
                    sdk.add_box("primary", [rw, wt, max(0.3, rh - 2.18)], [0.0, cy_wall, 2.18 + max(0.3, rh - 2.18) * 0.5], material=m_wall)
                    sdk.add_box("primary", [flank_w, wt, 2.18], [-door_w * 0.5 - flank_w * 0.5, cy_wall, 1.09], material=m_wall)
                    sdk.add_box("primary", [flank_w, wt, 2.18], [door_w * 0.5 + flank_w * 0.5, cy_wall, 1.09], material=m_wall)
                    sdk.add_box("retail_wood", [door_w - 0.08, 0.05, 2.10], [0.0, cy_wall, 1.05], material=m_wood_dk)

            # 5. Modern procedural furniture fit-out per RoomKind!
            y_ext_sign = 1.0 if room.exterior_side == "N" else -1.0
            self._populate_room_furniture(
                sdk, room, rw - 0.36, rd - 0.36, rh, y_ext_sign,
                m_wood, m_wood_dk, m_tile, m_dark, m_steel, m_glass, m_acc,
                m_sofa, m_bed, m_pillow, m_plant, m_desk, m_led_off, m_led_warm,
            )

            sdk.append_to_scene(
                scene,
                prefix=f"{self.ctx.building_id}_{room.room_id}",
                pos_xyz=[float(pt[0]), float(pt[1]), float(room.z0)],
                yaw_rad=fp.yaw_rad,
            )

    def _populate_room_furniture(
        self,
        sdk: EnhancedModuleSDK,
        room: RoomIR,
        iw: float,
        id_m: float,
        rh: float,
        y_ext_sign: float,
        m_wood, m_wood_dk, m_tile, m_dark, m_steel, m_glass, m_acc,
        m_sofa, m_bed, m_pillow, m_plant, m_desk, m_led_off, m_led_warm,
    ) -> None:
        k = room.kind
        area = iw * id_m
        # Skip furnishing tiny rooms so props never clip or overcrowd!
        if k in ("bathroom", "restroom"):
            if area < 3.6 or min(iw, id_m) < 1.65:
                return
        elif area < 6.0 or min(iw, id_m) < 2.0:
            return

        if k in ("open_office", "lab_zone"):
            # Modern workstation rows + monitors + ergonomic chairs + suspended linear light bars
            # Scale up cleanly for large open-plan rooms so big rooms are never sparse!
            n_cols = max(1, min(6, int(iw // 1.55)))
            n_rows = max(1, min(4, int(id_m // 2.05)))
            y_span = min(id_m * 0.36, max(0.0, (n_rows - 1) * 1.15))
            for r_i, dy in enumerate(np.linspace(-y_span, y_span, n_rows) if n_rows > 1 else [0.0]):
                desk_w = min(iw * 0.86, n_cols * 1.45)
                sdk.add_box("primary", [desk_w, 1.15, 0.05], [0.0, float(dy), 0.74], material=m_desk)
                # Metal trestle legs
                for lx in (-desk_w * 0.45, 0.0, desk_w * 0.45):
                    sdk.add_box("metal_dark", [0.05, 1.05, 0.72], [lx, float(dy), 0.36], material=m_dark)
                # Acoustic desk divider + dual monitors + office chairs
                sdk.add_box("accent", [desk_w * 0.94, 0.04, 0.34], [0.0, float(dy), 0.92], material=m_acc)
                for cx in np.linspace(-desk_w * 0.38, desk_w * 0.38, n_cols):
                    for side in (-1.0, 1.0):
                        sdk.add_box("metal_dark", [0.46, 0.04, 0.30], [float(cx), float(dy) + side * 0.16, 0.98], material=m_dark)
                        sdk.add_box("fabric", [0.46, 0.46, 0.46], [float(cx), float(dy) + side * 0.82, 0.23], material=m_dark)
                        sdk.add_box("fabric", [0.44, 0.08, 0.44], [float(cx), float(dy) + side * 1.02, 0.62], material=m_dark)
                # Suspended linear LED light bar above each workstation row
                sdk.add_box("led_strip", [desk_w * 0.82, 0.08, 0.06], [0.0, float(dy), min(rh - 0.35, 2.38)], material=m_led_off)
            # Large office bonus: side credenza storage + corner plants along solid side walls
            if area >= 28.0:
                for side_s, has_w in ((-1.0, room.build_left_wall), (1.0, room.build_right_wall)):
                    if has_w:
                        sdk.add_box("retail_wood", [0.46, min(2.6, id_m * 0.45), 0.86], [side_s * (iw * 0.5 - 0.28), 0.0, 0.43], material=m_wood)
                sdk.add_cylinder("ceramic", radius=0.22, height=0.40, center_xyz=[-iw * 0.40, id_m * 0.36 * y_ext_sign, 0.20], sections=10, material=m_tile)
                sdk.add_cylinder("primary", radius=0.34, height=0.82, center_xyz=[-iw * 0.40, id_m * 0.36 * y_ext_sign, 0.78], sections=10, material=m_plant)

        elif k == "conference_room":
            # Modern oak boardroom table + chairs + wall-mounted display screen (scales up for large boardrooms!)
            tw = min(iw * 0.72, 6.2)
            td = min(id_m * 0.46, 1.65)
            sdk.add_box("retail_wood", [tw, td, 0.06], [0.0, 0.0, 0.75], material=m_wood)
            sdk.add_box("metal_dark", [tw * 0.65, 0.18, 0.72], [0.0, 0.0, 0.36], material=m_dark)
            n_ch = max(2, min(8, int(tw // 0.78)))
            for cx in np.linspace(-tw * 0.42, tw * 0.42, n_ch):
                for sy in (-td * 0.5 - 0.32, td * 0.5 + 0.32):
                    sdk.add_box("fabric", [0.46, 0.44, 0.46], [float(cx), sy, 0.23], material=m_sofa)
                    sdk.add_box("fabric", [0.44, 0.08, 0.42], [float(cx), sy + (0.20 if sy > 0 else -0.20), 0.60], material=m_sofa)
            # Wall-mounted presentation screen ONLY on an interior partition wall (NEVER blocking exterior windows!)
            if room.build_left_wall:
                sdk.add_box("metal_dark", [0.06, min(2.2, id_m * 0.52), 1.10], [-iw * 0.48, 0.0, 1.48], material=m_dark)
                sdk.add_box("led_strip", [0.08, min(2.0, id_m * 0.46), 0.94], [-iw * 0.46, 0.0, 1.48], material=m_led_off)
            elif room.build_right_wall:
                sdk.add_box("metal_dark", [0.06, min(2.2, id_m * 0.52), 1.10], [iw * 0.48, 0.0, 1.48], material=m_dark)
                sdk.add_box("led_strip", [0.08, min(2.0, id_m * 0.46), 0.94], [iw * 0.46, 0.0, 1.48], material=m_led_off)
            if area >= 26.0:
                # Add credenza & twin corner plants in large conference rooms
                if room.build_right_wall and room.build_left_wall:
                    sdk.add_box("retail_wood", [0.45, min(2.4, id_m * 0.44), 0.80], [iw * 0.48 - 0.25, 0.0, 0.40], material=m_wood_dk)
                for px in (-iw * 0.40, iw * 0.40):
                    sdk.add_cylinder("ceramic", radius=0.20, height=0.38, center_xyz=[px, id_m * 0.36 * y_ext_sign, 0.19], sections=10, material=m_tile)
                    sdk.add_cylinder("primary", radius=0.30, height=0.76, center_xyz=[px, id_m * 0.36 * y_ext_sign, 0.74], sections=10, material=m_plant)

        elif k == "private_office":
            # Executive desk + ergonomic chair + visitor chairs + credenza + plant
            sdk.add_box("retail_wood", [min(2.1, iw * 0.54), 0.88, 0.06], [0.0, 0.0, 0.75], material=m_wood_dk)
            sdk.add_box("metal_dark", [min(2.0, iw * 0.50), 0.72, 0.72], [0.0, 0.0, 0.36], material=m_dark)
            sdk.add_box("fabric", [0.54, 0.54, 0.96], [0.0, 0.72 * y_ext_sign, 0.48], material=m_sofa)
            sdk.add_box("retail_wood", [0.48, min(2.0, id_m * 0.5), 0.82], [iw * 0.38, 0.0, 0.41], material=m_wood)
            sdk.add_cylinder("ceramic", radius=0.20, height=0.38, center_xyz=[-iw * 0.38, id_m * 0.32 * y_ext_sign, 0.19], sections=10, material=m_tile)
            sdk.add_cylinder("primary", radius=0.30, height=0.72, center_xyz=[-iw * 0.38, id_m * 0.32 * y_ext_sign, 0.72], sections=10, material=m_plant)
            if area >= 24.0 and iw >= 5.0:
                # Visitor sofa + low coffee table in large executive offices
                lx = -iw * 0.28
                ly = -0.22 * id_m * y_ext_sign
                sdk.add_box("fabric", [min(1.8, iw * 0.32), 0.80, 0.42], [lx, ly, 0.21], material=m_sofa)
                sdk.add_box("retail_wood", [0.95, 0.52, 0.36], [lx, ly + 0.82 * y_ext_sign, 0.18], material=m_wood)

        elif k == "reception":
            # Modern marble reception counter + glowing feature logo wall + lounge sofa
            sdk.add_box("ceramic", [min(2.8, iw * 0.54), 0.72, 1.02], [0.0, 0.0, 0.51], material=m_tile)
            sdk.add_box("led_strip", [min(2.4, iw * 0.46), 0.06, 0.16], [0.0, -0.37 * y_ext_sign, 0.78], material=m_led_warm)
            sdk.add_box("fabric", [min(2.0, iw * 0.40), 0.80, 0.44], [-iw * 0.26, 0.30 * id_m * y_ext_sign, 0.22], material=m_sofa)
            if area >= 26.0:
                sdk.add_box("fabric", [min(1.8, iw * 0.36), 0.80, 0.44], [iw * 0.26, 0.30 * id_m * y_ext_sign, 0.22], material=m_sofa)
                sdk.add_box("retail_wood", [1.05, 0.60, 0.36], [0.0, 0.30 * id_m * y_ext_sign, 0.18], material=m_wood)

        elif k == "living_room":
            # L-shaped modern sofa + coffee table + TV console + warm floor lamp + potted tree
            # For large living rooms (area >= 24m2), split cleanly into Lounge Zone + Dining Zone so it's never empty!
            has_dining = (area >= 24.0 and iw >= 5.6)
            lx_off = -iw * 0.20 if has_dining else 0.0
            sy = -0.18 * id_m * y_ext_sign
            sw_s = min(2.6, (iw * 0.44 if has_dining else iw * 0.62))
            sdk.add_box("fabric", [sw_s, 0.90, 0.42], [lx_off, sy, 0.21], material=m_sofa)
            sdk.add_box("fabric", [sw_s, 0.20, 0.44], [lx_off, sy - 0.35 * y_ext_sign, 0.56], material=m_sofa)
            sdk.add_box("retail_wood", [1.20, 0.64, 0.36], [lx_off, sy + 0.92 * y_ext_sign, 0.18], material=m_wood)
            # Low TV console along opposite side
            sdk.add_box("retail_wood", [min(2.1, sw_s * 0.88), 0.42, 0.46], [lx_off, id_m * 0.34 * y_ext_sign, 0.23], material=m_wood_dk)
            sdk.add_box("metal_dark", [1.40, 0.06, 0.80], [lx_off, id_m * 0.34 * y_ext_sign, 1.02], material=m_dark)
            # Warm arc floor lamp + indoor plant
            sdk.add_cylinder("metal_brushed", radius=0.025, height=1.68, center_xyz=[lx_off + sw_s * 0.56, sy, 0.84], sections=8, material=m_steel)
            sdk.add_cylinder("led_strip", radius=0.20, height=0.24, center_xyz=[lx_off + sw_s * 0.56, sy, 1.72], sections=10, material=m_led_warm)
            sdk.add_cylinder("ceramic", radius=0.20, height=0.38, center_xyz=[-iw * 0.40, id_m * 0.30 * y_ext_sign, 0.19], sections=10, material=m_tile)
            sdk.add_cylinder("primary", radius=0.32, height=0.78, center_xyz=[-iw * 0.40, id_m * 0.30 * y_ext_sign, 0.75], sections=10, material=m_plant)
            if has_dining:
                # Dining table + 4 chairs + sideboard in the secondary half of large living rooms
                dx_c = iw * 0.26
                dtw = min(1.85, iw * 0.30)
                dtd = min(1.00, id_m * 0.28)
                sdk.add_box("retail_wood", [dtw, dtd, 0.05], [dx_c, 0.05 * id_m * y_ext_sign, 0.75], material=m_wood)
                sdk.add_box("metal_dark", [dtw * 0.65, 0.12, 0.72], [dx_c, 0.05 * id_m * y_ext_sign, 0.36], material=m_dark)
                for cx_d in (-dtw * 0.28, dtw * 0.28):
                    for sy_d in (-dtd * 0.5 - 0.28, dtd * 0.5 + 0.28):
                        sdk.add_box("fabric", [0.44, 0.44, 0.46], [dx_c + cx_d, 0.05 * id_m * y_ext_sign + sy_d, 0.23], material=m_sofa)
                if room.build_right_wall:
                    sdk.add_box("retail_wood", [0.42, min(1.9, id_m * 0.42), 0.85], [iw * 0.5 - 0.25, 0.05 * id_m * y_ext_sign, 0.425], material=m_wood_dk)

        elif k in ("bedroom", "hotel_room"):
            # Modern platform king/queen bed placed against a SOLID SIDE WALL (headboard flush to ±X wall!)
            # -> Leaves 100% clear unobstructed entry walkway from corridor door to exterior window!
            side_s = -1.0 if room.build_left_wall else (1.0 if room.build_right_wall else -1.0)
            b_len_x = min(2.05, max(1.55, iw * 0.48))
            b_wid_y = min(1.85, max(1.30, id_m * 0.42))
            head_x = side_s * (iw * 0.5 - 0.08)
            bed_cx = head_x - side_s * (b_len_x * 0.5 + 0.06)
            bed_cy = 0.14 * id_m * y_ext_sign
            sdk.add_box("retail_wood", [b_len_x + 0.10, b_wid_y + 0.12, 0.26], [bed_cx, bed_cy, 0.13], material=m_wood_dk)
            sdk.add_box("fabric", [b_len_x, b_wid_y, 0.24], [bed_cx, bed_cy, 0.38], material=m_bed)
            sdk.add_box("retail_wood", [0.12, b_wid_y + 0.30, 1.08], [head_x, bed_cy, 0.54], material=m_wood)
            for py in (-b_wid_y * 0.24, b_wid_y * 0.24):
                sdk.add_box("fabric", [0.36, 0.56, 0.14], [head_x - side_s * 0.28, bed_cy + py, 0.56], material=m_pillow)
            if id_m >= 3.0:
                for ny in (-b_wid_y * 0.5 - 0.32, b_wid_y * 0.5 + 0.32):
                    if abs(bed_cy + ny) < id_m * 0.45:
                        sdk.add_box("retail_wood", [0.42, 0.44, 0.50], [head_x - side_s * 0.24, bed_cy + ny, 0.25], material=m_wood)
                        sdk.add_cylinder("led_strip", radius=0.11, height=0.22, center_xyz=[head_x - side_s * 0.24, bed_cy + ny, 0.64], sections=10, material=m_led_warm)
            opp_s = -side_s
            opp_has_wall = room.build_right_wall if opp_s > 0 else room.build_left_wall
            if opp_has_wall and iw >= 3.0:
                sdk.add_box("primary", [0.54, min(1.65, id_m * 0.36), 2.15], [opp_s * (iw * 0.5 - 0.30), bed_cy, 1.08], material=m_desk)
            # Large bedroom / suite bonus: lounge chair + side table + study desk near opposite side
            if area >= 22.0 and iw >= 4.8:
                lx = opp_s * (iw * 0.28)
                ly = 0.26 * id_m * y_ext_sign
                sdk.add_box("retail_wood", [1.20, 0.58, 0.05], [lx, ly, 0.74], material=m_wood)
                sdk.add_box("metal_dark", [1.10, 0.50, 0.72], [lx, ly, 0.36], material=m_dark)
                sdk.add_box("fabric", [0.50, 0.50, 0.46], [lx, ly - 0.56 * y_ext_sign, 0.23], material=m_sofa)

        elif k in ("kitchen", "pantry"):
            # Place kitchen/pantry counter flush against a SOLID SIDE WALL (corridor door 100% clear!)
            side_s = -1.0 if room.build_left_wall else (1.0 if room.build_right_wall else -1.0)
            k_len_y = min(id_m * 0.64, 2.8)
            kx = side_s * (iw * 0.5 - 0.34)
            ky = 0.08 * id_m * y_ext_sign
            sdk.add_box("primary", [0.64, k_len_y, 0.88], [kx, ky, 0.44], material=m_desk)
            sdk.add_box("ceramic", [0.68, k_len_y + 0.04, 0.05], [kx, ky, 0.90], material=m_tile)
            sdk.add_box("retail_wood", [0.36, k_len_y * 0.72, 0.68], [side_s * (iw * 0.5 - 0.20), ky, 1.92], material=m_wood)
            sdk.add_box("metal_brushed", [0.68, 0.70, 1.92], [kx, ky + k_len_y * 0.45 * y_ext_sign, 0.96], material=m_steel)

        elif k in ("bathroom", "restroom"):
            # === RECOGNIZABLE MODERN RESTROOM / BATHROOM — ALL FIXTURES ALONG SOLID SIDE WALLS (DOORWAY 100% CLEAR!) ===
            m_porc = self._mat("int_porcelain", "#FFFFFF", metallic=0.05, roughness=0.18)
            m_stall = self._mat("int_wc_stall", "#CFC8BE", metallic=0.02, roughness=0.55)
            # Pick solid side wall for vanity + backlit mirror (parallel to Y axis, facing inward into clear central aisle!)
            van_s = -1.0 if room.build_left_wall else (1.0 if room.build_right_wall else -1.0)
            v_len_y = min(id_m * 0.54, 2.2)
            vx = van_s * (iw * 0.5 - 0.30)
            vy_c = 0.12 * id_m * y_ext_sign  # shifted away from corridor door!
            sdk.add_box("ceramic", [0.54, v_len_y, 0.84], [vx, vy_c, 0.42], material=m_tile)
            n_basins = 2 if v_len_y >= 1.45 else 1
            for by in ([-v_len_y * 0.25, v_len_y * 0.25] if n_basins == 2 else [0.0]):
                sdk.add_cylinder("ceramic", radius=0.20, height=0.12, center_xyz=[vx, vy_c + by, 0.88], sections=12, material=m_porc)
                sdk.add_box("metal_brushed", [0.12, 0.04, 0.18], [vx + van_s * 0.16, vy_c + by, 0.94], material=m_steel)
            # Backlit LED mirror mounted FLUSH on the solid side wall facing into the room!
            sdk.add_box("led_strip", [0.05, v_len_y * 0.86, 0.86], [van_s * (iw * 0.5 - 0.05), vy_c, 1.48], material=m_led_off)
            sdk.add_box("glass", [0.06, v_len_y * 0.78, 0.76], [van_s * (iw * 0.5 - 0.08), vy_c, 1.48], material=m_steel)

            # Opposite solid side wall (or further down same wall if opposite is exterior window): Ceramic Toilets + Stalls/Shower!
            opp_s = -van_s
            opp_is_solid = room.build_right_wall if opp_s > 0 else room.build_left_wall
            wc_s = opp_s if (opp_is_solid and iw >= 2.2) else van_s
            wc_x = wc_s * (iw * 0.5 - 0.36)
            if k == "restroom" and wc_s != van_s:
                n_stalls = max(1, min(3, int(id_m // 1.25)))
                for s_i, sy in enumerate(np.linspace(-id_m * 0.12, id_m * 0.34, n_stalls) if n_stalls > 1 else [vy_c]):
                    sy_use = float(sy) * y_ext_sign
                    sdk.add_cylinder("ceramic", radius=0.18, height=0.40, center_xyz=[wc_x, sy_use, 0.20], sections=12, material=m_porc)
                    sdk.add_box("ceramic", [0.20, 0.38, 0.44], [wc_x + wc_s * 0.20, sy_use, 0.56], material=m_porc)
                    if s_i < n_stalls - 1:
                        div_y = (float(sy) + (0.46 * id_m / max(1, n_stalls - 1)) * 0.5) * y_ext_sign
                        sdk.add_box("primary", [min(1.15, iw * 0.42), 0.05, 1.85], [wc_x, div_y, 1.05], material=m_stall)
            else:
                # Private bathroom or single-wall restroom: Ceramic toilet + walk-in glass shower tucked clear of door!
                wc_y = (0.28 * id_m if wc_s == van_s else 0.08 * id_m) * y_ext_sign
                sdk.add_cylinder("ceramic", radius=0.18, height=0.40, center_xyz=[wc_x, wc_y, 0.20], sections=12, material=m_porc)
                sdk.add_box("ceramic", [0.20, 0.38, 0.44], [wc_x + wc_s * 0.20, wc_y, 0.56], material=m_porc)
                if iw >= 2.2:
                    sh_y = 0.30 * id_m * y_ext_sign
                    sdk.add_box("glass", [min(1.05, iw * 0.38), 0.05, 2.05], [opp_s * (iw * 0.5 - 0.52), sh_y - 0.52 * y_ext_sign, 1.03], material=m_glass)
                    sdk.add_box("ceramic", [min(1.00, iw * 0.36), 0.96, 0.08], [opp_s * (iw * 0.5 - 0.52), sh_y, 0.04], material=m_porc)
