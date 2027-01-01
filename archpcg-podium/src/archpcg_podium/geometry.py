from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional, Sequence, Tuple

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
from archpcg_podium.mall_solver import EscalatorFlightIR, MallInlineShopIR, SolvedMallPlan
from archpcg_podium.retail_solver import SolvedLobbyZone, SolvedShopSegment


class PodiumGeometryBuilder:
    """Procedural 3D builder for street-front retail storefronts, shop interiors, and multi-floor malls."""

    def __init__(self, ctx: BuildingContextIR, lighting_mode: Literal["day", "night"] = "day") -> None:
        self.ctx = ctx
        self.lighting_mode: Literal["day", "night"] = lighting_mode
        self._mat_cache: Dict[str, trimesh.visual.material.PBRMaterial] = {}

    def _mat(
        self,
        key: str,
        hex_str: str,
        metallic: float = 0.05,
        roughness: float = 0.65,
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

    def _glow_mat(self, key: str, hex_str: str, strength: float = 1.8) -> trimesh.visual.material.PBRMaterial:
        if key not in self._mat_cache:
            self._mat_cache[key] = make_interior_glow_material(
                color_hex=hex_str, lit=True, night_strength=strength, mode=self.lighting_mode
            )
        return self._mat_cache[key]

    def _led_mat(self, key: str, hex_str: str, strength: float = 2.4) -> trimesh.visual.material.PBRMaterial:
        if key not in self._mat_cache:
            self._mat_cache[key] = make_led_strip_material(
                color_hex=hex_str, night_strength=strength, mode=self.lighting_mode
            )
        return self._mat_cache[key]

    def build_scene(
        self,
        shop_segments: Sequence[SolvedShopSegment],
        mall_plan: Optional[SolvedMallPlan] = None,
        lobbies: Optional[Sequence[SolvedLobbyZone]] = None,
        vertical_shafts: Optional[VerticalShaftRegistry] = None,
    ) -> trimesh.Scene:
        scene = trimesh.Scene()
        for seg in shop_segments:
            self._build_shop_segment(scene, seg)
        for lobby in (lobbies or []):
            self._build_entrance_lobby(scene, lobby)
        if mall_plan is not None:
            self._build_mall_assembly(scene, mall_plan)
        if vertical_shafts is not None:
            p_zs = (
                list(mall_plan.floor_zs)
                if mall_plan is not None
                else (list(self.ctx.podium_aperture.floor_zs) if self.ctx.podium_aperture else [])
            )
            if len(p_zs) >= 2:
                self._build_shaft_core_enclosures(scene, p_zs, vertical_shafts)
        return scene

    def _build_entrance_lobby(self, scene: trimesh.Scene, lobby: SolvedLobbyZone) -> None:
        """Build an OPEN through-arcade entrance hall behind ArchProto's main_entrance doors (NO blocking wall!)."""
        sw = lobby.s1 - lobby.s0
        sh = max(2.6, lobby.z1 - lobby.z0 - 0.24)
        d_in = max(3.6, lobby.depth_m)
        sc = 0.5 * (lobby.s0 + lobby.s1)
        p0 = np.array(lobby.p0, dtype=float)
        edir = np.array(lobby.edir, dtype=float)
        pt = p0 + edir * sc

        m_floor = self._mat("lobby_marble", "#EAE4DA", metallic=0.08, roughness=0.22)
        m_wood = self._mat("retail_wood", "#B07D4F", metallic=0.0, roughness=0.64)
        m_brass = self._mat("prop_brass", "#D8B36A", metallic=0.76, roughness=0.26)
        m_plant = self._mat("prop_plant", "#2D6A4F", metallic=0.0, roughness=0.85)
        m_ceil = self._glow_mat("lobby_ceil", "#FFF2DA", strength=1.8)
        m_led = self._led_mat("lobby_led", "#FFD88A", strength=2.2)

        sdk = EnhancedModuleSDK(lighting_mode=self.lighting_mode)
        # Continuous polished marble through-arcade floor extending cleanly into the central interior corridor
        sdk.add_box("retail_tile", [sw + 0.10, d_in + 2.4, 0.04], [0.0, (d_in + 2.4) * 0.5, 0.02], material=m_floor)
        # Warm glowing recessed ceiling cove + linear architectural LED ribs overhead (100% open sightline below!)
        sdk.add_box("interior_lit_ceiling", [sw * 0.78, d_in * 0.85, 0.06], [0.0, d_in * 0.5, sh - 0.10], material=m_ceil)
        for ry in np.linspace(0.8, d_in - 0.4, 3):
            sdk.add_box("led_strip", [sw * 0.72, 0.08, 0.06], [0.0, float(ry), sh - 0.16], material=m_led)
        # Decorative brass portal arch frame at inner corridor threshold (open walk-through, ZERO blocking wall!)
        sdk.add_box("metal_brushed", [0.10, 0.16, sh], [-sw * 0.5 + 0.06, d_in, sh * 0.5], material=m_brass)
        sdk.add_box("metal_brushed", [0.10, 0.16, sh], [sw * 0.5 - 0.06, d_in, sh * 0.5], material=m_brass)
        sdk.add_box("metal_brushed", [sw, 0.18, 0.24], [0.0, d_in, sh - 0.12], material=m_brass)
        # Flanking potted indoor trees tucked neatly near threshold corners (clear central walk path!)
        for px in (-sw * 0.40, sw * 0.40):
            sdk.add_cylinder("ceramic", radius=0.20, height=0.42, center_xyz=[px, 0.75, 0.21], sections=10, material=m_floor)
            sdk.add_cylinder("primary", radius=0.32, height=0.88, center_xyz=[px, 0.75, 0.85], sections=10, material=m_plant)
        # Compact wood bench tucked along rear-left threshold (never blocking straight-ahead circulation!)
        sdk.add_box("retail_wood", [0.52, 1.35, 0.44], [-sw * 0.36, d_in * 0.68, 0.22], material=m_wood)

        sdk.append_to_scene(scene, prefix=lobby.lobby_id, pos_xyz=[float(pt[0]), float(pt[1]), float(lobby.z0)], yaw_rad=lobby.yaw_rad)

    def _build_shaft_core_enclosures(
        self,
        scene: trimesh.Scene,
        floor_zs: Sequence[float],
        vertical_shafts: VerticalShaftRegistry,
    ) -> None:
        """Enclose every VerticalShaftIR passing through the podium so NO unguarded slab voids remain open!"""
        m_wall = self._mat("core_stone", "#E6E2DA", metallic=0.04, roughness=0.72)
        m_steel = self._mat("core_steel", "#B2BAC4", metallic=0.76, roughness=0.26)
        m_dark = self._mat("core_dark", "#252B36", metallic=0.65, roughness=0.34)
        m_exit = self._led_mat("core_exit_green", "#22C55E", strength=2.2)
        m_ind = self._led_mat("core_elev_amber", "#F59E0B", strength=2.0)

        podium_z0 = float(floor_zs[0])
        podium_z1 = float(floor_zs[-1])
        n_floors = len(floor_zs) - 1

        for sh in vertical_shafts.shafts:
            if sh.z_bottom > podium_z1 - 0.5:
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
            wt = 0.18
            sdk = EnhancedModuleSDK(lighting_mode=self.lighting_mode)
            total_h = max(2.5, podium_z1 - podium_z0)
            # Full-height 4-sided structural core walls sealing the slab void cleanly across all podium floors
            sdk.add_box("primary", [sx, wt, total_h], [0.0, sy * 0.5 - wt * 0.5, total_h * 0.5], material=m_wall)
            sdk.add_box("primary", [sx, wt, total_h], [0.0, -sy * 0.5 + wt * 0.5, total_h * 0.5], material=m_wall)
            sdk.add_box("primary", [wt, sy, total_h], [-sx * 0.5 + wt * 0.5, 0.0, total_h * 0.5], material=m_wall)
            sdk.add_box("primary", [wt, sy, total_h], [sx * 0.5 - wt * 0.5, 0.0, total_h * 0.5], material=m_wall)
            # Architectural doors & real stepped double-run staircases (reusing ArchProto's stepped stairwell layout!)
            m_step = self._mat("core_stair_conc", "#C9C6BE", metallic=0.02, roughness=0.80)
            for f_idx in range(n_floors):
                fz = float(floor_zs[f_idx]) - podium_z0
                fh = float(floor_zs[f_idx + 1]) - float(floor_zs[f_idx])
                if sh.shaft_kind == "elevator_shaft":
                    n_cabs = 1 if sx <= 2.8 else (2 if sx <= 4.4 else 3)
                    for dx in (np.linspace(-sx * 0.26, sx * 0.26, n_cabs) if n_cabs > 1 else [0.0]):
                        sdk.add_box("metal_dark", [1.14, 0.10, 2.22], [float(dx), -sy * 0.5 - 0.01, fz + 1.11], material=m_dark)
                        sdk.add_box("metal_brushed", [1.00, 0.12, 2.10], [float(dx), -sy * 0.5 - 0.02, fz + 1.05], material=m_steel)
                        sdk.add_box("led_strip", [0.40, 0.06, 0.12], [float(dx), -sy * 0.5 - 0.04, fz + 2.36], material=m_ind)
                elif sh.shaft_kind == "stairwell":
                    sdk.add_box("metal_dark", [1.18, 0.10, 2.20], [0.0, -sy * 0.5 - 0.01, fz + 1.10], material=m_dark)
                    sdk.add_box("metal_brushed", [1.02, 0.12, 2.08], [0.0, -sy * 0.5 - 0.02, fz + 1.04], material=m_steel)
                    sdk.add_box("led_strip", [0.46, 0.06, 0.14], [0.0, -sy * 0.5 - 0.04, fz + 2.38], material=m_exit)
                    entry_land = min(1.05, sy * 0.26)
                    # Floor-level entry landing slab inside stairwell door on every floor >= 1 (fills door-side void cleanly!)
                    if f_idx >= 1:
                        sdk.add_box("primary", [sx - 0.24, entry_land + 0.14, 0.18], [0.0, -sy * 0.5 + entry_land * 0.5 + 0.06, fz - 0.09], material=m_step)
                    # Real stepped double-run staircase + mid-landing + handrails (strictly within floor height!)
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

            sdk.append_to_scene(
                scene,
                prefix=f"{self.ctx.building_id}_core_{sh.shaft_id}",
                pos_xyz=[cx, cy, podium_z0],
                yaw_rad=float(sh.yaw_rad) + door_yaw_off,
            )

    def _build_shop_segment(self, scene: trimesh.Scene, seg: SolvedShopSegment) -> None:
        sdk = EnhancedModuleSDK(lighting_mode=self.lighting_mode)
        sw = seg.s1 - seg.s0
        sh = seg.z1 - seg.z0
        if sw < 0.8 or sh < 2.0:
            return

        sc = 0.5 * (seg.s0 + seg.s1)
        p0 = np.array(seg.p0, dtype=float)
        edir = np.array(seg.edir, dtype=float)
        pt = p0 + edir * sc
        anchor = [float(pt[0]), float(pt[1]), float(seg.z0)]

        # Materials matched to shop brand palette
        m_frame = self._mat(f"frame_{seg.spec.primary_color_hex}", seg.spec.primary_color_hex, metallic=0.35, roughness=0.42)
        m_accent = self._mat(f"acc_{seg.spec.accent_color_hex}", seg.spec.accent_color_hex, metallic=0.35, roughness=0.38)
        m_dark = self._mat("dark_mullion", "#1E242B", metallic=0.65, roughness=0.30)
        m_glass = self._mat("shop_glass", "#B8D8EE", metallic=0.10, roughness=0.06, alpha=0.16)
        m_wood = self._mat("retail_wood", "#B07D4F", metallic=0.0, roughness=0.64)
        m_wood_dk = self._mat("retail_wood_dk", "#5E3E24", metallic=0.0, roughness=0.58)
        m_floor = self._mat("shop_tile", "#E6E2DA", metallic=0.04, roughness=0.35)
        m_wall_in = self._mat("shop_wall_in", "#F2EFE9", metallic=0.0, roughness=0.84)
        m_ceil_glow = self._glow_mat(f"ceil_{seg.spec.shop_type}", "#FFF0D1", strength=1.8)
        m_led = self._led_mat(f"led_{seg.spec.accent_color_hex}", seg.spec.accent_color_hex, strength=2.2)

        # 1. Seam-sealed outer perimeter storefront frame (flush at y=0, 0.28m thick inward + overlaps!)
        # Left & right solid divider piers (0.28m wide each)
        pier_w = min(0.32, sw * 0.08)
        sdk.add_box("primary", [pier_w, 0.30, sh], [-sw * 0.5 + pier_w * 0.5, 0.14, sh * 0.5], material=m_frame)
        sdk.add_box("primary", [pier_w, 0.30, sh], [sw * 0.5 - pier_w * 0.5, 0.14, sh * 0.5], material=m_frame)

        # Top lintel fascia backing panel (from lintel_z0 to z1 -> exact sign mount backing!)
        lintel_local_z0 = max(2.2, seg.lintel_z0 - seg.z0)
        lintel_h = max(0.35, sh - lintel_local_z0)
        sdk.add_box("primary", [sw, 0.32, lintel_h], [0.0, 0.14, lintel_local_z0 + lintel_h * 0.5], material=m_frame)
        # Subtle glowing accent trim along bottom of lintel
        sdk.add_box("led_strip", [sw - 0.12, 0.06, 0.05], [0.0, -0.02, lintel_local_z0 + 0.03], material=m_led)

        # Bottom stallriser plinth (0.16m high base curb)
        sdk.add_box("primary", [sw, 0.30, 0.18], [0.0, 0.14, 0.09], material=m_dark)

        # 2. Glazed storefront showcase window + double glass entrance door
        inner_w = max(0.5, sw - 2.0 * pier_w)
        win_h = max(1.6, lintel_local_z0 - 0.18)
        win_zc = 0.18 + win_h * 0.5

        if seg.is_mall_glazing or seg.is_corner_return or seg.floor_idx > 0 or seg.is_shaft_backed:
            # Full-height showcase/core glass + slim dark mullions (NEVER put exterior street doors on 2F+, corner returns, or shaft cores!)
            sdk.add_box("glass", [inner_w, 0.05, win_h], [0.0, 0.10, win_zc], material=m_glass)
            n_mul = max(2, int(round(inner_w / 2.0)))
            for mx in np.linspace(-inner_w * 0.48, inner_w * 0.48, n_mul + 1):
                sdk.add_box("metal_dark", [0.07, 0.14, win_h], [float(mx), 0.10, win_zc], material=m_dark)
        else:
            # Recessed shop entrance door (1.5m wide) + wide showcase glass window
            door_w = min(1.55, inner_w * 0.38)
            recess = min(0.55, seg.spec.recess_door_m)
            door_x = -inner_w * 0.5 + door_w * 0.5 + 0.08
            show_w = max(0.4, inner_w - door_w - 0.12)
            show_x = inner_w * 0.5 - show_w * 0.5 - 0.04

            # Recessed door alcove frame + double glass leaf doors + metal handles
            sdk.add_box("metal_dark", [door_w + 0.08, 0.10, 0.08], [door_x, recess, min(win_h + 0.14, 2.48)], material=m_dark)
            sdk.add_box("glass", [door_w - 0.08, 0.04, min(win_h - 0.04, 2.28)], [door_x, recess, 0.18 + min(win_h - 0.04, 2.28) * 0.5], material=m_glass)
            for hx in (-0.10, 0.10):
                sdk.add_box("metal_brushed", [0.04, 0.08, 0.65], [door_x + hx, recess - 0.04, 1.15], material=m_accent)
            # Side return glass into recessed door
            if recess > 0.12:
                sdk.add_box("glass", [0.04, recess, win_h], [door_x + door_w * 0.5, recess * 0.5, win_zc], material=m_glass)
                sdk.add_box("glass", [0.04, recess, win_h], [door_x - door_w * 0.5, recess * 0.5, win_zc], material=m_glass)

            # Main display window glass + vertical mullions
            sdk.add_box("glass", [show_w, 0.04, win_h], [show_x, 0.08, win_zc], material=m_glass)
            sdk.add_box("metal_dark", [show_w + 0.04, 0.10, 0.07], [show_x, 0.08, 0.18 + win_h - 0.03], material=m_dark)

            # 3. Shop Interior Fit-out (floor tile + side/back partition walls + warm lit ceiling + props!)
            d_in = seg.interior_depth_m
            if d_in >= 1.5 and not seg.is_mall_glazing:
                # Raised finished floor tile (+0.02m above structural slab -> ZERO Z-fighting!)
                sdk.add_box("retail_tile", [sw - 0.12, d_in, 0.04], [0.0, 0.20 + d_in * 0.5, 0.02], material=m_floor)
                # Left, right, and rear interior walls — open portals onto building corners, adjacent lobby & inner corridor!
                w_h = max(2.2, sh - seg.slab_thickness_m - 0.06)
                open_left = seg.openness == "open_360" or (seg.openness == "corner_two_sides" and seg.open_side in ("left", "both"))
                open_right = seg.openness == "open_360" or (seg.openness == "corner_two_sides" and seg.open_side in ("right", "both"))
                lobby_left = seg.lobby_open_side in ("left", "both")
                lobby_right = seg.lobby_open_side in ("right", "both")

                if open_left:
                    sdk.add_box("metal_dark", [0.08, 0.08, w_h], [-sw * 0.5 + 0.06, 0.20 + d_in - 0.06, w_h * 0.5], material=m_dark)
                elif lobby_left:
                    # Wide open glazed inner shop entrance facing the main lobby (walk directly from lobby into shop!)
                    sdk.add_box("metal_dark", [0.12, d_in, 0.48], [-sw * 0.5 + 0.08, 0.20 + d_in * 0.5, w_h - 0.24], material=m_dark)
                    sdk.add_box("led_strip", [0.06, d_in * 0.60, 0.14], [-sw * 0.5 + 0.01, 0.20 + d_in * 0.5, w_h - 0.24], material=m_led)
                    side_gw = max(0.35, (d_in - 2.1) * 0.5)
                    sdk.add_box("glass", [0.05, side_gw, w_h - 0.48], [-sw * 0.5 + 0.08, 0.20 + side_gw * 0.5, (w_h - 0.48) * 0.5], material=m_glass)
                    sdk.add_box("glass", [0.05, side_gw, w_h - 0.48], [-sw * 0.5 + 0.08, 0.20 + d_in - side_gw * 0.5, (w_h - 0.48) * 0.5], material=m_glass)
                else:
                    sdk.add_box("primary", [0.14, d_in, w_h], [-sw * 0.5 + 0.09, 0.20 + d_in * 0.5, w_h * 0.5], material=m_wall_in)

                if open_right:
                    sdk.add_box("metal_dark", [0.08, 0.08, w_h], [sw * 0.5 - 0.06, 0.20 + d_in - 0.06, w_h * 0.5], material=m_dark)
                elif lobby_right:
                    # Wide open glazed inner shop entrance facing the main lobby (walk directly from lobby into shop!)
                    sdk.add_box("metal_dark", [0.12, d_in, 0.48], [sw * 0.5 - 0.08, 0.20 + d_in * 0.5, w_h - 0.24], material=m_dark)
                    sdk.add_box("led_strip", [0.06, d_in * 0.60, 0.14], [sw * 0.5 - 0.01, 0.20 + d_in * 0.5, w_h - 0.24], material=m_led)
                    side_gw = max(0.35, (d_in - 2.1) * 0.5)
                    sdk.add_box("glass", [0.05, side_gw, w_h - 0.48], [sw * 0.5 - 0.08, 0.20 + side_gw * 0.5, (w_h - 0.48) * 0.5], material=m_glass)
                    sdk.add_box("glass", [0.05, side_gw, w_h - 0.48], [sw * 0.5 - 0.08, 0.20 + d_in - side_gw * 0.5, (w_h - 0.48) * 0.5], material=m_glass)
                else:
                    sdk.add_box("primary", [0.14, d_in, w_h], [sw * 0.5 - 0.09, 0.20 + d_in * 0.5, w_h * 0.5], material=m_wall_in)

                if seg.openness != "open_360":
                    ry_back = 0.20 + d_in - 0.07
                    if seg.has_rear_corridor_door and sw >= 2.8:
                        # Open inner-corridor portal (2.0m open entry + glazed flanks + transom) so shoppers can enter from inside too!
                        door_gap = min(2.0, sw * 0.42)
                        flank_w = max(0.25, (sw - 0.16 - door_gap) * 0.5)
                        sdk.add_box("metal_dark", [sw - 0.16, 0.12, 0.48], [0.0, ry_back, w_h - 0.24], material=m_dark)
                        sdk.add_box("glass", [flank_w, 0.05, w_h - 0.48], [-door_gap * 0.5 - flank_w * 0.5, ry_back, (w_h - 0.48) * 0.5], material=m_glass)
                        sdk.add_box("glass", [flank_w, 0.05, w_h - 0.48], [door_gap * 0.5 + flank_w * 0.5, ry_back, (w_h - 0.48) * 0.5], material=m_glass)
                    else:
                        sdk.add_box("primary", [sw - 0.16, 0.14, w_h], [0.0, ry_back, w_h * 0.5], material=m_wall_in)
                # Warm illuminated ceiling light panel (glows warmly through storefront glass at night!)
                sdk.add_box("interior_lit_ceiling", [sw * 0.72, d_in * 0.72, 0.06], [0.0, 0.20 + d_in * 0.5, w_h - 0.12], material=m_ceil_glow)

                # Populate shop-type specific procedural interior props!
                self._populate_shop_props(
                    sdk,
                    seg.spec.shop_type,
                    iw=sw - 0.45,
                    id_m=d_in,
                    wh=w_h,
                    y_front=0.20,
                    y_dir=1.0,
                    m_wood=m_wood,
                    m_wood_dk=m_wood_dk,
                    m_accent=m_accent,
                    m_dark=m_dark,
                    m_tile=m_floor,
                    m_led=m_led,
                    openness=seg.openness,
                    dense=False,
                    secondary_prop_type=seg.spec.secondary_prop_type,
                    double_sided_glass=seg.has_rear_corridor_door,
                )

            # 4. Outdoor sidewalk cafe seating (tables + chairs + umbrella)
            if seg.has_outdoor_seating:
                self._add_outdoor_seating(sdk, show_x, show_w, m_wood, m_dark, m_accent)

        sdk.append_to_scene(scene, prefix=seg.shop_id, pos_xyz=anchor, yaw_rad=seg.yaw_rad)

    def _populate_shop_props(
        self,
        sdk: EnhancedModuleSDK,
        shop_type: str,
        iw: float,
        id_m: float,
        wh: float,
        y_front: float,
        y_dir: float,
        m_wood,
        m_wood_dk,
        m_accent,
        m_dark,
        m_tile,
        m_led,
        openness: str = "single_front",
        dense: bool = False,
        secondary_prop_type: str = "",
        double_sided_glass: bool = False,
    ) -> None:
        """Populate modern, recognizable procedural commercial props (supports both street shops & mall inline/360° shops).

        `y_front` is the Y coordinate of the shopfront glass; `y_dir` (+1 or -1) points inward into the shop.
        When `openness == 'open_360'` or `double_sided_glass=True`, tall opaque back walls against the exterior
        glass are omitted (never placing backs of shelves/panels against street windows!).
        """
        def _y(frac: float) -> float:
            return y_front + y_dir * (id_m * frac)

        is_360 = openness == "open_360"
        no_rear_wall = is_360 or double_sided_glass

        m_sofa = self._mat("prop_sofa_camel", "#9C6B4E", metallic=0.0, roughness=0.86)
        m_sofa_gr = self._mat("prop_sofa_sage", "#5C7A6B", metallic=0.0, roughness=0.88)
        m_steel = self._mat("prop_steel", "#B8C0C8", metallic=0.78, roughness=0.24)
        m_brass = self._mat("prop_brass", "#D8B36A", metallic=0.76, roughness=0.26)
        m_mirror = self._mat("prop_mirror", "#D4E6F1", metallic=0.92, roughness=0.06)
        m_glass_disp = self._mat("prop_disp_glass", "#CFE9F7", metallic=0.10, roughness=0.06, alpha=0.26)
        m_plant = self._mat("prop_plant", "#2D6A4F", metallic=0.0, roughness=0.85)
        m_item_r = self._mat("prop_c_coral", "#E05A47", metallic=0.05, roughness=0.45)
        m_item_b = self._mat("prop_c_navy", "#3B6E9C", metallic=0.05, roughness=0.45)
        m_item_y = self._mat("prop_c_ochre", "#E6A94F", metallic=0.05, roughness=0.45)
        m_item_p = self._mat("prop_c_blush", "#D88CA8", metallic=0.05, roughness=0.45)
        m_item_w = self._mat("prop_c_cream", "#EDEAE2", metallic=0.05, roughness=0.45)
        m_fridge = self._glow_mat("prop_fridge_glow", "#E0F7FA", strength=1.5)
        m_pendant = self._glow_mat("prop_pendant_glow", "#FFE8B8", strength=2.2)

        if shop_type in ("cafe", "bakery"):
            # Modern marble/wood bar counter + glass pastry display case + espresso machine + menu board + seating + plant
            cw = min(iw * 0.76, 4.2)
            cy = _y(0.72)
            sdk.add_box("retail_wood", [cw, 0.76, 1.00], [0.0, cy, 0.50], material=m_wood_dk)
            sdk.add_box("ceramic", [cw + 0.06, 0.82, 0.06], [0.0, cy, 1.03], material=m_tile)
            # Glass pastry showcase on right side of bar with warm golden pastries inside
            sdk.add_box("glass", [cw * 0.42, 0.62, 0.56], [cw * 0.24, cy - y_dir * 0.05, 1.34], material=m_glass_disp)
            for px in (-0.28, 0.0, 0.28):
                sdk.add_box("accent", [0.18, 0.24, 0.10], [cw * 0.24 + px, cy - y_dir * 0.05, 1.18], material=m_item_y)
                sdk.add_box("accent", [0.16, 0.22, 0.09], [cw * 0.24 + px, cy - y_dir * 0.05, 1.40], material=m_item_r)
            # Espresso machine on left side of bar + glowing menu board on rear wall (skip solid wall when glass/360°)
            sdk.add_box("metal_brushed", [0.68, 0.46, 0.46], [-cw * 0.25, cy + y_dir * 0.08, 1.29], material=m_steel)
            if not no_rear_wall:
                sdk.add_box("led_strip", [cw * 0.78, 0.06, 0.62], [0.0, _y(0.95), 2.30], material=m_led)
            # Hanging warm pendant lights above counter
            for lx in (-cw * 0.30, 0.0, cw * 0.30):
                sdk.add_cylinder("metal_dark", radius=0.015, height=max(0.4, wh - 2.35), center_xyz=[lx, cy, 2.25 + max(0.4, wh - 2.35) * 0.5], sections=6, material=m_dark)
                sdk.add_cylinder("led_strip", radius=0.14, height=0.16, center_xyz=[lx, cy, 2.18], sections=10, material=m_pendant)
            # Front seating tables + modern chairs + corner potted plant
            n_tbl = max(1, min(3, int(iw // 1.65)))
            for tx in np.linspace(-iw * 0.32, iw * 0.32, n_tbl):
                ty = _y(0.28)
                sdk.add_cylinder("retail_wood", radius=0.42, height=0.05, center_xyz=[float(tx), ty, 0.74], sections=12, material=m_wood)
                sdk.add_cylinder("metal_dark", radius=0.04, height=0.72, center_xyz=[float(tx), ty, 0.36], sections=8, material=m_dark)
                for dx in (-0.50, 0.50):
                    sdk.add_box("fabric", [0.38, 0.38, 0.46], [float(tx) + dx, ty, 0.23], material=m_sofa)
            # Corner indoor potted plant
            sdk.add_cylinder("ceramic", radius=0.22, height=0.42, center_xyz=[iw * 0.42, _y(0.18), 0.21], sections=10, material=m_tile)
            sdk.add_cylinder("primary", radius=0.34, height=0.75, center_xyz=[iw * 0.42, _y(0.18), 0.76], sections=10, material=m_plant)

        elif shop_type == "restaurant":
            # === MODERN OPEN KITCHEN (Rear 30%) + DINING ZONE (Front 70%) ===
            y_pass = _y(0.68)
            y_stove = _y(0.90)
            kw = iw * 0.88
            # 1. Open-kitchen pass counter + half-height glass sneeze-guard + glowing linear hood bar
            sdk.add_box("retail_wood", [kw, 0.68, 1.02], [0.0, y_pass, 0.51], material=m_wood_dk)
            sdk.add_box("ceramic", [kw + 0.04, 0.74, 0.05], [0.0, y_pass, 1.04], material=m_tile)
            sdk.add_box("glass", [kw * 0.72, 0.04, 0.48], [0.0, y_pass - y_dir * 0.26, 1.30], material=m_glass_disp)
            # 2. Rear stainless-steel stove bench, burners, stockpots & prep rack
            sdk.add_box("metal_brushed", [kw, 0.65, 0.88], [0.0, y_stove, 0.44], material=m_steel)
            for bx in np.linspace(-kw * 0.34, kw * 0.34, max(2, min(4, int(kw // 1.1)))):
                sdk.add_box("metal_dark", [0.42, 0.42, 0.05], [float(bx), y_stove, 0.90], material=m_dark)
                sdk.add_cylinder("metal_brushed", radius=0.14, height=0.18, center_xyz=[float(bx), y_stove, 1.01], sections=10, material=m_steel)
            # 3. Suspended stainless-steel commercial range hood + exhaust duct up to ceiling!
            hood_h = 0.52
            hood_z = 2.15
            sdk.add_box("metal_brushed", [kw * 0.86, 0.82, hood_h], [0.0, y_stove - y_dir * 0.06, hood_z], material=m_steel)
            sdk.add_box("led_strip", [kw * 0.78, 0.10, 0.05], [0.0, y_stove - y_dir * 0.38, hood_z - hood_h * 0.5], material=m_pendant)
            duct_h = max(0.35, wh - (hood_z + hood_h * 0.5))
            sdk.add_box("metal_brushed", [0.48, 0.48, duct_h], [0.0, y_stove, hood_z + hood_h * 0.5 + duct_h * 0.5], material=m_steel)
            # Kitchen pass warm linear pendant
            sdk.add_box("led_strip", [kw * 0.68, 0.08, 0.08], [0.0, y_pass, 2.28], material=m_pendant)

            # 4. Modern Dining Area: walnut tables + upholstered booths/chairs + tabletop accents
            n_rows = 2 if id_m >= 4.4 else 1
            n_cols = max(1, min(3, int(iw // 1.75)))
            for r_i in range(n_rows):
                ty = _y(0.22 + r_i * 0.24)
                for tx in np.linspace(-iw * 0.34, iw * 0.34, n_cols):
                    sdk.add_box("retail_wood", [1.08, 0.72, 0.06], [float(tx), ty, 0.74], material=m_wood)
                    sdk.add_box("metal_dark", [0.12, 0.12, 0.72], [float(tx), ty, 0.36], material=m_dark)
                    # Modern upholstered booth backs + seats
                    for dy_s in (-0.50, 0.50):
                        sdk.add_box("fabric", [0.96, 0.38, 0.44], [float(tx), ty + dy_s, 0.22], material=m_sofa)
                        sdk.add_box("fabric", [0.96, 0.10, 0.42], [float(tx), ty + dy_s + (0.16 if dy_s > 0 else -0.16), 0.62], material=m_sofa)
                    # Minimalist tabletop lamp/plate accent
                    sdk.add_cylinder("led_strip", radius=0.06, height=0.18, center_xyz=[float(tx), ty, 0.86], sections=8, material=m_pendant)

        elif shop_type in ("fashion", "boutique"):
            # === MODERN FASHION FLAGSHIP: Clothing Racks + Folded Display Table + Glass Jewelry Case + Mirror ===
            garment_mats = (m_item_w, m_item_b, m_item_y, m_item_p, m_item_r)
            # 1. Two sleek brass/dark-steel garment portal racks with hanging clothes silhouettes!
            rack_positions = [(-iw * 0.30, _y(0.42)), (iw * 0.30, _y(0.42))] if iw >= 3.2 else [(0.0, _y(0.45))]
            for r_idx, (rx, ry) in enumerate(rack_positions):
                rlen = min(1.85, max(1.1, id_m * 0.36))
                rh = 1.62
                # Portal frame (2 vertical posts + top hanging bar + lower shoe shelf)
                sdk.add_box("metal_brushed", [0.04, 0.04, rh], [rx, ry - rlen * 0.5, rh * 0.5], material=m_brass)
                sdk.add_box("metal_brushed", [0.04, 0.04, rh], [rx, ry + rlen * 0.5, rh * 0.5], material=m_brass)
                sdk.add_box("metal_brushed", [0.04, rlen + 0.06, 0.04], [rx, ry, rh], material=m_brass)
                sdk.add_box("retail_wood", [0.42, rlen, 0.06], [rx, ry, 0.16], material=m_tile)
                # Hanging garments along the bar!
                n_garm = max(4, int(rlen / 0.24))
                for g_i, gy in enumerate(np.linspace(ry - rlen * 0.42, ry + rlen * 0.42, n_garm)):
                    gh = 0.72 + (g_i % 3) * 0.12
                    sdk.add_box("fabric", [0.38, 0.10, gh], [rx, float(gy), rh - 0.10 - gh * 0.5], material=garment_mats[(r_idx * 2 + g_i) % len(garment_mats)])

            # 2. Central minimalist tiered display island table + folded stacks
            sdk.add_box("ceramic", [min(1.55, iw * 0.34), min(0.95, id_m * 0.24), 0.82], [0.0, _y(0.32), 0.41], material=m_tile)
            sdk.add_box("fabric", [0.36, 0.28, 0.18], [-0.28, _y(0.32), 0.91], material=m_item_w)
            sdk.add_box("fabric", [0.36, 0.28, 0.14], [0.24, _y(0.32), 0.89], material=m_item_b)

            # 3. Rear illuminated feature wall + brass-framed full-length dressing mirror + checkout counter
            if not no_rear_wall:
                sdk.add_box("led_strip", [iw * 0.64, 0.06, 1.85], [0.0, _y(0.94), 1.48], material=m_led)
                sdk.add_box("metal_brushed", [0.82, 0.06, 1.95], [-iw * 0.38, _y(0.86), 1.00], material=m_brass)
                sdk.add_box("mirror", [0.72, 0.08, 1.85], [-iw * 0.38, _y(0.85), 1.00], material=m_mirror)
            else:
                # Outward-facing street-window display pedestal + sleek low counter (never blocking street glass!)
                sdk.add_box("ceramic", [min(1.5, iw * 0.42), 0.72, 0.68], [0.0, _y(0.80), 0.34], material=m_tile)
                sdk.add_box("fabric", [0.36, 0.28, 0.22], [-0.26, _y(0.80), 0.79], material=m_item_r)
                sdk.add_box("fabric", [0.36, 0.28, 0.18], [0.24, _y(0.80), 0.77], material=m_item_y)
            sdk.add_box("primary", [min(1.4, iw * 0.32), 0.56, 0.92], [iw * 0.26, _y(0.72), 0.46], material=m_dark)

        elif shop_type == "tech_store":
            # === MODERN TECH FLAGSHIP (Apple/Huawei aesthetic): Clean oak experience tables + demo devices + backlit wall ===
            n_tbls = 2 if iw >= 3.2 else 1
            for tx in ([-iw * 0.26, iw * 0.26] if n_tbls == 2 else [0.0]):
                t_len = min(2.4, id_m * 0.52)
                ty = _y(0.48)
                sdk.add_box("retail_wood", [0.95, t_len, 0.07], [tx, ty, 0.84], material=m_wood)
                for dy_l in (-t_len * 0.42, t_len * 0.42):
                    for dx_l in (-0.40, 0.40):
                        sdk.add_box("metal_brushed", [0.05, 0.05, 0.82], [tx + dx_l, ty + dy_l, 0.41], material=m_steel)
                # Sleek laptop/tablet demo units lined on the oak table
                for dy_d in np.linspace(-t_len * 0.35, t_len * 0.35, 3):
                    sdk.add_box("metal_dark", [0.32, 0.24, 0.03], [tx - 0.20, ty + float(dy_d), 0.89], material=m_dark)
                    sdk.add_box("led_strip", [0.30, 0.04, 0.22], [tx - 0.20, ty + float(dy_d) + 0.11, 1.00], rot_deg_xyz=(-15, 0, 0), material=m_led)
                    sdk.add_box("metal_dark", [0.22, 0.16, 0.03], [tx + 0.22, ty + float(dy_d), 0.89], material=m_dark)
            # Full-height glowing product hero wall ONLY when backed by solid wall (never blocking exterior glass!)
            if not no_rear_wall:
                sdk.add_box("led_strip", [iw * 0.82, 0.08, 2.20], [0.0, _y(0.94), 1.40], material=m_led)
            else:
                # Street-window oak showcase table facing outward through the glass!
                sdk.add_box("retail_wood", [min(2.2, iw * 0.62), 0.72, 0.06], [0.0, _y(0.84), 0.82], material=m_wood)
                for dx_t in (-0.65, 0.0, 0.65):
                    sdk.add_box("metal_dark", [0.28, 0.20, 0.03], [dx_t, _y(0.84), 0.87], material=m_dark)
                    sdk.add_box("led_strip", [0.26, 0.04, 0.20], [dx_t, _y(0.84), 0.98], material=m_led)

        elif shop_type == "cosmetics":
            # === MODERN BEAUTY & FRAGRANCE BOUTIQUE: Central fragrance tower + illuminated vanity islands ===
            # Central stepped marble & gold perfume tower
            cy = _y(0.45)
            sdk.add_cylinder("ceramic", radius=0.68, height=0.88, center_xyz=[0.0, cy, 0.44], sections=16, material=m_tile)
            sdk.add_cylinder("metal_brushed", radius=0.45, height=0.35, center_xyz=[0.0, cy, 1.05], sections=16, material=m_brass)
            sdk.add_cylinder("led_strip", radius=0.26, height=0.55, center_xyz=[0.0, cy, 1.50], sections=14, material=m_led)
            # Side illuminated vanity makeup testers + mirrors
            for sx in (-iw * 0.34, iw * 0.34):
                if iw < 3.0 and sx > 0:
                    continue
                sdk.add_box("metal_dark", [0.65, min(2.0, id_m * 0.48), 0.88], [sx, _y(0.55), 0.44], material=m_dark)
                if not no_rear_wall:
                    sdk.add_box("mirror", [0.06, min(1.7, id_m * 0.40), 0.85], [sx, _y(0.55), 1.32], material=m_mirror)
                sdk.add_box("led_strip", [0.10, min(1.7, id_m * 0.40), 0.06], [sx, _y(0.55), 1.25 if no_rear_wall else 1.78], material=m_pendant)
            # Rear glowing beauty display wall ONLY when backed by solid wall (outward glass showcase otherwise!)
            if not no_rear_wall:
                sdk.add_box("led_strip", [iw * 0.80, 0.08, 2.15], [0.0, _y(0.94), 1.35], material=m_led)
            else:
                sdk.add_box("ceramic", [min(2.0, iw * 0.58), 0.55, 0.88], [0.0, _y(0.84), 0.44], material=m_tile)
                sdk.add_box("glass", [min(1.8, iw * 0.52), 0.48, 0.46], [0.0, _y(0.84), 1.12], material=m_glass_disp)
                for bx in (-0.45, 0.0, 0.45):
                    sdk.add_cylinder("metal_brushed", radius=0.07, height=0.22, center_xyz=[bx, _y(0.84), 1.02], sections=10, material=m_brass)

        elif shop_type == "bookstore":
            # === MODERN BOOKSTORE & LIFESTYLE: Warm oak bookshelves + colorful spines + display table ===
            book_mats = (m_item_r, m_item_b, m_item_y, m_item_w, m_sofa_gr)
            # Rear full-height bookcase wall ONLY when backed by solid wall; double-sided low island bookcase when glass/360°!
            bw = iw * 0.84
            if not no_rear_wall:
                sdk.add_box("retail_wood", [bw, 0.42, 2.35], [0.0, _y(0.92), 1.18], material=m_wood_dk)
                for lv, lz in enumerate((0.42, 0.88, 1.34, 1.80, 2.16)):
                    sdk.add_box("retail_wood", [bw - 0.08, 0.44, 0.04], [0.0, _y(0.91), lz - 0.14], material=m_wood)
                    n_blk = max(4, int(bw / 0.52))
                    for bi, bx in enumerate(np.linspace(-bw * 0.44, bw * 0.44, n_blk)):
                        sdk.add_box("accent", [0.38, 0.24, 0.26], [float(bx), _y(0.89), lz], material=book_mats[(lv + bi) % len(book_mats)])
            else:
                sdk.add_box("retail_wood", [bw * 0.82, 0.62, 1.12], [0.0, _y(0.74), 0.56], material=m_wood_dk)
                for lv, lz in enumerate((0.38, 0.82)):
                    n_blk = max(4, int(bw * 0.78 / 0.50))
                    for bi, bx in enumerate(np.linspace(-bw * 0.35, bw * 0.35, n_blk)):
                        sdk.add_box("accent", [0.36, 0.68, 0.24], [float(bx), _y(0.74), lz], material=book_mats[(lv + bi) % len(book_mats)])
            # Central tiered wooden book display table + warm desk lamps
            sdk.add_box("retail_wood", [min(2.2, iw * 0.56), 1.05, 0.78], [0.0, _y(0.36), 0.39], material=m_wood)
            for lx in (-0.55, 0.55):
                sdk.add_cylinder("led_strip", radius=0.14, height=0.22, center_xyz=[lx, _y(0.36), 0.92], sections=10, material=m_pendant)

        elif shop_type == "home_living":
            # === MODERN HOME & FURNITURE GALLERY: Low-profile L-sofa + coffee table + floor lamp + art wall ===
            sy = _y(0.56)
            sdk.add_box("fabric", [min(2.4, iw * 0.62), 0.92, 0.42], [0.0, sy, 0.21], material=m_sofa_gr)
            sdk.add_box("fabric", [min(2.4, iw * 0.62), 0.22, 0.44], [0.0, sy + y_dir * 0.35, 0.56], material=m_sofa_gr)
            sdk.add_cylinder("retail_wood", radius=0.52, height=0.34, center_xyz=[0.0, _y(0.28), 0.17], sections=14, material=m_wood)
            # Arc floor lamp + rear minimalist art frame
            sdk.add_cylinder("metal_brushed", radius=0.03, height=1.75, center_xyz=[iw * 0.34, sy, 0.88], sections=8, material=m_brass)
            sdk.add_cylinder("led_strip", radius=0.22, height=0.26, center_xyz=[iw * 0.34, sy, 1.78], sections=12, material=m_pendant)
            if not no_rear_wall:
                sdk.add_box("accent", [iw * 0.55, 0.06, 1.25], [0.0, _y(0.94), 1.55], material=m_item_y)

        else:
            # === MODERN CONVENIENCE / PHARMACY: Illuminated cooler wall + gondola retail shelving + L-checkout ===
            if not no_rear_wall:
                fy = _y(0.90)
                sdk.add_box("metal_dark", [iw * 0.86, 0.65, 2.15], [0.0, fy, 1.08], material=m_dark)
                sdk.add_box("interior_warm_glow", [iw * 0.80, 0.06, 1.85], [0.0, fy - y_dir * 0.34, 1.12], material=m_fridge)
            # Checkout counter + dual POS screen
            sdk.add_box("primary", [1.60, 0.62, 0.96], [-iw * 0.26, _y(0.24), 0.48], material=m_accent)
            sdk.add_box("metal_dark", [0.36, 0.10, 0.28], [-iw * 0.26, _y(0.24), 1.14], material=m_dark)
            # Multi-tier double-sided gondola shelving aisles with colorful goods visible from BOTH sides!
            n_aisles = max(1, min(3, int(iw // 1.75)))
            shelf_mats = (m_item_r, m_item_b, m_item_y)
            for idx_a, sx in enumerate(np.linspace(-iw * 0.30, iw * 0.34, n_aisles)):
                sy = _y(0.54)
                slen = max(1.2, id_m * 0.40)
                sh_g = 1.32 if no_rear_wall else 1.68
                sdk.add_box("metal_dark", [0.54, slen, sh_g], [float(sx), sy, sh_g * 0.5], material=m_tile)
                for lv, lz in enumerate((0.38, 0.78, 1.14)):
                    sdk.add_box("accent", [0.60, slen * 0.86, 0.20], [float(sx), sy, lz], material=shelf_mats[(idx_a + lv) % 3])

        # === DENSE MALL CROSS-SHOP PROP REUSE LAYER (layered cleanly in front/side display zones) ===
        if dense:
            sec = secondary_prop_type or ("fashion" if shop_type != "fashion" else "cosmetics")
            garment_mats = (m_item_r, m_item_b, m_item_y, m_item_p, m_item_w)
            # 1. Cross-shop reused hero display unit on left-front / right-front flanks
            if sec == "fashion":
                # Extra brass clothing rack + hanging garments along the left flank
                rx, ry = -iw * 0.36, _y(0.24)
                rlen = min(1.35, max(0.85, iw * 0.28))
                sdk.add_box("metal_brushed", [0.04, 0.04, 1.50], [rx - rlen * 0.5, ry, 0.75], material=m_brass)
                sdk.add_box("metal_brushed", [0.04, 0.04, 1.50], [rx + rlen * 0.5, ry, 0.75], material=m_brass)
                sdk.add_box("metal_brushed", [rlen + 0.06, 0.04, 0.04], [rx, ry, 1.50], material=m_brass)
                for g_i, gx in enumerate(np.linspace(rx - rlen * 0.38, rx + rlen * 0.38, 4)):
                    sdk.add_box("fabric", [0.10, 0.34, 0.68], [float(gx), ry, 1.08], material=garment_mats[g_i % len(garment_mats)])
            elif sec == "cosmetics":
                # Mini tiered fragrance display pedestal + glowing tester showcase on right-front flank
                px, py = iw * 0.34, _y(0.20)
                sdk.add_cylinder("ceramic", radius=0.44, height=0.84, center_xyz=[px, py, 0.42], sections=12, material=m_tile)
                sdk.add_cylinder("metal_brushed", radius=0.28, height=0.28, center_xyz=[px, py, 0.98], sections=12, material=m_brass)
                sdk.add_cylinder("led_strip", radius=0.16, height=0.34, center_xyz=[px, py, 1.28], sections=10, material=m_led)
            elif sec == "cafe":
                # Reused coffee/pastry mini bar + bistro table on front flank
                bx, by = iw * 0.32, _y(0.20)
                sdk.add_box("retail_wood", [1.15, 0.55, 0.96], [bx, by, 0.48], material=m_wood_dk)
                sdk.add_box("glass", [0.56, 0.46, 0.42], [bx + 0.22, by, 1.18], material=m_glass_disp)
                sdk.add_box("accent", [0.36, 0.24, 0.12], [bx + 0.22, by, 1.06], material=m_item_y)
                sdk.add_box("metal_brushed", [0.38, 0.34, 0.34], [bx - 0.30, by, 1.14], material=m_steel)
            elif sec == "bookstore":
                # Reused low book display island + colorful book stacks on front flank
                bx, by = -iw * 0.32, _y(0.20)
                sdk.add_box("retail_wood", [1.20, 0.72, 0.76], [bx, by, 0.38], material=m_wood)
                for bi, dx in enumerate((-0.34, 0.0, 0.34)):
                    sdk.add_box("accent", [0.24, 0.32, 0.22], [bx + dx, by, 0.87], material=garment_mats[bi % len(garment_mats)])
            elif sec == "home_living":
                # Reused designer lounge armchair + side table + brass floor lamp
                lx, ly = -iw * 0.34, _y(0.22)
                sdk.add_box("fabric", [0.78, 0.76, 0.42], [lx, ly, 0.21], material=m_sofa)
                sdk.add_box("fabric", [0.78, 0.18, 0.42], [lx, ly + y_dir * 0.28, 0.54], material=m_sofa)
                sdk.add_cylinder("metal_brushed", radius=0.025, height=1.62, center_xyz=[lx + 0.52, ly, 0.81], sections=8, material=m_brass)
                sdk.add_cylinder("led_strip", radius=0.18, height=0.22, center_xyz=[lx + 0.52, ly, 1.66], sections=10, material=m_pendant)
            else:
                # Reused gondola shelf display stand with colorful merchandise
                gx, gy = iw * 0.34, _y(0.24)
                sdk.add_box("metal_dark", [0.92, 0.44, 1.32], [gx, gy, 0.66], material=m_tile)
                for lv, lz in enumerate((0.40, 0.82, 1.18)):
                    sdk.add_box("accent", [0.80, 0.48, 0.18], [gx, gy, lz], material=garment_mats[lv % len(garment_mats)])

            # 2. Modern indoor greenery planter + warm suspended pendant cluster for rich architectural depth
            sdk.add_cylinder("ceramic", radius=0.24, height=0.44, center_xyz=[-iw * 0.42, _y(0.14), 0.22], sections=10, material=m_tile)
            sdk.add_cylinder("primary", radius=0.36, height=0.82, center_xyz=[-iw * 0.42, _y(0.14), 0.82], sections=10, material=m_plant)
            sdk.add_cylinder("ceramic", radius=0.22, height=0.38, center_xyz=[iw * 0.42, _y(0.84), 0.19], sections=10, material=m_tile)
            sdk.add_cylinder("primary", radius=0.32, height=0.72, center_xyz=[iw * 0.42, _y(0.84), 0.72], sections=10, material=m_plant)
            for px in (-iw * 0.24, iw * 0.24):
                p_drop = max(0.35, wh - 2.45)
                sdk.add_cylinder("metal_dark", radius=0.015, height=p_drop, center_xyz=[px, _y(0.45), 2.38 + p_drop * 0.5], sections=6, material=m_dark)
                sdk.add_cylinder("led_strip", radius=0.13, height=0.14, center_xyz=[px, _y(0.45), 2.32], sections=10, material=m_pendant)

    def _add_outdoor_seating(self, sdk: EnhancedModuleSDK, show_x: float, show_w: float, m_wood, m_dark, m_accent) -> None:
        """Sidewalk cafe table, chairs & umbrella cleanly placed outside the showcase window."""
        ty = -1.25
        sdk.add_cylinder("retail_wood", radius=0.42, height=0.05, center_xyz=[show_x, ty, 0.74], sections=12, material=m_wood)
        sdk.add_cylinder("metal_dark", radius=0.04, height=0.72, center_xyz=[show_x, ty, 0.36], sections=8, material=m_dark)
        # Umbrella pole & canopy
        sdk.add_cylinder("metal_dark", radius=0.03, height=2.25, center_xyz=[show_x, ty, 1.15], sections=8, material=m_dark)
        sdk.add_cylinder("fabric", radius=1.05, height=0.18, center_xyz=[show_x, ty, 2.25], sections=12, material=m_accent)
        for dx in (-0.58, 0.58):
            sdk.add_box("metal_dark", [0.38, 0.38, 0.44], [show_x + dx, ty, 0.22], material=m_dark)

    def _build_mall_assembly(self, scene: trimesh.Scene, mall: SolvedMallPlan) -> None:
        """Build multi-floor shopping mall atrium balustrades, skylight, 30° escalators, center plaza & inline shops."""
        origin = np.array(mall.origin_xy, dtype=float)
        u_dir = np.array(mall.u_dir, dtype=float)
        v_dir = np.array(mall.v_dir, dtype=float)
        au0, au1, av0, av1 = mall.atrium_uv
        aw, ad = au1 - au0, av1 - av0
        a_uc, a_vc = 0.5 * (au0 + au1), 0.5 * (av0 + av1)
        a_pt = origin + u_dir * a_uc + v_dir * a_vc

        m_gold = self._mat("mall_gold", "#C8A97E", metallic=0.62, roughness=0.30)
        m_dark = self._mat("mall_dark", "#242A34", metallic=0.65, roughness=0.32)
        m_steel = self._mat("mall_steel", "#A8B2BE", metallic=0.72, roughness=0.28)
        m_glass = self._mat("mall_rail_glass", "#B5DCF5", metallic=0.10, roughness=0.06, alpha=0.24)
        m_floor = self._mat("mall_floor", "#EAE6DE", metallic=0.06, roughness=0.28)
        m_wall = self._mat("mall_wall", "#F4F1EA", metallic=0.0, roughness=0.82)
        m_glow = self._glow_mat("mall_glow", "#FFF1D6", strength=1.7)
        m_led = self._led_mat("mall_atrium_led", "#FFD479", strength=2.3)

        sdk = EnhancedModuleSDK(lighting_mode=self.lighting_mode)
        n_floors = len(mall.floor_zs) - 1

        # 1. Ground floor atrium feature & concourse seating planters
        z0_g = mall.floor_zs[0]
        m_plant = self._mat("prop_plant", "#2D6A4F", metallic=0.0, roughness=0.85)
        m_wood = self._mat("retail_wood", "#B07D4F", metallic=0.0, roughness=0.64)
        if not any(isl.shop_id.endswith("ATRIUM_ISLAND_360") for isl in mall.island_shops):
            sdk.add_cylinder("retail_tile", radius=min(aw, ad) * 0.24, height=0.18, center_xyz=[0.0, 0.0, z0_g + 0.09], sections=20, material=m_gold)
            sdk.add_cylinder("led_strip", radius=min(aw, ad) * 0.14, height=2.6, center_xyz=[0.0, 0.0, z0_g + 1.48], sections=16, material=m_led)
        else:
            # Subtle terrazzo floor mat + perimeter modern oak planter benches flanking the 1F 360° island!
            for bx in (-aw * 0.42, aw * 0.42):
                sdk.add_box("retail_wood", [0.58, min(2.2, ad * 0.36), 0.44], [bx, 0.0, z0_g + 0.22], material=m_wood)
                sdk.add_cylinder("ceramic", radius=0.28, height=0.52, center_xyz=[bx, min(1.3, ad * 0.24), z0_g + 0.26], sections=10, material=m_floor)
                sdk.add_cylinder("primary", radius=0.42, height=0.92, center_xyz=[bx, min(1.3, ad * 0.24), z0_g + 0.94], sections=10, material=m_plant)

        # 2. Upper-floor atrium perimeter fascia + LED ribbon + glass balustrade railings (1.12m high)
        for f_idx in range(1, n_floors):
            zf = mall.floor_zs[f_idx]
            # 4 sides around atrium void
            edges_4 = [
                (0.0, -ad * 0.5, aw, 0.14, True),
                (0.0, ad * 0.5, aw, 0.14, True),
                (-aw * 0.5, 0.0, 0.14, ad, False),
                (aw * 0.5, 0.0, 0.14, ad, False),
            ]
            for ex, ey, sx, sy, is_horiz in edges_4:
                # Slab-edge aluminum fascia + warm LED cove ribbon
                sdk.add_box("metal_brushed", [sx + 0.16, sy + 0.16, 0.30], [ex, ey, zf - 0.14], material=m_gold)
                sdk.add_box("led_strip", [sx + 0.18, sy + 0.18, 0.06], [ex, ey, zf - 0.28], material=m_led)
                # Transparent glass balustrade + metal top handrail
                gx, gy = (sx, 0.05) if is_horiz else (0.05, sy)
                sdk.add_box("glass", [gx, gy, 1.05], [ex, ey, zf + 0.54], material=m_glass)
                rx, ry = (sx + 0.06, 0.08) if is_horiz else (0.08, sy + 0.06)
                sdk.add_box("metal_dark", [rx, ry, 0.06], [ex, ey, zf + 1.10], material=m_dark)

        # 3. Atrium roof steel-grid glass skylight above top podium slab
        if mall.has_skylight:
            z_top = mall.floor_zs[-1]
            sdk.add_box("glass", [aw + 0.4, ad + 0.4, 0.08], [0.0, 0.0, z_top + 0.45], material=m_glass)
            n_ribs = max(3, int(round(aw / 2.2)))
            for rx in np.linspace(-aw * 0.5, aw * 0.5, n_ribs):
                sdk.add_box("metal_dark", [0.14, ad + 0.5, 0.26], [float(rx), 0.0, z_top + 0.32], material=m_dark)
            for ry in (-ad * 0.5, 0.0, ad * 0.5):
                sdk.add_box("metal_dark", [aw + 0.5, 0.14, 0.26], [0.0, float(ry), z_top + 0.32], material=m_dark)

        sdk.append_to_scene(scene, prefix=f"{self.ctx.building_id}_mall_atrium", pos_xyz=[float(a_pt[0]), float(a_pt[1]), 0.0], yaw_rad=mall.yaw_rad)

        # 4. Parametric 30-degree Escalators connecting consecutive floors
        for esc in mall.escalators:
            self._build_escalator(scene, esc, m_steel, m_dark, m_glass, m_led)

        # 5. Inline Glass Mall Shops (single_front, corner_two_sides & open_360) + 360° Island Pop-up Boutiques
        for ishop in mall.inline_shops:
            self._build_inline_mall_shop(scene, ishop, origin, u_dir, v_dir, mall.yaw_rad, m_wall, m_dark, m_glass, m_floor, m_glow)
        for isl in mall.island_shops:
            self._build_inline_mall_shop(scene, isl, origin, u_dir, v_dir, mall.yaw_rad, m_wall, m_dark, m_glass, m_floor, m_glow)

    def _build_escalator(
        self,
        scene: trimesh.Scene,
        esc: EscalatorFlightIR,
        m_steel,
        m_dark,
        m_glass,
        m_led,
    ) -> None:
        sdk = EnhancedModuleSDK(lighting_mode=self.lighting_mode)
        dz = esc.z1 - esc.z0
        run = esc.run_len_m
        slope_len = math.hypot(run, dz)
        pitch_deg = -math.degrees(math.atan2(dz, run))
        w = esc.width_m

        mid_xy = (0.5 * (esc.start_xy[0] + esc.end_xy[0]), 0.5 * (esc.start_xy[1] + esc.end_xy[1]))
        mid_z = 0.5 * (esc.z0 + esc.z1)

        # Inclined structural truss box + underside warm LED accent strip
        sdk.add_box("metal_brushed", [slope_len, w, 0.58], [0.0, 0.0, -0.32], rot_deg_xyz=(0.0, pitch_deg, 0.0), material=m_steel)
        sdk.add_box("led_strip", [slope_len * 0.92, 0.14, 0.06], [0.0, 0.0, -0.62], rot_deg_xyz=(0.0, pitch_deg, 0.0), material=m_led)

        # Left & right inclined glass balustrades + black rubber moving handrails
        for sy in (-w * 0.5 + 0.05, w * 0.5 - 0.05):
            sdk.add_box("glass", [slope_len, 0.05, 0.92], [0.0, sy, 0.48], rot_deg_xyz=(0.0, pitch_deg, 0.0), material=m_glass)
            sdk.add_box("metal_dark", [slope_len + 0.18, 0.09, 0.07], [0.0, sy, 0.96], rot_deg_xyz=(0.0, pitch_deg, 0.0), material=m_dark)

        # Stepped horizontal metallic escalator treads along the inclined run
        n_steps = max(8, min(22, int(round(dz / 0.24))))
        for k in range(n_steps):
            t = (k + 0.5) / n_steps
            sx = -run * 0.5 + t * run
            sz = -dz * 0.5 + t * dz
            sdk.add_box("metal_dark", [run / n_steps * 0.95, w - 0.18, 0.14], [sx, 0.0, sz - 0.04], material=m_dark)

        # Flush horizontal landing plates at bottom & top
        sdk.add_box("metal_brushed", [0.75, w, 0.20], [-run * 0.5 - 0.25, 0.0, -dz * 0.5 - 0.10], material=m_steel)
        sdk.add_box("metal_brushed", [0.75, w, 0.20], [run * 0.5 + 0.25, 0.0, dz * 0.5 - 0.10], material=m_steel)

        sdk.append_to_scene(scene, prefix=f"{self.ctx.building_id}_{esc.flight_id}", pos_xyz=[mid_xy[0], mid_xy[1], mid_z], yaw_rad=esc.yaw_rad)

    def _build_inline_mall_shop(
        self,
        scene: trimesh.Scene,
        shop: MallInlineShopIR,
        origin: np.ndarray,
        u_dir: np.ndarray,
        v_dir: np.ndarray,
        yaw_rad: float,
        m_wall,
        m_dark,
        m_glass,
        m_floor,
        m_glow,
    ) -> None:
        sdk = EnhancedModuleSDK(lighting_mode=self.lighting_mode)
        raw_u = shop.u1 - shop.u0
        raw_v = shop.v1 - shop.v0
        sh = max(2.2, shop.z1 - shop.z0 - 0.24)
        uc, vc = 0.5 * (shop.u0 + shop.u1), 0.5 * (shop.v0 + shop.v1)
        pt = origin + u_dir * uc + v_dir * vc

        # Rotate East/West wing shops by ±90° so local +X is always frontage width & front_y faces concourse!
        if shop.side == "E":
            sw, sd, local_yaw = raw_v, raw_u, yaw_rad - math.pi * 0.5
            front_y, y_dir_in = -sd * 0.5, 1.0
        elif shop.side == "W":
            sw, sd, local_yaw = raw_v, raw_u, yaw_rad + math.pi * 0.5
            front_y, y_dir_in = -sd * 0.5, 1.0
        else:
            sw, sd, local_yaw = raw_u, raw_v, yaw_rad
            front_y = -sd * 0.5 if shop.side == "N" else (sd * 0.5 if shop.side == "S" else -sd * 0.5)
            y_dir_in = 1.0 if front_y < 0.0 else -1.0

        m_acc = self._mat(f"mshop_acc_{shop.accent_hex}", shop.accent_hex, metallic=0.25, roughness=0.42)
        m_led = self._led_mat(f"mshop_led_{shop.accent_hex}", shop.accent_hex, strength=2.0)

        if shop.openness == "open_360":
            # === 360° OPEN ISLAND / PAVILION SHOP: ZERO solid walls, raised plinth + 4 slim posts + floating LED halo! ===
            sdk.add_box("retail_tile", [sw, sd, 0.04], [0.0, 0.0, 0.02], material=m_floor)
            # 4 ultra-slim corner posts supporting a floating 4-sided illuminated sign canopy overhead
            for px in (-sw * 0.5 + 0.06, sw * 0.5 - 0.06):
                for py in (-sd * 0.5 + 0.06, sd * 0.5 - 0.06):
                    sdk.add_box("metal_dark", [0.07, 0.07, sh - 0.06], [px, py, (sh - 0.06) * 0.5], material=m_dark)
            # Floating 4-sided illuminated halo fascia (completely open walk-in below!)
            hz = sh - 0.28
            for fy_h in (-sd * 0.5 + 0.05, sd * 0.5 - 0.05):
                sdk.add_box("metal_dark", [sw, 0.10, 0.36], [0.0, fy_h, hz], material=m_dark)
                sdk.add_box("led_strip", [sw * 0.72, 0.05, 0.14], [0.0, fy_h + (0.06 if fy_h > 0 else -0.06), hz], material=m_led)
            for fx_h in (-sw * 0.5 + 0.05, sw * 0.5 - 0.05):
                sdk.add_box("metal_dark", [0.10, sd, 0.36], [fx_h, 0.0, hz], material=m_dark)
                sdk.add_box("led_strip", [0.05, sd * 0.72, 0.14], [fx_h + (0.06 if fx_h > 0 else -0.06), 0.0, hz], material=m_led)

        elif shop.openness == "corner_two_sides":
            # === CORNER TWO-SIDE OPEN SHOP: Omit side wall on open_corner_side -> L-shaped 2-side open frontage! ===
            open_left = shop.open_corner_side in ("left", "all")
            open_right = shop.open_corner_side in ("right", "all")
            if not open_left:
                sdk.add_box("primary", [0.12, sd, sh], [-sw * 0.5 + 0.06, 0.0, sh * 0.5], material=m_wall)
            else:
                # Open left corner: slim corner post + side overhead illuminated transom + corner glass return!
                sdk.add_box("metal_dark", [0.08, 0.08, sh], [-sw * 0.5 + 0.05, front_y, sh * 0.5], material=m_dark)
                sdk.add_box("metal_dark", [0.12, sd, 0.52], [-sw * 0.5 + 0.06, 0.0, sh - 0.26], material=m_dark)
                sdk.add_box("led_strip", [0.06, sd * 0.65, 0.22], [-sw * 0.5 - 0.02, 0.0, sh - 0.26], material=m_led)
            if not open_right:
                sdk.add_box("primary", [0.12, sd, sh], [sw * 0.5 - 0.06, 0.0, sh * 0.5], material=m_wall)
            else:
                sdk.add_box("metal_dark", [0.08, 0.08, sh], [sw * 0.5 - 0.05, front_y, sh * 0.5], material=m_dark)
                sdk.add_box("metal_dark", [0.12, sd, 0.52], [sw * 0.5 - 0.06, 0.0, sh - 0.26], material=m_dark)
                sdk.add_box("led_strip", [0.06, sd * 0.65, 0.22], [sw * 0.5 + 0.02, 0.0, sh - 0.26], material=m_led)
            # Front transom header + wide open corner entrance
            sdk.add_box("metal_dark", [sw, 0.14, 0.52], [0.0, front_y, sh - 0.26], material=m_dark)
            sdk.add_box("led_strip", [sw * 0.68, 0.06, 0.22], [0.0, front_y + (-0.08 if front_y < 0 else 0.08), sh - 0.26], material=m_led)

        else:
            # === STANDARD SINGLE-FRONT INLINE MALL SHOP ===
            sdk.add_box("primary", [0.12, sd, sh], [-sw * 0.5 + 0.06, 0.0, sh * 0.5], material=m_wall)
            sdk.add_box("primary", [0.12, sd, sh], [sw * 0.5 - 0.06, 0.0, sh * 0.5], material=m_wall)
            sdk.add_box("metal_dark", [sw, 0.14, 0.55], [0.0, front_y, sh - 0.28], material=m_dark)
            sdk.add_box("led_strip", [sw * 0.65, 0.06, 0.26], [0.0, front_y + (-0.08 if shop.side == "N" else 0.08), sh - 0.28], material=m_led)
            # Left & right storefront glass panels flanking open central mall shop entrance
            gw = max(0.4, (sw - 1.8) * 0.5)
            for gx in (-sw * 0.5 + gw * 0.5 + 0.08, sw * 0.5 - gw * 0.5 - 0.08):
                sdk.add_box("glass", [gw, 0.05, sh - 0.56], [gx, front_y, (sh - 0.56) * 0.5], material=m_glass)

        # Warm lit ceiling + DENSE modern shop-type props + cross-shop reused props!
        sdk.add_box("interior_lit_ceiling", [sw * 0.72, sd * 0.70, 0.05], [0.0, 0.0, sh - 0.08], material=m_glow)
        m_wood = self._mat("retail_wood", "#B07D4F", metallic=0.0, roughness=0.64)
        m_wood_dk = self._mat("retail_wood_dk", "#5E3E24", metallic=0.0, roughness=0.58)
        self._populate_shop_props(
            sdk,
            shop.shop_type,
            iw=max(1.8, sw - 0.36),
            id_m=max(1.8, sd - 0.24),
            wh=sh,
            y_front=front_y,
            y_dir=y_dir_in,
            m_wood=m_wood,
            m_wood_dk=m_wood_dk,
            m_accent=m_acc,
            m_dark=m_dark,
            m_tile=m_floor,
            m_led=m_led,
            openness=shop.openness,
            dense=True,
            secondary_prop_type=shop.secondary_prop_type,
            double_sided_glass=(shop.side in ("N", "S", "E", "W")),
        )

        sdk.append_to_scene(scene, prefix=f"{self.ctx.building_id}_{shop.shop_id}", pos_xyz=[float(pt[0]), float(pt[1]), float(shop.z0)], yaw_rad=local_yaw)
