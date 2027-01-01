from __future__ import annotations

import math
from typing import Dict, List, Literal, Sequence, Tuple

import numpy as np
import trimesh

from archpcg_contract import (
    BuildingContextIR,
    DayNightMaterialSpec,
    EnhancedModuleSDK,
    FacadeEdgeIR,
    build_pbr_from_spec,
    make_led_strip_material,
)
from archpcg_contract.materials import hex_to_rgb01
from archpcg_facade.atlas import SignAtlasSynthesizer
from archpcg_facade.solver import PlacedAttachment


def _add_oriented_bar(
    sdk: EnhancedModuleSDK,
    part_type: str,
    p_start: Sequence[float],
    p_end: Sequence[float],
    thickness: float = 0.06,
    material: trimesh.visual.material.Material | None = None,
) -> None:
    """Create a 3D strut/rod directly connecting p_start -> p_end in module-local coordinates."""
    a = np.asarray(p_start, dtype=float)
    b = np.asarray(p_end, dtype=float)
    vec = b - a
    length = float(np.linalg.norm(vec))
    if length < 0.03:
        return
    mid = 0.5 * (a + b)
    u = vec / length
    # Align box +Z axis to u
    z_axis = np.array([0.0, 0.0, 1.0])
    dot = float(np.clip(np.dot(z_axis, u), -1.0, 1.0))
    m = trimesh.creation.box(extents=[thickness, thickness, length])
    if dot < -0.9999:
        m.apply_transform(trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0]))
    elif dot < 0.9999:
        axis = np.cross(z_axis, u)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
        angle = math.acos(dot)
        m.apply_transform(trimesh.transformations.rotation_matrix(angle, axis))
    m.apply_translation(mid.tolist())
    sdk._register(part_type, m, custom_material=material)


def _add_side_facing_quad(
    sdk: EnhancedModuleSDK,
    part_type: str,
    depth_y: float,
    height_z: float,
    center_xyz: Sequence[float],
    facing_pos_x: bool,
    uv_rect: Tuple[float, float, float, float],
    material: trimesh.visual.material.Material,
) -> None:
    """Add an upright quad on the +X or -X side of a projecting cantilevered signboard.

    Both sides read left-to-right & upright when viewed from down the street!
    """
    hd, hh = depth_y * 0.5, height_z * 0.5
    u0, vb, u1, vt = uv_rect
    cx, cy, cz = [float(v) for v in center_xyz]
    if facing_pos_x:
        # Viewer standing at +X looking toward -X: left is -Y (street outer edge), right is +Y (wall)
        verts = np.array(
            [
                [cx, cy - hd, cz - hh],
                [cx, cy + hd, cz - hh],
                [cx, cy + hd, cz + hh],
                [cx, cy - hd, cz + hh],
            ],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        uvs = np.array([[u0, vb], [u1, vb], [u1, vt], [u0, vt]], dtype=np.float32)
    else:
        # Viewer standing at -X looking toward +X: left is +Y (wall), right is -Y (street outer edge)
        verts = np.array(
            [
                [cx, cy + hd, cz - hh],
                [cx, cy - hd, cz - hh],
                [cx, cy - hd, cz + hh],
                [cx, cy + hd, cz + hh],
            ],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        uvs = np.array([[u0, vb], [u1, vb], [u1, vt], [u0, vt]], dtype=np.float32)

    m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    sdk._register(part_type, m, custom_material=material, custom_uv=uvs)


class FacadeGeometryBuilder:
    """Builds high-craft procedural 3D meshes for all solved PlacedAttachment items."""

    def __init__(self, ctx: BuildingContextIR, lighting_mode: Literal["day", "night"] = "day") -> None:
        self.ctx = ctx
        self.lighting_mode: Literal["day", "night"] = lighting_mode
        self.atlas = SignAtlasSynthesizer(atlas_w=2048, atlas_h=4096)
        self._led_mat_cache: Dict[str, trimesh.visual.material.PBRMaterial] = {}
        self._solid_mat_cache: Dict[Tuple[str, float, float], trimesh.visual.material.PBRMaterial] = {}

    def _get_led_mat(self, color_hex: str, strength: float = 2.6) -> trimesh.visual.material.PBRMaterial:
        key = f"{color_hex}_{strength:.1f}"
        if key not in self._led_mat_cache:
            self._led_mat_cache[key] = make_led_strip_material(
                color_hex=color_hex, night_strength=strength, mode=self.lighting_mode
            )
        return self._led_mat_cache[key]

    def _get_metal_mat(self, color_hex: str, metallic: float = 0.55, roughness: float = 0.34) -> trimesh.visual.material.PBRMaterial:
        key = (color_hex, metallic, roughness)
        if key not in self._solid_mat_cache:
            r, g, b = hex_to_rgb01(color_hex)
            spec = DayNightMaterialSpec(
                slot="metal_brushed",
                day_base_rgba=(r, g, b, 1.0),
                metallic=metallic,
                roughness=roughness,
            )
            self._solid_mat_cache[key] = build_pbr_from_spec(spec, mode=self.lighting_mode)
        return self._solid_mat_cache[key]

    def _edge_anchor_world(self, edge: FacadeEdgeIR, s: float, z: float) -> List[float]:
        # Delegated podium facades are built strictly on outer edge.p0 (not inset wall_p0) -> match 0.000m!
        base_p0 = edge.p0 if edge.is_delegated_facade else edge.wall_p0
        p0 = np.array(base_p0, dtype=float)
        edir = np.array(edge.edir, dtype=float)
        pt = p0 + edir * s
        return [float(pt[0]), float(pt[1]), float(z)]

    def build_scene(self, attachments: Sequence[PlacedAttachment]) -> trimesh.Scene:
        # Pass 1: synthesize all sign & screen textures into ONE shared Texture Atlas
        uv_map: Dict[str, Tuple[float, float, float, float]] = {}
        for att in attachments:
            if att.sign_copy is not None:
                is_vert = att.kind in ("cantilever_vertical_sign", "vertical_banner_flag")
                uv_map[att.att_id] = self.atlas.add_sign_tile(att.att_id, att.sign_copy, vertical=is_vert)
            elif att.media_screen is not None:
                uv_map[att.att_id] = self.atlas.add_media_screen_tile(att.att_id, att.media_screen)

        atlas_mat = self.atlas.build_atlas_material(mode=self.lighting_mode)
        dark_steel = self._get_metal_mat("#1C2026", metallic=0.68, roughness=0.32)
        truss_steel = self._get_metal_mat("#323842", metallic=0.62, roughness=0.36)

        scene = trimesh.Scene()
        for att in attachments:
            edge = self.ctx.get_edge(att.edge_id)
            if edge is None:
                continue
            sdk = EnhancedModuleSDK(lighting_mode=self.lighting_mode)
            zc = 0.5 * (att.z0 + att.z1)
            anchor = self._edge_anchor_world(edge, att.s_center, zc)

            if att.kind == "cantilever_vertical_sign":
                self._build_cantilever_sign(
                    sdk, att, zc, uv_map[att.att_id], atlas_mat, dark_steel, truss_steel, is_horizontal=False
                )
            elif att.kind == "cantilever_horizontal_sign":
                self._build_cantilever_sign(
                    sdk, att, zc, uv_map[att.att_id], atlas_mat, dark_steel, truss_steel, is_horizontal=True
                )
            elif att.kind in ("wall_horizontal_sign", "fascia_sign", "crown_logo"):
                self._build_wall_sign(sdk, att, zc, uv_map[att.att_id], atlas_mat, dark_steel, truss_steel)
            elif att.kind == "angled_sign":
                self._build_angled_sign(sdk, att, zc, uv_map[att.att_id], atlas_mat, dark_steel, truss_steel)
            elif att.kind == "canopy_top_sign":
                self._build_canopy_top_sign(sdk, att, uv_map[att.att_id], atlas_mat, dark_steel, truss_steel)
            elif att.kind == "roof_standing_sign":
                self._build_roof_standing_sign(sdk, att, uv_map[att.att_id], atlas_mat, dark_steel, truss_steel)
            elif att.kind == "arcade_hanging_sign":
                self._build_arcade_hanging_sign(sdk, att, uv_map[att.att_id], atlas_mat, dark_steel, truss_steel)
            elif att.kind == "corner_l_sign":
                self._build_corner_l_screen(scene, att, uv_map[att.att_id], atlas_mat, dark_steel, truss_steel)
                continue
            elif att.kind == "flat_media_screen":
                self._build_flat_screen(sdk, att, zc, uv_map[att.att_id], atlas_mat, dark_steel, truss_steel)
            elif att.kind == "corner_l_screen":
                self._build_corner_l_screen(scene, att, uv_map[att.att_id], atlas_mat, dark_steel, truss_steel)
                continue
            elif att.kind == "double_skin_fins":
                self._build_double_skin_fins(sdk, att, zc, truss_steel)
            elif att.kind in ("led_corner_vertical", "led_spandrel_belt", "led_parapet_crown"):
                self._build_led_strip(sdk, att, dark_steel)
            elif att.kind == "storefront_canopy":
                self._build_canopy(sdk, att, zc, dark_steel, truss_steel)
            elif att.kind == "hanging_lantern_row":
                self._build_lantern_row(sdk, att, zc, dark_steel)
            elif att.kind == "ac_pipe_stack":
                self._build_ac_pipe_stack(sdk, att, zc, dark_steel, truss_steel)
            elif att.kind == "facade_medallion_sculpture":
                self._build_medallion_sculpture(sdk, att, zc, truss_steel)
            elif att.kind == "window_planter_box":
                self._build_window_planter(sdk, att, dark_steel)
            elif att.kind == "icicle_light_curtain":
                self._build_icicle_curtain(sdk, att, dark_steel)
            elif att.kind == "vertical_banner_flag":
                self._build_vertical_banner(sdk, att, zc, uv_map[att.att_id], atlas_mat, truss_steel)

            if sdk.parts:
                sdk.append_to_scene(scene, prefix=att.att_id, pos_xyz=anchor, yaw_rad=edge.yaw_rad)

        return scene

    def _build_cantilever_sign(
        self,
        sdk: EnhancedModuleSDK,
        att: PlacedAttachment,
        zc: float,
        uv_rect: Tuple[float, float, float, float],
        atlas_mat: trimesh.visual.material.Material,
        dark_steel: trimesh.visual.material.Material,
        truss_steel: trimesh.visual.material.Material,
        is_horizontal: bool,
    ) -> None:
        thick = att.width_m
        sh = att.height_m
        proj_d = att.cantilever_depth_m
        standoff = att.standoff_m
        y_inner = -standoff
        y_outer = -(standoff + proj_d)
        y_mid = 0.5 * (y_inner + y_outer)

        # 1. Slim metal sign cabinet
        sdk.add_box("metal_dark", [thick, proj_d, sh], [0.0, y_mid, 0.0], material=dark_steel)

        # 2. Double-sided Atlas faces (+X and -X)
        face_d = max(0.30, proj_d - 0.14)
        face_h = max(0.40, sh - 0.14)
        _add_side_facing_quad(sdk, "sign_emissive", face_d, face_h, [thick * 0.5 + 0.012, y_mid, 0.0], True, uv_rect, atlas_mat)
        _add_side_facing_quad(sdk, "sign_emissive", face_d, face_h, [-thick * 0.5 - 0.012, y_mid, 0.0], False, uv_rect, atlas_mat)

        # 3. Neon outer rim accent bar (adds crisp glow silhouette even from front/bottom angles!)
        if att.sign_copy and att.sign_copy.neon_border:
            rim_mat = self._get_led_mat(att.sign_copy.accent_hex, strength=2.4)
            sdk.add_box("led_strip", [thick + 0.05, 0.05, sh + 0.04], [0.0, y_outer - 0.02, 0.0], material=rim_mat)
            sdk.add_box("led_strip", [thick + 0.05, proj_d + 0.04, 0.05], [0.0, y_mid, sh * 0.5 + 0.02], material=rim_mat)
            sdk.add_box("led_strip", [thick + 0.05, proj_d + 0.04, 0.05], [0.0, y_mid, -sh * 0.5 - 0.02], material=rim_mat)

        # 4. Structural steel wall brackets & diagonal tension cables anchored to exact validated mount_points!
        for mp_s, mp_z in att.mount_points:
            dx = mp_s - att.s_center
            dz = mp_z - zc
            # Anchor base plate bolted flush onto solid pier
            sdk.add_box("metal_dark", [0.16, 0.05, 0.18], [dx, -0.02, dz], material=dark_steel)
            if dz > sh * 0.5 + 0.10:
                # Upper diagonal tension cable from solid pier down to outer top corner of cantilever sign
                _add_oriented_bar(sdk, "metal_dark", [dx, -0.03, dz], [0.0, y_outer + 0.18, sh * 0.5], thickness=0.035, material=truss_steel)
            else:
                # Horizontal steel arm connecting wall mount plate to sign inner spine
                tz = max(-sh * 0.45, min(sh * 0.45, dz))
                _add_oriented_bar(sdk, "metal_dark", [dx, -0.03, dz], [0.0, y_inner + 0.02, tz], thickness=0.065, material=truss_steel)
                # For heavy horizontal street-overhanging signs, add a diagonal truss strut beneath!
                if is_horizontal and dz < 0.0:
                    _add_oriented_bar(sdk, "metal_dark", [dx, -0.03, dz - 0.15], [0.0, y_mid, -sh * 0.48], thickness=0.05, material=truss_steel)

    def _build_wall_sign(
        self,
        sdk: EnhancedModuleSDK,
        att: PlacedAttachment,
        zc: float,
        uv_rect: Tuple[float, float, float, float],
        atlas_mat: trimesh.visual.material.Material,
        dark_steel: trimesh.visual.material.Material,
        truss_steel: trimesh.visual.material.Material,
    ) -> None:
        sw, sh = att.width_m, att.height_m
        standoff = att.standoff_m
        cab_d = 0.14
        y_cab = -(standoff + cab_d * 0.5)

        # Cabinet body + Atlas front face (-Y outward)
        sdk.add_box("metal_dark", [sw, cab_d, sh], [0.0, y_cab, 0.0], material=dark_steel)
        sdk.add_planar_quad(
            "sign_emissive",
            width=max(0.3, sw - 0.12),
            height=max(0.25, sh - 0.12),
            center_xyz=[0.0, y_cab - cab_d * 0.5 - 0.012, 0.0],
            uv_rect=uv_rect,
            material=atlas_mat,
        )
        # Back horizontal steel sub-frame rail linking brackets
        sdk.add_box("metal_dark", [sw * 0.90, 0.06, 0.07], [0.0, -standoff + 0.04, sh * 0.28], material=truss_steel)
        sdk.add_box("metal_dark", [sw * 0.90, 0.06, 0.07], [0.0, -standoff + 0.04, -sh * 0.28], material=truss_steel)

        # Exact steel struts from back sub-frame straight to each validated pier/spandrel mount point!
        for mp_s, mp_z in att.mount_points:
            dx = mp_s - att.s_center
            dz = mp_z - zc
            sdk.add_box("metal_dark", [0.14, 0.04, 0.14], [dx, -0.02, dz], material=dark_steel)
            tx = max(-sw * 0.44, min(sw * 0.44, dx))
            tz = max(-sh * 0.35, min(sh * 0.35, dz))
            _add_oriented_bar(sdk, "metal_dark", [dx, -0.02, dz], [tx, -standoff + 0.04, tz], thickness=0.06, material=truss_steel)

    def _build_flat_screen(
        self,
        sdk: EnhancedModuleSDK,
        att: PlacedAttachment,
        zc: float,
        uv_rect: Tuple[float, float, float, float],
        atlas_mat: trimesh.visual.material.Material,
        dark_steel: trimesh.visual.material.Material,
        truss_steel: trimesh.visual.material.Material,
    ) -> None:
        sw, sh = att.width_m, att.height_m
        standoff = att.standoff_m
        cab_d = 0.22
        y_cab = -(standoff + cab_d * 0.5)

        # Heavy bezel + glossy LED screen quad + perimeter glowing accent frame
        sdk.add_box("metal_dark", [sw, cab_d, sh], [0.0, y_cab, 0.0], material=dark_steel)
        sdk.add_planar_quad(
            "sign_emissive",
            width=max(0.5, sw - 0.24),
            height=max(0.5, sh - 0.24),
            center_xyz=[0.0, y_cab - cab_d * 0.5 - 0.014, 0.0],
            uv_rect=uv_rect,
            material=atlas_mat,
        )
        trim_mat = self._get_led_mat("#38BDF8", strength=2.2)
        sdk.add_box("led_strip", [sw + 0.06, 0.06, 0.06], [0.0, y_cab - cab_d * 0.5, sh * 0.5 + 0.03], material=trim_mat)
        sdk.add_box("led_strip", [sw + 0.06, 0.06, 0.06], [0.0, y_cab - cab_d * 0.5, -sh * 0.5 - 0.03], material=trim_mat)

        # Steel back truss & struts to validated pier/spandrel mounts
        for rz in (-sh * 0.34, 0.0, sh * 0.34):
            sdk.add_box("metal_dark", [sw * 0.92, 0.08, 0.08], [0.0, -standoff + 0.06, rz], material=truss_steel)
        for mp_s, mp_z in att.mount_points:
            dx = mp_s - att.s_center
            dz = mp_z - zc
            sdk.add_box("metal_dark", [0.18, 0.05, 0.18], [dx, -0.02, dz], material=dark_steel)
            tx = max(-sw * 0.45, min(sw * 0.45, dx))
            tz = max(-sh * 0.38, min(sh * 0.38, dz))
            _add_oriented_bar(sdk, "metal_dark", [dx, -0.02, dz], [tx, -standoff + 0.06, tz], thickness=0.08, material=truss_steel)

    def _build_corner_l_screen(
        self,
        scene: trimesh.Scene,
        att: PlacedAttachment,
        uv_rect: Tuple[float, float, float, float],
        atlas_mat: trimesh.visual.material.Material,
        dark_steel: trimesh.visual.material.Material,
        truss_steel: trimesh.visual.material.Material,
    ) -> None:
        ea = self.ctx.get_edge(att.edge_id)
        eb = self.ctx.get_edge(att.second_edge_id) if att.second_edge_id else None
        if ea is None or eb is None:
            return

        zc = 0.5 * (att.z0 + att.z1)
        sh = att.height_m
        wa = att.width_m
        wb = float(att.meta.get("width_b_m", wa * 0.8))
        standoff = att.standoff_m
        cab_d = 0.22
        total_out = standoff + cab_d
        u0, vb, u1, vt = uv_rect
        u_split = u0 + (u1 - u0) * (wa / max(wa + wb, 1e-3))

        # Wing A (extends slightly past corner by total_out so both wings form a seamless 90° wrap!)
        sdk_a = EnhancedModuleSDK(lighting_mode=self.lighting_mode)
        wa_ext = wa + total_out
        shift_a = total_out * 0.5
        y_cab = -(standoff + cab_d * 0.5)
        sdk_a.add_box("metal_dark", [wa_ext, cab_d, sh], [shift_a, y_cab, 0.0], material=dark_steel)
        sdk_a.add_planar_quad(
            "sign_emissive",
            width=max(0.5, wa_ext - 0.16),
            height=max(0.5, sh - 0.22),
            center_xyz=[shift_a, y_cab - cab_d * 0.5 - 0.015, 0.0],
            uv_rect=(u0, vb, u_split, vt),
            material=atlas_mat,
        )
        trim_mat = self._get_led_mat("#00E5FF", strength=2.5)
        sdk_a.add_box("led_strip", [wa_ext + 0.04, 0.07, 0.07], [shift_a, y_cab - cab_d * 0.5, sh * 0.5 + 0.03], material=trim_mat)
        sdk_a.add_box("led_strip", [wa_ext + 0.04, 0.07, 0.07], [shift_a, y_cab - cab_d * 0.5, -sh * 0.5 - 0.03], material=trim_mat)
        for mp_s, mp_z in att.mount_points:
            dx, dz = mp_s - att.s_center, mp_z - zc
            _add_oriented_bar(sdk_a, "metal_dark", [dx, -0.02, dz], [max(-wa * 0.45, min(wa * 0.45, dx)), -standoff + 0.04, max(-sh * 0.35, min(sh * 0.35, dz))], thickness=0.08, material=truss_steel)
        anc_a = self._edge_anchor_world(ea, att.s_center, zc)
        sdk_a.append_to_scene(scene, prefix=f"{att.att_id}_A", pos_xyz=anc_a, yaw_rad=ea.yaw_rad)

        # Wing B (starts at edgeB s=0 and extends backward -total_out to meet Wing A cleanly!)
        sdk_b = EnhancedModuleSDK(lighting_mode=self.lighting_mode)
        sc_b = wb * 0.5
        wb_ext = wb + total_out
        shift_b = -total_out * 0.5
        sdk_b.add_box("metal_dark", [wb_ext, cab_d, sh], [shift_b, y_cab, 0.0], material=dark_steel)
        sdk_b.add_planar_quad(
            "sign_emissive",
            width=max(0.5, wb_ext - 0.16),
            height=max(0.5, sh - 0.22),
            center_xyz=[shift_b, y_cab - cab_d * 0.5 - 0.015, 0.0],
            uv_rect=(u_split, vb, u1, vt),
            material=atlas_mat,
        )
        sdk_b.add_box("led_strip", [wb_ext + 0.04, 0.07, 0.07], [shift_b, y_cab - cab_d * 0.5, sh * 0.5 + 0.03], material=trim_mat)
        sdk_b.add_box("led_strip", [wb_ext + 0.04, 0.07, 0.07], [shift_b, y_cab - cab_d * 0.5, -sh * 0.5 - 0.03], material=trim_mat)
        for mp_s, mp_z in att.second_mount_points:
            dx, dz = mp_s - sc_b, mp_z - zc
            _add_oriented_bar(sdk_b, "metal_dark", [dx, -0.02, dz], [max(-wb * 0.45, min(wb * 0.45, dx)), -standoff + 0.04, max(-sh * 0.35, min(sh * 0.35, dz))], thickness=0.08, material=truss_steel)
        anc_b = self._edge_anchor_world(eb, sc_b, zc)
        sdk_b.append_to_scene(scene, prefix=f"{att.att_id}_B", pos_xyz=anc_b, yaw_rad=eb.yaw_rad)

    def _build_double_skin_fins(
        self,
        sdk: EnhancedModuleSDK,
        att: PlacedAttachment,
        zc: float,
        truss_steel: trimesh.visual.material.Material,
    ) -> None:
        sw, sh = att.width_m, att.height_m
        standoff = att.standoff_m
        spacing = float(att.meta.get("fin_spacing_m", 0.80))
        fin_mat = self._get_metal_mat(att.color_hex, metallic=0.52, roughness=0.32)

        # Horizontal structural tie-rails
        n_rails = max(2, int(round(sh / 3.6)) + 1)
        for rz in np.linspace(-sh * 0.46, sh * 0.46, n_rails):
            sdk.add_box("metal_dark", [sw, 0.07, 0.08], [0.0, -standoff + 0.12, float(rz)], material=truss_steel)

        # Parametric undulating vertical fins (sine-wave depth modulation for architectural sculpture!)
        n_fins = max(4, int(round(sw / max(0.35, spacing))) + 1)
        xs = np.linspace(-sw * 0.48, sw * 0.48, n_fins)
        for idx, fx in enumerate(xs):
            t = idx / max(1, n_fins - 1)
            wave = 0.5 + 0.5 * math.sin(t * math.pi * 2.0)
            fin_d = 0.24 + 0.22 * wave
            sdk.add_box("metal_brushed", [0.06, fin_d, sh], [float(fx), -(standoff + fin_d * 0.35), 0.0], material=fin_mat)

        # Struts to exact validated mount_points
        for mp_s, mp_z in att.mount_points:
            dx, dz = mp_s - att.s_center, mp_z - zc
            _add_oriented_bar(
                sdk, "metal_dark", [dx, -0.02, dz],
                [max(-sw * 0.46, min(sw * 0.46, dx)), -standoff + 0.12, max(-sh * 0.46, min(sh * 0.46, dz))],
                thickness=0.06, material=truss_steel,
            )

    def _build_led_strip(
        self,
        sdk: EnhancedModuleSDK,
        att: PlacedAttachment,
        dark_steel: trimesh.visual.material.Material,
    ) -> None:
        led_mat = self._get_led_mat(att.color_hex, strength=2.6)
        st = att.standoff_m
        if att.kind == "led_corner_vertical":
            sdk.add_box("metal_dark", [0.11, 0.06, att.height_m], [0.0, -st + 0.04, 0.0], material=dark_steel)
            sdk.add_box("led_strip", [0.08, 0.05, att.height_m], [0.0, -st - 0.01, 0.0], material=led_mat)
        else:
            sdk.add_box("metal_dark", [att.width_m, 0.08, 0.11], [0.0, -st + 0.04, 0.0], material=dark_steel)
            sdk.add_box("led_strip", [att.width_m, 0.05, 0.08], [0.0, -st - 0.02, 0.0], material=led_mat)

    def _build_canopy(
        self,
        sdk: EnhancedModuleSDK,
        att: PlacedAttachment,
        zc: float,
        dark_steel: trimesh.visual.material.Material,
        truss_steel: trimesh.visual.material.Material,
    ) -> None:
        cw, depth = att.width_m, att.cantilever_depth_m
        # Main fascia roof deck + slim warm soffit accent LED edge
        sdk.add_box("metal_dark", [cw, depth, 0.18], [0.0, -depth * 0.5, 0.0], material=dark_steel)
        led_mat = self._get_led_mat(att.color_hex, strength=2.0)
        sdk.add_box("led_strip", [cw - 0.12, 0.05, 0.06], [0.0, -depth - 0.01, -0.04], material=led_mat)
        # Diagonal tension rods up to solid spandrel/pier mounts
        for mp_s, mp_z in att.mount_points:
            dx = max(-cw * 0.44, min(cw * 0.44, mp_s - att.s_center))
            _add_oriented_bar(sdk, "metal_dark", [dx, -0.03, 0.65], [dx, -depth * 0.80, 0.08], thickness=0.04, material=truss_steel)

    def _build_lantern_row(
        self,
        sdk: EnhancedModuleSDK,
        att: PlacedAttachment,
        zc: float,
        dark_steel: trimesh.visual.material.Material,
    ) -> None:
        sw = att.width_m
        st = att.standoff_m
        oscl = float(att.meta.get("scale", 1.25))
        # Horizontal wrought-iron suspension rod
        sdk.add_box("metal_dark", [sw, 0.05, 0.05], [0.0, -st, att.height_m * 0.45], material=dark_steel)
        n_lan = max(3, int(round(sw / 1.55)))
        lan_mat = self._get_colored_glow_mat(att.color_hex, day_emissive=0.05, night_strength=2.3)
        gold_mat = self._get_metal_mat(att.secondary_color_hex, metallic=0.50, roughness=0.32)
        rad = 0.22 * oscl
        lh = 0.42 * oscl
        for lx in np.linspace(-sw * 0.44, sw * 0.44, n_lan):
            sdk.add_cylinder("led_strip", radius=rad, height=lh, center_xyz=[float(lx), -st, -0.02], sections=14, material=lan_mat)
            sdk.add_cylinder("metal_brushed", radius=rad * 0.62, height=0.06, center_xyz=[float(lx), -st, lh * 0.5 + 0.01], sections=12, material=gold_mat)
            sdk.add_cylinder("metal_brushed", radius=rad * 0.52, height=0.06, center_xyz=[float(lx), -st, -lh * 0.5 - 0.03], sections=12, material=gold_mat)

    def _build_ac_pipe_stack(
        self,
        sdk: EnhancedModuleSDK,
        att: PlacedAttachment,
        zc: float,
        dark_steel: trimesh.visual.material.Material,
        truss_steel: trimesh.visual.material.Material,
    ) -> None:
        sh = att.height_m
        ac_body = self._get_metal_mat("#CBD2D9", metallic=0.18, roughness=0.52)
        # Continuous vertical condensate & refrigerant pipe conduit
        sdk.add_cylinder("metal_dark", radius=0.05, height=sh, center_xyz=[0.38, -0.10, 0.0], sections=10, material=truss_steel)
        floor_zs = [float(z) for z in att.meta.get("floor_zs", [])]
        placed_z = [z + 0.55 for z in floor_zs[:-1] if att.z0 <= (z + 0.55) <= (att.z1 - 0.65)]
        if not placed_z:
            placed_z = list(np.linspace(att.z0 + 0.5, att.z1 - 0.8, max(2, int(sh / 3.2))))
        for uz in placed_z:
            dz = uz - zc
            # Metal bracket + AC outdoor unit box + fan grille disk
            sdk.add_box("metal_dark", [0.84, 0.44, 0.05], [0.0, -0.24, dz - 0.30], material=dark_steel)
            sdk.add_box("metal_brushed", [0.76, 0.34, 0.56], [0.0, -0.22, dz], material=ac_body)
            sdk.add_cylinder("metal_dark", radius=0.20, height=0.04, center_xyz=[-0.12, -0.40, dz], rot_deg_xyz=(90, 0, 0), sections=12, material=dark_steel)

    def _get_colored_glow_mat(self, color_hex: str, day_emissive: float = 0.08, night_strength: float = 2.4) -> trimesh.visual.material.PBRMaterial:
        key = f"cg_{color_hex}_{night_strength:.1f}"
        if key not in self._led_mat_cache:
            r, g, b = hex_to_rgb01(color_hex)
            spec = DayNightMaterialSpec(
                slot="led_strip",
                day_base_rgba=(r, g, b, 1.0),
                night_base_rgba=(r, g, b, 1.0),
                day_emissive_rgb=(r, g, b),
                night_emissive_rgb=(r, g, b),
                day_emissive_strength=day_emissive,
                night_emissive_strength=night_strength,
                metallic=0.32,
                roughness=0.25,
                is_emissive_in_night=True,
            )
            self._led_mat_cache[key] = build_pbr_from_spec(spec, mode=self.lighting_mode)
        return self._led_mat_cache[key]

    def _build_medallion_sculpture(
        self,
        sdk: EnhancedModuleSDK,
        att: PlacedAttachment,
        zc: float,
        truss_steel: trimesh.visual.material.Material,
    ) -> None:
        """Dior-inspired glowing architectural star medallion & sweeping festive garland sculpture."""
        sw, sh = att.width_m, att.height_m
        y_main = -att.standoff_m
        gold_led = self._get_colored_glow_mat(att.color_hex, day_emissive=0.06, night_strength=2.6)
        blue_led = self._get_colored_glow_mat(att.secondary_color_hex, day_emissive=0.05, night_strength=2.3)
        pink_led = self._get_colored_glow_mat("#F472B6", day_emissive=0.05, night_strength=2.2)
        cyan_led = self._get_colored_glow_mat("#38BDF8", day_emissive=0.05, night_strength=2.2)
        gold_metal = self._get_metal_mat("#E6B84C", metallic=0.72, roughness=0.25)

        radius = min(sw * 0.34, sh * 0.38)
        z_ring = sh * 0.08

        # 1. Deep sapphire illuminated circular core disc
        sdk.add_cylinder(
            "led_strip",
            radius=radius * 0.78,
            height=0.08,
            center_xyz=[0.0, y_main + 0.04, z_ring],
            rot_deg_xyz=(90, 0, 0),
            sections=28,
            material=blue_led,
        )

        # 2. Concentric outer & inner glowing gold rings (18 segments)
        n_seg = 18
        for r_ring, thick in ((radius, 0.13), (radius * 0.79, 0.09), (radius * 0.16, 0.08)):
            for i in range(n_seg):
                a0 = 2.0 * math.pi * i / n_seg
                a1 = 2.0 * math.pi * (i + 1) / n_seg
                p0 = [r_ring * math.cos(a0), y_main - 0.02, z_ring + r_ring * math.sin(a0)]
                p1 = [r_ring * math.cos(a1), y_main - 0.02, z_ring + r_ring * math.sin(a1)]
                _add_oriented_bar(sdk, "led_strip", p0, p1, thickness=thick, material=gold_led)

        # 3. 5-pointed illuminated star inscribed inside the sapphire core
        r_outer = radius * 0.76
        r_inner = radius * 0.31
        star_pts = []
        for k in range(10):
            ang = math.pi * 0.5 + k * math.pi / 5.0
            rk = r_outer if k % 2 == 0 else r_inner
            star_pts.append([rk * math.cos(ang), y_main - 0.05, z_ring + rk * math.sin(ang)])
        for k in range(10):
            _add_oriented_bar(sdk, "led_strip", star_pts[k], star_pts[(k + 1) % 10], thickness=0.09, material=gold_led)

        # 4. Radiant top sun-star finial at 12 o'clock + perimeter pastel floral rosette clusters
        z_sun = z_ring + radius + 0.32
        sdk.add_cylinder("led_strip", radius=0.34, height=0.10, center_xyz=[0.0, y_main - 0.05, z_sun], rot_deg_xyz=(90, 0, 0), sections=14, material=gold_led)
        for ray_i in range(8):
            ang = ray_i * math.pi / 4.0
            _add_oriented_bar(
                sdk, "led_strip",
                [0.25 * math.cos(ang), y_main - 0.05, z_sun + 0.25 * math.sin(ang)],
                [0.62 * math.cos(ang), y_main - 0.05, z_sun + 0.62 * math.sin(ang)],
                thickness=0.05, material=gold_led,
            )

        rosette_mats = [pink_led, cyan_led, gold_led, pink_led, cyan_led, gold_led]
        for idx_r, deg in enumerate((-35, 25, 145, 205, 270, 325)):
            ang = math.radians(deg)
            rx = (radius + 0.14) * math.cos(ang)
            rz = z_ring + (radius + 0.14) * math.sin(ang)
            sdk.add_cylinder("led_strip", radius=0.32, height=0.12, center_xyz=[rx, y_main - 0.06, rz], rot_deg_xyz=(90, 0, 0), sections=8, material=rosette_mats[idx_r % len(rosette_mats)])

        # 5. Sweeping symmetric golden festive garland apron cascading across the lower podium band
        z_bot = -sh * 0.46
        n_garland = max(9, int(round(sw / 0.65)))
        for idx_g, gx in enumerate(np.linspace(-sw * 0.48, sw * 0.48, n_garland)):
            t_norm = abs(float(gx)) / max(sw * 0.5, 0.1)
            arch_h = (1.0 - t_norm * 0.78) * (sh * 0.25)
            # Layered scalloped diamond/rosette garland instead of blocky bars
            n_tiers_g = max(1, int(round(arch_h / 0.42)))
            for tg in range(n_tiers_g):
                gz = z_bot + 0.18 + tg * 0.38
                sdk.add_box("led_strip", [0.42, 0.10, 0.42], [float(gx), y_main + 0.02, gz], rot_deg_xyz=(0, 45, 0), material=gold_led)
            if idx_g % 2 == 0:
                sdk.add_cylinder("led_strip", radius=0.26, height=0.12, center_xyz=[float(gx), y_main - 0.08, z_bot + arch_h * 0.55], rot_deg_xyz=(90, 0, 0), sections=7, material=pink_led if idx_g % 4 == 0 else cyan_led)

        # Diagonal gold filigree struts linking ring to garland base
        _add_oriented_bar(sdk, "metal_brushed", [-sw * 0.46, y_main + 0.04, z_bot], [-radius * 0.85, y_main + 0.04, z_ring], thickness=0.08, material=gold_metal)
        _add_oriented_bar(sdk, "metal_brushed", [sw * 0.46, y_main + 0.04, z_bot], [radius * 0.85, y_main + 0.04, z_ring], thickness=0.08, material=gold_metal)

        # 6. Rear steel struts strictly anchored onto validated pier/spandrel mount_points
        for mp_s, mp_z in att.mount_points:
            dx = mp_s - att.s_center
            dz = mp_z - zc
            tx = max(-sw * 0.42, min(sw * 0.42, dx))
            tz = max(-sh * 0.42, min(sh * 0.42, dz))
            _add_oriented_bar(sdk, "metal_dark", [dx, -0.02, dz], [tx, y_main + 0.08, tz], thickness=0.07, material=truss_steel)

    def _build_window_planter(
        self,
        sdk: EnhancedModuleSDK,
        att: PlacedAttachment,
        dark_steel: trimesh.visual.material.Material,
    ) -> None:
        """Window-sill planter box with lush greenery, bold glossy festive baubles & warm micro-LEDs."""
        pw, ph = att.width_m, att.height_m
        oscl = float(att.meta.get("scale", 1.25))
        box_d = min(0.46, 0.34 * oscl)
        y_box = -(att.standoff_m + box_d * 0.5)

        ivory_mat = self._get_metal_mat("#EAE6DF", metallic=0.04, roughness=0.68)
        pine_dark = self._get_metal_mat("#1B4332", metallic=0.0, roughness=0.88)
        pine_mid = self._get_metal_mat("#2D6A4F", metallic=0.0, roughness=0.85)
        bauble_mat = self._get_metal_mat(att.color_hex, metallic=0.72, roughness=0.14)
        fairy_led = self._get_led_mat(att.secondary_color_hex, strength=2.6)

        # 1. Planter trough & wall brackets
        sdk.add_box("primary", [pw, box_d, ph], [0.0, y_box, 0.0], material=ivory_mat)
        for bx in (-pw * 0.34, pw * 0.34):
            sdk.add_box("metal_dark", [0.07, box_d * 0.9, 0.09], [bx, y_box + 0.02, -ph * 0.5 - 0.04], material=dark_steel)

        # 2. Lush layered evergreen foliage tufts spilling over front rim
        n_tufts = max(4, int(round(pw / 0.28)))
        for idx_t, tx in enumerate(np.linspace(-pw * 0.46, pw * 0.46, n_tufts)):
            ang_z = ((idx_t % 3) - 1) * 18.0
            sdk.add_box(
                "primary",
                [0.28 * oscl, 0.32 * oscl, 0.26 * oscl],
                [float(tx), y_box - 0.08, ph * 0.48 + (0.05 if idx_t % 2 == 0 else 0.0)],
                rot_deg_xyz=(16.0, 0.0, ang_z),
                material=pine_dark if idx_t % 2 == 0 else pine_mid,
            )
            sdk.add_box("led_strip", [0.06, 0.06, 0.06], [float(tx), y_box - box_d * 0.62, ph * 0.45], material=fairy_led)

        # 3. Bold glossy red ornament spheres (or flower clusters)
        festive = bool(att.meta.get("festive_baubles", True))
        if festive:
            n_balls = 2 if pw >= 1.35 else 1
            ball_xs = [-pw * 0.22, pw * 0.22] if n_balls == 2 else [0.0]
            b_rad = min(0.24, 0.18 * oscl)
            for bx in ball_xs:
                sph = trimesh.creation.icosphere(subdivisions=2, radius=b_rad)
                sph.apply_translation([bx, y_box - 0.06, ph * 0.55 + b_rad * 0.85])
                sdk._register("accent", sph, custom_material=bauble_mat)
        else:
            for fx in np.linspace(-pw * 0.35, pw * 0.35, max(3, int(pw / 0.4))):
                sph = trimesh.creation.icosphere(subdivisions=1, radius=0.095 * oscl)
                sph.apply_translation([float(fx), y_box - 0.12, ph * 0.55 + 0.07])
                sdk._register("accent", sph, custom_material=bauble_mat)

    def _build_icicle_curtain(
        self,
        sdk: EnhancedModuleSDK,
        att: PlacedAttachment,
        dark_steel: trimesh.visual.material.Material,
    ) -> None:
        """Cascading warm-gold icicle / curtain fairy lights draped along eaves and floor ledges."""
        sw, sh = att.width_m, att.height_m
        y_st = -att.standoff_m
        led_mat = self._get_colored_glow_mat(att.color_hex, day_emissive=0.05, night_strength=2.8)

        # Top mounting wire + bright top light garland header
        sdk.add_box("metal_dark", [sw, 0.04, 0.04], [0.0, y_st + 0.03, sh * 0.5], material=dark_steel)
        sdk.add_box("led_strip", [sw, 0.07, 0.10], [0.0, y_st, sh * 0.5 - 0.04], material=led_mat)

        # Alternating vertical icicle strands with bold glowing bulbs
        n_strands = max(8, min(58, int(round(sw / 0.34))))
        xs = np.linspace(-sw * 0.49, sw * 0.49, n_strands)
        pattern = (0.42, 0.78, 0.54, 0.98, 0.46, 0.86, 0.64)
        for idx_s, sx in enumerate(xs):
            drop = sh * pattern[idx_s % len(pattern)]
            sdk.add_box("led_strip", [0.038, 0.038, drop], [float(sx), y_st, sh * 0.5 - 0.07 - drop * 0.5], material=led_mat)
            sdk.add_box("led_strip", [0.082, 0.082, 0.082], [float(sx), y_st - 0.01, sh * 0.5 - 0.07 - drop], material=led_mat)

    def _build_angled_sign(
        self,
        sdk: EnhancedModuleSDK,
        att: PlacedAttachment,
        zc: float,
        uv_rect: Tuple[float, float, float, float],
        atlas_mat: trimesh.visual.material.Material,
        dark_steel: trimesh.visual.material.Material,
        truss_steel: trimesh.visual.material.Material,
    ) -> None:
        """45-degree street-angled double-sided signboard mounted on a solid pier arm."""
        sw, sh = att.width_m, att.height_m
        ang = float(att.meta.get("angle_deg", 45.0))
        rad = math.radians(ang)
        cab_d = 0.16
        # Pivot slightly outside wall standoff so rotated inner edge clears all pilasters
        y_piv = -(att.standoff_m + abs(math.sin(rad)) * sw * 0.5 + 0.12)
        sdk.add_box("metal_dark", [sw, cab_d, sh], [0.0, y_piv, 0.0], rot_deg_xyz=(0, 0, ang), material=dark_steel)
        # Front face (-Y in rotated frame)
        nx, ny = math.sin(rad), -math.cos(rad)
        sdk.add_planar_quad(
            "sign_emissive",
            width=max(0.4, sw - 0.12),
            height=max(0.3, sh - 0.12),
            center_xyz=[nx * (cab_d * 0.5 + 0.014), y_piv + ny * (cab_d * 0.5 + 0.014), 0.0],
            rot_deg_xyz=(0, 0, ang),
            uv_rect=uv_rect,
            material=atlas_mat,
        )
        # Steel support arms back to solid pier mount_points
        for mp_s, mp_z in att.mount_points:
            dx, dz = mp_s - att.s_center, mp_z - zc
            sdk.add_box("metal_dark", [0.16, 0.05, 0.16], [dx, -0.02, dz], material=dark_steel)
            _add_oriented_bar(sdk, "metal_dark", [dx, -0.02, dz], [0.0, y_piv, max(-sh * 0.35, min(sh * 0.35, dz))], thickness=0.07, material=truss_steel)

    def _build_canopy_top_sign(
        self,
        sdk: EnhancedModuleSDK,
        att: PlacedAttachment,
        uv_rect: Tuple[float, float, float, float],
        atlas_mat: trimesh.visual.material.Material,
        dark_steel: trimesh.visual.material.Material,
        truss_steel: trimesh.visual.material.Material,
    ) -> None:
        """Illuminated signboard standing cleanly on top of an entrance canopy."""
        sw, sh = att.width_m, att.height_m
        y_c = -att.standoff_m
        cab_d = 0.18
        sdk.add_box("metal_dark", [sw, cab_d, sh], [0.0, y_c, 0.0], material=dark_steel)
        sdk.add_planar_quad(
            "sign_emissive",
            width=max(0.4, sw - 0.12),
            height=max(0.3, sh - 0.12),
            center_xyz=[0.0, y_c - cab_d * 0.5 - 0.014, 0.0],
            uv_rect=uv_rect,
            material=atlas_mat,
        )
        # Vertical steel legs bolted down onto canopy deck
        for lx in (-sw * 0.36, sw * 0.36):
            sdk.add_box("metal_dark", [0.08, 0.12, 0.24], [lx, y_c, -sh * 0.5 - 0.08], material=truss_steel)

    def _build_roof_standing_sign(
        self,
        sdk: EnhancedModuleSDK,
        att: PlacedAttachment,
        uv_rect: Tuple[float, float, float, float],
        atlas_mat: trimesh.visual.material.Material,
        dark_steel: trimesh.visual.material.Material,
        truss_steel: trimesh.visual.material.Material,
    ) -> None:
        """Freestanding A-frame steel-truss rooftop billboard."""
        sw, sh = att.width_m, att.height_m
        y_c = -att.standoff_m
        cab_d = 0.22
        sdk.add_box("metal_dark", [sw, cab_d, sh], [0.0, y_c, 0.0], material=dark_steel)
        sdk.add_planar_quad(
            "sign_emissive",
            width=max(0.5, sw - 0.16),
            height=max(0.4, sh - 0.16),
            center_xyz=[0.0, y_c - cab_d * 0.5 - 0.015, 0.0],
            uv_rect=uv_rect,
            material=atlas_mat,
        )
        # Rear steel A-frame truss legs down onto roof parapet/deck
        for lx in (-sw * 0.38, 0.0, sw * 0.38):
            sdk.add_box("metal_dark", [0.10, 0.10, sh + 0.55], [lx, y_c + 0.16, -0.25], material=truss_steel)
            _add_oriented_bar(sdk, "metal_dark", [lx, y_c + 0.16, sh * 0.35], [lx, y_c + 0.95, -sh * 0.5 - 0.45], thickness=0.07, material=truss_steel)

    def _build_arcade_hanging_sign(
        self,
        sdk: EnhancedModuleSDK,
        att: PlacedAttachment,
        uv_rect: Tuple[float, float, float, float],
        atlas_mat: trimesh.visual.material.Material,
        dark_steel: trimesh.visual.material.Material,
        truss_steel: trimesh.visual.material.Material,
    ) -> None:
        """Double-sided suspended sign hanging from ceiling/soffit rods."""
        thick = att.width_m
        sh = att.height_m
        proj_d = att.cantilever_depth_m
        y_mid = -(att.standoff_m + proj_d * 0.5)
        sdk.add_box("metal_dark", [thick, proj_d, sh], [0.0, y_mid, 0.0], material=dark_steel)
        _add_side_facing_quad(sdk, "sign_emissive", proj_d - 0.10, sh - 0.10, [thick * 0.5 + 0.012, y_mid, 0.0], True, uv_rect, atlas_mat)
        _add_side_facing_quad(sdk, "sign_emissive", proj_d - 0.10, sh - 0.10, [-thick * 0.5 - 0.012, y_mid, 0.0], False, uv_rect, atlas_mat)
        # Dual vertical ceiling suspension rods
        for dy in (-proj_d * 0.32, proj_d * 0.32):
            sdk.add_cylinder("metal_dark", radius=0.025, height=0.42, center_xyz=[0.0, y_mid + dy, sh * 0.5 + 0.18], sections=8, material=truss_steel)

    def _build_vertical_banner(
        self,
        sdk: EnhancedModuleSDK,
        att: PlacedAttachment,
        zc: float,
        uv_rect: Tuple[float, float, float, float],
        atlas_mat: trimesh.visual.material.Material,
        truss_steel: trimesh.visual.material.Material,
    ) -> None:
        """Double-pole vertical street banner flag anchored cleanly to a solid pier."""
        sh = att.height_m
        proj_d = att.cantilever_depth_m
        standoff = att.standoff_m
        y_mid = -(standoff + proj_d * 0.5)

        # Top & bottom horizontal metal flagpoles extending from solid pier
        for pz in (-sh * 0.5 - 0.04, sh * 0.5 + 0.04):
            sdk.add_box("metal_dark", [0.09, 0.04, 0.12], [0.0, -0.02, pz], material=truss_steel)
            sdk.add_cylinder(
                "metal_brushed",
                radius=0.025,
                height=standoff + proj_d + 0.08,
                center_xyz=[0.0, -(standoff + proj_d) * 0.5, pz],
                rot_deg_xyz=(90, 0, 0),
                sections=10,
                material=truss_steel,
            )

        # Slim double-sided fabric banner panel with Atlas custom text
        sdk.add_box("fabric", [0.03, proj_d - 0.04, sh], [0.0, y_mid, 0.0], material=truss_steel)
        _add_side_facing_quad(sdk, "sign_emissive", proj_d - 0.06, sh - 0.06, [0.022, y_mid, 0.0], True, uv_rect, atlas_mat)
        _add_side_facing_quad(sdk, "sign_emissive", proj_d - 0.06, sh - 0.06, [-0.022, y_mid, 0.0], False, uv_rect, atlas_mat)
