from __future__ import annotations

import math
from typing import Dict, Literal, Optional, Sequence, Tuple

import numpy as np
import trimesh
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from archpcg_contract.materials import (
    DayNightMaterialSpec,
    STANDARD_MATERIAL_SLOTS,
    build_pbr_from_spec,
)


_DEFAULT_SLOT_SPECS: Dict[str, DayNightMaterialSpec] = {
    "primary": DayNightMaterialSpec(slot="primary", day_base_rgba=(0.80, 0.78, 0.74, 1.0), metallic=0.0, roughness=0.80),
    "accent": DayNightMaterialSpec(slot="accent", day_base_rgba=(0.26, 0.28, 0.32, 1.0), metallic=0.45, roughness=0.36),
    "glass": DayNightMaterialSpec(slot="glass", day_base_rgba=(0.30, 0.50, 0.65, 0.25), metallic=0.10, roughness=0.08, alpha_mode="BLEND"),
    "door": DayNightMaterialSpec(slot="door", day_base_rgba=(0.38, 0.23, 0.13, 1.0), metallic=0.05, roughness=0.52),
    "metal_dark": DayNightMaterialSpec(slot="metal_dark", day_base_rgba=(0.16, 0.17, 0.19, 1.0), metallic=0.65, roughness=0.32),
    "sign_emissive": DayNightMaterialSpec(
        slot="sign_emissive",
        day_base_rgba=(0.95, 0.78, 0.28, 1.0),
        day_emissive_rgb=(0.95, 0.78, 0.28),
        night_emissive_rgb=(0.98, 0.80, 0.32),
        day_emissive_strength=0.12,
        night_emissive_strength=2.2,
        metallic=0.08,
        roughness=0.22,
        is_emissive_in_night=True,
    ),
    "led_strip": DayNightMaterialSpec(
        slot="led_strip",
        day_base_rgba=(0.80, 0.82, 0.86, 1.0),
        night_base_rgba=(0.25, 0.78, 1.0, 1.0),
        night_emissive_rgb=(0.25, 0.78, 1.0),
        day_emissive_strength=0.0,
        night_emissive_strength=2.6,
        metallic=0.15,
        roughness=0.20,
        is_emissive_in_night=True,
    ),
    "interior_lit_ceiling": DayNightMaterialSpec(
        slot="interior_lit_ceiling",
        day_base_rgba=(0.95, 0.95, 0.94, 1.0),
        night_base_rgba=(1.0, 0.94, 0.82, 1.0),
        night_emissive_rgb=(1.0, 0.92, 0.78),
        day_emissive_strength=0.05,
        night_emissive_strength=1.8,
        metallic=0.0,
        roughness=0.45,
        is_emissive_in_night=True,
    ),
    "interior_warm_glow": DayNightMaterialSpec(
        slot="interior_warm_glow",
        day_base_rgba=(0.92, 0.91, 0.88, 1.0),
        night_base_rgba=(0.98, 0.86, 0.65, 1.0),
        night_emissive_rgb=(0.98, 0.84, 0.60),
        day_emissive_strength=0.0,
        night_emissive_strength=1.4,
        metallic=0.0,
        roughness=0.85,
        is_emissive_in_night=True,
    ),
    "retail_wood": DayNightMaterialSpec(slot="retail_wood", day_base_rgba=(0.64, 0.45, 0.27, 1.0), metallic=0.0, roughness=0.64),
    "retail_tile": DayNightMaterialSpec(slot="retail_tile", day_base_rgba=(0.86, 0.85, 0.82, 1.0), metallic=0.05, roughness=0.28),
    "fabric": DayNightMaterialSpec(slot="fabric", day_base_rgba=(0.68, 0.72, 0.75, 1.0), metallic=0.0, roughness=0.92),
    "ceramic": DayNightMaterialSpec(slot="ceramic", day_base_rgba=(0.95, 0.96, 0.97, 1.0), metallic=0.05, roughness=0.18),
    "metal_brushed": DayNightMaterialSpec(slot="metal_brushed", day_base_rgba=(0.72, 0.74, 0.77, 1.0), metallic=0.78, roughness=0.28),
}


def compute_box_uv(mesh: trimesh.Trimesh, uv_scale: float = 2.0) -> np.ndarray:
    mesh.unmerge_vertices()
    verts, fn = mesh.vertices, mesh.face_normals
    uvs = np.zeros((len(verts), 2), dtype=np.float32)
    inv_s = 1.0 / max(float(uv_scale), 1e-4)
    for f_idx, face in enumerate(mesh.faces):
        n = np.abs(fn[f_idx])
        v = verts[face]
        if n[0] >= n[1] and n[0] >= n[2]:
            uvs[face, 0], uvs[face, 1] = v[:, 1] * inv_s, v[:, 2] * inv_s
        elif n[1] >= n[0] and n[1] >= n[2]:
            uvs[face, 0], uvs[face, 1] = v[:, 0] * inv_s, v[:, 2] * inv_s
        else:
            uvs[face, 0], uvs[face, 1] = v[:, 0] * inv_s, v[:, 1] * inv_s
    return uvs


class EnhancedModuleSDK:
    """Extended procedural 3D module builder supporting Day/Night PBR slots & custom materials."""

    VALID_TAGS = STANDARD_MATERIAL_SLOTS

    def __init__(self, lighting_mode: Literal["day", "night"] = "day") -> None:
        self.lighting_mode: Literal["day", "night"] = lighting_mode
        self.parts: Dict[str, trimesh.Trimesh] = {}
        self._counters: Dict[str, int] = {k: 0 for k in self.VALID_TAGS}
        self._custom_counter: int = 0

    def _register(
        self,
        part_type: str,
        mesh: trimesh.Trimesh,
        custom_material: Optional[trimesh.visual.material.Material] = None,
        uv_scale: float = 2.0,
        custom_uv: Optional[np.ndarray] = None,
    ) -> str:
        uvs = custom_uv if custom_uv is not None else compute_box_uv(mesh, uv_scale=uv_scale)
        if custom_material is not None:
            mat = custom_material
        else:
            spec = _DEFAULT_SLOT_SPECS.get(part_type, _DEFAULT_SLOT_SPECS["primary"])
            mat = build_pbr_from_spec(spec, mode=self.lighting_mode)
        mesh.visual = trimesh.visual.TextureVisuals(uv=uvs, material=mat)
        mat_extras = getattr(mat, "extras", None)
        if isinstance(mat_extras, dict) and "archpcg_lighting" in mat_extras:
            mesh.metadata["archpcg_lighting"] = mat_extras["archpcg_lighting"]
        if part_type in self._counters:
            self._counters[part_type] += 1
            c = self._counters[part_type]
            name = part_type if c == 1 else f"{part_type}_{c}"
        else:
            self._custom_counter += 1
            name = f"{part_type}_{self._custom_counter}"
        self.parts[name] = mesh
        return name

    @staticmethod
    def _apply_rot_trans(
        mesh: trimesh.Trimesh,
        center_xyz: Sequence[float],
        rot_deg_xyz: Sequence[float],
    ) -> None:
        rx, ry, rz = [math.radians(float(a)) for a in rot_deg_xyz]
        if abs(rx) > 1e-5:
            mesh.apply_transform(trimesh.transformations.rotation_matrix(rx, [1, 0, 0]))
        if abs(ry) > 1e-5:
            mesh.apply_transform(trimesh.transformations.rotation_matrix(ry, [0, 1, 0]))
        if abs(rz) > 1e-5:
            mesh.apply_transform(trimesh.transformations.rotation_matrix(rz, [0, 0, 1]))
        mesh.apply_translation([float(c) for c in center_xyz])

    def add_box(
        self,
        part_type: str,
        size_xyz: Sequence[float],
        center_xyz: Sequence[float],
        rot_deg_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        material: Optional[trimesh.visual.material.Material] = None,
        uv_scale: float = 2.0,
    ) -> str:
        m = trimesh.creation.box(extents=[float(v) for v in size_xyz])
        self._apply_rot_trans(m, center_xyz, rot_deg_xyz)
        return self._register(part_type, m, custom_material=material, uv_scale=uv_scale)

    def add_cylinder(
        self,
        part_type: str,
        radius: float,
        height: float,
        center_xyz: Sequence[float],
        rot_deg_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        sections: int = 16,
        material: Optional[trimesh.visual.material.Material] = None,
    ) -> str:
        m = trimesh.creation.cylinder(radius=float(radius), height=float(height), sections=int(sections))
        self._apply_rot_trans(m, center_xyz, rot_deg_xyz)
        return self._register(part_type, m, custom_material=material)

    def add_profile_yz(
        self,
        part_type: str,
        points_yz: Sequence[Tuple[float, float]],
        width_x: float,
        center_x: float = 0.0,
        material: Optional[trimesh.visual.material.Material] = None,
    ) -> str:
        poly = orient(Polygon([(float(p[0]), float(p[1])) for p in points_yz]), 1.0)
        m = trimesh.creation.extrude_polygon(poly, height=float(width_x))
        m.apply_translation([0.0, 0.0, -float(width_x) / 2.0])
        M = np.array(
            [[0, 0, 1, float(center_x)], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            dtype=float,
        )
        m.apply_transform(M)
        return self._register(part_type, m, custom_material=material)

    def add_planar_quad(
        self,
        part_type: str,
        width: float,
        height: float,
        center_xyz: Sequence[float],
        rot_deg_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        uv_rect: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        material: Optional[trimesh.visual.material.Material] = None,
    ) -> str:
        """Add an outward (-Y) facing quad with exact UV rectangle (ideal for Atlas signs/screens)."""
        hw, hh = float(width) * 0.5, float(height) * 0.5
        u0, v0, u1, v1 = [float(x) for x in uv_rect]
        verts = np.array(
            [
                [-hw, 0.0, -hh],
                [hw, 0.0, -hh],
                [hw, 0.0, hh],
                [-hw, 0.0, hh],
            ],
            dtype=np.float64,
        )
        # Winding facing -Y outward
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        uvs = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], dtype=np.float32)
        m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        self._apply_rot_trans(m, center_xyz, rot_deg_xyz)
        return self._register(part_type, m, custom_material=material, custom_uv=uvs)

    def append_to_scene(
        self,
        target_scene: trimesh.Scene,
        prefix: str,
        pos_xyz: Sequence[float] = (0.0, 0.0, 0.0),
        yaw_rad: float = 0.0,
    ) -> List[str]:
        M = trimesh.transformations.translation_matrix(pos_xyz) @ trimesh.transformations.rotation_matrix(
            float(yaw_rad), [0, 0, 1]
        )
        added: List[str] = []
        for pname, mesh in self.parts.items():
            gname = f"{prefix}_{pname}"
            m_copy = mesh.copy()
            # Preserve shared material object (including Day/Night extras & emissive texture refs)
            orig_mat = getattr(mesh.visual, "material", None)
            orig_uv = getattr(mesh.visual, "uv", None)
            if orig_mat is not None:
                m_copy.visual = trimesh.visual.TextureVisuals(uv=orig_uv, material=orig_mat)
            target_scene.geometry[gname] = m_copy
            target_scene.graph.update(frame_to=f"{gname}_n", matrix=M, geometry=gname)
            added.append(gname)
        return added

    def to_scene(self) -> trimesh.Scene:
        sc = trimesh.Scene()
        for k, g in self.parts.items():
            sc.add_geometry(g, geom_name=k, node_name=k)
        return sc
