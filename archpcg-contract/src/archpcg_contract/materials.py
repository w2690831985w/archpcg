from __future__ import annotations

import copy
from typing import Any, Dict, Literal, Optional, Sequence, Tuple

import numpy as np
import trimesh
from PIL import Image
from pydantic import BaseModel, Field


LightingMode = Literal["day", "night", "both"]


STANDARD_MATERIAL_SLOTS: Tuple[str, ...] = (
    # Core ArchProto slots
    "primary",
    "accent",
    "glass",
    "door",
    "metal_dark",
    # Extension Day/Night & Procedural Fit-out slots
    "sign_emissive",
    "led_strip",
    "interior_lit_ceiling",
    "interior_warm_glow",
    "retail_wood",
    "retail_tile",
    "fabric",
    "ceramic",
    "metal_brushed",
)


class DayNightMaterialSpec(BaseModel):
    """Unified Day/Night PBR + Emissive specification stored in material.extras."""

    slot: str = "primary"
    day_base_rgba: Tuple[float, float, float, float] = (0.80, 0.78, 0.74, 1.0)
    night_base_rgba: Optional[Tuple[float, float, float, float]] = None
    day_emissive_rgb: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    night_emissive_rgb: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    day_emissive_strength: float = 0.0
    night_emissive_strength: float = 0.0
    metallic: float = 0.0
    roughness: float = 0.75
    alpha_mode: Literal["OPAQUE", "BLEND", "MASK"] = "OPAQUE"
    double_sided: bool = False
    is_emissive_in_night: bool = False


def hex_to_rgb01(hex_str: str) -> Tuple[float, float, float]:
    s = str(hex_str or "#888888").strip().lstrip("#")
    if len(s) != 6:
        return (0.53, 0.53, 0.53)
    return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)


def build_pbr_from_spec(
    spec: DayNightMaterialSpec,
    mode: Literal["day", "night"] = "day",
    base_texture: Optional[Image.Image] = None,
    emissive_texture: Optional[Image.Image] = None,
) -> trimesh.visual.material.PBRMaterial:
    """Create a glTF-ready PBRMaterial with Day/Night extras attached for non-destructive switching."""
    is_night = mode == "night"
    rgba = list(spec.night_base_rgba if (is_night and spec.night_base_rgba is not None) else spec.day_base_rgba)
    em_rgb = list(spec.night_emissive_rgb if is_night else spec.day_emissive_rgb)
    em_str = float(spec.night_emissive_strength if is_night else spec.day_emissive_strength)

    # Scale emissiveFactor cleanly into [0, 1] for glTF 2.0 compatibility; record HDR strength in extras
    eff_em = [min(1.0, max(0.0, c * min(1.0, em_str))) for c in em_rgb] if em_str > 1e-4 else [0.0, 0.0, 0.0]

    kwargs: Dict[str, Any] = {
        "baseColorFactor": [1.0, 1.0, 1.0, rgba[3]] if base_texture is not None else rgba,
        "metallicFactor": float(spec.metallic),
        "roughnessFactor": float(spec.roughness),
        "alphaMode": spec.alpha_mode,
        "doubleSided": bool(spec.double_sided),
    }
    if base_texture is not None:
        kwargs["baseColorTexture"] = base_texture
    if any(v > 1e-4 for v in eff_em):
        kwargs["emissiveFactor"] = eff_em
        if emissive_texture is not None:
            kwargs["emissiveTexture"] = emissive_texture

    mat = trimesh.visual.material.PBRMaterial(**kwargs)
    mat.extras = {
        "archpcg_lighting": spec.model_dump(),
        "archpcg_active_mode": mode,
        "archpcg_emissive_strength": round(em_str, 3),
        "archpcg_has_emissive_tex": emissive_texture is not None,
    }
    # Stash optional emissive texture reference so day->night switching preserves it
    if emissive_texture is not None:
        setattr(mat, "_archpcg_emissive_tex", emissive_texture)
    if base_texture is not None:
        setattr(mat, "_archpcg_base_tex", base_texture)
    return mat


def make_emissive_sign_material(
    base_texture: Optional[Image.Image] = None,
    emissive_texture: Optional[Image.Image] = None,
    tint_hex: str = "#FFE082",
    day_emissive: float = 0.12,
    night_emissive: float = 2.2,
    mode: Literal["day", "night"] = "day",
) -> trimesh.visual.material.PBRMaterial:
    r, g, b = hex_to_rgb01(tint_hex)
    em_rgb = (1.0, 1.0, 1.0) if emissive_texture is not None else (r, g, b)
    spec = DayNightMaterialSpec(
        slot="sign_emissive",
        day_base_rgba=(r, g, b, 1.0),
        night_base_rgba=(r * 0.9, g * 0.9, b * 0.9, 1.0),
        day_emissive_rgb=em_rgb,
        night_emissive_rgb=em_rgb,
        day_emissive_strength=day_emissive,
        night_emissive_strength=night_emissive,
        metallic=0.08,
        roughness=0.22,
        is_emissive_in_night=True,
    )
    return build_pbr_from_spec(spec, mode=mode, base_texture=base_texture, emissive_texture=emissive_texture)


def make_led_strip_material(
    color_hex: str = "#38BDF8",
    night_strength: float = 2.6,
    mode: Literal["day", "night"] = "day",
) -> trimesh.visual.material.PBRMaterial:
    r, g, b = hex_to_rgb01(color_hex)
    spec = DayNightMaterialSpec(
        slot="led_strip",
        day_base_rgba=(0.76, 0.78, 0.82, 1.0),
        night_base_rgba=(r, g, b, 1.0),
        day_emissive_rgb=(0.0, 0.0, 0.0),
        night_emissive_rgb=(r, g, b),
        day_emissive_strength=0.0,
        night_emissive_strength=night_strength,
        metallic=0.15,
        roughness=0.20,
        is_emissive_in_night=True,
    )
    return build_pbr_from_spec(spec, mode=mode)


def make_interior_glow_material(
    color_hex: str = "#FFE4B5",
    lit: bool = True,
    night_strength: float = 1.6,
    mode: Literal["day", "night"] = "day",
) -> trimesh.visual.material.PBRMaterial:
    r, g, b = hex_to_rgb01(color_hex)
    spec = DayNightMaterialSpec(
        slot="interior_warm_glow",
        day_base_rgba=(0.94, 0.94, 0.92, 1.0),
        night_base_rgba=(r, g, b, 1.0) if lit else (0.28, 0.30, 0.34, 1.0),
        day_emissive_rgb=(0.0, 0.0, 0.0),
        night_emissive_rgb=(r, g, b) if lit else (0.0, 0.0, 0.0),
        day_emissive_strength=0.0,
        night_emissive_strength=night_strength if lit else 0.0,
        metallic=0.0,
        roughness=0.85,
        is_emissive_in_night=lit,
    )
    return build_pbr_from_spec(spec, mode=mode)


def apply_lighting_mode_to_scene(
    scene: trimesh.Scene,
    mode: Literal["day", "night"],
    darken_non_emissive_at_night: float = 0.78,
) -> trimesh.Scene:
    """Return a shallow-geometry copy of `scene` with materials switched to Day or Night mode."""
    out = trimesh.Scene()
    mat_map: Dict[int, Any] = {}

    for gname, geom in scene.geometry.items():
        orig_mat = getattr(geom.visual, "material", None)
        g_copy = geom.copy()
        if orig_mat is not None:
            mid = id(orig_mat)
            if mid not in mat_map:
                extras = getattr(orig_mat, "extras", None) or {}
                meta_spec = (geom.metadata or {}).get("archpcg_lighting")
                spec_dict = extras.get("archpcg_lighting") if isinstance(extras, dict) else None
                if spec_dict is None and isinstance(meta_spec, dict):
                    spec_dict = meta_spec
                if spec_dict is not None:
                    spec = DayNightMaterialSpec.model_validate(spec_dict)
                    btex = getattr(orig_mat, "_archpcg_base_tex", getattr(orig_mat, "baseColorTexture", None))
                    etex = getattr(orig_mat, "_archpcg_emissive_tex", getattr(orig_mat, "emissiveTexture", None))
                    mat_map[mid] = build_pbr_from_spec(spec, mode=mode, base_texture=btex, emissive_texture=etex)
                else:
                    # Non-annotated base building material: gently tone down baseColor at night
                    m_new = copy.copy(orig_mat)
                    if mode == "night" and getattr(m_new, "emissiveFactor", None) is None:
                        bcf = getattr(m_new, "baseColorFactor", None)
                        if bcf is not None and len(bcf) >= 3:
                            arr = np.asarray(bcf, dtype=float).copy()
                            arr[:3] = np.clip(arr[:3] * darken_non_emissive_at_night, 0.05, 1.0)
                            m_new.baseColorFactor = arr.tolist()
                    mat_map[mid] = m_new
            new_mat = mat_map[mid]
            new_extras = getattr(new_mat, "extras", None)
            if isinstance(new_extras, dict) and "archpcg_lighting" in new_extras:
                g_copy.metadata["archpcg_lighting"] = new_extras["archpcg_lighting"]
            uv = getattr(g_copy.visual, "uv", None)
            if uv is not None:
                g_copy.visual = trimesh.visual.TextureVisuals(uv=uv, material=new_mat)
            else:
                g_copy.visual = trimesh.visual.TextureVisuals(
                    uv=np.zeros((len(g_copy.vertices), 2), dtype=np.float32), material=new_mat
                )
        out.geometry[gname] = g_copy

    for node_name in scene.graph.nodes_geometry:
        M, geom_name = scene.graph[node_name]
        out.graph.update(frame_to=node_name, matrix=M, geometry=geom_name)
    return out
