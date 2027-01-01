from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

import numpy as np
import trimesh

from archpcg_contract.blackboard import SharedBlackboard
from archpcg_contract.ir import BuildingContextIR
from archpcg_contract.materials import LightingMode, apply_lighting_mode_to_scene


def zup_to_gltf_yup_matrix() -> np.ndarray:
    """Exact rotation matrix matching ArchProto's glTF Y-up convention (-90 deg around X)."""
    return trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1, 0, 0])


def gltf_yup_to_zup_matrix() -> np.ndarray:
    """Inverse rotation matrix (+90 deg around X) to bring a glTF Y-up scene back to local Z-up."""
    return trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0])


def save_building_context(ctx: BuildingContextIR, path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(ctx.model_dump_json(indent=2), encoding="utf-8")
    return p


def load_building_context(path: Path | str) -> BuildingContextIR:
    return BuildingContextIR.model_validate_json(Path(path).read_text(encoding="utf-8"))


def save_blackboard(bb: SharedBlackboard, path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(bb.model_dump_json(indent=2), encoding="utf-8")
    return p


def load_blackboard(path: Path | str) -> SharedBlackboard:
    return SharedBlackboard.model_validate_json(Path(path).read_text(encoding="utf-8"))


def export_overlay_glb(
    scene_zup: trimesh.Scene,
    out_dir: Path | str,
    stem: str,
    lighting_mode: LightingMode = "both",
    also_save_zup: bool = False,
) -> Dict[str, str]:
    """Export an extension overlay scene (in local Z-up) to glTF Y-up GLB(s) sharing ArchProto's exact origin.

    Returns dict mapping mode ("day", "night", optional "zup") -> file path string.
    """
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    exported: Dict[str, str] = {}

    if also_save_zup:
        zp = out_p / f"{stem}_zup.glb"
        scene_zup.export(zp)
        exported["zup"] = str(zp)

    modes: Tuple[Literal["day", "night"], ...] = ("day", "night") if lighting_mode == "both" else (lighting_mode,)
    rot = zup_to_gltf_yup_matrix()

    for m in modes:
        sc_m = apply_lighting_mode_to_scene(scene_zup, mode=m)
        if sc_m.geometry:
            sc_m.apply_transform(rot)
        suffix = f"_{m}.glb" if lighting_mode == "both" else ".glb"
        fp = out_p / f"{stem}{suffix}"
        if sc_m.geometry:
            sc_m.export(fp)
            exported[m] = str(fp)

    return exported


def load_overlay_glb_as_zup(glb_path: Path | str) -> trimesh.Scene:
    """Load an exported Y-up overlay GLB back into local Z-up coordinates for merging with ArchProto scenes."""
    loaded = trimesh.load(str(glb_path), force="scene")
    if isinstance(loaded, trimesh.Trimesh):
        sc = trimesh.Scene()
        sc.add_geometry(loaded, geom_name="mesh_0", node_name="mesh_0")
    else:
        sc = loaded
    if sc.geometry:
        sc.apply_transform(gltf_yup_to_zup_matrix())
    return sc
