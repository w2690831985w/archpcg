from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import trimesh

from archpcg_contract import LLMConfig, save_blackboard, save_building_context
from archpcg_facade import FacadePipeline
from archpcg_interior import InteriorPipeline
from archpcg_orchestrator.config import (
    BuildingRunReport,
    BuildingTaskSpec,
    DistrictOrchestratorConfig,
    DistrictRunReport,
)
from archpcg_podium import PodiumPipeline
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


class ArchPCGOrchestrator:
    """Unified 6-stage DAG runner uniting archproto + podium + interior + facade."""

    def __init__(
        self,
        work_dir: Path | str,
        llm_config: Optional[LLMConfig] = None,
    ) -> None:
        self.cfg = ArchProtoConfig(work_dir=Path(work_dir))
        self.cfg.ensure_dirs()
        self.al = AssetLibrary(self.cfg.assets_dir, self.cfg.staging_dir)
        self.al.init_or_sync(force_rebuild=False)
        self.ml = MaterialLibrary(self.cfg.materials_dir, dedup_textures=True)
        self.ml.init_library()
        self.base_backend = HeuristicBackend()

        self.llm_config = llm_config or LLMConfig(mode="cpu_only")
        self.podium_pipe = PodiumPipeline(llm_config=self.llm_config)
        self.interior_pipe = InteriorPipeline(llm_config=self.llm_config)
        self.facade_pipe = FacadePipeline(llm_config=self.llm_config)

    def _run_one_building(
        self,
        spec: BuildingTaskSpec,
        base_scene: trimesh.Scene,
        out_dir: Path,
        lighting_mode: str,
    ) -> Tuple[List[trimesh.Scene], BuildingRunReport]:
        delegated: Dict[str, str] = {}
        if spec.enable_podium:
            delegated["podium_facade"] = "archpcg-podium"
            delegated["podium_interior"] = "archpcg-podium"
        if spec.enable_interior:
            delegated["upper_interior"] = "archpcg-interior"
        if spec.enable_facade:
            delegated["facade_decor"] = "archpcg-facade"

        case = {
            "id": spec.id,
            "footprint": spec.footprint,
            "height": spec.height,
            "building_type": spec.building_type,
            "climate_zone": spec.climate_zone,
            "style_preset": spec.style_preset,
        }
        g_raw, l_raw, _ = plan_building_bundle(
            case, self.base_backend, self.al, self.ml, fixed_attrs={"podium_floors": spec.podium_floors}
        )
        g_fin, l_fin, cctx, pctx = run_dual_review_pipeline_v6(
            g_raw, l_raw, spec.footprint, spec.height,
            building_type=spec.building_type,
            climate_zone=spec.climate_zone,
            fixed_attrs={"podium_floors": spec.podium_floors},
            mat_catalog_map=self.ml.catalog_map,
        )
        # Apply optional porch / corridor / veranda / arcade parameters to base tier
        if spec.corridor_depth_m > 0.0 and getattr(g_fin, "tiers", None):
            t0 = g_fin.tiers[0]
            t0.corridor_depth_m = float(spec.corridor_depth_m)
            t0.corridor_sides = list(spec.corridor_sides or ["main"])
            t0.corridor_column_spacing_m = float(spec.corridor_column_spacing_m)
            t0.corridor_railing = bool(spec.corridor_railing)
            t0.corridor_open_ends = bool(spec.corridor_open_ends)

        # Stage 1: Pass-1 base shell assembly to extract BuildingContextIR & freeze VerticalShaftRegistry
        tmp_sc = trimesh.Scene()
        meta_pre = assemble_building_shell(
            tmp_sc, spec.id, spec.footprint, spec.height, g_fin, self.al, self.ml,
            seed=spec.seed, layout=l_fin, compliance_ctx=cctx,
            preferred_entrance_side=spec.preferred_entrance_side,
            height_zones=spec.height_zones,
            delegated_slots=delegated,
        )
        ctx = export_building_context(meta_pre, spec.id, spec.footprint, g_fin, l_fin, style_preset=spec.style_preset, seed=spec.seed)
        _, bb = init_building_blackboard(ctx)
        save_building_context(ctx, out_dir / "context" / f"{spec.id}.json")

        overlays: List[trimesh.Scene] = []
        metrics_by_stage: Dict[str, Dict[str, object]] = {}
        all_errors: List[str] = []

        # Stage 2: archpcg-podium (emits StorefrontSlotIR + ShellPatchIR.slab_voids)
        if spec.enable_podium:
            sc_pod, pod_b, bb, _, _ = self.podium_pipe.run(
                ctx=ctx,
                blackboard=bb,
                mode=spec.podium_mode,
                custom_shops=spec.custom_shops,
                user_prompt=spec.podium_prompt,
                lighting_mode=lighting_mode,  # type: ignore[arg-type]
                out_dir=out_dir / "overlays",
            )
            overlays.append(sc_pod)
            metrics_by_stage["archpcg-podium"] = dict(pod_b.audit.metrics)
            all_errors.extend(pod_b.audit.errors)

        # Stage 3: archpcg-interior (inherits frozen VerticalShaftRegistry 0.000m drift + emits WindowPriorityIR)
        if spec.enable_interior:
            sc_int, int_b, bb, _ = self.interior_pipe.run(
                ctx=ctx,
                blackboard=bb,
                typology=spec.interior_typology,
                user_prompt=spec.interior_prompt,
                skip_podium_floors=spec.enable_podium,
                glass_alpha_override=spec.glass_alpha_override,
                lighting_mode=lighting_mode,  # type: ignore[arg-type]
                out_dir=out_dir / "overlays",
            )
            overlays.append(sc_int)
            metrics_by_stage["archpcg-interior"] = dict(int_b.audit.metrics)
            all_errors.extend(int_b.audit.errors)

        # Stage 4: Pass-2 base shell assembly WITH bb.shell_patch (slab_voids + glass_alpha_override + penthouse_anchor)
        meta_final = assemble_building_shell(
            base_scene, spec.id, spec.footprint, spec.height, g_fin, self.al, self.ml,
            seed=spec.seed, layout=l_fin, compliance_ctx=cctx,
            preferred_entrance_side=spec.preferred_entrance_side,
            height_zones=spec.height_zones,
            delegated_slots=delegated,
            shell_patch=bb.shell_patch,
        )
        apply_functional_layout(
            base_scene, spec.id, spec.footprint, spec.height, g_fin, l_fin, self.ml,
            shell_meta=meta_final, plausibility_ctx=pctx,
        )

        # Stage 5: archpcg-facade (consumes podium's StorefrontSlotIR + interior's WindowPriorityIR + Occupancy3D!)
        if spec.enable_facade:
            sc_fac, fac_b, bb, _ = self.facade_pipe.run(
                ctx=ctx,
                blackboard=bb,
                preset=spec.facade_preset,  # type: ignore[arg-type]
                density=spec.facade_density,
                custom_sign_texts=spec.custom_sign_texts,
                custom_crown_text=spec.custom_crown_text,
                user_prompt=spec.facade_prompt,
                lighting_mode=lighting_mode,  # type: ignore[arg-type]
                out_dir=out_dir / "overlays",
            )
            overlays.append(sc_fac)
            metrics_by_stage["archpcg-facade"] = dict(fac_b.audit.metrics)
            all_errors.extend(fac_b.audit.errors)

        save_blackboard(bb, out_dir / "blackboard" / f"{spec.id}.json")
        rep = BuildingRunReport(
            building_id=spec.id,
            passed=(len(all_errors) == 0),
            stages_completed=list(bb.completed_stages),
            metrics_by_stage=metrics_by_stage,
            errors=all_errors,
        )
        return overlays, rep

    def run_district(
        self,
        config: DistrictOrchestratorConfig,
        out_dir: Path | str,
    ) -> DistrictRunReport:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        base_scene = trimesh.Scene()
        all_overlays: List[trimesh.Scene] = []
        reports: List[BuildingRunReport] = []

        xs: List[float] = []
        ys: List[float] = []
        for bspec in config.buildings:
            for pt in bspec.footprint:
                xs.append(float(pt[0]))
                ys.append(float(pt[1]))
            b_ovs, b_rep = self._run_one_building(bspec, base_scene, out_p, config.lighting_mode)
            all_overlays.extend(b_ovs)
            reports.append(b_rep)

        bounds = [min(xs), min(ys), max(xs), max(ys)] if xs else [0.0, 0.0, 40.0, 40.0]

        # Stage 6: Unified Dual-LOD Day & Night GLB Merge & Export
        merged = merge_overlays_and_export_dual_lod(
            base_scene,
            all_overlays,
            out_dir=out_p,
            tile_id=config.tile_id,
            local_bounds_xy=bounds,
            mat_lib=self.ml,
            lighting_mode=config.lighting_mode,
            add_ground=config.add_ground,
            use_gltfpack=config.use_gltfpack,
        )
        d_rep = DistrictRunReport(
            tile_id=config.tile_id,
            passed=all(r.passed for r in reports),
            buildings=reports,
            merged_outputs=merged,
        )
        (out_p / "orchestrator_report.json").write_text(
            json.dumps(d_rep.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return d_rep

    def run_building(
        self,
        spec: BuildingTaskSpec,
        out_dir: Path | str,
        lighting_mode: str = "both",
    ) -> DistrictRunReport:
        cfg = DistrictOrchestratorConfig(
            tile_id=spec.id,
            lighting_mode=lighting_mode,  # type: ignore[arg-type]
            buildings=[spec],
        )
        return self.run_district(cfg, out_dir)
