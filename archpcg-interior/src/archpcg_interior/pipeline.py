from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import trimesh

from archpcg_contract import (
    BuildingContextIR,
    ExtensionAuditIR,
    ExtensionOutputBundle,
    LLMConfig,
    LightingMode,
    LightingZoneIR,
    SharedBlackboard,
    VerticalShaftPlanner,
    export_overlay_glb,
    save_blackboard,
    validate_vertical_shaft_alignment,
)
from archpcg_interior.geometry import FurnitureAssetRegistry, InteriorGeometryBuilder
from archpcg_interior.planner import InteriorLLMPlanner
from archpcg_interior.schemas import InteriorProgramPlan, InteriorTypology, SolvedFloorPlanIR
from archpcg_interior.solver import solve_building_interiors


class InteriorPipeline:
    """End-to-end procedural + LLM per-floor interior refinement pipeline built on ArchIR v1.0."""

    LIB_NAME = "archpcg-interior"

    def __init__(
        self,
        llm_config: Optional[LLMConfig] = None,
        asset_registry: Optional[FurnitureAssetRegistry] = None,
    ) -> None:
        self.planner = InteriorLLMPlanner(llm_config=llm_config)
        self.asset_registry = asset_registry or FurnitureAssetRegistry()

    def run(
        self,
        ctx: BuildingContextIR,
        blackboard: Optional[SharedBlackboard] = None,
        plan: Optional[InteriorProgramPlan] = None,
        typology: InteriorTypology = "auto",
        user_prompt: str = "",
        skip_podium_floors: bool = True,
        glass_alpha_override: Optional[float] = None,
        lighting_mode: LightingMode = "both",
        out_dir: Optional[Path | str] = None,
        save_updated_blackboard: Optional[Path | str] = None,
    ) -> Tuple[trimesh.Scene, ExtensionOutputBundle, SharedBlackboard, List[SolvedFloorPlanIR]]:
        bb = blackboard
        if bb is None:
            shafts = VerticalShaftPlanner.plan(ctx)
            bb = SharedBlackboard.from_context(ctx, shafts=shafts)

        prog_plan = plan or self.planner.plan(
            ctx=ctx,
            blackboard=bb,
            typology=typology,
            user_prompt=user_prompt,
        )

        # Optional transparent exterior glass override so interior floors are clearly visible from outside!
        if glass_alpha_override is not None:
            bb.shell_patch.glass_alpha_override = float(glass_alpha_override)

        # Solve per-floor layouts inheriting frozen VerticalShaftRegistry + writing WindowPriorityIR back
        floors, shaft_records_by_floor = solve_building_interiors(
            ctx=ctx,
            blackboard=bb,
            plan=prog_plan,
            skip_podium_floors=skip_podium_floors,
        )

        # Build 3D procedural geometry (continuous vertical cores + partitions + modern furniture + Day/Night glow)
        builder = InteriorGeometryBuilder(
            ctx=ctx,
            plan=prog_plan,
            lighting_mode="day",
            asset_registry=self.asset_registry,
        )
        scene_zup = builder.build_scene(floors, vertical_shafts=bb.vertical_shafts)

        # Hard architectural audit: 0.000m vertical shaft alignment across ALL stories!
        errors: List[str] = []
        warnings: List[str] = []
        max_drift_m = 0.0
        if bb.vertical_shafts is not None and shaft_records_by_floor:
            flat_instances = [
                {"shaft_id": rec["shaft_id"], "floor_idx": f_i, "center_xy": rec["center_xy"]}
                for f_i, recs in shaft_records_by_floor.items()
                for rec in recs
            ]
            vr = validate_vertical_shaft_alignment(ctx, bb.vertical_shafts, floor_instances=flat_instances)
            max_drift_m = float(vr.metrics.get("max_drift_m", 0.0))
            if not vr.ok:
                errors.extend(vr.errors)

        total_rooms = sum(len(f.rooms) for f in floors)
        total_snapped = sum(f.pier_snapped_partitions for f in floors)
        total_win_conflicts = sum(f.window_split_conflicts for f in floors)
        unique_buckets = len({f.bucket_key for f in floors})
        if total_win_conflicts > 0:
            warnings.append(f"{total_win_conflicts} partition(s) could not snap cleanly off a window bay.")

        # Register interior lighting zone
        bb.lighting_zones.append(
            LightingZoneIR(
                zone_id=f"lz_{ctx.building_id}_interior",
                owner_lib=self.LIB_NAME,
                kind="interior_window_glow",
                color_hex=prog_plan.warm_light_hex if prog_plan.typology in ("residential", "hotel") else prog_plan.office_light_hex,
                night_strength=1.85,
                day_strength=0.05,
            )
        )

        score = max(0.0, round(100.0 - len(errors) * 25.0, 1))
        audit = ExtensionAuditIR(
            lib_name=self.LIB_NAME,
            building_id=ctx.building_id,
            passed=(len(errors) == 0),
            score=score,
            errors=errors,
            warnings=warnings,
            metrics={
                "typology": prog_plan.typology,
                "floors_solved": len(floors),
                "unique_floor_buckets": unique_buckets,
                "total_rooms": total_rooms,
                "pier_snapped_partitions": total_snapped,
                "window_split_conflicts": total_win_conflicts,
                "max_shaft_drift_m": round(max_drift_m, 5),
                "window_priorities_published": len(bb.window_priorities),
                "scene_meshes": len(scene_zup.geometry),
            },
        )

        exported_paths: Dict[str, str] = {}
        if out_dir is not None:
            exported_paths = export_overlay_glb(
                scene_zup,
                out_dir=out_dir,
                stem=f"{ctx.building_id}_interior",
                lighting_mode=lighting_mode,
            )
            bb.overlay_files[self.LIB_NAME] = exported_paths

        bb.audits.append(audit)
        if self.LIB_NAME not in bb.completed_stages:
            bb.completed_stages.append(self.LIB_NAME)

        if save_updated_blackboard is not None:
            save_blackboard(bb, save_updated_blackboard)

        bundle = ExtensionOutputBundle(
            lib_name=self.LIB_NAME,
            building_id=ctx.building_id,
            lighting_mode=lighting_mode,
            overlay_day_glb=exported_paths.get("day"),
            overlay_night_glb=exported_paths.get("night"),
            audit=audit,
            meta={"typology": prog_plan.typology, "concept": prog_plan.concept},
        )
        return scene_zup, bundle, bb, floors
