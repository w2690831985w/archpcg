from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
    validate_podium_seam_closure,
)
from archpcg_podium.geometry import PodiumGeometryBuilder
from archpcg_podium.mall_solver import SolvedMallPlan, solve_integrated_mall
from archpcg_podium.planner import PodiumLLMPlanner
from archpcg_podium.retail_solver import SolvedShopSegment, solve_retail_strip
from archpcg_podium.schemas import PodiumMode, PodiumProgramPlan, ShopUnitSpec


class PodiumPipeline:
    """End-to-end procedural + LLM lower podium & commercial pipeline built on ArchIR v1.0."""

    LIB_NAME = "archpcg-podium"

    def __init__(self, llm_config: Optional[LLMConfig] = None) -> None:
        self.planner = PodiumLLMPlanner(llm_config=llm_config)

    def run(
        self,
        ctx: BuildingContextIR,
        blackboard: Optional[SharedBlackboard] = None,
        plan: Optional[PodiumProgramPlan] = None,
        mode: PodiumMode = "auto",
        shop_count: Optional[int] = None,
        custom_shops: Optional[Sequence[Union[str, Dict[str, Any], ShopUnitSpec]]] = None,
        user_prompt: str = "",
        lighting_mode: LightingMode = "both",
        out_dir: Optional[Path | str] = None,
        save_updated_blackboard: Optional[Path | str] = None,
    ) -> Tuple[trimesh.Scene, ExtensionOutputBundle, SharedBlackboard, List[SolvedShopSegment], Optional[SolvedMallPlan]]:
        bb = blackboard
        if bb is None:
            shafts = VerticalShaftPlanner.plan(ctx)
            bb = SharedBlackboard.from_context(ctx, shafts=shafts)

        prog_plan = plan or self.planner.plan(
            ctx=ctx,
            blackboard=bb,
            mode=mode,
            shop_count=shop_count,
            custom_shops=custom_shops,
            user_prompt=user_prompt,
        )

        # Solve perimeter storefronts (in integrated_mall mode, exterior uses sleek mall curtain glazing)
        exterior_only_glazing = (prog_plan.mode == "integrated_mall")
        shop_segments, segs_by_edge, lobbies = solve_retail_strip(
            ctx, bb, prog_plan, exterior_only_glazing=exterior_only_glazing
        )

        # Solve multi-floor integrated mall atrium + escalators + inline shops aligned 1-to-1 with exterior bays!
        mall_plan: Optional[SolvedMallPlan] = None
        if prog_plan.mode in ("integrated_mall", "hybrid_podium"):
            mall_plan = solve_integrated_mall(ctx, bb, prog_plan, exterior_segments=shop_segments)
            # If an irregular/narrow footprint cannot fit a mall atrium, fall back cleanly to full retail_strip (NEVER empty!)
            if mall_plan is None and exterior_only_glazing:
                bb.storefront_slots.clear()
                shop_segments, segs_by_edge, lobbies = solve_retail_strip(
                    ctx, bb, prog_plan, exterior_only_glazing=False
                )

        # Build 3D procedural geometry (including open main-entrance lobbies & enclosed vertical shaft cores!)
        builder = PodiumGeometryBuilder(ctx, lighting_mode="day")
        scene_zup = builder.build_scene(
            shop_segments,
            mall_plan=mall_plan,
            lobbies=lobbies,
            vertical_shafts=bb.vertical_shafts,
        )

        # Hard seam-closure validation on EVERY podium edge slot (100.0% 1D coverage & <1-2mm Z lock!)
        errors: List[str] = []
        warnings: List[str] = []
        min_cov_pct = 100.0
        max_z_err_mm = 0.0
        ap = ctx.podium_aperture
        if ap is not None:
            for slot in ap.edge_slots:
                vr = validate_podium_seam_closure(slot, segs_by_edge.get(slot.edge_id, []))
                min_cov_pct = min(min_cov_pct, float(vr.metrics.get("coverage_pct", 0.0)))
                max_z_err_mm = max(max_z_err_mm, float(vr.metrics.get("max_z_err_mm", 0.0)))
                if not vr.ok:
                    errors.extend(vr.errors)

        # Register warm commercial lighting zone
        bb.lighting_zones.append(
            LightingZoneIR(
                zone_id=f"lz_{ctx.building_id}_podium",
                owner_lib=self.LIB_NAME,
                kind="mall_atrium" if mall_plan is not None else "storefront_glow",
                color_hex=prog_plan.interior_warm_hex,
                night_strength=1.8,
                day_strength=0.05,
            )
        )

        score = max(0.0, round(100.0 - len(errors) * 20.0, 1))
        audit = ExtensionAuditIR(
            lib_name=self.LIB_NAME,
            building_id=ctx.building_id,
            passed=(len(errors) == 0),
            score=score,
            errors=errors,
            warnings=warnings,
            metrics={
                "mode": prog_plan.mode,
                "shop_segments_placed": len(shop_segments),
                "storefront_slots_published": len(bb.storefront_slots),
                "min_edge_coverage_pct": round(min_cov_pct, 3),
                "max_z_err_mm": round(max_z_err_mm, 3),
                "has_mall_atrium": mall_plan is not None,
                "escalators_placed": len(mall_plan.escalators) if mall_plan else 0,
                "mall_inline_shops": len(mall_plan.inline_shops) if mall_plan else 0,
                "mall_island_shops_360": len(mall_plan.island_shops) if mall_plan else 0,
                "open_360_shops": (
                    sum(1 for s in shop_segments if s.openness == "open_360")
                    + (sum(1 for s in mall_plan.inline_shops if s.openness == "open_360") if mall_plan else 0)
                    + (len(mall_plan.island_shops) if mall_plan else 0)
                ),
                "corner_two_side_shops": (
                    sum(1 for s in shop_segments if s.openness == "corner_two_sides")
                    + (sum(1 for s in mall_plan.inline_shops if s.openness == "corner_two_sides") if mall_plan else 0)
                ),
                "slab_voids_emitted": len(bb.shell_patch.slab_voids),
                "scene_meshes": len(scene_zup.geometry),
            },
        )

        exported_paths: Dict[str, str] = {}
        if out_dir is not None:
            exported_paths = export_overlay_glb(
                scene_zup,
                out_dir=out_dir,
                stem=f"{ctx.building_id}_podium",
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
            meta={"mode": prog_plan.mode, "concept": prog_plan.concept},
        )
        return scene_zup, bundle, bb, shop_segments, mall_plan
