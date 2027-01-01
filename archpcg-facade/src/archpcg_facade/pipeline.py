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
    validate_facade_anchor_and_overlap,
)
from archpcg_facade.geometry import FacadeGeometryBuilder
from archpcg_facade.planner import FacadeLLMPlanner
from archpcg_facade.schemas import DensityLevel, FacadeDecorPlan, FacadePreset
from archpcg_facade.solver import FacadeAnchorSolver, PlacedAttachment


class FacadePipeline:
    """End-to-end procedural + LLM facade addon pipeline compatible with ArchIR v1.0."""

    LIB_NAME = "archpcg-facade"

    def __init__(self, llm_config: Optional[LLMConfig] = None) -> None:
        self.planner = FacadeLLMPlanner(llm_config=llm_config)

    def run(
        self,
        ctx: BuildingContextIR,
        blackboard: Optional[SharedBlackboard] = None,
        plan: Optional[FacadeDecorPlan] = None,
        preset: FacadePreset = "auto",
        density: DensityLevel = "high",
        user_prompt: str = "",
        custom_sign_texts: Optional[Sequence[Union[str, Dict[str, Any]]]] = None,
        custom_screen_headlines: Optional[Sequence[str]] = None,
        custom_crown_text: Optional[str] = None,
        lighting_mode: LightingMode = "both",
        out_dir: Optional[Path | str] = None,
        save_updated_blackboard: Optional[Path | str] = None,
    ) -> Tuple[trimesh.Scene, ExtensionOutputBundle, SharedBlackboard, List[PlacedAttachment]]:
        bb = blackboard
        if bb is None:
            shafts = VerticalShaftPlanner.plan(ctx)
            bb = SharedBlackboard.from_context(ctx, shafts=shafts)

        decor_plan = plan or self.planner.plan(
            ctx=ctx,
            blackboard=bb,
            preset=preset,
            density=density,
            user_prompt=user_prompt,
            custom_sign_texts=custom_sign_texts,
            custom_screen_headlines=custom_screen_headlines,
            custom_crown_text=custom_crown_text,
        )

        solver = FacadeAnchorSolver(ctx, bb)
        attachments = solver.solve(decor_plan)

        # Build Z-up geometry scene in base "day" state (non-destructively switchable to "night")
        builder = FacadeGeometryBuilder(ctx, lighting_mode="day")
        scene_zup = builder.build_scene(attachments)

        # Hard post-validation of EVERY placed attachment
        errors: List[str] = []
        warnings: List[str] = []
        total_mounts = 0
        bad_mounts = 0
        rescue_hits = 0

        for att in attachments:
            anchors, openings = bb.effective_facade_zones(ctx, att.edge_id)
            vr = validate_facade_anchor_and_overlap(
                anchors,
                openings,
                mount_points=att.mount_points,
                body_rect_sz=att.body_rect_sz,
                window_overlap_policy=att.window_overlap_policy,
            )
            total_mounts += int(vr.metrics.get("mount_points_checked", 0))
            bad_mounts += int(vr.metrics.get("bad_mounts", 0))
            rescue_hits += int(vr.metrics.get("rescue_hits", 0))
            if not vr.ok:
                errors.extend([f"{att.att_id}: {e}" for e in vr.errors])

            if att.second_edge_id and att.second_mount_points:
                anc_b, op_b = bb.effective_facade_zones(ctx, att.second_edge_id)
                sb0 = float(att.meta.get("sb0", 0.0))
                sb1 = float(att.meta.get("sb1", att.width_m))
                vrb = validate_facade_anchor_and_overlap(
                    anc_b,
                    op_b,
                    mount_points=att.second_mount_points,
                    body_rect_sz=(sb0, sb1, att.z0, att.z1),
                    window_overlap_policy=att.window_overlap_policy,
                )
                total_mounts += int(vrb.metrics.get("mount_points_checked", 0))
                bad_mounts += int(vrb.metrics.get("bad_mounts", 0))
                rescue_hits += int(vrb.metrics.get("rescue_hits", 0))
                if not vrb.ok:
                    errors.extend([f"{att.att_id}[wingB]: {e}" for e in vrb.errors])

        # Register lighting zones & audit onto SharedBlackboard
        for att in attachments:
            if att.kind in ("cantilever_vertical_sign", "cantilever_horizontal_sign", "wall_horizontal_sign", "fascia_sign", "crown_logo", "corner_l_screen", "flat_media_screen"):
                bb.lighting_zones.append(
                    LightingZoneIR(
                        zone_id=f"lz_{att.att_id}",
                        owner_lib=self.LIB_NAME,
                        kind="sign_emissive",
                        color_hex=att.sign_copy.accent_hex if att.sign_copy else "#38BDF8",
                        night_strength=2.4,
                        day_strength=0.18,
                    )
                )
            elif att.kind.startswith("led_"):
                bb.lighting_zones.append(
                    LightingZoneIR(
                        zone_id=f"lz_{att.att_id}",
                        owner_lib=self.LIB_NAME,
                        kind="led_strip",
                        color_hex=att.color_hex,
                        night_strength=2.6,
                        day_strength=0.0,
                    )
                )

        by_kind: Dict[str, int] = {}
        for att in attachments:
            by_kind[att.kind] = by_kind.get(att.kind, 0) + 1

        score = 100.0 - len(errors) * 15.0
        if not attachments:
            warnings.append("No facade attachments could be placed within spatial/anchor constraints.")
            score -= 10.0

        audit = ExtensionAuditIR(
            lib_name=self.LIB_NAME,
            building_id=ctx.building_id,
            passed=(len(errors) == 0),
            score=max(0.0, round(score, 1)),
            errors=errors,
            warnings=warnings,
            metrics={
                "preset": decor_plan.preset,
                "density": decor_plan.density,
                "attachments_placed": len(attachments),
                "attachments_rejected": solver.rejected_count,
                "by_kind": by_kind,
                "total_mount_points_checked": total_mounts,
                "bad_mount_points": bad_mounts,
                "fire_rescue_overlaps": rescue_hits,
                "atlas_tiles_packed": len(builder.atlas.uv_rects),
                "scene_meshes": len(scene_zup.geometry),
            },
        )

        exported_paths: Dict[str, str] = {}
        if out_dir is not None:
            exported_paths = export_overlay_glb(
                scene_zup,
                out_dir=out_dir,
                stem=f"{ctx.building_id}_facade",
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
            meta={"preset": decor_plan.preset, "concept": decor_plan.concept},
        )
        return scene_zup, bundle, bb, attachments
