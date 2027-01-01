from __future__ import annotations

from typing import Optional

from archpcg_contract import (
    BuildingContextIR,
    CallableHeuristicBackend,
    LLMConfig,
    SharedBlackboard,
    create_extension_llm_backend,
)
from archpcg_interior.schemas import InteriorProgramPlan, InteriorTypology

STATIC_INTERIOR_SYSTEM_PROMPT = (
    "You are a senior architectural interior space planner. Output STRICT JSON matching InteriorProgramPlan. "
    "Keep corridor_width_m between 1.6 and 2.8, target_unit_width_m realistic, and respect the building typology."
)


class InteriorLLMPlanner:
    """Plans per-building interior typology & fit-out palette via unified archpcg-contract LLM backend."""

    def __init__(self, llm_config: Optional[LLMConfig] = None) -> None:
        self.llm_config = llm_config or LLMConfig(mode="cpu_only")

    def plan(
        self,
        ctx: BuildingContextIR,
        blackboard: Optional[SharedBlackboard] = None,
        typology: InteriorTypology = "auto",
        user_prompt: str = "",
    ) -> InteriorProgramPlan:
        resolved = self._resolve_typology(ctx, typology, user_prompt)
        fallback = self._heuristic_plan(ctx, resolved)
        backend = create_extension_llm_backend(
            self.llm_config,
            heuristic_fallback=CallableHeuristicBackend(lambda *_a, **_kw: fallback, name="interior_heuristic"),
        )
        payload = {
            "building_id": ctx.building_id,
            "building_type": ctx.profile.building_type,
            "style_preset": ctx.profile.style_preset,
            "height_m": ctx.profile.total_height_m,
            "typology": resolved,
            "user_prompt": user_prompt or "modern interior",
        }
        out = backend.generate_structured(
            system_prompt=STATIC_INTERIOR_SYSTEM_PROMPT,
            user_payload=payload,
            schema_cls=InteriorProgramPlan,
            temperature=0.25,
            max_tokens=1600,
        )
        out.typology = resolved
        return out

    @staticmethod
    def _resolve_typology(ctx: BuildingContextIR, typology: InteriorTypology, user_prompt: str) -> str:
        if typology != "auto":
            return typology
        p = (user_prompt or "").lower()
        if any(k in p for k in ("hotel", "酒店", "宾馆", "客房")):
            return "hotel"
        if any(k in p for k in ("residential", "apartment", "住宅", "公寓", "居家")):
            return "residential"
        if any(k in p for k in ("lab", "研发", "科研", "医院", "学校")):
            return "rd_public"
        if any(k in p for k in ("office", "办公", "写字楼", "工位")):
            return "office"
        bt = (ctx.profile.building_type or "").lower()
        if "residential" in bt or "villa" in bt or "apartment" in bt:
            return "residential"
        if "hotel" in bt:
            return "hotel"
        if "rd" in bt or "lab" in bt:
            return "rd_public"
        return "office"

    @staticmethod
    def _heuristic_plan(ctx: BuildingContextIR, typology: str) -> InteriorProgramPlan:
        if typology == "residential":
            return InteriorProgramPlan(
                typology="residential",
                concept="Warm contemporary urban apartments with sunlit living rooms & aligned wet stacks",
                corridor_width_m=1.8,
                target_unit_width_m=7.4,
                furniture_density="standard",
                night_lit_ratio=0.62,
                wall_hex="#F5F2EB",
                floor_wood_hex="#C19263",
                floor_tile_hex="#E4E0D8",
                accent_hex="#D97706",
                warm_light_hex="#FFE2A8",
            )
        if typology == "hotel":
            return InteriorProgramPlan(
                typology="hotel",
                concept="Boutique modern business hotel with double-loaded corridor & back-to-back en-suite baths",
                corridor_width_m=2.0,
                target_unit_width_m=4.2,
                furniture_density="standard",
                night_lit_ratio=0.52,
                wall_hex="#F3EFE8",
                floor_wood_hex="#9E734E",
                floor_tile_hex="#DDD8CF",
                accent_hex="#C8A97E",
                warm_light_hex="#FFE0A6",
            )
        if typology == "rd_public":
            return InteriorProgramPlan(
                typology="rd_public",
                concept="Modern R&D studio & collaborative lab bays with glass meeting suites",
                corridor_width_m=2.2,
                target_unit_width_m=7.8,
                open_office_ratio=0.62,
                furniture_density="standard",
                night_lit_ratio=0.48,
                wall_hex="#F2F4F7",
                floor_wood_hex="#B5906A",
                floor_tile_hex="#DCE1E8",
                accent_hex="#0EA5E9",
                office_light_hex="#E8F4FF",
            )
        return InteriorProgramPlan(
            typology="office",
            concept="Grade-A modern open-plan office with glass conference rooms, executive suites & pantry",
            corridor_width_m=2.2,
            target_unit_width_m=6.8,
            open_office_ratio=0.58,
            furniture_density="standard",
            night_lit_ratio=0.58,
            wall_hex="#F3F5F8",
            floor_wood_hex="#BA9167",
            floor_tile_hex="#DFE3E8",
            accent_hex="#2563EB",
            office_light_hex="#EBF4FF",
        )
