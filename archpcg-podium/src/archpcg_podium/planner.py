from __future__ import annotations

import hashlib
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, Union

from pydantic import BaseModel

from archpcg_contract import (
    BuildingContextIR,
    CallableHeuristicBackend,
    LLMBackend,
    LLMConfig,
    SharedBlackboard,
    create_extension_llm_backend,
)
from archpcg_podium.schemas import MallAtriumSpec, PodiumMode, PodiumProgramPlan, ShopUnitSpec


# Realistic commercial tenant mix bank
_TENANT_BANK: List[Tuple[str, str, str, str, str, float, bool]] = [
    # (brand_name, subtitle, shop_type, primary_hex, accent_hex, width_weight, outdoor_seating)
    ("星辰咖啡", "SPECIALTY COFFEE", "cafe", "#1C2A24", "#E6C78A", 1.15, True),
    ("一蘭拉麵館", "OPEN KITCHEN", "restaurant", "#2B1416", "#F59E0B", 1.25, False),
    ("ATELIER 服飾", "MODERN FASHION", "fashion", "#18181B", "#E5D3B3", 1.30, False),
    ("NOVA 數碼館", "TECH FLAGSHIP", "tech_store", "#0F172A", "#38BDF8", 1.30, False),
    ("LUMINA 美妝", "BEAUTY & SCENT", "cosmetics", "#231426", "#F472B6", 1.10, False),
    ("蔦屋書局", "BOOKS & LIVING", "bookstore", "#2A1F18", "#D9A86C", 1.25, False),
    ("24H 便利店", "DAILY MART", "convenience", "#0F2942", "#38BDF8", 1.0, False),
    ("初見烘焙坊", "ARTISAN BAKERY", "bakery", "#3A2418", "#FCD34D", 0.95, True),
    ("NORDIC 家居", "HOME GALLERY", "home_living", "#252422", "#C8A97E", 1.25, False),
    ("小滿居酒屋", "BISTRO KITCHEN", "restaurant", "#1F1714", "#FB923C", 1.15, True),
]

STATIC_PODIUM_SYSTEM_PROMPT = """你是资深商业建筑师与商业业态规划专家，需根据建筑裙房尺寸、区位与用户需求输出严格符合 JSON Schema 的 PodiumProgramPlan。
设计原则：
1. 根据裙房面积（podium_area_m2）与层数（podium_floors）选择合理模式：
   - 面积 >= 480㎡ 且层数 >= 2（或用户指定“大商场/购物中心/中庭”）选择 integrated_mall 或 hybrid_podium；
   - 临街底商、小面积或单层裙房选择 retail_strip。
2. retail_strip 模式下，根据临街长度合理决定 target_shops_per_main_edge（单间宽约 4m~9m），并规划多样化的餐饮、咖啡、便利店、烘焙、精品店组合，避免全街同质化。
3. integrated_mall 模式下，规划协调的中庭比例（atrium_width_ratio / atrium_depth_ratio）、自动扶梯布局（scissor/parallel）与暖色商业灯光主题。
"""


def _resolve_podium_mode(ctx: BuildingContextIR, mode: PodiumMode, user_prompt: str = "") -> str:
    if mode != "auto":
        return mode
    pl = f"{ctx.profile.user_prompt or ''} {user_prompt or ''}".lower()
    if any(k in pl for k in ("大商场", "购物中心", "中庭", "扶梯", "mall", "shopping center", "atrium")):
        return "integrated_mall"
    if any(k in pl for k in ("综合体", "hybrid")):
        return "hybrid_podium"
    if any(k in pl for k in ("底商", "商业街", "店铺", "餐馆", "咖啡", "shop", "retail strip")):
        return "retail_strip"

    ap = ctx.podium_aperture
    if ap is not None:
        n_floors = max(1, len(ap.floor_zs) - 1)
        if ap.podium_area_m2 >= 520.0 and n_floors >= 2:
            return "integrated_mall"
    return "retail_strip"


def _heuristic_podium_handler(payload: Dict[str, Any], schema_cls: Type[BaseModel]) -> PodiumProgramPlan:
    resolved_mode = str(payload.get("resolved_mode", "retail_strip"))
    seed_src = f"{payload.get('building_id', 'B')}_{resolved_mode}_{payload.get('seed', 42)}"
    rng = random.Random(int(hashlib.md5(seed_src.encode("utf-8")).hexdigest()[:8], 16))
    main_len = float(payload.get("main_edge_len_m", 22.0))
    target_shops = int(payload.get("requested_shop_count") or max(2, min(8, int(round(main_len / 5.4)))))

    pool = list(_TENANT_BANK)
    rng.shuffle(pool)
    shops: List[ShopUnitSpec] = []
    for i in range(max(target_shops * 2, 8)):
        bname, sub, cat, phex, ahex, ww, out_s = pool[i % len(pool)]
        shops.append(
            ShopUnitSpec(
                brand_name=bname,
                brand_subtitle=sub,
                shop_type=cat,  # type: ignore[arg-type]
                width_weight=ww,
                primary_color_hex=phex,
                accent_color_hex=ahex,
                outdoor_seating=out_s,
                recess_door_m=0.55 if cat in ("cafe", "boutique") else 0.35,
            )
        )

    return PodiumProgramPlan(
        mode=resolved_mode,  # type: ignore[arg-type]
        concept=(
            "多层贯通中庭大型购物中心：核心中庭挑空配玻璃栏板、顶部采光天窗、30° 剪刀式自动扶梯与环廊玻璃专卖店。"
            if resolved_mode == "integrated_mall"
            else "沿街精细底商切分：自由重划商铺开间，涵括咖啡馆、餐馆、便利店、烘焙坊与精品店，门面与内部道具一体化无缝衔接。"
        ),
        target_shops_per_main_edge=target_shops,
        shop_depth_m=min(8.5, max(4.5, float(payload.get("podium_depth_m", 14.0)) * 0.44)),
        shops=shops[:20],
        mall_atrium=MallAtriumSpec(
            enabled=(resolved_mode in ("integrated_mall", "hybrid_podium")),
            atrium_width_ratio=0.40,
            atrium_depth_ratio=0.38,
            concourse_width_m=3.6,
            add_escalators=True,
            escalator_layout="scissor",
            add_skylight=True,
            center_feature="sculpture_plaza",
        ),
    )


class PodiumLLMPlanner:
    """Unified LLM + Heuristic planner for archpcg-podium."""

    def __init__(self, llm_config: Optional[LLMConfig] = None) -> None:
        self.heuristic = CallableHeuristicBackend(_heuristic_podium_handler, name="podium_heuristic")
        self.backend: LLMBackend = create_extension_llm_backend(llm_config, heuristic_fallback=self.heuristic)

    def plan(
        self,
        ctx: BuildingContextIR,
        blackboard: Optional[SharedBlackboard] = None,
        mode: PodiumMode = "auto",
        shop_count: Optional[int] = None,
        custom_shops: Optional[Sequence[Union[str, Dict[str, Any], ShopUnitSpec]]] = None,
        user_prompt: str = "",
    ) -> PodiumProgramPlan:
        resolved_mode = _resolve_podium_mode(ctx, mode, user_prompt=user_prompt)
        ap = ctx.podium_aperture
        main_slot = next((s for s in (ap.edge_slots if ap else []) if s.is_main), None)
        main_len = main_slot.elen if main_slot else 20.0
        n_floors = max(1, len(ap.floor_zs) - 1) if ap else 1
        podium_area = ap.podium_area_m2 if ap else 280.0
        podium_depth = podium_area / max(main_len, 4.0)

        payload = {
            "building_id": ctx.building_id,
            "building_type": ctx.profile.building_type,
            "style_preset": ctx.profile.style_preset,
            "zone_code": ctx.profile.zone_code,
            "seed": ctx.profile.seed,
            "resolved_mode": resolved_mode,
            "podium_area_m2": round(podium_area, 1),
            "podium_floors": n_floors,
            "main_edge_len_m": round(main_len, 2),
            "podium_depth_m": round(podium_depth, 2),
            "requested_shop_count": shop_count,
            "user_prompt": user_prompt or ctx.profile.user_prompt,
        }
        plan = self.backend.generate_structured(
            system_prompt=STATIC_PODIUM_SYSTEM_PROMPT,
            user_payload=payload,
            schema_cls=PodiumProgramPlan,
            temperature=0.25,
            max_tokens=2000,
        )
        if mode != "auto":
            plan.mode = resolved_mode  # type: ignore[assignment]
        if shop_count is not None:
            plan.target_shops_per_main_edge = max(1, min(10, int(shop_count)))
        if custom_shops:
            parsed: List[ShopUnitSpec] = []
            for idx, item in enumerate(custom_shops):
                if isinstance(item, ShopUnitSpec):
                    parsed.append(item)
                elif isinstance(item, str):
                    base = _TENANT_BANK[idx % len(_TENANT_BANK)]
                    parsed.append(
                        ShopUnitSpec(
                            brand_name=item.strip()[:24],
                            shop_type=base[2],  # type: ignore[arg-type]
                            primary_color_hex=base[3],
                            accent_color_hex=base[4],
                            outdoor_seating=base[6],
                        )
                    )
                elif isinstance(item, dict):
                    parsed.append(ShopUnitSpec.model_validate(item))
            if parsed:
                plan.shops = parsed
                if shop_count is None:
                    plan.target_shops_per_main_edge = len(parsed)
        return plan
