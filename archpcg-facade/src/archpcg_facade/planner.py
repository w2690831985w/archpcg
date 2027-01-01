from __future__ import annotations

import hashlib
import random
import re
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
from archpcg_facade.schemas import (
    DensityLevel,
    DoubleSkinSpec,
    FacadeDecorPlan,
    FacadePreset,
    LedStripSpec,
    MediaScreenSpec,
    SignCopySpec,
)


# Authentic Traditional Chinese / Bilingual HK street signage banks
_HK_NEON_BANK: List[Tuple[str, str, str, str, str, str, str]] = [
    # (title, subtitle, category, style, bg, fg, accent)
    ("金龍海鮮酒家", "GOLDEN DRAGON", "restaurant", "hk_neon_gold_red", "#9E1218", "#FFE066", "#FF3B30"),
    ("大押", "PAWN SHOP", "pawn", "hk_neon_red_white", "#FFFFFF", "#C8102E", "#FFD166"),
    ("旺角冰室", "CAFE & TEA", "cafe", "hk_neon_cyan_pink", "#0B1633", "#00F5D4", "#FF4D8D"),
    ("永安參茸藥行", "HERBS & TONIC", "pharmacy", "hk_neon_red_white", "#FFF9EC", "#B81D24", "#D4AF37"),
    ("霓虹燒臘", "ROAST GOOSE", "restaurant", "hk_neon_green_yellow", "#0A2A1E", "#FFE600", "#00E676"),
    ("九龍珠寶金行", "JEWELLERY", "jewelry", "hk_neon_gold_red", "#1C1410", "#F7C948", "#E63946"),
    ("星光大戲院", "STAR CINEMA", "cinema", "hk_neon_cyan_pink", "#140D2E", "#FF4D8D", "#38BDF8"),
    ("華興麻雀館", "MAHJONG", "club", "hk_neon_green_yellow", "#0F2F1D", "#39FF88", "#FFEB3B"),
    ("好運茶餐廳", "CHA CHAAN TENG", "cafe", "hk_neon_red_white", "#FFFFFF", "#D62828", "#00B4D8"),
    ("利豐錶行", "WATCHES", "retail", "hk_neon_cyan_pink", "#0D1B2A", "#4CC9F0", "#F72585"),
    ("新世界賓館", "HOTEL", "hotel", "hk_neon_gold_red", "#2B0B14", "#FFBE0B", "#FB5607"),
    ("德昌電器", "ELECTRONICS", "retail", "hk_neon_cyan_pink", "#0B132B", "#00F5D4", "#3A86FF"),
    ("祥記雲吞麵", "NOODLES", "restaurant", "hk_neon_red_white", "#FFF8E7", "#C1121F", "#2A9D8F"),
    ("銀都舞廳", "NIGHT CLUB", "club", "hk_neon_cyan_pink", "#1B0B2E", "#FF007F", "#00E5FF"),
    ("仁和中西藥房", "DISPENSARY", "pharmacy", "hk_neon_green_yellow", "#FFFFFF", "#007F5F", "#E63946"),
    ("百樂門夜市", "PARAMOUNT", "retail", "hk_neon_gold_red", "#1F0E18", "#FFD166", "#FF4D6D"),
]

_MALL_COPY_BANK: List[Tuple[str, str, str, str, str, str]] = [
    ("AURORA", "FLAGSHIP STORE", "fashion", "#111827", "#F3E5AB", "#D4AF37"),
    ("LUMINA", "BEAUTY & ART", "beauty", "#1B1525", "#F8FAFC", "#F472B6"),
    ("星悅廣場", "STAR PLAZA", "mall", "#0F172A", "#38BDF8", "#F472B6"),
    ("NOVA TECH", "EXPERIENCE", "tech", "#090E1A", "#00E5FF", "#38BDF8"),
    ("CAFE VERDE", "SPECIALTY COFFEE", "cafe", "#162A22", "#E9F5EE", "#A7F3D0"),
    ("ATELIER 88", "DESIGN LAB", "boutique", "#1E1E24", "#FFFFFF", "#EAB308"),
]

_HISTORIC_COPY_BANK: List[Tuple[str, str, str, str, str, str]] = [
    ("同仁茶莊", "EST. 1928", "tea", "#2E1A12", "#E8C56E", "#B8860B"),
    ("錦繡綢緞莊", "SILK HOUSE", "textile", "#3D1518", "#F3D37A", "#C99A2E"),
    ("古韻書局", "BOOKSHOP", "books", "#1F2A24", "#E9D8A6", "#B08968"),
    ("醉仙酒樓", "TAVERN", "restaurant", "#3A1614", "#F4D06F", "#D97706"),
    ("百草堂藥棧", "APOTHECARY", "pharmacy", "#241C18", "#E6C77A", "#9A6B2F"),
    ("雅集工藝坊", "CRAFTS", "crafts", "#2B1E16", "#F1D58B", "#C89D46"),
]


STATIC_FACADE_SYSTEM_PROMPT = """你是资深建筑立面外挂装饰与城市商业街景设计专家，需根据建筑上下文输出严格符合 JSON Schema 的 FacadeDecorPlan。
设计原则：
1. 根据建筑风格区、业态、高度与用户提示词，选择最匹配的 preset（hk_neon_street / commercial_mall / historic_street / corporate_landmark）。
2. hk_neon_street（香港高密商业街）：多配置竖向与横向悬挑霓虹招牌（繁体中文+英文副标），配色鲜明高对比（红白/金红/青粉/绿黄），并开启 add_ac_pipe_stacks 与 add_storefront_canopies。
3. commercial_mall（商业街/大型商场）：配置 1-2 块转角 L 型或立面裸眼 3D 巨幕（media_screens），开启 LED 轮廓与腰线灯带（led_strips）以及参数化穿孔/波浪格栅二层表皮（double_skin），并设简约塔冠大字。
4. historic_street（历史文旅街区）：使用木质金字匾额（historic_wood_gold），开启 add_hanging_lanterns，禁用刺眼现代巨幕。
5. corporate_landmark（现代办公地标）：克制简洁，以建筑轮廓灯带、竖向遮阳鳍片和楼顶企业标识字为主，禁止杂乱港式悬挑招牌。
6. 若上下文提供了 storefront_slots（裙房底商清单），请优先围绕这些商铺业态与品牌名设计匹配的招牌风格与文案。
"""


def _resolve_auto_preset(ctx: BuildingContextIR, preset: FacadePreset, user_prompt: str = "") -> str:
    if preset != "auto":
        return preset
    prompt_low = f"{ctx.profile.user_prompt or ''} {user_prompt or ''}".lower()
    zone_low = (ctx.profile.zone_code or "").lower()
    style_low = (ctx.profile.style_preset or "").lower()
    if any(k in prompt_low for k in ("圣诞", "节庆", "星环", "花箱", "灯串", "旗舰", "festive", "christmas", "luxury", "dior", "冰条灯")):
        return "festive_luxury"
    if any(k in prompt_low for k in ("香港", "旺角", "霓虹", "hong kong", "hk", "neon", "九龙")):
        return "hk_neon_street"
    if any(k in prompt_low for k in ("商场", "商业街", "巨幕", "灯带", "mall", "plaza", "commercial", "3d屏")):
        return "commercial_mall"
    if any(k in prompt_low for k in ("历史", "古街", "骑楼", "historic", "traditional")) or "historic" in zone_low:
        return "historic_street"
    if ctx.profile.total_height_m >= 45.0 or "cbd" in zone_low or "tech" in zone_low:
        return "corporate_landmark"
    if ctx.profile.building_type == "public":
        return "commercial_mall"
    if "brick" in style_low:
        return "hk_neon_street"
    return "commercial_mall"


def _extract_quoted_texts_from_prompt(prompt: str) -> List[str]:
    """Extract explicit signboard names mentioned inside quotes or after '招牌写/字样:' in natural-language prompts."""
    if not prompt:
        return []
    found: List[str] = []
    # Match Chinese/English quotes: 「...」 『...』 “...” "..."
    for m in re.findall(r"[「『“\"]([^」』”\"]{1,20})[」』”\"]", prompt):
        s = m.strip()
        if s and s not in found:
            found.append(s)
    # Match "招牌写：A、B、C" or "招牌: A, B"
    m_list = re.search(r"(?:招牌|店名|字样)[^:：]{0,6}[:：]\s*([^。；\n]+)", prompt)
    if m_list:
        for tok in re.split(r"[、,，/|]+", m_list.group(1)):
            s = tok.strip(" 「『“”\"'")
            if 1 <= len(s) <= 20 and s not in found:
                found.append(s)
    return found


def _apply_custom_text_overrides(
    plan: FacadeDecorPlan,
    custom_sign_texts: Optional[Sequence[Union[str, Dict[str, Any]]]] = None,
    custom_screen_headlines: Optional[Sequence[str]] = None,
    custom_crown_text: Optional[str] = None,
    user_prompt: str = "",
) -> FacadeDecorPlan:
    """Strictly apply user-supplied signboard/screen/crown texts onto the planned FacadeDecorPlan."""
    # 1. Merge explicit custom_sign_texts with any quoted names in user_prompt
    items: List[Dict[str, Any]] = []
    if custom_sign_texts:
        for it in custom_sign_texts:
            if isinstance(it, str):
                s = it.strip()
                if s:
                    items.append({"title": s})
            elif isinstance(it, dict) and str(it.get("title", "")).strip():
                items.append(dict(it))
    elif user_prompt:
        for s in _extract_quoted_texts_from_prompt(user_prompt):
            items.append({"title": s})

    if items:
        if not plan.sign_copies:
            plan.sign_copies = [
                SignCopySpec(title=it["title"], subtitle=str(it.get("subtitle", "")))
                for it in items
            ]
        else:
            # Override sign copies in order; cycle custom texts across all signs so EVERY sign reflects user input!
            for idx, cp in enumerate(plan.sign_copies):
                src = items[idx % len(items)]
                cp.title = str(src["title"])[:24]
                if "subtitle" in src:
                    cp.subtitle = str(src["subtitle"])[:32]
                elif len(items) > 0:
                    # Keep subtitle clean or empty if title was explicitly changed without a matching subtitle
                    cp.subtitle = ""
                for k in ("bg_hex", "fg_hex", "accent_hex", "orientation", "style", "placement_mode", "zone_band", "horizontal_align", "along_ratio", "angle_deg", "scale", "target_edge_dir"):
                    if k in src and src[k] is not None:
                        setattr(cp, k, src[k])

    if custom_screen_headlines:
        hl_list = [str(h).strip() for h in custom_screen_headlines if str(h).strip()]
        if hl_list:
            for idx, scr in enumerate(plan.media_screens):
                scr.headline = hl_list[idx % len(hl_list)][:24]

    if custom_crown_text is not None:
        s_cr = str(custom_crown_text).strip()
        plan.crown_logo_text = s_cr if s_cr else None

    return plan


def _heuristic_plan_handler(payload: Dict[str, Any], schema_cls: Type[BaseModel]) -> FacadeDecorPlan:
    preset = str(payload.get("resolved_preset", "hk_neon_street"))
    density: DensityLevel = payload.get("density", "high")
    seed_src = f"{payload.get('building_id', 'B')}_{preset}_{density}_{payload.get('seed', 42)}"
    rng = random.Random(int(hashlib.md5(seed_src.encode("utf-8")).hexdigest()[:8], 16))
    storefronts = payload.get("storefront_slots", []) or []
    total_h = float(payload.get("total_height_m", 18.0))

    density_mult = {"low": 0.55, "medium": 0.85, "high": 1.20, "extreme": 1.65}[density]

    if preset == "hk_neon_street":
        pool = list(_HK_NEON_BANK)
        rng.shuffle(pool)
        n_signs = max(6, min(26, int(round((10 + total_h * 0.28) * density_mult))))
        copies: List[SignCopySpec] = []
        # Match any upstream storefront slots first
        for sf in storefronts:
            copies.append(
                SignCopySpec(
                    title=sf.get("brand_name") or "香港名店",
                    subtitle=sf.get("brand_subtitle") or sf.get("shop_type", "").upper(),
                    category=sf.get("shop_type", "retail"),
                    orientation="fascia_band",
                    style="hk_neon_gold_red",
                    bg_hex=sf.get("primary_color_hex", "#9E1218"),
                    fg_hex=sf.get("accent_color_hex", "#FFE066"),
                    accent_hex="#FFD166",
                    neon_border=True,
                    importance=3,
                    target_edge_dir="main",
                )
            )
        for i in range(n_signs):
            title, sub, cat, st, bg, fg, acc = pool[i % len(pool)]
            r = rng.random()
            if i < 2:
                orient_t = "cantilever_horizontal"
                imp = 3
            elif r < 0.48:
                orient_t = "cantilever_vertical"
                imp = 3 if i < 6 else 2
            elif r < 0.78:
                orient_t = "cantilever_horizontal"
                imp = 2
            else:
                orient_t = "wall_horizontal"
                imp = 2
            copies.append(
                SignCopySpec(
                    title=title,
                    subtitle=sub,
                    category=cat,
                    orientation=orient_t,  # type: ignore[arg-type]
                    style=st,  # type: ignore[arg-type]
                    bg_hex=bg,
                    fg_hex=fg,
                    accent_hex=acc,
                    neon_border=True,
                    importance=imp,
                    target_edge_dir="main" if i % 4 != 3 else "side",
                )
            )
        return FacadeDecorPlan(
            preset="hk_neon_street",
            density=density,
            concept="香港旺角/油麻地高密度悬挑双面霓虹招牌阵列，支架严守窗间实墙锚固，搭配底商灯箱与空调管线。",
            sign_copies=copies[:28],
            media_screens=[],
            led_strips=LedStripSpec(
                enabled=(density in ("high", "extreme")),
                color_hex="#FF4D8D",
                secondary_color_hex="#00F5D4",
                corner_verticals=False,
                spandrel_belts=True,
                parapet_crown=True,
                belt_every_n_floors=3,
            ),
            double_skin=DoubleSkinSpec(enabled=False),
            add_storefront_canopies=True,
            add_hanging_lanterns=False,
            add_ac_pipe_stacks=True,
            crown_logo_text=pool[0][0] if total_h >= 16.0 else None,
            crown_logo_hex="#FF4D6D",
        )

    if preset == "commercial_mall":
        pool = list(_MALL_COPY_BANK)
        rng.shuffle(pool)
        n_signs = max(4, min(14, int(round(6 * density_mult))))
        copies = []
        for sf in storefronts:
            copies.append(
                SignCopySpec(
                    title=sf.get("brand_name") or "FLAGSHIP",
                    subtitle=sf.get("brand_subtitle") or sf.get("shop_type", "").upper(),
                    category=sf.get("shop_type", "retail"),
                    orientation="fascia_band",
                    style="mall_luxury_gold",
                    bg_hex=sf.get("primary_color_hex", "#111827"),
                    fg_hex=sf.get("accent_color_hex", "#F3E5AB"),
                    accent_hex="#D4AF37",
                    neon_border=True,
                    importance=3,
                    target_edge_dir="main",
                )
            )
        for i in range(n_signs):
            title, sub, cat, bg, fg, acc = pool[i % len(pool)]
            # Mix modern placement modes on commercial malls (wall_flat, angled_45, canopy_top, cantilever_perp)
            pmode = ("canopy_top" if i == 0 else ("angled_45" if i % 3 == 1 else ("wall_flat" if i % 2 == 0 else "cantilever_perp")))
            copies.append(
                SignCopySpec(
                    title=title,
                    subtitle=sub,
                    category=cat,
                    orientation="wall_horizontal" if pmode != "cantilever_perp" else "cantilever_vertical",
                    placement_mode=pmode,  # type: ignore[arg-type]
                    style="modern_gradient_pill" if i % 2 == 0 else "modern_sleek_dark",
                    bg_hex=bg,
                    fg_hex=fg,
                    accent_hex=acc,
                    neon_border=True,
                    importance=2,
                    target_edge_dir="main" if i < n_signs - 1 else "side",
                )
            )
        screens = [
            MediaScreenSpec(
                headline="SKYLINE PLAZA 3D",
                subline="FUTURE FASHION · LIVE ART · DINING",
                prefer_corner_l=True,
                theme="cyber_blue",
                target_edge_dir="main",
                height_ratio=0.45,
                width_ratio=0.42,
            )
        ]
        if density in ("high", "extreme") and total_h >= 16.0:
            screens.append(
                MediaScreenSpec(
                    headline="LUXE COLLECTION",
                    subline="NEW SEASON OPENING",
                    prefer_corner_l=False,
                    theme="vivid_coral",
                    target_edge_dir="main",
                    height_ratio=0.68,
                    width_ratio=0.34,
                )
            )
        return FacadeDecorPlan(
            preset="commercial_mall",
            density=density,
            concept="现代商业综合体立面：转角 L 型裸眼 3D 巨幕、香槟金参数化波浪遮阳格栅、建筑转角与层间 LED 轮廓灯带及入口雕塑雨棚。",
            sign_copies=copies[:20],
            media_screens=screens,
            led_strips=LedStripSpec(
                enabled=True,
                color_hex="#38BDF8",
                secondary_color_hex="#F59E0B",
                corner_verticals=True,
                spandrel_belts=True,
                parapet_crown=True,
                belt_every_n_floors=2,
            ),
            double_skin=DoubleSkinSpec(
                enabled=True,
                kind="vertical_wave_fins",
                color_hex="#C8A97E",
                fin_spacing_m=0.80,
                standoff_m=0.46,
                target_edge_dir="main",
            ),
            add_storefront_canopies=True,
            add_hanging_lanterns=False,
            add_ac_pipe_stacks=False,
            crown_logo_text="SKYLINE PLAZA",
            crown_logo_hex="#38BDF8",
        )

    if preset == "festive_luxury":
        lux_bank = [
            ("LUMIÈRE", "MAISON PARIS", "luxury", "#18141C", "#F6D98B", "#FFD479"),
            ("星光旗艦店", "FLAGSHIP BOUTIQUE", "fashion", "#141A2E", "#FFE08A", "#60A5FA"),
            ("冬日盛典", "WINTER GALA", "event", "#241219", "#FDE68A", "#F472B6"),
            ("皇家珠寶", "HIGH JEWELLERY", "jewelry", "#1A1412", "#F5D06C", "#FFD166"),
        ]
        copies = []
        for i, (title, sub, cat, bg, fg, acc) in enumerate(lux_bank):
            copies.append(
                SignCopySpec(
                    title=title,
                    subtitle=sub,
                    category=cat,
                    orientation="fascia_band" if i < 2 else "wall_horizontal",
                    placement_mode="auto" if i < 2 else ("angled_45" if i == 2 else "wall_flat"),
                    style="modern_glass_gold" if i % 2 == 0 else "modern_sleek_dark",
                    bg_hex=bg,
                    fg_hex=fg,
                    accent_hex=acc,
                    neon_border=True,
                    importance=3 if i == 0 else 2,
                    target_edge_dir="main",
                )
            )
        return FacadeDecorPlan(
            preset="festive_luxury",
            density=density,
            concept="奢华节庆旗舰立面：居中巨型星环发光雕塑装置、窗台松枝彩球微灯花箱、檐口与腰线垂挂暖金冰条灯串、竖向节日吊旗与金色典雅店招。",
            sign_copies=copies,
            media_screens=[],
            led_strips=LedStripSpec(
                enabled=True,
                color_hex="#FFE08A",
                secondary_color_hex="#60A5FA",
                corner_verticals=True,
                spandrel_belts=False,
                parapet_crown=True,
                belt_every_n_floors=2,
            ),
            double_skin=DoubleSkinSpec(enabled=False),
            add_storefront_canopies=False,
            add_hanging_lanterns=False,
            add_ac_pipe_stacks=False,
            add_medallion_sculpture=True,
            medallion_primary_hex="#FFD479",
            medallion_core_hex="#1D4ED8",
            add_window_planters=True,
            window_planter_festive_baubles=True,
            add_icicle_lights=True,
            icicle_light_hex="#FFE08A",
            add_vertical_banners=True,
            crown_logo_text="LUMIÈRE",
            crown_logo_hex="#FFE08A",
        )

    if preset == "historic_street":
        pool = list(_HISTORIC_COPY_BANK)
        rng.shuffle(pool)
        n_signs = max(4, min(10, int(round(5 * density_mult))))
        copies = []
        for i in range(n_signs):
            title, sub, cat, bg, fg, acc = pool[i % len(pool)]
            copies.append(
                SignCopySpec(
                    title=title,
                    subtitle=sub,
                    category=cat,
                    orientation="fascia_band" if i < 3 else "cantilever_vertical",
                    style="historic_wood_gold",
                    bg_hex=bg,
                    fg_hex=fg,
                    accent_hex=acc,
                    neon_border=False,
                    importance=2,
                    target_edge_dir="main",
                )
            )
        return FacadeDecorPlan(
            preset="historic_street",
            density=density,
            concept="历史文旅街区：深色实木鎏金牌匾、骑楼暖光灯笼串与柔和建筑洗墙轮廓光。",
            sign_copies=copies,
            media_screens=[],
            led_strips=LedStripSpec(
                enabled=True,
                color_hex="#FFB74D",
                secondary_color_hex="#FFE0B2",
                corner_verticals=False,
                spandrel_belts=True,
                parapet_crown=True,
                belt_every_n_floors=2,
            ),
            double_skin=DoubleSkinSpec(enabled=False),
            add_storefront_canopies=True,
            add_hanging_lanterns=True,
            add_window_planters=True,
            window_planter_festive_baubles=False,
            add_icicle_lights=True,
            icicle_light_hex="#FFD88A",
            add_ac_pipe_stacks=False,
            crown_logo_text=None,
        )

    # corporate_landmark
    return FacadeDecorPlan(
        preset="corporate_landmark",
        density=density,
        concept="现代办公地标立面：通高转角 LED 光柱、克制水平光带、竖向金属遮阳鳍片与塔冠企业标识。",
        sign_copies=[
            SignCopySpec(
                title="APEX TOWER",
                subtitle="GLOBAL CENTER",
                category="office",
                orientation="wall_horizontal",
                style="corporate_minimal",
                bg_hex="#111827",
                fg_hex="#F8FAFC",
                accent_hex="#38BDF8",
                neon_border=False,
                importance=3,
                target_edge_dir="main",
            )
        ],
        media_screens=[],
        led_strips=LedStripSpec(
            enabled=True,
            color_hex="#E0F2FE",
            secondary_color_hex="#38BDF8",
            corner_verticals=True,
            spandrel_belts=True,
            parapet_crown=True,
            belt_every_n_floors=3,
        ),
        double_skin=DoubleSkinSpec(
            enabled=True,
            kind="vertical_wave_fins",
            color_hex="#64748B",
            fin_spacing_m=0.95,
            standoff_m=0.42,
            target_edge_dir="side",
        ),
        add_storefront_canopies=True,
        add_hanging_lanterns=False,
        add_ac_pipe_stacks=False,
        crown_logo_text="APEX GROUP",
        crown_logo_hex="#E0F2FE",
    )


class FacadeLLMPlanner:
    """Unified LLM + Heuristic planner for archpcg-facade."""

    def __init__(self, llm_config: Optional[LLMConfig] = None) -> None:
        self.heuristic = CallableHeuristicBackend(_heuristic_plan_handler, name="facade_heuristic")
        self.backend: LLMBackend = create_extension_llm_backend(llm_config, heuristic_fallback=self.heuristic)

    def plan(
        self,
        ctx: BuildingContextIR,
        blackboard: Optional[SharedBlackboard] = None,
        preset: FacadePreset = "auto",
        density: DensityLevel = "high",
        user_prompt: str = "",
        custom_sign_texts: Optional[Sequence[Union[str, Dict[str, Any]]]] = None,
        custom_screen_headlines: Optional[Sequence[str]] = None,
        custom_crown_text: Optional[str] = None,
    ) -> FacadeDecorPlan:
        resolved = _resolve_auto_preset(ctx, preset, user_prompt=user_prompt)
        storefronts = [sf.model_dump() for sf in blackboard.storefront_slots] if blackboard is not None else []
        payload = {
            "building_id": ctx.building_id,
            "building_type": ctx.profile.building_type,
            "style_preset": ctx.profile.style_preset,
            "zone_code": ctx.profile.zone_code,
            "total_height_m": ctx.profile.total_height_m,
            "seed": ctx.profile.seed,
            "resolved_preset": resolved,
            "density": density,
            "user_prompt": user_prompt or ctx.profile.user_prompt,
            "custom_sign_texts": list(custom_sign_texts or []),
            "custom_screen_headlines": list(custom_screen_headlines or []),
            "custom_crown_text": custom_crown_text,
            "palette": ctx.palette.model_dump(),
            "storefront_slots": storefronts[:12],
            "main_edges_count": sum(1 for e in ctx.facade_edges if e.is_main),
        }
        plan = self.backend.generate_structured(
            system_prompt=STATIC_FACADE_SYSTEM_PROMPT,
            user_payload=payload,
            schema_cls=FacadeDecorPlan,
            temperature=0.25,
            max_tokens=2200,
        )
        # Honor explicit preset/density/text overrides strictly
        if preset != "auto":
            plan.preset = resolved  # type: ignore[assignment]
        plan.density = density
        plan = _apply_custom_text_overrides(
            plan,
            custom_sign_texts=custom_sign_texts,
            custom_screen_headlines=custom_screen_headlines,
            custom_crown_text=custom_crown_text,
            user_prompt=user_prompt or ctx.profile.user_prompt,
        )
        return plan
