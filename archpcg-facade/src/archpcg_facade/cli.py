from __future__ import annotations

import argparse
import json
from pathlib import Path

from archpcg_contract import LLMConfig, load_blackboard, load_building_context
from archpcg_facade.pipeline import FacadePipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="archpcg-facade", description="Procedural + LLM building facade addon generator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Generate facade overlays from a BuildingContextIR JSON")
    run_p.add_argument("--context", required=True, help="Path to BuildingContextIR JSON exported by archproto")
    run_p.add_argument("--blackboard", default=None, help="Optional existing SharedBlackboard JSON")
    run_p.add_argument("--preset", default="auto", choices=["auto", "hk_neon_street", "commercial_mall", "historic_street", "corporate_landmark", "festive_luxury"])
    run_p.add_argument("--density", default="high", choices=["low", "medium", "high", "extreme"])
    run_p.add_argument("--lighting", default="both", choices=["day", "night", "both"])
    run_p.add_argument("--prompt", default="", help="Optional natural-language style prompt (may include quoted sign texts)")
    run_p.add_argument("--signs", default="", help="Comma-separated custom signboard texts, e.g. '星光百貨,翠華茶餐廳,大戲院'")
    run_p.add_argument("--screens", default="", help="Comma-separated custom LED screen headlines")
    run_p.add_argument("--crown", default=None, help="Custom rooftop crown illuminated text")
    run_p.add_argument("--llm-mode", default="auto", choices=["auto", "force_llm", "cpu_only"])
    run_p.add_argument("--out", required=True, help="Output directory for overlay GLBs")

    args = parser.parse_args()
    if args.cmd == "run":
        ctx = load_building_context(args.context)
        bb = load_blackboard(args.blackboard) if args.blackboard else None
        pipe = FacadePipeline(llm_config=LLMConfig(mode=args.llm_mode))
        out_dir = Path(args.out)
        bb_out = Path(args.blackboard) if args.blackboard else (out_dir / f"{ctx.building_id}_blackboard.json")
        custom_signs = [s.strip() for s in args.signs.split(",") if s.strip()] if args.signs else None
        custom_screens = [s.strip() for s in args.screens.split(",") if s.strip()] if args.screens else None
        _, bundle, _, _ = pipe.run(
            ctx,
            blackboard=bb,
            preset=args.preset,
            density=args.density,
            user_prompt=args.prompt,
            custom_sign_texts=custom_signs,
            custom_screen_headlines=custom_screens,
            custom_crown_text=args.crown,
            lighting_mode=args.lighting,
            out_dir=out_dir,
            save_updated_blackboard=bb_out,
        )
        print(json.dumps(bundle.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
