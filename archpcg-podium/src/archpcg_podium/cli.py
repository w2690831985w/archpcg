from __future__ import annotations

import argparse
import json
from pathlib import Path

from archpcg_contract import LLMConfig, load_blackboard, load_building_context
from archpcg_podium.pipeline import PodiumPipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="archpcg-podium", description="Procedural + LLM lower podium & commercial space generator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Generate podium storefronts or shopping mall from BuildingContextIR JSON")
    run_p.add_argument("--context", required=True, help="Path to BuildingContextIR JSON")
    run_p.add_argument("--blackboard", default=None, help="Optional existing SharedBlackboard JSON")
    run_p.add_argument("--mode", default="auto", choices=["auto", "retail_strip", "integrated_mall", "hybrid_podium"])
    run_p.add_argument("--shops", type=int, default=None, help="Explicit shop count per main street edge")
    run_p.add_argument("--brands", default="", help="Comma-separated custom shop brand names")
    run_p.add_argument("--lighting", default="both", choices=["day", "night", "both"])
    run_p.add_argument("--llm-mode", default="auto", choices=["auto", "force_llm", "cpu_only"])
    run_p.add_argument("--out", required=True, help="Output directory")

    args = parser.parse_args()
    if args.cmd == "run":
        ctx = load_building_context(args.context)
        bb = load_blackboard(args.blackboard) if args.blackboard else None
        pipe = PodiumPipeline(llm_config=LLMConfig(mode=args.llm_mode))
        out_dir = Path(args.out)
        bb_out = Path(args.blackboard) if args.blackboard else (out_dir / f"{ctx.building_id}_blackboard.json")
        brands = [b.strip() for b in args.brands.split(",") if b.strip()] if args.brands else None
        _, bundle, _, _, _ = pipe.run(
            ctx,
            blackboard=bb,
            mode=args.mode,
            shop_count=args.shops,
            custom_shops=brands,
            lighting_mode=args.lighting,
            out_dir=out_dir,
            save_updated_blackboard=bb_out,
        )
        print(json.dumps(bundle.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
