from __future__ import annotations

import argparse
from pathlib import Path

from archpcg_contract import LLMConfig, load_blackboard, load_building_context
from archpcg_interior.pipeline import InteriorPipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="archpcg-interior CLI: generate per-floor interior overlays from BuildingContextIR")
    ap.add_argument("--context", required=True, help="Path to BuildingContextIR JSON")
    ap.add_argument("--blackboard", default=None, help="Optional SharedBlackboard JSON")
    ap.add_argument("--typology", default="auto", choices=["auto", "residential", "office", "hotel", "rd_public"])
    ap.add_argument("--prompt", default="", help="Optional interior design prompt")
    ap.add_argument("--out-dir", required=True, help="Output directory for Day/Night overlay GLBs")
    ap.add_argument("--save-blackboard", default=None, help="Path to write updated SharedBlackboard JSON")
    ap.add_argument("--llm-mode", default="cpu_only", choices=["cpu_only", "remote_api", "auto"])
    args = ap.parse_args()

    ctx = load_building_context(args.context)
    bb = load_blackboard(args.blackboard) if args.blackboard else None
    pipe = InteriorPipeline(llm_config=LLMConfig(mode=args.llm_mode))
    _, bundle, _, _ = pipe.run(
        ctx=ctx,
        blackboard=bb,
        typology=args.typology,
        user_prompt=args.prompt,
        out_dir=Path(args.out_dir),
        save_updated_blackboard=args.save_blackboard,
    )
    print(f"[archpcg-interior] building={ctx.building_id} passed={bundle.audit.passed} metrics={bundle.audit.metrics}")


if __name__ == "__main__":
    main()
