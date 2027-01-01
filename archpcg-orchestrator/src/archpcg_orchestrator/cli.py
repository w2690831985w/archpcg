from __future__ import annotations

import argparse
from pathlib import Path

from archpcg_contract import LLMConfig
from archpcg_orchestrator.config import DistrictOrchestratorConfig
from archpcg_orchestrator.dag import ArchPCGOrchestrator


def main() -> None:
    ap = argparse.ArgumentParser(description="archpcg-run: Full-stack ArchPCG DAG orchestrator CLI")
    ap.add_argument("--config", required=True, help="Path to district/building YAML or JSON config")
    ap.add_argument("--out-dir", required=True, help="Output directory for merged Dual-LOD Day/Night GLBs & reports")
    ap.add_argument("--work-dir", default=".archproto_work", help="Working cache directory for ArchProto assets/materials")
    args = ap.parse_args()

    dcfg = DistrictOrchestratorConfig.load(args.config)
    orch = ArchPCGOrchestrator(work_dir=Path(args.work_dir), llm_config=LLMConfig(mode=dcfg.llm_mode))
    rep = orch.run_district(dcfg, out_dir=Path(args.out_dir))
    print(f"[archpcg-run] tile={rep.tile_id} passed={rep.passed} buildings={len(rep.buildings)}")
    for b in rep.buildings:
        print(f"  - {b.building_id}: passed={b.passed} stages={b.stages_completed}")


if __name__ == "__main__":
    main()
