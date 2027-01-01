from __future__ import annotations

from pathlib import Path

from archpcg_contract import LLMConfig
from archpcg_orchestrator import ArchPCGOrchestrator, BuildingTaskSpec, DistrictOrchestratorConfig


def test_full_six_package_ecosystem_dag(tmp_path: Path):
    orch = ArchPCGOrchestrator(work_dir=tmp_path / ".work", llm_config=LLMConfig(mode="cpu_only"))

    cfg = DistrictOrchestratorConfig(
        tile_id="e2e_district",
        lighting_mode="both",
        add_ground=True,
        buildings=[
            BuildingTaskSpec(
                id="B_OFFICE_MIXED",
                footprint=[[0.0, 0.0], [28.0, 0.0], [28.0, 16.0], [0.0, 16.0]],
                height=22.0,
                building_type="public",
                style_preset="sunny_modern_cbd",
                podium_floors=1,
                podium_mode="retail_strip",
                interior_typology="office",
                glass_alpha_override=0.22,
                facade_preset="commercial_mall",
                facade_density="low",
                custom_crown_text="SKYLINE HQ",
                seed=101,
            ),
            BuildingTaskSpec(
                id="B_MALL_HOTEL",
                footprint=[[36.0, 0.0], [70.0, 0.0], [70.0, 22.0], [36.0, 22.0]],
                height=24.0,
                building_type="public",
                style_preset="sunny_modern_cbd",
                podium_floors=2,
                podium_mode="integrated_mall",
                interior_typology="hotel",
                glass_alpha_override=0.22,
                facade_preset="commercial_mall",
                facade_density="low",
                custom_crown_text="GRAND PLAZA",
                seed=202,
            ),
        ],
    )

    rep = orch.run_district(cfg, out_dir=tmp_path / "out")
    assert rep.passed, [b.errors for b in rep.buildings]
    assert len(rep.buildings) == 2

    for b in rep.buildings:
        assert b.passed, b.errors
        assert "archpcg-podium" in b.stages_completed
        assert "archpcg-interior" in b.stages_completed
        assert "archpcg-facade" in b.stages_completed
        assert b.metrics_by_stage["archpcg-podium"]["min_edge_coverage_pct"] == 100.0
        assert b.metrics_by_stage["archpcg-interior"]["max_shaft_drift_m"] == 0.0
        assert b.metrics_by_stage["archpcg-facade"]["bad_mount_points"] == 0

    assert Path(rep.merged_outputs["modes"]["day"]["glb_hq"]).exists()
    assert Path(rep.merged_outputs["modes"]["night"]["glb_hq"]).exists()
    assert (tmp_path / "out" / "orchestrator_report.json").exists()
