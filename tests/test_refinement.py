"""Regression tests for frozen seed controls, paired analysis, and compact receipts."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from selfplay_opsd.core import read_json
from selfplay_opsd.refinement_evaluation import (
    EvaluationRecords,
    balanced_selection,
    debugging_proxies,
)
from selfplay_opsd.seed_statistics import matched_family_effects, paired_seed_statistics
from selfplay_opsd.task25 import A_PRIME, MATRIX, control_for
from selfplay_opsd.task27 import NAMESPACE, ContinuationControl

ROOT = Path(__file__).resolve().parents[1]


def test_matrix_uses_historical_science_except_seed_namespace_and_calibration():
    assert sum(map(len, MATRIX.values())) == 14
    for seed, methods in MATRIX.items():
        for method in methods:
            name = "task22-seed2027-main.json" if method in {"C", "D"} else "task21-main-2027.json"
            historical = read_json(ROOT / "configs" / name)
            actual = control_for(method, seed, historical)
            assert actual.seed == seed
            assert actual.milestones() == [0, 64, 128, 256, 384, 512]
            assert actual.calibrated_ungated_scale == (A_PRIME if method == "Aprime" else None)
            assert actual.model_dump(
                mode="json", exclude={"study", "seed", "calibrated_ungated_scale"}
            ) == {
                key: value
                for key, value in historical.items()
                if key not in {"study", "seed", "calibrated_ungated_scale"}
                # The Task 22 control explicitly serializes this optional lineage field.
            } | ({"parent_marker_sha256": None} if method in {"C", "D"} else {})
    with pytest.raises(ValueError, match="matrix"):
        control_for("C", 2029, historical)


def test_seed_and_family_uncertainty_are_distinct():
    result = paired_seed_statistics(
        {2026: {"x": [1.0, 1.0], "y": [1.0]}, 2027: {"x": [-1.0, -1.0], "y": [-1.0]}},
        draws=500,
    )
    assert result["difference"] == 0
    assert result["seed_sample_sd"] == pytest.approx(2**0.5)
    assert result["conditional_family_ci95"] == [0, 0]
    assert result["crossed_seed_family_ci95"] == [-1, 1]
    assert result["direction_counts"] == {"greater": 1, "equal": 0, "less": 1}
    with pytest.raises(ValueError, match="same task families"):
        paired_seed_statistics({2026: {"x": [1.0]}, 2027: {"y": [1.0]}})


def test_pairing_matches_task_and_decode():
    after = {
        ("a", "10"): {"family": "f", "success": True},
        ("a", "20"): {"family": "f", "success": False},
        ("b", "10"): {"family": "f", "success": True},
    }
    before = {key: {**row, "success": False} for key, row in after.items()}
    assert matched_family_effects(after, before, "success") == {"f": [0.5, 1.0]}
    with pytest.raises(ValueError, match="decoding coverage"):
        matched_family_effects(
            after, {key: row for key, row in before.items() if key[1] == "10"}, "success"
        )


def test_compact_receipts_resume_and_family_selection_is_deterministic(tmp_path):
    rows = [("f1", "a", "LCB", "logic"), ("f1", "b", "LCB", "logic"), ("f2", "c", "BCB", "state")]
    chosen = balanced_selection(rows, 3)
    assert chosen == balanced_selection(list(reversed(rows)), 3)
    assert len(chosen) == 2 and "c" in chosen
    store = EvaluationRecords(tmp_path / "records.sqlite")
    store.write("episode", {"task": "a", "success": False})
    store.close()
    restored = EvaluationRecords(tmp_path / "records.sqlite")
    assert restored.get("episode") == {"task": "a", "success": False}
    assert restored.get("missing") is None
    restored.close()


def test_component_repair_and_canonical_edit_are_separate_proxies():
    metrics = debugging_proxies(
        "a\nb\nc\n",
        "a\nfixed\nc\n",
        "a\nother fix\nc\n",
        [True, False, False],
        [True, True, False],
        [[1], [2]],
    )
    assert metrics["canonical_location_precision_proxy"] == 1
    assert metrics["component_hidden_test_recall_proxy"] == 0.5
    assert metrics["initially_passing_hidden_cases_preserved"] == 1


def test_continuation_control_retains_optimizer_and_exact_horizon():
    source = read_json(ROOT / "configs/task21-main-2027.json")
    control = ContinuationControl.model_validate(
        source
        | {
            "study": NAMESPACE,
            "endpoint": 1024,
            "dev_milestones": [640, 768, 896],
            "parent_marker_sha256": "a" * 64,
        }
    )
    assert control.learning_rate == source["learning_rate"]
    assert control.milestones() == [0, 64, 640, 768, 896, 1024]


def test_guarded_dispatch_selects_correct_followup_script():
    document = ROOT / "scripts/hpc_job.py"
    spec = importlib.util.spec_from_file_location("refinement_hpc_job", document)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.task13_command_args(
        {
            "SELFPLAY_SETTINGS": "configs/task21-main.json",
            "SELFPLAY_OUTPUT": "/runs/example/C-seed2028",
            "SELFPLAY_OPERATION": "task21-task25-train",
            "SELFPLAY_METHOD": "C",
        }
    )
    assert args[1] == "/workspace/scripts/task25_experiment.py"
    assert args[-2:] == ["--stage", "train"]


def test_generalization_plot_excludes_decoding_replications(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from plot_refinement import generalization_panel

    base = {"dataset": "primary_final", "budget": "original", "method": "B", "training_seed": 2026}
    full = base | {"inference_seed": None, "attempted": 64}
    replication = base | {"inference_seed": 123, "attempted": 24}
    fresh = base | {"dataset": "fresh_single", "inference_seed": 26001, "attempted": 24}
    assert generalization_panel([full, replication, fresh], "primary_final") == [full]
    assert generalization_panel([full, replication, fresh], "fresh_single") == [fresh]
    earlier = full | {"dataset": "ood_complexity", "attempted": 32}
    assert generalization_panel([earlier], "ood_complexity") == [earlier]
    with pytest.raises(ValueError, match="duplicate"):
        generalization_panel([full, full], "primary_final")


def test_unallocated_canceled_job_does_not_add_elapsed_gpu_time(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from analyze_refinement import elapsed_at

    allocations = [
        {"start": "None", "elapsed_seconds": 0, "gpus": 1},
        {"start": "2026-12-06T00:00:00", "elapsed_seconds": 3600, "gpus": 1},
    ]
    assert elapsed_at(allocations, 1796547600.0) == pytest.approx(1.0)
