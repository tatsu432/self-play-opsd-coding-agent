"""Compare paired continuations on the same ordered archived behavior batches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from summarize_portable_replay import verified_repairs

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.storage import file_hash


def load_run(directory: Path, plan_path: Path) -> tuple[dict, dict, dict]:
    frozen = read_json(directory / "frozen.json")
    result = read_json(directory / "diagnostics.json")
    plan = read_json(plan_path)
    fixed = frozen["fixed_data"]
    batches = result["batches"]
    completed = result["completed_batches"]
    if (
        result["identity"] != digest(frozen)
        or fixed["plan_sha256"] != file_hash(plan_path)
        or plan["anchor"] != frozen["manifest"]
        or plan["arm"] != fixed["arm"]
        or result["arm"] != fixed["arm"]
        or len(plan["batches"]) != fixed["batches"]
        or completed not in (4, 16)
        or completed > fixed["batches"]
        or [row["cursor"] for row in batches] != list(range(1, completed + 1))
        or result["milestones"].keys() != ({"0", "4"} if completed == 4 else {"0", "4", "16"})
    ):
        raise ValueError("Fixed-data receipt differs from the pinned plan")
    return frozen, result, plan


def summarize(gated_dir: Path, gated_plan: Path, ungated_dir: Path, ungated_plan: Path) -> dict:
    gated = load_run(gated_dir, gated_plan)
    ungated = load_run(ungated_dir, ungated_plan)
    runs = dict(zip(("GG", "UG"), (gated, ungated), strict=True))
    for arm, (_, result, _) in runs.items():
        if result["arm"] != arm:
            raise ValueError(f"Expected {arm} results")

    def comparison_inputs(frozen: dict, result: dict, plan: dict) -> tuple:
        return (
            {name: value for name, value in frozen.items() if name != "fixed_data"},
            {
                name: value
                for name, value in frozen["fixed_data"].items()
                if name not in ("arm", "plan_sha256")
            },
            {name: value for name, value in plan.items() if name != "arm"},
            [(row["policy_denominator"], row["archived_attempts"]) for row in result["batches"]],
        )

    if comparison_inputs(*gated) != comparison_inputs(*ungated):
        raise ValueError("Fixed-data arms differ in the runtime, anchor, or behavior sequence")

    baseline, gated_result, _ = gated
    milestones = {}
    for cursor in gated_result["milestones"]:
        probes = {
            arm: {"probe": result["milestones"][cursor]} for arm, (_, result, _) in runs.items()
        }
        gains = {arm: row["probe"]["utility"] for arm, row in probes.items()}
        milestones[cursor] = {
            "ce_gain": gains,
            "gated_minus_ungated_ce_gain": gains["GG"] - gains["UG"],
            "reference_ce_gain": {
                arm: row["probe"]["reference_utility"] for arm, row in probes.items()
            },
            "edit_forward_kl": {
                arm: row["probe"]["edit_forward_kl"] for arm, row in probes.items()
            },
            "verified_repairs": verified_repairs(baseline, probes),
        }
    by_arm = {}
    for arm, (_, result, _) in runs.items():
        rows = result["batches"]
        ratio_count = sum(row["active_student_ratio_count"] for row in rows)
        exits = sum(row["support_exits"] for row in rows)
        clipped = sum(row["clipped_ratio_count"] for row in rows)
        by_arm[arm] = {
            "optimizer_steps": sum(row["step"]["optimizer_step"] for row in rows),
            "active_student_ratios": ratio_count,
            "support_exits": exits,
            "clipped_ratios": clipped,
            "support_exit_fraction": exits / ratio_count if ratio_count else None,
            "clipped_fraction": clipped / ratio_count if ratio_count else None,
            "batches": rows,
        }
    return {
        "anchor": baseline["manifest"],
        "device": baseline["runtime"]["device"],
        "completed_batches": gated_result["completed_batches"],
        "archived_attempts": sum(row["archived_attempts"] for row in gated_result["batches"]),
        "arms": by_arm,
        "milestones": milestones,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gated", nargs=2, type=Path, required=True, metavar=("RESULT_DIR", "PLAN")
    )
    parser.add_argument(
        "--ungated", nargs=2, type=Path, required=True, metavar=("RESULT_DIR", "PLAN")
    )
    args = parser.parse_args()
    print(json.dumps(summarize(*args.gated, *args.ungated), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
