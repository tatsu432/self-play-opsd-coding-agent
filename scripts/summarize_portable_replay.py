"""Compare norm-matched updates from private, paired full-batch replay records."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.storage import file_hash


def verified_repairs(frozen: dict, selected: dict) -> dict | None:
    outcomes = {
        name: row["probe"]["verified_rollouts"]
        for name, row in selected.items()
        if row["probe"]["verified_rollouts"]
    }
    variants = frozen.get("verifier_selection", {}).get("variants", outcomes)
    if set(variants) != outcomes.keys():
        raise ValueError("Verifier branches differ from the frozen selection")
    if not outcomes:
        return None
    expected_tasks = set(frozen["verification_seeds"])

    scores = {}
    by_branch = {}
    families = None
    for name, rows in outcomes.items():
        tasks = {row["task"]: row["family"] for row in rows}
        if tasks.keys() != expected_tasks or len(tasks) != len(rows):
            raise ValueError("Verifier outcomes do not cover the paired panel exactly once")
        if any("seed" in row for row in rows) and any(
            row.get("seed") != frozen["verification_seeds"][row["task"]] for row in rows
        ):
            raise ValueError("Verifier outcomes used a different frozen sampling seed")
        if families is not None and tasks != families:
            raise ValueError("Verifier task family identities changed between branches")
        families = tasks
        by_branch[name] = {row["task"]: row["success"] for row in rows}
        scores[name] = {
            "attempts": len(rows),
            "verified": sum(row["success"] for row in rows),
            "attempts_with_invalid_calls": sum(row["invalid_calls"] > 0 for row in rows),
            "attempts_with_truncated_thinking": sum(row["truncated_thinking"] for row in rows),
            "accepted_edits": sum(row["accepted_edits"] for row in rows),
            "sampled_tokens": sum(row["tokens"] for row in rows),
            "termination": dict(Counter(row["termination"] for row in rows)),
            "verifier_status": dict(Counter(row["verifier"] for row in rows)),
        }
    paired = {}
    for a, b in (("GG", "UG"), ("GG", "baseline"), ("UG", "baseline"), ("RLSD", "GG")):
        if a in by_branch and b in by_branch:
            left, right = by_branch[a], by_branch[b]
            wins = sum(left[task] and not right[task] for task in expected_tasks)
            losses = sum(right[task] and not left[task] for task in expected_tasks)
            paired[f"{a}_vs_{b}"] = {
                "left_only": wins,
                "right_only": losses,
                "difference": wins - losses,
            }
    return {"branches": scores, "paired": paired}


def extended_controls(result: dict, selected: dict, gated_norm: float) -> dict:
    restored = {
        row["variant"]: row for row in result["rows"] if not row["fresh"] and row["proposer"]
    }
    gated_gain = selected["GG"]["probe"]["utility"]
    shuffled = {}
    for name in (f"shuffle{i}" for i in range(5)):
        row = restored[name]
        shuffled[name] = {"status": row["status"]}
        if row["status"] == "ok":
            vectors = row["vectors"]
            if not math.isclose(vectors["weighted"]["norm"], gated_norm, rel_tol=1e-6):
                raise ValueError(f"Auxiliary norm differs after matching {name}")
            shuffled[name].update(
                gated_minus_shuffle_ce_gain=gated_gain - row["probe"]["utility"],
                marginal_cosine=vectors["marginal"]["cosine_to_GG"],
                marginal_relative_difference=vectors["marginal"]["relative_difference"],
            )

    strata = {}
    for successes in range(5):
        groups = [group for group in result["groups"] if group["successes"] == successes]
        attempts = [attempt for group in groups for attempt in group["trajectories"]]
        omit = selected[f"omit_{successes}"] if groups else None
        strata[str(successes)] = {
            "groups": len(groups),
            "attempts": len(attempts),
            "attempts_with_invalid_calls": sum(row["invalid_calls"] > 0 for row in attempts),
            "attempts_with_truncated_thinking": sum(row["truncated_thinking"] for row in attempts),
            "gated_minus_omit_ce_gain": gated_gain - omit["probe"]["utility"] if omit else None,
        }

    rlsd_gain = selected["RLSD"]["probe"]["utility"]
    return {
        "shuffled": shuffled,
        "rlsd_minus_baseline_ce_gain": rlsd_gain - selected["baseline"]["probe"]["utility"],
        "rlsd_minus_gated_ce_gain": rlsd_gain - gated_gain,
        "reward_strata": strata,
    }


def summarize(directory: Path, manifest_path: Path) -> dict:
    frozen_path = directory / "frozen.json"
    result_path = directory / "diagnostics.json"
    frozen = read_json(frozen_path)
    result = read_json(result_path)
    manifest = read_json(manifest_path)
    identity = manifest["identity"]
    if (
        digest(frozen) != result["identity"]
        or digest(identity) != manifest["identity_sha256"]
        or frozen["manifest"] != manifest["identity_sha256"]
        or frozen["execution_scope"]["mode"] != "portable_exploratory"
    ):
        raise ValueError("Replay records and source snapshot do not match")
    selected = {}
    for row in result["rows"]:
        if row["fresh"] or not row["proposer"] or row["status"] != "ok":
            continue
        name = row["variant"]
        if name in selected:
            raise ValueError("Duplicate intervention")
        selected[name] = row
    primary = ("baseline", "GG", "UG", "UU", "GU", "fixed")
    if any(name not in selected for name in primary):
        raise ValueError("A required norm or direction contrast was undefined")
    gated = selected["GG"]
    ungated = selected["UG"]
    gated_vectors, ungated_vectors = gated["vectors"], ungated["vectors"]
    if not math.isclose(
        gated_vectors["weighted"]["norm"], ungated_vectors["weighted"]["norm"], rel_tol=1e-6
    ):
        raise ValueError("Auxiliary norms differ after matching")
    archived_step = result["archived"]
    reconstructed_step = gated["step"]
    sensitivity = []
    for condition in result["effects"]:
        options = {
            row["variant"]: row["probe"]["utility"]
            for row in result["rows"]
            if row["status"] == "ok"
            and row["fresh"] == condition["fresh"]
            and row["proposer"] == condition["proposer"]
        }
        sensitivity.append(
            {
                "fresh": condition["fresh"],
                "proposer": condition["proposer"],
                "gated_minus_matched_ungated": options["GG"] - options["UG"],
                "factorial": condition["factorial"],
            }
        )
    summary = {
        "method": manifest["method"],
        "seed": identity["seed"],
        "exposure": identity["exposure"],
        "device": frozen["runtime"]["device"],
        "device_evidence_sha256": frozen["execution_scope"]["diagnostic_sha256"],
        "probe": frozen["probe"],
        "probe_cohort": frozen["cohort"],
        "replay_identity": result["identity"],
        "replay_sha256": file_hash(result_path),
        "groups": len(result["groups"]),
        "episodes": sum(len(group["trajectories"]) for group in result["groups"]),
        "ungated_matched_coefficient": ungated["coefficient"],
        "matched_auxiliary_norm": gated_vectors["weighted"]["norm"],
        "marginal_cosine": ungated_vectors["marginal"]["cosine_to_GG"],
        "marginal_relative_difference": ungated_vectors["marginal"]["relative_difference"],
        "full_cosine": ungated_vectors["full"]["cosine_to_GG"],
        "full_relative_difference": ungated_vectors["full"]["relative_difference"],
        "nominal_gated_checkpoint_update": {
            "archived_norm": archived_step["update_norm"],
            "reconstructed_norm": reconstructed_step["update_norm"],
            "norm_error": reconstructed_step["update_norm"] - archived_step["update_norm"],
            "same_clipping_decision": archived_step["joint_clip"]
            == reconstructed_step["joint_clip"],
        },
        "probe_ce_gain": {name: selected[name]["probe"]["utility"] for name in primary},
        "gated_minus_matched_ungated_ce_gain": gated["probe"]["utility"]
        - ungated["probe"]["utility"],
        "auxiliary_decomposition": result["decomposition"],
        "probe_sensitivity": sensitivity,
        "runtime_measurements": result["runtime_measurements"],
    }
    if not frozen.get("core_only", True):
        summary["extended_controls"] = extended_controls(
            result, selected, gated_vectors["weighted"]["norm"]
        )
    behavior = verified_repairs(frozen, selected)
    if behavior is not None:
        summary["verified_repairs"] = behavior
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot", nargs=2, action="append", required=True, metavar=("RESULT_DIR", "MANIFEST")
    )
    args = parser.parse_args()
    rows = [summarize(Path(directory), Path(manifest)) for directory, manifest in args.snapshot]
    identities = {(row["method"], row["seed"], row["exposure"]) for row in rows}
    if len(identities) != len(rows):
        raise ValueError("Each scientific snapshot must appear once")
    common = {(row["device_evidence_sha256"], row["probe_cohort"], row["probe"]) for row in rows}
    if len(common) != 1:
        raise ValueError("Comparison requires the same pilot and prepared probe inputs")
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
