"""Compare norm-matched updates from private, paired full-batch replay records."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.storage import file_hash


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
    if any(row["probe"]["verified_rollouts"] for row in (gated, ungated)):
        raise ValueError("This summary is for the likelihood-only comparison")
    return {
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
        "probe_ce_gain": {name: selected[name]["probe"]["utility"] for name in primary},
        "gated_minus_matched_ungated_ce_gain": gated["probe"]["utility"]
        - ungated["probe"]["utility"],
        "runtime_measurements": result["runtime_measurements"],
    }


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
