"""Reconstruct completed learning curves across verified and resumed segments."""

import argparse
import json
from pathlib import Path

from dispatch_panel import ARMS, endpoint, proof

from selfplay_opsd.core import digest, read_json


def summarize(root: Path, seed: int, arm: str) -> dict:
    final = endpoint(root, seed, arm)
    segments = []
    for cell in root.glob(f"online-b{seed}-{arm}-*"):
        if not (cell / "gpu-prepared").is_file():
            continue
        run = cell / (cell / "gpu-prepared").read_text().strip()
        results = run / "results"
        status = proof(results, "status")
        if not (results / "diagnostics.json").is_file():
            if status["exit_code"] and (run / "cleaned-at").exists():
                continue
            raise ValueError("Missing segment")
        data = proof(results, "diagnostics")
        frozen = proof(results, "frozen")
        if (
            data["identity"] != digest(frozen)
            or (frozen["method"], frozen["seed"]) != (arm, seed)
            or status["artifact_upload_failed"]
            or data["marker_sha256"] != data["durable_checkpoint"]["checkpoint_marker_sha256"]
        ):
            raise ValueError("Broken segment identity")
        if status["exit_code"]:
            recovery = read_json(run / "resumable-and-cleaned.json")
            if (
                recovery["exit_code"] != status["exit_code"]
                or recovery["last_committed_episodes"] != data["episodes"]
            ):
                raise ValueError("Unreconciled interrupted segment")
        elif not (run / "verified-and-cleaned").is_file():
            raise ValueError("Missing terminal receipt")
        segments.append(data)
    segments.sort(key=lambda s: s["start_iteration"])
    iteration = read_json(root / f"online-b{seed}-{arm}-first/manifest.json")["identity"][
        "iteration"
    ]
    episodes = 64
    points = []
    for segment in segments:
        if (
            iteration != segment["start_iteration"]
            or segment["identity"] != segments[0]["identity"]
        ):
            raise ValueError("Missing or duplicate segment")
        for update in segment["updates"]:
            iteration += 1
            episodes += update["batch_episodes"]
            if update["iteration"] != iteration or update["attempted_episodes"] != episodes:
                raise ValueError("Missing or duplicate update")
            timing = update["timing"]
            match = update.get("dynamic_norm_match", {})
            points.append(
                dict(
                    episodes=episodes,
                    batch_attempts=update["batch_episodes"],
                    verified_training=update["student"]["verified"],
                    seconds=timing["total"],
                    generation=timing["student_generation"],
                    teacher=timing["teacher_scoring"],
                    backward=timing["student_and_alignment_backward"]
                    + match.get("backward_seconds", 0),
                    tools_verifier=timing["tools"] + timing["verifier"],
                    update_norm=update["shared"]["update_norm"],
                    joint_clip=update["shared"]["joint_clip"],
                    support_exits=update["rl"]["support_exits"],
                    coefficient=match.get("coefficient"),
                    peak_bytes=update["gpu_peak_bytes"],
                )
            )
        if iteration != segment["iteration"] or episodes != segment["episodes"]:
            raise ValueError("Incomplete segment")
    if episodes != 512 or segments[-1]["marker_sha256"] != final["checkpoint_sha256"]:
        raise ValueError("Incomplete endpoint")
    return dict(arm=arm, seed=seed, learning_curve=points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(2026, 2030), required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            [summarize(args.root, seed, arm) for seed in args.seeds for arm in ARMS],
            indent=2,
            allow_nan=False,
        )
    )
