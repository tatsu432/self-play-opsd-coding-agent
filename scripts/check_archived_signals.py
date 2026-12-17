"""Independent Task 27 signal check from the archived successor traces, without a model."""

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from refinement_replay import archived_candidates, checked_repairs
from task27_experiment import token_summary

from selfplay_opsd.core import digest, read_json


def check(history: Path, evidence: dict) -> Iterator[dict]:
    info = evidence["identity"]
    record = read_json(history / "iterations" / f"{info['iteration']:06d}.json")
    if record["episodes"] != info["exposure"] or record["identity"] != info["checkpoint_identity"]:
        raise ValueError("Wrong archived evidence")
    candidates = sorted(
        archived_candidates(history, record), key=lambda row: digest([27, row["task"]])
    )
    errors = []
    for candidate, target in zip(candidates, evidence["rows"], strict=True):
        repairs = checked_repairs(candidate["repairs"], candidate["task"])
        if target["family"] != candidate["family"]:
            raise ValueError("Wrong candidate order")
        fingerprints = [digest(token_summary(repairs)) for _ in range(3)]
        if len(set(fingerprints + [digest(target["tokens"])])) != 1:
            raise ValueError("Teacher gaps or category labels changed")
        for repair in repairs:
            for turn in repair.turns:
                if turn.ids:
                    gap = torch.tensor(turn.teacher_logps) - torch.tensor(turn.frozen_student_logps)
                    errors.extend(gap.sigmoid().tolist())
        predicted = torch.tensor(errors)
        expected = torch.tensor(target["gate_weights"])
        if predicted.shape != expected.shape:
            raise ValueError("Token count changed")
        yield {"tokens": len(errors), "max_gate_error": float((predicted - expected).abs().max())}
        errors.clear()


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    print(json.dumps(list(check(args.history, read_json(args.evidence)))))
