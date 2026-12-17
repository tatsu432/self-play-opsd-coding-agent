"""CPU-only integrity and AdamW recovery test on a trusted, pinned Task 27 snapshot."""

from __future__ import annotations

import argparse
import random
import statistics
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from refinement_replay import archived_candidates
from task28_experiment import zero_adam

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.storage import CheckpointManager, file_hash
from selfplay_opsd.task19_policy import SharedPolicy
from selfplay_opsd.task21 import PdbRepository, Task21Control


def check(path: Path, manifest: dict, config: Path, data: Path, history: Path, utility: dict):
    info = manifest["identity"]
    if digest(info) != manifest["identity_sha256"] or file_hash(config) != info["control_sha256"]:
        raise ValueError("Wrong frozen manifest or control")
    cfg = Task21Control.read(config)
    identity = info["checkpoint_identity"]
    if (
        identity["science"] != cfg.science
        or PdbRepository(data).hash != identity["data"]
        or cfg.seed != info["seed"]
        or file_hash(path / "complete.json") != info["checkpoint_sha256"]
        or utility["identity"]["checkpoint_sha256"] != info["checkpoint_sha256"]
    ):
        raise ValueError("Wrong snapshot, data, seed or utility lineage")
    if not {"metadata.json", "state.pt"} <= read_json(path / "complete.json")["files"].keys():
        raise ValueError("Unpinned checkpoint payload")
    state, record = CheckpointManager.load(path)
    if (
        record["identity"] != identity
        or record["episodes"] != info["exposure"]
        or record["iteration"] != info["iteration"]
    ):
        raise ValueError("Wrong checkpoint coordinates")
    candidates = archived_candidates(history, record)
    if not candidates:
        raise ValueError("No archived successor")
    rng = state["rng"]
    random.Random().setstate(rng["python"])
    np.random.RandomState().set_state(rng["numpy"])
    torch.Generator().set_state(rng["torch"])
    if len(rng["cuda"]) != 1 or not rng["cuda"][0].numel():
        raise ValueError("Expected single-device CUDA RNG")
    policy = SharedPolicy.__new__(SharedPolicy)
    saved = state["policy"]
    policy.parameters = [torch.nn.Parameter(t.clone()) for t in saved["shared"]]
    policy.named_parameters = list(zip(saved["parameter_names"], policy.parameters, strict=True))
    policy.optimizer = torch.optim.AdamW(
        policy.parameters, lr=cfg.learning_rate, weight_decay=0, eps=1e-8
    )
    if len(saved["optimizer"]["state"]) != len(policy.parameters):
        raise ValueError("Missing optimizer slots")
    observed = []
    for _ in range(3):
        policy.restore(deepcopy(saved))
        if policy.version() != record["snapshot"]:
            raise ValueError("Adapter integrity error")
        observed.append(zero_adam(SimpleNamespace(policy=policy)))
    # CPU and CUDA implementations may differ in FP32. Record that difference separately.
    baseline = statistics.median(observed)
    tolerance = max(observed) - min(observed)
    target = utility["controls"]["zero_adam_displacement"]
    return {
        "snapshot": record["snapshot"],
        "candidates": len(candidates),
        "cuda_rng_loaded_only": True,
        "optimizer_slots": len(policy.parameters),
        "repeats": observed,
        "repeat_range": tolerance,
        "archived": target,
        "absolute_error": abs(baseline - target),
        "within_repeat_range": abs(baseline - target) <= tolerance,
    }


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("path", "manifest", "config", "data", "history", "utility"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(
        json.dumps(
            check(
                args.path,
                read_json(args.manifest),
                args.config,
                args.data,
                args.history,
                read_json(args.utility),
            ),
            allow_nan=False,
        )
    )
