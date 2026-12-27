"""Resume the pinned portable trainer with lossless saved-activation offload."""

from __future__ import annotations

import argparse
import runpy
import subprocess
import sys
from functools import wraps
from pathlib import Path

import torch
from torch import Tensor

from selfplay_opsd.core import read_json
from selfplay_opsd.storage import CheckpointManager, atomic_json, file_hash
from selfplay_opsd.task19_policy import SharedPolicy
from selfplay_opsd.task19_train import Study

MINIMUM_OFFLOAD_BYTES = 16 * 1024 * 1024


class SavedActivations:
    def __init__(self) -> None:
        self.bytes = 0

    def pack(self, source: Tensor) -> tuple[torch.device, Tensor]:
        value = source.detach()
        size = value.numel() * value.element_size()
        if (
            source.is_cuda
            and source.is_contiguous()
            and source.is_floating_point()
            and not source.is_leaf
            and size >= MINIMUM_OFFLOAD_BYTES
        ):
            self.bytes += size
            value = value.cpu()
        return source.device, value

    def unpack(self, saved: tuple[torch.device, Tensor]) -> Tensor:
        device, value = saved
        return value.to(device)

    def hooks(self):
        return torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack)


def witness(groups):
    """Select one archived turn and retain its original four-episode reward group."""
    candidates = []
    for group_index, group in enumerate(groups):
        mixed_rewards = 0 < sum(episode.success for episode in group) < len(group)
        for row_index, episode in enumerate(group):
            for turn_index, turn in enumerate(episode.turns):
                length = len(turn.prompt) + len(turn.ids)
                if turn.ids and 2_048 <= length <= 6_000:
                    candidates.append(
                        (not mixed_rewards, length, group_index, row_index, turn_index)
                    )
    if not candidates:
        raise ValueError("The verified batch has no suitable saved-activation witness")
    _, length, group_index, row_index, turn_index = min(candidates)
    group = groups[group_index]
    turn = group[row_index].turns[turn_index]
    return [
        episode.model_copy(update={"turns": [turn] if index == row_index else []})
        for index, episode in enumerate(group)
    ], length


def qualify(arguments: list[str]) -> None:
    # These helpers are imported from the pinned checkout selected by main().
    from replay_batch import complete_groups, verified_snapshot

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--resume-sha256", required=True)
    parser.add_argument("--objective", choices=("B", "UG"), required=True)
    args, _ = parser.parse_known_args(arguments)
    manifest = read_json(args.manifest)
    cfg, _, _, _ = verified_snapshot(args.root, manifest)
    if file_hash(args.resume / "complete.json") != args.resume_sha256:
        raise ValueError("The recovery checkpoint marker differs")
    state, record = CheckpointManager.load(args.resume)
    batch = args.resume / record["batch"]["path"]
    if batch.parent != args.resume or file_hash(batch) != record["batch"]["sha256"]:
        raise ValueError("The recovery batch checksum differs")
    if (
        record["identity"]["execution"]["anchor"] != manifest["identity_sha256"]
        or record["identity"]["execution"]["objective"] != args.objective
        or record["episodes"] >= 512
    ):
        raise ValueError("Unexpected recovery checkpoint science identity")
    _, groups = complete_groups(read_json(batch))
    sample, tokens = witness(groups)
    policy = SharedPolicy(cfg)
    policy.restore(state["policy"])
    del state
    study = Study.__new__(Study)
    study.cfg, study.policy = cfg, policy

    def gradients(gated: bool, memory: SavedActivations | None):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.random.fork_rng(devices=[policy.device.index]):
            torch.manual_seed(29004)
            if memory is None:
                rl, aux, metrics = study.student_gradient(sample, gated=gated, use_sd=True)
            else:
                with memory.hooks():
                    rl, aux, metrics = study.student_gradient(sample, gated=gated, use_sd=True)
        peak = torch.cuda.max_memory_allocated()
        return [value.detach().cpu() for value in (*rl, *aux)], metrics, peak

    passes = {}
    for objective in ("gated", "ungated") if args.objective == "UG" else ("gated",):
        gated = objective == "gated"
        reference, old_metrics, old_peak = gradients(gated, None)
        memory = SavedActivations()
        recovered, new_metrics, new_peak = gradients(gated, memory)
        if (
            memory.bytes == 0
            or new_peak >= old_peak
            or old_metrics != new_metrics
            or any(
                not torch.equal(before, after)
                for before, after in zip(reference, recovered, strict=True)
            )
        ):
            raise ValueError(f"Saved-activation recovery failed the {objective} CUDA witness")
        if not any(bool(tensor.count_nonzero()) for tensor in recovered[len(policy.parameters) :]):
            raise ValueError(f"Recovery witness has zero {objective} auxiliary gradient")
        passes[objective] = dict(
            offloaded_bytes=memory.bytes,
            historical_peak_bytes=old_peak,
            recovery_peak_bytes=new_peak,
        )
    atomic_json(
        args.output.parent / "memory-recovery.json",
        dict(
            checkpoint_marker_sha256=args.resume_sha256,
            checkpoint_episodes=record["episodes"],
            checkpoint_iteration=record["iteration"],
            exact_student_components=True,
            witness_tokens=tokens,
            objective=args.objective,
            passes=passes,
            wrapper_sha256=file_hash(Path(__file__)),
        ),
    )
    print(f"CUDA recovery witness passed exact gradients at {tokens} tokens", flush=True)


def main() -> None:
    arguments = sys.argv[1:]
    check = arguments[0] == "--check"
    if check:
        arguments = arguments[1:]
    script = Path(arguments[0]).resolve(strict=True)
    if script.name != "run_portable_online.py":
        raise ValueError("The recovery wrapper requires the pinned portable trainer")
    sys.path.insert(0, str(script.parent))
    if check:
        qualify(arguments[1:])
        return
    # The witness runs separately so the actual restore gets fresh RNG and CUDA state.
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--check", *arguments], check=True
    )
    original = Study.student_gradient

    @wraps(original)
    def offloaded(study, *args, **kwargs):
        with SavedActivations().hooks():
            return original(study, *args, **kwargs)

    Study.student_gradient = offloaded
    sys.argv = arguments
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
