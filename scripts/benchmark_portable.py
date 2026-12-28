"""CUDA comparison on pinned training traces or development repairs. Never loads the panel."""

from __future__ import annotations

import argparse
import copy
import hashlib
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import median, quantiles
from threading import Lock

import torch
from qualify_portable_training import state_digest
from replay_batch import complete_groups
from task19_experiment import execution_identity
from task23_experiment import check_canary

from selfplay_opsd.accelerated import (
    BufferedPolicy,
    IndependentStreams,
    Request,
    TurnScheduler,
    capacity,
    compiler_arithmetic_environment,
)
from selfplay_opsd.core import digest, keyed_seed, read_json
from selfplay_opsd.mechanism import FLOOR, plus
from selfplay_opsd.pdb_verifier import PdbEnvironment
from selfplay_opsd.portable_study import MatchedUngatedStudy, SharedGradientStudy
from selfplay_opsd.sandbox import SandboxBackend
from selfplay_opsd.storage import CheckpointManager, atomic_json, file_hash, restore_rng
from selfplay_opsd.task19_policy import STUDENT_SAMPLING, SharedPolicy
from selfplay_opsd.task19_rollout import repair
from selfplay_opsd.task19_train import add_gradient, joint_step, norm
from selfplay_opsd.task21 import PdbRepository, Task21Control


def inputs(args):
    checkpoint = args.root / "resume"
    if file_hash(checkpoint / "complete.json") != args.marker:
        raise ValueError("Unpinned checkpoint")
    state, record = CheckpointManager.load(checkpoint)
    cfg = Task21Control.read(args.control)
    lineage = record["identity"]
    cfg = cfg.model_copy(update={"study": lineage["study"]})
    name = f"{record['iteration'] + 1:06d}.json"
    after = read_json(args.root / "iterations" / name)
    path = args.root / "batches" / name
    batch = read_json(path)
    if (
        lineage["arm"] != "B"
        or cfg.science != lineage["science"]
        or cfg.precision != "float32"
        or after["identity"] != lineage
        or after["iteration"] != record["iteration"] + 1
        or after["batch"] != {"path": name, "sha256": args.batch_sha256}
        or file_hash(path) != args.batch_sha256
        or batch["policy"] != record["snapshot"]
        or after["episodes"] - record["episodes"] != 4 * len(batch["repairs"])
    ):
        raise ValueError("Incompatible training checkpoint and successor")
    proposals, groups = complete_groups(batch)
    turns = sorted(
        (
            (len(t.prompt) + len(t.ids), r.seed, i, t)
            for group in groups
            for r in group
            for i, t in enumerate(r.turns)
            if t.ids
        ),
        key=lambda x: x[0],
    )
    requests = []
    for index in [0, len(turns) // 2, -1]:
        _, seed, turn_index, turn = turns[index]
        requests.append(
            Request(
                turn.prompt,
                min(args.tokens, len(turn.ids)),
                keyed_seed(seed, "turn", turn_index),
                True,
            )
        )
    return cfg, state, record, proposals, groups, requests


def tensor_digest(params):
    h = hashlib.sha256()
    for tensor in params:
        h.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def replay_update(policy, cfg, proposals, groups, engine):
    cls = MatchedUngatedStudy if engine == "baseline" else SharedGradientStudy
    study = cls.__new__(cls)
    study.cfg, study.policy, study.mode, study.arm = cfg, policy, "shared", "B"
    study.recompute_auxiliary = engine == "recompute"
    totals = [study.zeros() for _ in range(3)]
    exits = clipped = 0
    matched_groups = []
    component_events = {"forward": [], "backward": []}

    def instrument(fn, key):
        def call(*args, **kwargs):
            start = event()
            result = fn(*args, **kwargs)
            component_events[key].append((start, event()))
            return result

        return call

    original = policy.score
    policy.score = instrument(original, "forward")
    study.accumulate = instrument(study.accumulate, "backward")
    try:
        for episodes in groups:
            rl, g, u, metrics = study.components(episodes)
            for target, source in zip(totals, (rl, g, u), strict=True):
                add_gradient(target, source, 1 / len(groups))
            exits += metrics["ratio"].count(0.0)
            clipped += metrics["clipped"]
            # Online UG retains the RL and ungated components until the
            # complete batch coefficient is known.
            matched_groups.append((rl, u))
            del g
        rl, g, u = totals
        gn, un = norm(g), norm(u)
        coefficient = cfg.sd_scale * (gn / un if un > FLOOR else 0.0)
        proposer, _ = study.proposer_gradient(proposals)
    finally:
        policy.score = original
    start = event()
    step = joint_step(policy, plus(rl, u, coefficient), proposer, cfg.proposer_scale, cfg.grad_clip)
    end = event()
    end.synchronize()
    return dict(
        episodes=sum(map(len, groups)),
        optimizer_ms=start.elapsed_time(end),
        component_ms={
            key: sum(a.elapsed_time(b) for a, b in events)
            for key, events in component_events.items()
        },
        evidence=dict(
            components=[tensor_digest(t) for t in (*totals, proposer)],
            adapter=policy.version(),
            optimizer=state_digest(policy.optimizer.state_dict()),
            step=step,
            coefficient=coefficient,
            support_exits=exits,
            clipped=clipped,
        ),
    )


def event():
    value = torch.cuda.Event(enable_timing=True)
    value.record()
    return value


def sample_drift(reference, candidate):
    """Compare probabilities only while tokens share the same conditioning prefix."""
    deltas = []
    token_matches = 0
    stop_matches = 0
    first_divergences = []
    for old, new in zip(reference, candidate, strict=True):
        token_matches += old.ids == new.ids
        stop_matches += old.stopped == new.stopped
        common = 0
        for before, after, previous_lp, current_lp in zip(
            old.ids, new.ids, old.logps, new.logps, strict=False
        ):
            if before != after:
                break
            deltas.append(abs(previous_lp - current_lp))
            common += 1
        if old.ids != new.ids:
            first_divergences.append(common)
    return {
        "requests": len(reference),
        "matching_token_sequences": token_matches,
        "matching_stop_flags": stop_matches,
        "earliest_token_divergence": min(first_divergences, default=None),
        "matched_prefix_tokens": len(deltas),
        "median_abs_logp_delta": median(deltas) if deltas else None,
        "p95_abs_logp_delta": quantiles(deltas, n=20, method="inclusive")[-1]
        if len(deltas) > 1
        else max(deltas, default=None),
        "max_abs_logp_delta": max(deltas, default=None),
    }


def generate(policy, requests, engine, size, reference=None):
    samples = []
    prefill = []
    decode = []
    for i in range(0, len(requests), size):
        batch = requests[i : i + size]
        ticks = [event()]
        if engine == "baseline":
            (r,) = batch
            original = policy._last

            def observe(*args, original=original, ticks=ticks, r=r, **kwargs):
                # Entering the next forward means the previous token was sampled.
                if args[1] >= len(r.prompt):
                    ticks.append(event())
                return original(*args, **kwargs)

            policy._last = observe
            try:
                samples.append(
                    SharedPolicy.generate(
                        policy,
                        r.prompt,
                        r.maximum,
                        r.seed,
                        thinking=True,
                        sampling=STUDENT_SAMPLING,
                        cached=True,
                    )
                )
                ticks.append(event())
            finally:
                policy._last = original
        else:
            policy.observe = lambda _, ticks=ticks: ticks.append(event())
            try:
                samples.extend(policy.batch(batch, STUDENT_SAMPLING))
            finally:
                policy.observe = None
        ticks[-1].synchronize()
        prefill.append(ticks[0].elapsed_time(ticks[1]))
        decode.extend(a.elapsed_time(b) for a, b in zip(ticks[1:-1], ticks[2:], strict=True))
    drift = None
    if reference is not None:
        if not reference and engine == "baseline":
            reference.extend(samples)
        if reference:
            drift = sample_drift(reference, samples)
    return dict(
        drift=drift,
        tokens=sum(len(s.ids) for s in samples),
        ttft_ms=median(prefill),
        decode_ms=sum(decode),
        prefill_ms=sum(prefill),
        inter_token_ms=median(decode) if decode else None,
        evidence=digest([asdict(s) for s in samples]),
        sample_digests={
            "ids": digest([s.ids for s in samples]),
            "behavior": digest([s.logps for s in samples]),
            "stopping": digest([s.stopped for s in samples]),
        },
    )


def repair_batch_ready(size: int, cases: int, bytes_per_token: int) -> bool:
    return size == 1 or (size <= cases and bytes_per_token > 0)


def dev_repairs(policy, cfg, cases, worker, size, memory, *, independent_streams=False):
    scheduler = (
        TurnScheduler(policy, size, memory) if size > 1 and not independent_streams else None
    )
    streamed = IndependentStreams(policy, memory) if independent_streams else None
    execute = worker.execute
    if streamed:
        # Slurm provisions a separate execution step per verifier request.
        worker_lock = Lock()

        def queued_execute(*args, **kwargs):
            with worker_lock:
                return execute(*args, **kwargs)

        worker.execute = queued_execute

    def attempt(pair):
        task, oracle = pair
        events = []
        result = repair(
            streamed or scheduler or policy,
            worker,
            cfg,
            task,
            oracle,
            keyed_seed(29001, task.task_id),
            environment=PdbEnvironment,
            record_turn=events.append,
        )
        data = result.model_dump(exclude={"timings"})
        return data, [(e["call"], e["result"]) for e in events], result.timings

    try:
        if scheduler or streamed:
            with ThreadPoolExecutor(max_workers=size) as pool:
                outputs = list(pool.map(attempt, cases))
        else:
            outputs = list(map(attempt, cases))
    finally:
        if scheduler:
            scheduler.close()
        if streamed:
            worker.execute = execute
    return dict(
        episodes=len(outputs),
        concurrent_turns=streamed.peak_active_turns if streamed else None,
        verified=sum(row["success"] for row, _, _ in outputs),
        tokens=sum(len(turn["ids"]) for row, _, _ in outputs for turn in row["turns"]),
        timings={
            key: sum(t[key] for _, _, t in outputs) for key in ("generation", "tool", "verifier")
        },
        evidence=digest([(row, events) for row, events, _ in outputs]),
    )


def measured(work):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    start = time.perf_counter()
    before = event()
    row = work()
    after = event()
    after.synchronize()
    seconds = time.perf_counter() - start
    row.update(
        seconds=seconds,
        gpu_elapsed_ms=before.elapsed_time(after),
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        incremental_bytes=torch.cuda.max_memory_allocated() - resident,
    )
    if "tokens" in row:
        row["tokens_per_second"] = row["tokens"] / seconds
    for metric in ("episodes", "verified", "tokens"):
        if metric in row:
            row[metric + "_per_hour"] = row[metric] * 3600 / seconds
    return row


def profile(policy, request, engine):
    probe = Request(request.prompt, min(8, request.maximum), request.seed, True)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as trace:
        generate(policy, [probe], engine, 1)
    return {
        e.key: dict(count=e.count, cpu_us=e.self_cpu_time_total)
        for e in trace.key_averages()
        if any(
            s in e.key.lower()
            for s in ("launchkernel", "synchronize", "memcpy", "_local_scalar_dense")
        )
    }


def run(args):
    os.umask(0o077)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    began = time.perf_counter()
    cfg, state, record, proposals, groups, requests = inputs(args)
    if args.verify_inputs:
        print(
            f"Verified {len(groups)} training groups, prompt lengths {[len(r.prompt) for r in requests]}"
        )
        return
    runtime = execution_identity()
    packages = Path(__file__).resolve().parents[1] / "src/selfplay_opsd"
    receipt = dict(
        runtime=runtime,
        device=str(torch.cuda.get_device_properties(0)),
        cuda=torch.version.cuda,
        compiler_arithmetic=compiler_arithmetic_environment()
        if "compile" in args.engines
        else None,
        workload=args.workload,
        marker=args.marker,
        batch=args.batch_sha256,
        precision=cfg.precision,
        config=vars(args)
        | {
            "root": str(args.root),
            "control": str(args.control),
            "output": str(args.output),
            "data": str(args.data),
        },
        sources={
            p.name: file_hash(p)
            for p in (Path(__file__), packages / "accelerated.py", packages / "portable_study.py")
        },
        prompts=[len(r.prompt) for r in requests],
        longest_archived_context=max(
            len(turn.prompt) + len(turn.ids)
            for group in groups
            for episode in group
            for turn in episode.turns
        ),
        rows=[],
        promoted=False,
    )
    policy = BufferedPolicy(cfg)

    def reset():
        policy.restore(copy.deepcopy(state["policy"]))
        restore_rng(state["rng"])
        if policy.version() != record["snapshot"]:
            raise ValueError("Adapter restore failed")

    reset()
    receipt["cold_seconds"] = time.perf_counter() - began
    if args.workload == "repair":
        repo = PdbRepository(args.data)
        worker = SandboxBackend(
            cfg.sandbox.model_copy(update={"remote_url": os.environ["SELFPLAY_WORKER_URL"]})
        )
        worker.preflight()
        if (
            repo.hash != record["identity"]["data"]
            or worker.identity() != record["identity"]["worker"]
        ):
            raise ValueError("Wrong development data or worker")
        check_canary(worker, repo)
        cases = repo.tasks("dev_monitor")
        cases.sort(key=lambda pair: len(pair[0].initial_source))
        cases = [cases[i] for i in (0, len(cases) // 2, -1)]
    sizes = sorted(set([1, *args.batch_sizes])) if args.workload != "update" else [1]
    # Every variant sees the same requests, including the final short batch.
    workload = requests * max(sizes)
    reference_samples = []
    output = args.output / "benchmark.json"
    atomic_json(output, receipt)
    command = [
        "nvidia-smi",
        "--query-gpu=timestamp,utilization.gpu,memory.used",
        "--format=csv,noheader,nounits",
        "-l",
        "1",
    ]
    with (args.output / "gpu.csv").open("x") as log:
        observer = subprocess.Popen(command, stdout=log)
        try:
            for engine in args.engines:
                if engine == "compile":
                    policy.compile_decode()
                else:
                    policy.compiled_step = None
                policy.cuda_graph = engine == "graph"
                print(f"Benchmarking {args.workload} with {engine}", flush=True)
                if args.profile and args.workload == "generation":
                    receipt.setdefault("profiles", {})[engine] = profile(
                        policy, requests[0], engine
                    )
                per_token = 0
                engine_sizes = [1] if engine in {"baseline", "graph"} else sizes
                if engine == "streams":
                    engine_sizes = [size for size in sizes if size > 1]
                if engine == "compile" and args.compile_batch_size is not None:
                    engine_sizes = [args.compile_batch_size]
                for size in engine_sizes:
                    row = dict(engine=engine, batch_size=size, timed=[])
                    receipt["rows"].append(row)
                    if args.workload == "repair" and not repair_batch_ready(
                        size, len(cases), args.bytes_per_token
                    ):
                        row["skipped"] = "requires measured memory and enough distinct repairs"
                        continue
                    if size > 1 and args.workload == "generation":
                        free = (
                            torch.cuda.mem_get_info()[0]
                            + torch.cuda.memory_reserved()
                            - torch.cuda.memory_allocated()
                        )
                        large = max(requests, key=lambda r: len(r.prompt) + r.maximum)
                        if capacity([large] * size, size, free, per_token) < size:
                            row["skipped"] = "insufficient estimated headroom"
                            continue

                    def work(engine=engine, size=size):
                        if args.workload == "generation":
                            return generate(policy, workload, engine, size, reference_samples)
                        if args.workload == "repair":
                            if engine == "baseline":
                                policy.generate = SharedPolicy.generate.__get__(policy)
                            try:
                                return dev_repairs(
                                    policy,
                                    cfg,
                                    cases,
                                    worker,
                                    size,
                                    args.bytes_per_token,
                                    independent_streams=engine == "streams",
                                )
                            finally:
                                if engine == "baseline":
                                    del policy.generate
                        return replay_update(policy, cfg, proposals, groups, engine)

                    try:
                        for trial in range(1 + args.timed_repeats):
                            if args.workload == "update":
                                reset()
                            observation = measured(work)
                            if not trial:
                                row["warmup"] = observation
                                per_token = max(
                                    1,
                                    observation["incremental_bytes"]
                                    // (size * max(len(r.prompt) + r.maximum for r in requests)),
                                )
                            else:
                                row["timed"].append(observation)
                            atomic_json(output, receipt)
                            print(
                                f"{engine} batch {size} trial {trial}: {observation['seconds']:.2f} seconds",
                                flush=True,
                            )
                    except torch.cuda.OutOfMemoryError:
                        row["oom"] = True
                        atomic_json(output, receipt)
                        break
                    except Exception as error:
                        # Preserve the failure in the private receipt before the host terminates.
                        row["failure"] = {
                            "type": type(error).__name__,
                            "message": str(error)[:1000],
                        }
                        atomic_json(output, receipt)
                        raise
                    row["median_seconds"] = median(r["seconds"] for r in row["timed"])
                    row["median_peak_allocated"] = median(r["peak_allocated"] for r in row["timed"])
                    baseline = receipt["rows"][0]
                    if baseline["engine"] == "baseline" and "median_seconds" in baseline:
                        row["speedup"] = baseline["median_seconds"] / row["median_seconds"]
                        row["matches"] = all(
                            r["evidence"] == baseline["timed"][0]["evidence"]
                            for r in baseline["timed"] + row["timed"]
                        )
                        row["passes_workload"] = (
                            args.timed_repeats == 3 and row["matches"] and row["speedup"] >= 1.1
                        )
                    atomic_json(output, receipt)
        finally:
            observer.terminate()
            observer.wait(timeout=10)
            atomic_json(output, receipt)
    if not any(row["timed"] for row in receipt["rows"]):
        raise ValueError("No benchmark variant produced a timed observation")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "control", "output"):
        cli.add_argument("--" + arg, required=True, type=Path)
    cli.add_argument("--marker", required=True)
    cli.add_argument("--batch-sha256", required=True)
    cli.add_argument("--data", type=Path)
    cli.add_argument("--workload", choices=["generation", "repair", "update"], default="generation")
    cli.add_argument(
        "--engines",
        nargs="+",
        choices=["baseline", "buffered", "compile", "graph", "recompute", "streams"],
        default=["baseline", "buffered"],
    )
    cli.add_argument("--tokens", type=int, default=64)
    cli.add_argument(
        "--timed-repeats",
        type=int,
        choices=[1, 2, 3],
        default=3,
        help="Collect missing timed observations in a reconciled benchmark continuation",
    )
    cli.add_argument(
        "--bytes-per-token",
        type=int,
        default=0,
        help="Measured memory bound for concurrent repairs",
    )
    cli.add_argument(
        "--batch-sizes", nargs="+", type=int, choices=[1, 2, 4, 8], default=[1, 2, 4, 8]
    )
    cli.add_argument("--profile", action="store_true")
    cli.add_argument(
        "--compile-batch-size",
        type=int,
        choices=[1, 2, 4, 8],
        help="Limit the compile comparison to one batch size",
    )
    cli.add_argument("--verify-inputs", action="store_true")
    args = cli.parse_args()
    if ({"compile", "graph"}.intersection(args.engines) and args.workload == "update") or (
        "recompute" in args.engines and args.workload != "update"
    ):
        cli.error("Compile applies to decoding and recompute applies to updates")
    if "streams" in args.engines and (
        args.workload != "repair" or args.bytes_per_token < 1 or max(args.batch_sizes) < 2
    ):
        cli.error("Independent CUDA streams require concurrent repairs and a measured memory bound")
    if args.compile_batch_size is not None and (
        "compile" not in args.engines or args.compile_batch_size not in {1, *args.batch_sizes}
    ):
        cli.error("Choose a compile batch size that is present in the workload")
    if not 1 <= args.tokens <= 4096 or (args.workload == "repair" and not args.data):
        cli.error("Use 1–4096 tokens and supply --data for repairs")
    run(args)
