"""Screen a pinned vLLM runtime on archived training turns under a separate identity."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import median

VLLM = "0.34.0"


def digest(value) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def file_sha(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_report(destination: Path, report: dict) -> None:
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, allow_nan=False) + "\n")
    temporary.replace(destination)


def prepare(args) -> None:
    from benchmark_portable import inputs
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    from selfplay_opsd.task19 import MODEL, REVISION
    from selfplay_opsd.task19_policy import STUDENT_SAMPLING, TARGETS

    _, state, record, _, _, cases = inputs(args)
    state = state["policy"]
    fingerprint = hashlib.sha256()
    adapter = {}
    for name, tensor in zip(state["parameter_names"], state["shared"], strict=True):
        if (
            re.search(r"\.lora_[AB]\.shared\.weight$", name) is None
            or tensor.ndim != 2
            or str(tensor.dtype) != "torch.float32"
        ):
            raise ValueError("Unexpected shared adapter parameter")
        fingerprint.update(name.encode())
        fingerprint.update(tensor.contiguous().numpy().tobytes())
        adapter[name.replace(".shared.weight", ".weight")] = tensor.contiguous()
    if not adapter or fingerprint.hexdigest() != record["snapshot"]:
        raise ValueError("Archived adapter does not match the checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    stop = sorted(
        tokenizer.convert_tokens_to_ids(token) for token in ("<|im_end|>", "<|endoftext|>")
    )
    args.output.mkdir(mode=0o700, parents=True)
    weights = args.output / "adapter_model.safetensors"
    save_file(adapter, weights)
    config = {
        "base_model_name_or_path": MODEL,
        "revision": REVISION,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": list(TARGETS),
        "inference_mode": True,
    }
    adapter_config = args.output / "adapter_config.json"
    adapter_config.write_text(json.dumps(config) + "\n")
    workload = {
        "model": MODEL,
        "revision": REVISION,
        "checkpoint": args.marker,
        "batch": args.batch_sha256,
        "snapshot": record["snapshot"],
        "adapter_sha256": file_sha(weights),
        "adapter_config_sha256": file_sha(adapter_config),
        "requests": [asdict(case) for case in cases],
        "token_limit": args.tokens,
        "sampling": asdict(STUDENT_SAMPLING),
        "stop_token_ids": stop,
    }
    (args.output / "workload.json").write_text(json.dumps(workload) + "\n")


def trial(engine, adapter, workload: dict, width: int, requests: list[dict]) -> dict:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    stop = workload["stop_token_ids"]
    ids, logps = [], []
    started = time.perf_counter()
    for first in range(0, len(requests), width):
        rows = requests[first : first + width]
        outputs = engine.generate(
            [TokensPrompt(prompt_token_ids=row["prompt"]) for row in rows],
            [
                SamplingParams(
                    **workload["sampling"],
                    min_p=0.0,
                    repetition_penalty=1.0,
                    stop_token_ids=stop,
                    max_tokens=row["maximum"],
                    seed=row["seed"],
                    detokenize=False,
                    logprobs=1,
                )
                for row in rows
            ],
            lora_request=adapter,
            use_tqdm=False,
        )
        if len(outputs) != len(rows):
            raise ValueError("Incomplete generation batch")
        for result, request in zip(outputs, rows, strict=True):
            (completion,) = result.outputs
            tokens = list(completion.token_ids)
            values = [
                float(row[token].logprob)
                for token, row in zip(tokens, completion.logprobs, strict=True)
            ]
            if (
                not tokens
                or len(tokens) > request["maximum"]
                or not all(math.isfinite(value) and value <= 0 for value in values)
                or any(token in stop for token in tokens[:-1])
                or (len(tokens) < request["maximum"] and tokens[-1] not in stop)
            ):
                raise ValueError("Incomplete stop or sampled behavior evidence")
            ids.append(tokens)
            logps.append(values)
    elapsed = time.perf_counter() - started
    tokens_generated = sum(map(len, ids))
    return {
        "seconds": elapsed,
        "tokens": tokens_generated,
        "tokens_per_second": tokens_generated / elapsed,
        "sample_digests": {
            "ids": digest(ids),
            "behavior": digest(logps),
            "stopping": digest([tokens[-1] in stop for tokens in ids]),
        },
    }


def run(args) -> None:
    import torch
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    if version("vllm") != VLLM or torch.cuda.device_count() != 1:
        raise ValueError("The screen requires the pinned vLLM release and one CUDA GPU")
    workload = json.loads((args.input / "workload.json").read_text())
    if (
        args.model.name != workload["revision"]
        or not (args.model / "config.json").is_file()
        or file_sha(args.input / "adapter_model.safetensors") != workload["adapter_sha256"]
        or file_sha(args.input / "adapter_config.json") != workload["adapter_config_sha256"]
    ):
        raise ValueError("Unpinned model path or altered adapter")
    widths = sorted(set(args.batch_sizes))
    requests = workload["requests"] * max(widths)
    config = {
        "model": str(args.model),
        "dtype": args.dtype,
        "language_model_only": True,
        "enable_lora": True,
        "max_lora_rank": 32,
        "max_loras": 1,
        "generation_config": "vllm",
        "logprobs_mode": "processed_logprobs",
        "gdn_prefill_backend": "triton",
        "enable_prefix_caching": args.prefix_cache,
        "trust_remote_code": False,
        "gpu_memory_utilization": 0.85,
        "max_model_len": 9216,
        "max_num_seqs": max(widths),
    }
    if max(len(row["prompt"]) + row["maximum"] for row in requests) > config["max_model_len"]:
        raise ValueError("Archived context is outside the configured memory envelope")
    args.output.mkdir(mode=0o700, parents=True)
    destination = args.output / "benchmark.json"
    results = {
        "engine": "vllm-development-only",
        "phase": "startup",
        "vllm": VLLM,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "source_sha256": file_sha(Path(__file__)),
        "workload_sha256": file_sha(args.input / "workload.json"),
        "checkpoint": workload["checkpoint"],
        "batch": workload["batch"],
        "config": config,
        "rows": {width: {"timed": []} for width in widths},
    }
    save_report(destination, results)
    try:
        started = time.perf_counter()
        engine = LLM(**config)
        adapter = LoRARequest(workload["snapshot"], 1, str(args.input))
        results.update(phase="timing", cold_seconds=time.perf_counter() - started)
        for repeat in range(4):
            order = widths if repeat % 2 == 0 else reversed(widths)
            for width in order:
                observation = trial(engine, adapter, workload, width, requests)
                cell = results["rows"][width]
                if repeat == 0:
                    cell["warmup"] = observation
                else:
                    cell["timed"].append(observation)
                    cell["median_tokens_per_second"] = median(
                        row["tokens_per_second"] for row in cell["timed"]
                    )
                save_report(destination, results)
    except Exception as exc:
        results["failure"] = type(exc).__name__
        save_report(destination, results)
        raise
    results["phase"] = "complete"
    save_report(destination, results)


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    export = subcommands.add_parser("prepare")
    for name in ("root", "control", "output"):
        export.add_argument(f"--{name}", type=Path, required=True)
    export.add_argument("--marker", required=True)
    export.add_argument("--batch-sha256", required=True)
    export.add_argument("--tokens", type=int, choices=(128, 256, 512), default=256)
    benchmark = subcommands.add_parser("run")
    for name in ("input", "model", "output"):
        benchmark.add_argument(f"--{name}", type=Path, required=True)
    benchmark.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    benchmark.add_argument(
        "--batch-sizes", nargs="+", type=int, choices=(1, 2, 4, 8), default=[1, 2, 4, 8]
    )
    benchmark.add_argument("--prefix-cache", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
