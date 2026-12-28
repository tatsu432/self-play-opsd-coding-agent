"""Experimental FP32 generation. No cache survives a call or an optimizer step."""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Condition, Lock, local

import torch
from torch import Tensor

from selfplay_opsd.sandbox import SandboxBackend
from selfplay_opsd.task19_policy import (
    Sample,
    Sampling,
    SharedPolicy,
    sampling_distribution,
    visibility,
)


def compiler_arithmetic_environment() -> dict[str, str | None]:
    """Record the arithmetic overrides that can change compiled sample probabilities."""
    names = (
        "TRITON_DEFAULT_FP_FUSION",
        "TRITON_F32_DEFAULT",
        "TORCHINDUCTOR_EMULATE_DIVISION_ROUNDING",
        "TORCHINDUCTOR_ONLINE_SOFTMAX",
        "TORCHINDUCTOR_SPLIT_REDUCTIONS",
        "TORCHINDUCTOR_USE_FAST_MATH",
    )
    return {name: os.environ.get(name) for name in names}


@dataclass(frozen=True)
class Request:
    prompt: list[int]
    maximum: int
    seed: int
    thinking: bool


def capacity(requests: list[Request], limit: int, free: int, bytes_per_token: int) -> int:
    """Bound padded prefill from a measured high-water mark, leaving 25% headroom."""
    if limit < 1 or bytes_per_token < 1:
        raise ValueError("Invalid concurrency or memory estimate")
    longest = 0
    for i, r in enumerate(requests[:limit], 1):
        longest = max(longest, len(r.prompt) + r.maximum)
        if longest * i * bytes_per_token > free * 0.75:
            return i - 1
    return min(limit, len(requests))


def graph_cache_state(cache) -> list[tuple[Tensor, Tensor]]:
    """Save device tensors without replacing objects referenced by a captured graph."""
    state = []
    for layer in cache.layers:
        names = (
            ("conv_states", "recurrent_states")
            if hasattr(layer, "conv_states")
            else ("keys", "values", "cumulative_length")
        )
        for name in names:
            value = getattr(layer, name, None)
            if not isinstance(value, Tensor) or value.device.type != "cuda":
                raise RuntimeError(f"Unsupported static CUDA cache tensor: {name}")
            state.append((value, value.clone()))
    return state


class CapturedDecode:
    """Own a static cache and replay one CUDA generation step within one turn."""

    def __init__(self, step, tokens: Tensor, positions: Tensor, cache):
        self.tokens = tokens.clone()
        self.positions = positions.clone()
        state = graph_cache_state(cache)
        main = torch.cuda.current_stream(tokens.device)
        side = torch.cuda.Stream(device=tokens.device)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            # Initialize lazy backend resources outside capture, then restore the prompt.
            step(self.tokens, self.positions, None, cache, True)
            for target, original in state:
                target.copy_(original)
        main.wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.logits, captured_cache = step(self.tokens, self.positions, None, cache, True)
        if captured_cache is not cache:
            raise RuntimeError("Captured decoding replaced the static cache")
        for target, original in state:
            target.copy_(original)

    def __call__(self, tokens: Tensor, positions: Tensor) -> Tensor:
        self.tokens.copy_(tokens)
        self.positions.copy_(positions)
        self.graph.replay()
        return self.logits


class BufferedPolicy(SharedPolicy):
    """Batch one uses the original unpadded computation. Larger batches are experimental."""

    interval = 8
    observe: Callable[[int], None] | None = None
    compiled_step: Callable | None = None
    cuda_graph: bool = False

    def compile_decode(self) -> None:
        self.compiled_step = torch.compile(self._step, dynamic=True, fullgraph=False)

    def _step(self, ids: Tensor, positions: Tensor, mask: Tensor | None, past, cached: bool):
        output = self.base.model(
            input_ids=ids,
            position_ids=positions,
            attention_mask=mask,
            past_key_values=past,
            use_cache=cached,
        )
        return self.base.lm_head(output.last_hidden_state[:, -1]), output.past_key_values

    def generate(
        self,
        prompt: list[int],
        maximum: int,
        seed: int,
        *,
        thinking: bool,
        sampling: Sampling,
        cached: bool,
    ) -> Sample:
        return self.batch([Request(prompt, maximum, seed, thinking)], sampling, cached=cached)[0]

    @torch.inference_mode()
    def batch(
        self, requests: list[Request], sampling: Sampling, *, cached: bool = True
    ) -> list[Sample]:
        if not requests:
            return []
        if self.interval < 1 or any(not r.prompt or r.maximum < 0 for r in requests):
            raise ValueError("Invalid generation request")
        self.model.eval()
        generators = [torch.Generator(device=self.device).manual_seed(r.seed) for r in requests]
        width = max(len(r.prompt) for r in requests)
        maximum = max(r.maximum for r in requests)
        size = len(requests)
        # Keep all layers of the native hybrid cache, including convolution and recurrent state.
        # No rows move between slots, even when another row reaches EOS.
        tokens = torch.empty((size, width + maximum), device=self.device, dtype=torch.long)
        pads = [width - len(r.prompt) for r in requests]
        tokens[:, :width] = torch.tensor(
            [[0] * n + r.prompt for n, r in zip(pads, requests, strict=True)], device=self.device
        )
        pos = torch.arange(width + maximum, device=self.device).unsqueeze(0)
        mask = None
        if any(pads):
            pos = pos - torch.tensor(pads, device=self.device)[:, None]
            mask = (pos >= 0).long()
            pos = pos.clamp_min_(0)
        elif size > 1:
            pos = pos.expand(size, -1)
        values = torch.empty((size, maximum), device=self.device, dtype=torch.float32)
        stops = torch.zeros((size, maximum), device=self.device, dtype=torch.bool)
        limits = torch.tensor([r.maximum for r in requests], device=self.device)
        past = None
        captured = None
        if self.cuda_graph:
            if not cached or size != 1 or self.device.type != "cuda" or self.compiled_step:
                raise ValueError("Static CUDA graphs require one cached CUDA request")
            from transformers import StaticCache

            past = StaticCache(config=self.base.config, max_cache_len=width + maximum)
        used = 0
        for index in range(maximum):
            end = width + index
            start = end - 1 if cached and index and past is not None else 0
            step = self.compiled_step if start and self.compiled_step else self._step
            token_chunk, position_chunk = tokens[:, start:end], pos[:, start:end]
            if self.cuda_graph and start:
                if captured is None:
                    captured = CapturedDecode(self._step, token_chunk, position_chunk, past)
                logits = captured(token_chunk, position_chunk)
            else:
                logits, past = step(
                    token_chunk,
                    position_chunk,
                    None if mask is None else mask[:, :end],
                    past,
                    cached,
                )
            finite = torch.isfinite(logits).all(dim=-1, keepdim=True)
            # Invalid logits must never enter multinomial. The sentinel is checked before
            # returning a sample and fed back as a valid dummy token only for discarded tails.
            shortlist, logps = sampling_distribution(torch.where(finite, logits, 0.0), sampling)
            choices = torch.cat(
                [
                    torch.multinomial(row, 1, generator=g)
                    for row, g in zip(logps.exp().split(1), generators, strict=True)
                ]
            )
            selected = shortlist.gather(1, choices).flatten()
            tokens[:, end] = selected
            values[:, index] = (
                logps.gather(1, choices).flatten().masked_fill(~finite.flatten(), torch.nan)
            )
            stop = ~finite.flatten()
            for eos in self.eos:
                stop = stop | (selected == eos)
            stops[:, index] = stop
            used = index + 1
            if self.observe:
                self.observe(used)
            if used % self.interval == 0 and bool(
                ((limits <= used) | stops[:, :used].any(dim=1)).all()
            ):
                break
        ids = tokens[:, width : width + used].tolist()
        probabilities = values[:, :used].tolist()
        samples = []
        for r, row, probs in zip(requests, ids, probabilities, strict=True):
            length = min(r.maximum, used)
            for i, token in enumerate(row[:length]):
                if token in self.eos:
                    length = i + 1
                    break
            row = row[:length]
            probs = probs[:length]
            if any(v != v for v in probs):
                raise FloatingPointError("Nonfinite Qwen3.5 generation logits")
            kinds, visible = visibility(row, self.markers, self.eos, r.thinking)

            def decode(sequence):
                return self.tokenizer.decode(
                    sequence, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )

            samples.append(
                Sample(
                    row,
                    probs,
                    decode(row),
                    decode(visible),
                    kinds,
                    bool(row and row[-1] in self.eos),
                )
            )
        return samples


class TurnScheduler:
    """Serialize model ownership and coalesce queued repair turns between tool calls."""

    def __init__(self, policy: BufferedPolicy, slots: int, bytes_per_token: int):
        from queue import Queue
        from threading import Thread

        if slots < 1 or bytes_per_token < 1:
            raise ValueError(
                "A measured per-token memory bound and positive slot count are required"
            )
        self.policy = policy
        self.tokenizer = policy.tokenizer
        self.is_coordinator = policy.is_coordinator
        self.broadcast = policy.broadcast
        self.slots = slots
        self.bytes_per_token = bytes_per_token
        self.queue: Queue = Queue()
        self.thread = Thread(target=self._serve)
        self.thread.start()

    def encode(self, *args, **kwargs):
        return self.policy.encode(*args, **kwargs)

    def generate(self, prompt, maximum, seed, *, thinking, sampling, cached):
        from concurrent.futures import Future

        reply: Future[Sample] = Future()
        self.queue.put((Request(prompt, maximum, seed, thinking), sampling, cached, reply))
        return reply.result()

    def close(self) -> None:
        self.queue.put(None)
        self.thread.join()

    def _serve(self) -> None:
        from queue import Empty

        while True:
            first = self.queue.get()
            if first is None:
                return
            waiting = [first]
            while len(waiting) < self.slots:
                try:
                    following = self.queue.get(timeout=0.003)
                except Empty:
                    break
                if following is None:
                    self.queue.put(None)
                    break
                waiting.append(following)
            while waiting:
                try:
                    requests = [w[0] for w in waiting]
                    size = len(waiting)
                    if self.policy.device.type == "cuda":
                        free = (
                            torch.cuda.mem_get_info()[0]
                            + torch.cuda.memory_reserved()
                            - torch.cuda.memory_allocated()
                        )
                        size = capacity(requests, self.slots, free, self.bytes_per_token)
                        if not size:
                            raise MemoryError("Even one padded context exceeds measured headroom")
                    _, sampling, cached, _ = waiting[0]
                    for i, (_, other, mode, _) in enumerate(waiting[:size]):
                        if (sampling, cached) != (other, mode):
                            size = i
                            break
                    outputs = self.policy.batch(requests[:size], sampling, cached=cached)
                    if len(outputs) != size:
                        raise ValueError("Incomplete decoder output")
                except Exception as error:
                    for *_, reply in waiting:
                        reply.set_exception(error)
                    break
                for entry, sample in zip(waiting[:size], outputs, strict=True):
                    entry[-1].set_result(sample)
                del waiting[:size]


class IndependentStreams:
    """Overlap independent single-request turns without padding their model inputs."""

    def __init__(self, policy: BufferedPolicy, bytes_per_token: int):
        if (
            bytes_per_token < 1
            or policy.device.type != "cuda"
            or policy.cuda_graph
            or policy.compiled_step is not None
        ):
            raise ValueError("Independent streams require an eager CUDA policy and measured memory")
        self.policy = policy
        self.tokenizer = policy.tokenizer
        self.is_coordinator = policy.is_coordinator
        self.broadcast = policy.broadcast
        self.bytes_per_token = bytes_per_token
        self.owner = torch.cuda.current_stream(policy.device)
        free, _ = torch.cuda.mem_get_info(policy.device)
        reusable = torch.cuda.memory_reserved(policy.device) - torch.cuda.memory_allocated(
            policy.device
        )
        self.limit = int((free + reusable) * 0.75)
        self.in_use = 0
        self.active_turns = 0
        self.peak_active_turns = 0
        self.admission = Condition()
        self.streams = local()

    def encode(self, *args, **kwargs):
        return self.policy.encode(*args, **kwargs)

    def generate(self, prompt, maximum, seed, *, thinking, sampling, cached):
        estimate = (len(prompt) + maximum) * self.bytes_per_token
        if estimate > self.limit:
            raise MemoryError("One turn exceeds the measured independent-stream budget")
        with self.admission:
            self.admission.wait_for(lambda: self.in_use + estimate <= self.limit)
            self.in_use += estimate
            self.active_turns += 1
            self.peak_active_turns = max(self.peak_active_turns, self.active_turns)
        try:
            stream = getattr(self.streams, "current", None)
            if stream is None:
                stream = torch.cuda.Stream(device=self.policy.device)
                stream.wait_stream(self.owner)
                self.streams.current = stream
            with torch.cuda.stream(stream):
                try:
                    return self.policy.generate(
                        prompt, maximum, seed, thinking=thinking, sampling=sampling, cached=cached
                    )
                finally:
                    stream.synchronize()
        finally:
            with self.admission:
                self.in_use -= estimate
                self.active_turns -= 1
                self.admission.notify_all()


@contextmanager
def queued_worker(worker: SandboxBackend):
    """Keep the single-slot worker protocol while GPU turns run concurrently."""
    execute = worker.execute
    lock = Lock()

    def queued_execute(*args, **kwargs):
        with lock:
            return execute(*args, **kwargs)

    worker.execute = queued_execute  # type: ignore[method-assign]
    try:
        yield worker
    finally:
        worker.execute = execute  # type: ignore[method-assign]
