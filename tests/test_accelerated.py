from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch

from selfplay_opsd.accelerated import BufferedPolicy, IndependentStreams, Request, capacity
from selfplay_opsd.core import keyed_seed
from selfplay_opsd.environment import RepairEnvironment
from selfplay_opsd.portable_study import (
    IndependentRolloutStudy,
    MatchedUngatedStudy,
    SharedGradientStudy,
)
from selfplay_opsd.task19_policy import STUDENT_SAMPLING, SharedPolicy
from selfplay_opsd.task19_train import joint_step


class Model:
    def __init__(self, broken=False):
        self.broken = broken

    def __call__(
        self, input_ids, position_ids, attention_mask=None, past_key_values=None, use_cache=False
    ):
        a = (
            input_ids
            if attention_mask is None
            else input_ids * attention_mask[:, -input_ids.shape[1] :]
        )
        state = a.cumsum(dim=1)
        if past_key_values is not None:
            state = state + past_key_values
        return SimpleNamespace(
            last_hidden_state=(state + position_ids).unsqueeze(-1),
            past_key_values=state[:, -1:] if use_cache else None,
        )

    def lm_head(self, hidden):
        if self.broken:
            return torch.full((len(hidden), 8), torch.nan)
        return -((torch.arange(8) - hidden % 8).float() ** 2) * 0.4


def policy():
    p = BufferedPolicy.__new__(BufferedPolicy)
    p.model = SimpleNamespace(eval=lambda: None)
    p.base = SimpleNamespace(model=Model(), lm_head=lambda hidden: p.base.model.lm_head(hidden))
    p.device = torch.device("cpu")
    p.markers = {"<think>": 1, "</think>": 2, "<tool_call>": 3, "</tool_call>": 4}
    p.eos = {6, 7}
    p.tokenizer = SimpleNamespace(decode=lambda seq, **kwargs: str(seq))
    return p


@pytest.mark.parametrize("cached", [True, False])
def test_batched_sampling_and_independent_rng(cached):
    p = policy()
    requests = [
        Request([7], 12, 9, False),
        Request([2, 1, 1], 8, 13, True),
        Request([3, 5], 1, 3, False),
        Request([5], 0, 11, True),
    ]
    reference = [
        SharedPolicy.generate(
            p,
            r.prompt,
            r.maximum,
            r.seed,
            thinking=r.thinking,
            sampling=STUDENT_SAMPLING,
            cached=cached,
        )
        for r in requests
    ]
    assert reference[0].stopped and len(reference[0].ids) == 1
    assert reference[-1].ids == []
    assert p.batch(requests, STUDENT_SAMPLING, cached=cached) == reference
    assert p.batch(requests[::-1], STUDENT_SAMPLING, cached=cached) == reference[::-1]
    for r, expected in zip(requests, reference, strict=True):
        assert (
            p.generate(
                r.prompt,
                r.maximum,
                r.seed,
                thinking=r.thinking,
                sampling=STUDENT_SAMPLING,
                cached=cached,
            )
            == expected
        )
    assert capacity(requests, 4, 400, 10) == 2
    assert capacity(requests, 4, 10, 10) == 0
    p.base.model.broken = True
    with pytest.raises(FloatingPointError):
        p.batch(requests, STUDENT_SAMPLING)


def test_independent_streams_bound_and_release_turn_memory(monkeypatch):
    barrier = Barrier(2, timeout=2)
    stream = SimpleNamespace(wait_stream=lambda owner: None, synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *, device: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda current: nullcontext())
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (120, 120))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)

    def sample(prompt, maximum, seed, *, thinking, sampling, cached):
        if seed < 0:
            raise RuntimeError("sample failed")
        barrier.wait()
        return prompt, maximum, seed, thinking, sampling, cached

    eager = SimpleNamespace(
        device=torch.device("cuda:0"),
        tokenizer=None,
        is_coordinator=True,
        broadcast=lambda value: value,
        cuda_graph=False,
        compiled_step=None,
        generate=sample,
    )
    scheduler = IndependentStreams(eager, bytes_per_token=10)
    env = RepairEnvironment.__new__(RepairEnvironment)
    env.policy = scheduler
    env.verify_source = lambda *, public: public
    assert env.verify(public=True) is True

    def generate(seed, maximum=2):
        return scheduler.generate(
            [seed, 9], maximum, seed, thinking=True, sampling=STUDENT_SAMPLING, cached=True
        )

    with pytest.raises(MemoryError):
        generate(3, maximum=8)
    with pytest.raises(RuntimeError, match="sample failed"):
        generate(-1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(generate, (1, 2)))
    assert [item[:3] for item in outputs] == [([1, 9], 2, 1), ([2, 9], 2, 2)]
    assert scheduler.peak_active_turns == 2
    assert scheduler.in_use == scheduler.active_turns == 0


def test_stream_study_reassembles_frozen_rollout_order(monkeypatch):
    from selfplay_opsd import portable_study

    study = IndependentRolloutStudy.__new__(IndependentRolloutStudy)
    study.policy = policy()
    study.mode = "shared"
    study.arm = "B"
    study.cfg = SimpleNamespace(seed=2027)
    study.sandbox = SimpleNamespace(execute=lambda: None)
    study.iteration = 5
    study.student_group_size = 2
    teacher_calls = []
    matches = []

    monkeypatch.setattr(
        portable_study,
        "IndependentStreams",
        lambda policy, memory: SimpleNamespace(peak_active_turns=2),
    )
    monkeypatch.setattr(
        portable_study,
        "repair",
        lambda engine, worker, cfg, task, oracle, seed, **kwargs: (task, seed),
    )
    monkeypatch.setattr(
        portable_study,
        "privilege",
        lambda policy, cfg, oracle, row: teacher_calls.append((oracle, row)),
    )
    study.match_rollouts = matches.append
    tasks = {"z": ("z", 1), "a": ("a", 2)}
    rolls, _ = study.rollouts(tasks, distill=True)
    expected = {
        key: [(task, keyed_seed(2027, "student", 5, key, slot)) for slot in range(2)]
        for key, (task, _) in tasks.items()
    }
    assert list(rolls.items()) == list(expected.items())
    assert teacher_calls == [(tasks[key][1], row) for key, rows in expected.items() for row in rows]
    assert matches == [expected]
    assert study.peak_student_turns == 2


@pytest.mark.parametrize("successes", [0, 1, 4])
@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("zero", [False, True])
def test_shared_components(successes, recompute, zero):
    episodes = []
    for i in range(4):
        turn = SimpleNamespace(
            prompt=[i],
            ids=[1, 2],
            logps=[-0.2, -2.0],
            teacher_logps=[-1.0, -1.0] if zero else [-0.1, -5.3],
            frozen_student_logps=[-1.0, -1.0],
            token_kinds=["tool", "reasoning"],
        )
        episodes.append(SimpleNamespace(success=i < successes, turns=[turn, turn]))

    def compute(cls):
        study = cls.__new__(cls)
        study.recompute_auxiliary = recompute
        study.cfg = SimpleNamespace(
            episode=SimpleNamespace(max_generated_tokens=4), clip=0.2, cached_rollout=True
        )
        x = torch.nn.Parameter(torch.tensor([0.2, -0.1]))
        calls = []

        def score(prompt, *args, **kwargs):
            calls.append(prompt)
            y = (x * (prompt[0] + 1)).log_softmax(0)
            return y.masked_fill(torch.tensor([False, True]), -torch.inf), y

        study.policy = SimpleNamespace(
            parameters=[x], score=score, optimizer=torch.optim.AdamW([x])
        )
        rl, g, u, metrics = study.components(episodes)
        scale = (g[0].norm() / u[0].norm()).item() if u[0].norm() else 0.0
        update = joint_step(
            study.policy, [rl[0] + scale * u[0]], [torch.tensor([1.0, -0.2])], 0.1, 0.02
        )
        return len(calls), [v[0].tolist() for v in (rl, g, u)], metrics, scale, update, x.tolist()

    baseline = compute(MatchedUngatedStudy)
    candidate = compute(SharedGradientStudy)
    assert baseline[0] == 16 and candidate[0] == (16 if recompute else 8)
    assert baseline[1:] == candidate[1:]


def test_concurrent_tools_refill_without_state_leaks():
    from concurrent.futures import ThreadPoolExecutor

    from selfplay_opsd.accelerated import TurnScheduler

    p = policy()
    scheduler = TurnScheduler(p, 2, 10)

    def run(model, i):
        return model.generate([i + 1], 4, i, thinking=False, sampling=STUDENT_SAMPLING, cached=True)

    expected = [run(p, i) for i in range(6)]
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            observed = list(pool.map(lambda i: run(scheduler, i), range(6)))
        assert observed == expected
        p.base.model.broken = True
        with pytest.raises(FloatingPointError):
            run(scheduler, 0)
    finally:
        scheduler.close()
    assert not scheduler.thread.is_alive()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture requires a GPU")
@torch.inference_mode()
def test_captured_decode_restores_prefill_and_advances_device_state():
    from selfplay_opsd.accelerated import CapturedDecode

    device = torch.device("cuda:0")
    cache = SimpleNamespace(
        layers=[
            SimpleNamespace(
                keys=torch.tensor([7], device=device),
                values=torch.tensor([0], device=device),
                cumulative_length=torch.tensor(3, device=device),
            ),
            SimpleNamespace(
                conv_states=torch.tensor([5], device=device),
                recurrent_states=torch.tensor([8], device=device),
            ),
        ]
    )

    def step(token, position, _mask, state, _cached):
        attn, recurrent = state.layers
        attn.keys.add_(token)
        attn.values.add_(position)
        attn.cumulative_length.add_(1)
        recurrent.conv_states.add_(token)
        recurrent.recurrent_states.add_(position)
        return attn.keys + attn.values + recurrent.conv_states + recurrent.recurrent_states, state

    token = torch.tensor([2], device=device)
    position = torch.tensor([3], device=device)
    capture = CapturedDecode(step, token, position, cache)
    assert cache.layers[0].cumulative_length.item() == 3
    assert capture(token, position).item() == 30
    token.fill_(4)
    position.fill_(2)
    assert capture(token, position).item() == 42
    assert cache.layers[0].cumulative_length.item() == 5
