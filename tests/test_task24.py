"""Task 24 tests for paired inference behavior, costs and private trajectories."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from selfplay_opsd.config import EpisodeConfig
from selfplay_opsd.core import Status, digest, keyed_seed
from selfplay_opsd.sandbox import Verification
from selfplay_opsd.task19_policy import Sample
from selfplay_opsd.task19_protocol import render_call
from selfplay_opsd.task19_rollout import repair
from selfplay_opsd.task24 import (
    anytime_at,
    episode_limits,
    evaluation_seed,
    frozen_order,
    intermediate_states,
    strength_coefficient,
)


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("analyze_task24")


def test_paired_interaction_and_cost_use_failed_attempts(analysis):
    def rows(a, b, missing=False):
        return [
            {"task_id": "a", "family": "aa", "success": a, "tokens": 100},
            {"task_id": "b", "family": "bb", "success": b, "tokens": None if missing else 300},
        ]

    control = rows(True, False)
    contrast = analysis.paired_contrast(
        [(1, rows(True, False)), (-1, control), (-1, rows(True, True)), (1, control)],
        "success",
    )
    assert contrast["estimate"] == -0.5
    assert contrast["ci95"] == [-1, 0]
    cost = analysis.paired_contrast([(1, control)], "tokens_per_verified")
    assert cost["estimate"] == 400
    assert 0 < cost["defined_replicates"] < 10000
    assert (
        analysis.paired_contrast([(1, rows(False, False))], "tokens_per_verified")["ci95"] is None
    )
    assert analysis.paired_contrast([(1, rows(True, True, True))], "tokens")["estimate"] is None


def test_historical_release_interaction(analysis):
    result = analysis.released_baseline(Path("docs/figures/task23/sensitivity.csv"))
    assert result["total"] == 768
    assert result["original_verified"] == result["relaxed_verified"] == 300
    assert result["gains"] == result["losses"] == 89
    assert result["method_budget_interaction"] == -0.09375


def test_budget_and_seed_definitions():
    base = EpisodeConfig()
    for name, physical_cap, advertised_cap in (("p2", 6144, 4096), ("p3", 4096, 6144)):
        physical, advertised = episode_limits(base, name)
        assert physical.max_turn_generated_tokens == physical_cap
        assert advertised.max_turn_generated_tokens == advertised_cap
        assert physical.max_generated_tokens == advertised.max_generated_tokens == 12288
    long, advertised = episode_limits(base, "generous", 32768)
    assert advertised == long
    assert long.max_student_sequence_tokens == 32768
    assert (
        long.max_teacher_sequence_tokens
        >= long.max_student_sequence_tokens + long.privilege_reserve
    )
    assert evaluation_seed(2026, None, "primary_final", "task") == keyed_seed(
        2026, "evaluation", "primary_final", "task"
    )
    assert evaluation_seed(2026, 24021, "primary_final", "task") == evaluation_seed(
        2027, 24021, "primary_final", "task"
    )
    cases = [(f"family-{i // 2}", f"task-{i}") for i in range(64)]
    selected = frozen_order(cases, subset=True)
    assert selected == frozen_order(reversed(cases), subset=True)
    assert len({int(task.split("-")[1]) // 2 for task in selected}) == 24
    assert strength_coefficient([0.2, 0.3, 0.6], 0.17) == pytest.approx(0.051)


def test_state_reconstruction_tracks_loss_and_restoration():
    initial = "return 0"

    def event(tokens, old, new):
        return {
            "turn": tokens // 10,
            "tokens": tokens,
            "generation_seconds": 0.8,
            "tool_seconds": 0.2,
            "source_hash": digest(new),
            "result": "accepted",
            "call": ["replace_text", {"old_text": old, "new_text": new}],
        }

    events = [
        event(10, initial, "return 1"),
        event(20, "return 1", initial),
        event(30, initial, "return 1"),
    ]
    from dataclasses import asdict

    def verified(source):
        return source == "return 1"

    states = [asdict(state) for state in intermediate_states(initial, events, verified)]
    assert anytime_at(states, 9) == (False, False)
    assert anytime_at(states, 10) == (True, True)
    assert anytime_at(states, 20) == (True, False)
    assert anytime_at(states, 30) == (True, True)
    assert states[-1]["seconds"] == 3
    events[-1]["source_hash"] = "incorrect"
    with pytest.raises(ValueError, match="source hash"):
        intermediate_states(initial, events, verified)


def test_recording_preserves_prompts_and_valid_actions_without_eos():
    class Policy:
        def __init__(self):
            self.history = []
            self.calls = []
            self.tokenizer = SimpleNamespace(encode=lambda *args, **kw: [1])

        def encode(self, history, *args):
            self.history.append(history)
            return [1, 2, 3]

        def generate(self, prompt, maximum, seed, **kwargs):
            self.calls.append((maximum, seed))
            name, args = (
                ("read_file", {"path": "src/solution.py"})
                if len(self.calls) == 1
                else ("finish", {})
            )
            visible = render_call(name, args)
            return Sample([2], [-1.0], visible, visible, ["tool"], False)

    class Environment:
        def __init__(self, *args):
            self.source = "return 0"
            self.finished = False
            self.test_calls = 0

        def step(self, call):
            self.finished = call["action"] == "finish"
            return {"ok": True}

        def verify(self):
            return Verification(Status.OK, True, [True, True], 0, 0, 0)

    task = SimpleNamespace(
        task_id="t", parent_id="p", specification="Repair", student_files=lambda: {}
    )
    oracle = SimpleNamespace(public_cases=[None], hidden_cases=[None])
    physical, advertised = episode_limits(EpisodeConfig(), "p2")
    cfg = SimpleNamespace(episode=physical, cached_rollout=True)
    first, second = Policy(), Policy()
    baseline = repair(first, None, cfg, task, oracle, 42, environment=Environment)
    recorded = []
    with_trace = repair(
        second, None, cfg, task, oracle, 42, environment=Environment, record_turn=recorded.append
    )
    assert first.history == second.history and first.calls == second.calls
    assert baseline.model_dump(exclude={"timings"}) == with_trace.model_dump(exclude={"timings"})
    assert [row["call"][0] for row in recorded] == ["read_file", "finish"]
    policy = Policy()
    repair(policy, None, cfg, task, oracle, 42, environment=Environment, advertised=advertised)
    assert policy.calls == first.calls
    assert json.loads(policy.history[0][-1]["content"])["budget"]["max_next_action_tokens"] == 4096
    assert json.loads(policy.history[1][-1]["content"])["budget"]["max_next_action_tokens"] == 4096


def test_fixed_prompt_partial_turn_reparses_complete_call_without_eos():
    from selfplay_opsd.task24 import fixed_prompt_source

    args = {"old_text": "return 0", "new_text": "return 1", "path": "src/solution.py"}
    turns = [
        {"tokens": 5, "ids": [1, 2, 3, 4, 5], "call": ["replace_text", args], "result": "accepted"}
    ]

    def parse(ids):
        if len(ids) < 3:
            raise ValueError("Incomplete call")
        return "replace_text", args

    def replace(source, args):
        return source.replace(args["old_text"], args["new_text"])

    assert fixed_prompt_source("return 0", turns, 2, parse, replace) == "return 0"
    assert fixed_prompt_source("return 0", turns, 3, parse, replace) == "return 1"
    assert fixed_prompt_source("return 0", turns, 5, parse, replace) == "return 1"


def test_coefficient_only_control_and_hpc_wiring(analysis):
    from selfplay_opsd.task21 import Task21Control, Task21Study
    from selfplay_opsd.task24 import NAMESPACE

    config = Task21Control.read(Path("configs/task21-main.json"))
    data = config.model_dump()
    frozen = Task21Control.model_validate(
        data | {"study": NAMESPACE, "calibrated_ungated_scale": 0.0472}
    )
    study = object.__new__(Task21Study)
    study.cfg, study.arm, study.mode = frozen, "A", "shared"
    assert study.loss_scales() == (0.0472, config.proposer_scale)
    assert config.science != frozen.science
    command = importlib.import_module("hpc_job").task13_command_args
    base = {
        "SELFPLAY_METHOD": "B",
        "SELFPLAY_OUTPUT": "/runs/task24/cell",
        "SELFPLAY_SETTINGS": "configs/task21-main.yaml",
        "SELFPLAY_TASK22_EXPOSURE": "8",
    }
    assert command(base | {"SELFPLAY_OPERATION": "task21-task24-eval"})[-2:] == ["--limit", "8"]
    assert command(base | {"SELFPLAY_OPERATION": "task21-task24-offline"})[-1] == "--offline"
    assert command(base | {"SELFPLAY_OPERATION": "task21-task24-train"})[1].endswith(
        "task24_train.py"
    )
