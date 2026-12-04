"""Frozen inference policies and intermediate-state diagnostics for Task 24."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from selfplay_opsd.config import EpisodeConfig
from selfplay_opsd.core import digest, keyed_seed
from selfplay_opsd.mutations import replace_span

NAMESPACE = "repair-selfplay-2026-task24-v1"
ANALYSIS_SEED = 24001
DECODING_SEEDS = (24021, 24022, 24023)
CONTEXT_CAPS = (40960, 32768, 24576)
BUDGETS = {
    "original": (4096, 8, 12288, 20480),
    "relaxed": (6144, 8, 12288, 20480),
    "generous": (8192, 16, 24576, 40960),
    "interactions": (4096, 16, 12288, 20480),
    "total": (4096, 16, 24576, 40960),
    "tight": (2048, 8, 8192, 20480),
    "p2": (6144, 8, 12288, 20480),
    "p3": (4096, 8, 12288, 20480),
}


def episode_limits(
    base: EpisodeConfig, name: str, context: int | None = None
) -> tuple[EpisodeConfig, EpisodeConfig]:
    per_turn, turns, total, window = BUDGETS[name]
    if context is not None:
        if window != CONTEXT_CAPS[0] or context not in CONTEXT_CAPS:
            raise ValueError("Context fallback applies only to the long-context budgets")
        window = context
    physical = EpisodeConfig.model_validate(
        base.model_dump()
        | {
            "max_turn_generated_tokens": per_turn,
            "max_turns": turns,
            "max_generated_tokens": total,
            "max_student_sequence_tokens": window,
            "max_teacher_sequence_tokens": max(
                base.max_teacher_sequence_tokens, window + base.privilege_reserve
            ),
        }
    )
    advertised_turn = {"p2": 4096, "p3": 6144}.get(name, per_turn)
    return physical, physical.model_copy(update={"max_turn_generated_tokens": advertised_turn})


def evaluation_seed(training_seed: int, inference_seed: int | None, split: str, task: str) -> int:
    if inference_seed is None:
        return keyed_seed(training_seed, "evaluation", split, task)
    return keyed_seed(inference_seed, "task24-evaluation", task)


def frozen_order(pairs: Iterable[tuple[str, str]], *, subset: bool = False) -> list[str]:
    ordered = sorted(pairs, key=lambda pair: digest(list(pair)))
    if not subset:
        return [task for _, task in ordered]
    # Take one per family before filling with further members, independent of outcomes.
    by_family: dict[str, str] = {}
    for family, task in ordered:
        by_family.setdefault(family, task)
    first = list(by_family.values())
    selected = set(first)
    return (first + [task for _, task in ordered if task not in selected])[:24]


@dataclass(frozen=True)
class RepairState:
    tokens: int
    turn: int
    edits: int
    tests: int
    seconds: float
    source_hash: str
    passed: bool


def intermediate_states(
    initial: str, turns: list[dict], verify: Callable[[str], bool]
) -> list[RepairState]:
    """Replay accepted exact replacements and verify only changed source states."""
    source = initial
    states = [RepairState(0, 0, 0, 0, 0.0, digest(source), verify(source))]
    edits = tests = 0
    seconds = 0.0
    for event in turns:
        seconds += event["generation_seconds"] + event["tool_seconds"]
        call = event["call"]
        changed = call is not None and event["result"] == "accepted" and call[0] == "replace_text"
        if call is not None and event["result"] == "accepted" and call[0] == "run_tests":
            tests += 1
        if changed:
            arguments = call[1]
            source = replace_span(source, arguments["old_text"], arguments["new_text"])
            edits += 1
        sha = digest(source)
        if sha != event["source_hash"]:
            raise ValueError("Replayed trace source does not match the accepted source hash")
        if changed:
            states.append(
                RepairState(
                    event["tokens"], event["turn"], edits, tests, seconds, sha, verify(source)
                )
            )
    return states


def anytime_at(states: list[dict], cutoff: int) -> tuple[bool, bool]:
    eligible = [state for state in states if state["tokens"] <= cutoff]
    if not eligible:
        raise ValueError("Anytime replay requires a time-zero state")
    return any(state["passed"] for state in eligible), eligible[-1]["passed"]


def strength_coefficient(ratios: list[float], original: float) -> float:
    from math import isfinite
    from statistics import median

    if not ratios or any(not isfinite(ratio) or ratio < 0 for ratio in ratios):
        raise ValueError("Calibration needs finite nonnegative paired ratios")
    result = original * median(ratios)
    if result <= 0:
        raise ValueError("The calibrated coefficient must be positive")
    return result


def parity_digest(repair: dict) -> str:
    return digest(
        {
            "turns": [
                {
                    key: turn[key]
                    for key in ("prompt", "ids", "token_kinds", "action", "result", "stopped")
                }
                for turn in repair["turns"]
            ],
            **{key: repair[key] for key in ("termination", "success", "final_source_hash")},
        }
    )


def fixed_prompt_source(
    initial: str,
    turns: list[dict],
    cutoff: int,
    parse_prefix: Callable[[list[int]], tuple[str, dict]],
    replace: Callable[[str, dict], str],
) -> str:
    """Reconstruct a total-token cutoff with the observed prompt history held fixed."""
    source = initial
    prior = 0
    for turn in turns:
        if cutoff <= prior:
            break
        if cutoff < turn["tokens"]:
            # The rollout parses a sampled reply before checking its stop marker.
            try:
                action, args = parse_prefix(turn["ids"][: cutoff - prior])
                if action == "replace_text":
                    return replace(source, args)
            except ValueError:
                pass
            break
        call = turn["call"]
        if call is not None and call[0] == "replace_text" and turn["result"] == "accepted":
            source = replace(source, call[1])
        prior = turn["tokens"]
    return source


def behavior_diagnostics(episode: dict, turns: list[dict], states: list[RepairState]) -> dict:
    leading_reasoning = 0
    before_action = before_edit = None
    reads: set[tuple[str, str]] = set()
    failed_tests: set[str] = set()
    repeat_reads = repeat_failures = accepted = recovered = 0
    failed_public = False
    for turn in turns:
        why = turn["token_kinds"].count("reasoning")
        call = turn["call"]
        if call is not None:
            if before_action is None:
                before_action = leading_reasoning + why
            name, args = call
            if turn["result"] == "accepted":
                accepted += 1
                if name == "replace_text" and before_edit is None:
                    before_edit = leading_reasoning + why
                if name == "read_file":
                    key = (args["path"], turn["source_hash"])
                    repeat_reads += int(key in reads)
                    reads.add(key)
                if name == "run_tests":
                    if turn["observation"].get("public_passed") is False:
                        failed_public = True
                        repeat_failures += int(turn["source_hash"] in failed_tests)
                        failed_tests.add(turn["source_hash"])
                    elif failed_public and turn["observation"].get("public_passed") is True:
                        recovered = 1
        leading_reasoning += why
    first = next((state for state in states if state.passed), None)
    correct = first is not None
    return {
        "reasoning_before_first_action": before_action,
        "reasoning_before_first_edit": before_edit,
        "attempted_actions": len(turns),
        "accepted_actions": accepted,
        "repeated_reads": repeat_reads,
        "repeated_failed_tests": repeat_failures,
        "failed_public_test": failed_public,
        "public_recovered": recovered if failed_public else None,
        "first_correct_tokens": first.tokens if first else None,
        "first_correct_seconds": first.seconds if first else None,
        "first_correct_turn": first.turn if first else None,
        "first_correct_edits": first.edits if first else None,
        "first_correct_tests": first.tests if first else None,
        "post_correct_tokens": episode["tokens"] - first.tokens if first else None,
        "broke_correct_state": any(
            not state.passed for state in states if first and state.turn > first.turn
        )
        if correct
        else None,
        "finished_after_correct": episode["termination"] == "finish" if correct else None,
        "limited_after_correct": episode["termination"]
        in {"turn_limit", "context_limit", "episode_tokens", "turn_tokens"}
        if correct
        else None,
        "finished_without_edit_and_failed": episode["termination"] == "finish"
        and not episode["success"]
        and not episode["accepted_edits"],
    }
