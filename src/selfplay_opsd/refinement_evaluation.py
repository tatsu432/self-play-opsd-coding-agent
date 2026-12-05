"""Quota-efficient episode records and pre-frozen family-balanced selection."""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict, deque
from pathlib import Path

from selfplay_opsd.core import digest


class EvaluationRecords:
    def __init__(self, path: Path):
        self.connection = sqlite3.connect(path)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS records (name TEXT PRIMARY KEY, payload TEXT)"
        )

    def close(self) -> None:
        self.connection.close()

    def get(self, name: str) -> dict | None:
        value = self.connection.execute(
            "SELECT payload FROM records WHERE name = ?", (name,)
        ).fetchone()
        return json.loads(value[0]) if value is not None else None

    def write(self, name: str, value: dict) -> None:
        with self.connection:
            self.connection.execute("INSERT INTO records VALUES (?, ?)", (name, json.dumps(value)))


def balanced_selection(rows: list[tuple[str, str, str, str]], count: int) -> list[str]:
    """Round-robin across source and bug strata, at most one task per family."""
    groups: dict[tuple[str, str], deque[tuple[str, str]]] = defaultdict(deque)
    for family, task, source, bug in sorted(rows, key=lambda row: digest([26, *row])):
        groups[source, bug].append((family, task))
    ordered = sorted(groups, key=lambda key: digest([26, *key]))
    selected: list[str] = []
    used: set[str] = set()
    while groups and len(selected) < count:
        for key in ordered:
            queue = groups.get(key)
            if queue is None:
                continue
            while queue:
                family, task = queue.popleft()
                if family not in used:
                    selected.append(task)
                    used.add(family)
                    break
            if not queue:
                del groups[key]
            if len(selected) == count:
                break
    return selected


def changed_locations(before: str, after: str) -> set[tuple[str, int]]:
    """Compare edits on original lines and insertion gaps, independent of edit order."""
    from difflib import SequenceMatcher

    result: set[tuple[str, int]] = set()
    for change, start, end, _, _ in SequenceMatcher(
        None, before.splitlines(), after.splitlines(), autojunk=False
    ).get_opcodes():
        if change == "insert":
            result.add(("gap", start))
        elif change in {"replace", "delete"}:
            result.update(("line", index) for index in range(start, end))
    return result


def debugging_proxies(
    initial: str,
    canonical: str,
    final: str,
    initial_hidden: list[bool],
    final_hidden: list[bool],
    component_cases: list[list[int]],
) -> dict:
    edits, expected = changed_locations(initial, final), changed_locations(initial, canonical)
    eligible = sum(initial_hidden)
    preserved = sum(
        before and after for before, after in zip(initial_hidden, final_hidden, strict=True)
    )
    return {
        "canonical_location_precision_proxy": len(edits & expected) / len(edits) if edits else None,
        "canonical_location_recall_proxy": len(edits & expected) / len(expected)
        if expected
        else None,
        "changed_locations_outside_canonical_patch": len(edits - expected),
        "initially_passing_hidden_cases": eligible,
        "initially_passing_hidden_cases_preserved": preserved,
        "component_hidden_test_recall_proxy": (
            sum(all(final_hidden[index] for index in group) for group in component_cases)
            / len(component_cases)
            if component_cases
            else None
        ),
    }
