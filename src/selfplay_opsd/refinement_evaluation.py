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
