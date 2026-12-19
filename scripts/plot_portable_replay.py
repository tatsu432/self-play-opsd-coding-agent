"""Plot paired archived-batch optimizer displacement and frozen-probe results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from selfplay_opsd.core import read_json


def plot(summary: Path, output: Path) -> None:
    rows = sorted(read_json(summary), key=lambda row: (row["exposure"], row["seed"]))
    if not rows or any(row["marginal_relative_difference"] is None for row in rows):
        raise ValueError("Expected at least one defined matched marginal displacement")
    full = [100 * row["full_relative_difference"] for row in rows]
    marginal = [100 * row["marginal_relative_difference"] for row in rows]
    gain = [1e6 * row["gated_minus_matched_ungated_ce_gain"] for row in rows]
    labels = [f"{row['seed']} seed · {row['exposure']} episodes" for row in rows]
    y = list(range(len(rows)))

    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(11.5, 4.4), layout="constrained")
    fig.suptitle("Gated and norm-matched ungated replay", fontsize=15, fontweight="bold")
    for row, start, end in zip(y, full, marginal, strict=True):
        left.hlines(row, min(start, end), max(start, end), color="#aab7c4", linewidth=1.7)
    left.scatter(full, y, color="#17618a", label="Full update", zorder=3)
    left.scatter(marginal, y, marker="D", color="#a54c1a", label="Marginal update", zorder=3)
    left.set(
        xlim=(0, max(1.0, max(full + marginal) * 1.10)), xlabel="Difference relative to gated (%)"
    )
    left.set_title("Optimizer displacement", fontsize=11, loc="left", fontweight="bold")
    left.set_yticks(y, labels)
    left.set_ylim(len(rows) - 0.45, -1.0)
    left.legend(frameon=False, loc="best")

    right.axvline(0, color="#334155", linewidth=1)
    right.barh(y, gain, height=0.48, color=["#17618a" if x >= 0 else "#a54c1a" for x in gain])
    limit = max(1.0, max(map(abs, gain)) * 1.12)
    right.set_xlim(-limit, limit)
    right.set_xlabel("Gated minus ungated gain (µnats per edit token)")
    right.set_title("Verified-edit likelihood", fontsize=11, loc="left", fontweight="bold")
    for axis in (left, right):
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e2e8f0", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#a0aec0")
        axis.tick_params(axis="y", length=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def plot_shuffles(summary: Path, output: Path) -> None:
    rows = sorted(
        (row for row in read_json(summary) if "extended_controls" in row),
        key=lambda row: (row["exposure"], row["seed"]),
    )
    if not rows:
        raise ValueError("Expected completed shuffle controls")
    fig, (left, right) = plt.subplots(
        1, 2, sharey=True, figsize=(10.8, 2.5 + 0.55 * len(rows)), layout="constrained"
    )
    displacements = []
    for y, row in enumerate(rows):
        controls = row["extended_controls"]["shuffled"]
        if row["marginal_relative_difference"] is None:
            raise ValueError("Undefined norm-matched ungated update")
        displacements.append(100 * row["marginal_relative_difference"])
        for axis, value in (
            (left, 100 * row["marginal_relative_difference"]),
            (right, 1e6 * row["gated_minus_matched_ungated_ce_gain"]),
        ):
            axis.scatter(
                value,
                y,
                marker="D",
                color="#a54c1a",
                s=48,
                zorder=3,
                label="Norm-matched ungated" if y == 0 else None,
            )
        for i, control in enumerate(controls.values()):
            if control["status"] != "ok":
                continue
            offset = y + (-0.19, -0.12, -0.06, 0.07, 0.14)[i]
            distance = control["marginal_relative_difference"]
            if distance is not None:
                displacements.append(100 * distance)
                left.scatter(
                    100 * distance,
                    offset,
                    color="#17618a",
                    s=28,
                    label="Norm-matched shuffle" if y == 0 and i == 0 else None,
                )
            right.scatter(
                1e6 * control["gated_minus_shuffle_ce_gain"], offset, color="#17618a", s=28
            )

    left.set_title("Marginal optimizer displacement", loc="left", fontweight="bold", fontsize=11)
    left.set_xlabel("Difference relative to gated (%)")
    left.set_xlim(0, max(1.0, max(displacements) * 1.12))
    left.set_yticks(
        range(len(rows)), [f"Seed {r['seed']} · {r['exposure']} episodes" for r in rows]
    )
    left.set_ylim(len(rows) - 0.45, -0.65)
    left.legend(loc="lower left", frameon=False, fontsize=9)
    right.set_title("Fixed verified-edit likelihood", loc="left", fontweight="bold", fontsize=11)
    right.set_xlabel("Gated minus control gain (µnats per edit token)")
    right.axvline(0, color="#334155", linewidth=1)
    for axis in (left, right):
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e2e8f0", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--shuffles", action="store_true", help="Plot the extended shuffled controls"
    )
    options = parser.parse_args()
    (plot_shuffles if options.shuffles else plot)(options.summary, options.output)
