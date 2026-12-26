"""Plot timing and memory from a verified portable benchmark summary."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(summary: Path, output: Path, tokens: int | None) -> None:
    data = json.loads(summary.read_text())
    workload = data["workload"]
    if workload == "generation":
        if tokens is None or tokens < 1:
            raise ValueError("Generation plots require the positive token cap")
        timing_key, units, scale = "median_tokens_per_second", "Sampled tokens per second", 1
        timing_title = "Generation throughput"
        overall_title = f"L40S FP32 decode benchmark with a {tokens}-token cap"
    elif workload == "update":
        timing_key, units, scale = "median_seconds", "Minutes per update", 60
        timing_title = "Archived optimizer update"
        overall_title = "L40S FP32 archived update benchmark"
    elif workload == "repair":
        timing_key, units, scale = "median_seconds", "Minutes per timed sample", 60
        timing_title = "Three development attempts"
        overall_title = "L40S FP32 development repair benchmark"
    else:
        raise ValueError("Expected a generation, update or repair workload")
    rows = [row for row in data["metrics"] if row[timing_key] is not None]
    if not rows:
        raise ValueError("The figure requires completed timing samples")
    names = [
        f"{row['engine'].capitalize()}\nBatch {row['batch_size']}"
        if workload == "generation"
        else (
            "Shared"
            if row["engine"] == "buffered" and workload == "update"
            else row["engine"].capitalize()
        )
        for row in rows
    ]
    colors = [
        "#627180" if row["engine"] == "baseline" else "#236587" if row["exact_match"] else "#bb6935"
        for row in rows
    ]
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), layout="constrained")
    for ax, key, title, label, divisor in (
        (axes[0], timing_key, timing_title, units, scale),
        (axes[1], "peak_mib", "Peak GPU memory", "Allocated GiB", 1024),
    ):
        values = [row[key] / divisor for row in rows]
        bars = ax.bar(names, values, color=colors, width=0.68)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
        if key == "median_seconds":
            for index, row in enumerate(rows):
                seconds = row["seconds"]
                offsets = [index + 0.10 * (i - (len(seconds) - 1) / 2) for i in range(len(seconds))]
                ax.scatter(
                    offsets,
                    [second / divisor for second in seconds],
                    marker="o",
                    facecolor="white",
                    edgecolor="#203746",
                    s=16,
                    zorder=4,
                )
        ax.set(title=title, ylabel=label, ylim=(0, max(values) * 1.18))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8, length=0)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    figure.suptitle(overall_title)
    figure.savefig(output, dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--token-cap", type=int)
    args = parser.parse_args()
    plot(args.summary, args.output, args.token_cap)
