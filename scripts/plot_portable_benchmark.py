"""Plot aggregate generation timing and memory from a verified benchmark summary."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(summary: Path, output: Path, tokens: int) -> None:
    data = json.loads(summary.read_text())
    rows = [row for row in data["metrics"] if row["median_tokens_per_second"] is not None]
    if data["workload"] != "generation" or not rows:
        raise ValueError("The figure requires generation timings")
    names = [f"{row['engine'].capitalize()}\nBatch {row['batch_size']}" for row in rows]
    colors = [
        "#627180" if row["engine"] == "baseline" else "#236587" if row["exact_match"] else "#bb6935"
        for row in rows
    ]
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), layout="constrained")
    for ax, key, title, units in (
        (axes[0], "median_tokens_per_second", "Generation throughput", "Sampled tokens per second"),
        (axes[1], "peak_mib", "Peak GPU memory", "Allocated GiB"),
    ):
        values = [row[key] / 1024 if key == "peak_mib" else row[key] for row in rows]
        bars = ax.bar(names, values, color=colors, width=0.68)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
        ax.set(title=title, ylabel=units, ylim=(0, max(values) * 1.18))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8, length=0)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    figure.suptitle(f"L40S FP32 decode benchmark with a {tokens}-token cap")
    figure.savefig(output, dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--token-cap", type=int, required=True)
    args = parser.parse_args()
    plot(args.summary, args.output, args.token_cap)
