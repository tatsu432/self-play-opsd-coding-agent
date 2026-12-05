"""Paired uncertainty for training seeds crossed with a fixed family panel."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import t


def paired_seed_statistics(
    observations: dict[int, dict[str, list[float]]],
    *,
    draws: int = 10_000,
    rng_seed: int = 25001,
) -> dict:
    """Each family entry contains already paired task effects averaged over matched decodes."""
    if not observations:
        raise ValueError("Expected one or more matched training seeds")
    seeds = sorted(observations)
    families = sorted(observations[seeds[0]])
    if not families or any(set(row) != set(families) for row in observations.values()):
        raise ValueError("Every seed must retain the same task families")
    counts = np.array([len(observations[seeds[0]][family]) for family in families])
    if min(counts) < 1 or any(
        [len(row[family]) for family in families] != counts.tolist()
        for row in observations.values()
    ):
        raise ValueError("Every seed must retain the same tasks within each family")
    sums = np.array([[sum(observations[seed][family]) for family in families] for seed in seeds])
    if not np.isfinite(sums).all():
        raise ValueError("Paired effects must be finite")
    seed_effects = sums.sum(axis=1) / counts.sum()
    mean = float(seed_effects.mean())
    sd = float(seed_effects.std(ddof=1)) if len(seeds) > 1 else None
    seed_interval = None
    if sd is not None:
        margin = float(t.ppf(0.975, len(seeds) - 1) * sd / np.sqrt(len(seeds)))
        seed_interval = [mean - margin, mean + margin]

    rng = np.random.default_rng(rng_seed)
    by_family = rng.multinomial(
        len(families), np.full(len(families), 1 / len(families)), size=draws
    )
    covered = by_family @ counts
    effect_matrix = (by_family @ sums.T) / covered[:, None]
    conditional = effect_matrix.mean(axis=1)
    crossed_interval = None
    if len(seeds) > 1:
        by_seed = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=draws)
        crossed_interval = np.quantile(
            np.sum(effect_matrix * by_seed, axis=1) / len(seeds), [0.025, 0.975]
        ).tolist()
    return {
        "training_seeds": seeds,
        "families": len(families),
        "tasks": int(counts.sum()),
        "seed_differences": dict(zip(map(str, seeds), seed_effects.tolist(), strict=True)),
        "difference": mean,
        "seed_sample_sd": sd,
        "seed_t_ci95": seed_interval,
        "conditional_family_ci95": np.quantile(conditional, [0.025, 0.975]).tolist(),
        "crossed_seed_family_ci95": crossed_interval,
        "direction_counts": {
            "greater": int(sum(seed_effects > 0)),
            "equal": int(sum(seed_effects == 0)),
            "less": int(sum(seed_effects < 0)),
        },
    }


def matched_family_effects(
    after: dict[tuple[str, str], dict], before: dict[tuple[str, str], dict], metric: str
) -> dict[str, list[float]]:
    if not after or after.keys() != before.keys():
        raise ValueError("Compared cells must have exactly the same task and decoding coverage")
    by_task: dict[tuple[str, str], list[float]] = defaultdict(list)
    for task, decode in sorted(after):
        left, right = after[task, decode], before[task, decode]
        if left["family"] != right["family"]:
            raise ValueError("Task family changed across methods")
        by_task[left["family"], task].append(float(left[metric]) - float(right[metric]))
    out: dict[str, list[float]] = defaultdict(list)
    for (family, _), values in by_task.items():
        out[family].append(float(np.mean(values)))
    return dict(out)
