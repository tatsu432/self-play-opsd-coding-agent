# Task 24 · Scientific refinement completed

Task 24 reanalyzed the frozen Task 21–23 records, then evaluated the matched
Control and B checkpoints under Generous and longer-interaction policies across
both training seeds and all 64 primary families. It also completed three
independent decoding-seed replications on 24 families, the advertised versus
enforced budget diagnostic, and the existing source and complexity transfer
cohorts. Intermediate accepted edits were replayed with hidden tests offline.

Under Original, B verified 56/128 repairs versus Control's 43/128. Under
Generous, B verified 66/128 versus 56/128; B minus Control was +7.81 percentage
points with a conditional task-family interval [−1.56, +17.97]. The change in
that contrast from Original was −2.34 points [−13.28, +8.59]. B used fewer
sampled tokens and measured seconds per attempt on these tasks. The shared
24,576-token context cap was selected after larger context probes exceeded H200
memory. Budget policies change multiple limits and model-visible messages.

The calibrated ungated A′ controls completed both 512-episode training runs.
At Original, A′ verified 61/128 versus B's 56/128; under Generous it verified
73/128 versus B's 66/128, with B minus A′ −5.47 points [−14.84, +3.91].
Calibration matches an archived median gradient norm approximately; it does
not match directions or curricula. These results do not establish a selective
gating advantage. Transfer did not reproduce B's primary advantage under
Generous, and the decoding replications show variable, uncertain interactions.
Intervals condition on the observed training runs; they are not training-seed
uncertainty. There is no qualified family-disjoint probe for the proposed
counterfactual proposer-utility experiment, so gradient density remains a
mechanistic observation rather than proof of learning utility.

The executed scientific checkout was
`0e682629c66f40b5dd56d2e36d5fe11939a5f40b`. Checkpoint identities and file
checksums were verified, timing tranches reused, failed and resumed jobs
retained, and private trajectories remain ignored. Actual Task 24 allocations
were 521,810 H200-seconds (144.9472 H200-hours), including failed and resumed
jobs. CPU-only offline verification is separate from this GPU total. Local
validation passed 522 tests (19 skipped, 4 deselected), Ruff lint and format,
and mypy (69 source files).

- [Results and scientific limitations](../report/task24-results-and-discussion.md)
- [Execution history, allocation accounting, and reproduction](../investigations/task24-status.md)
- [Aggregate statistics and figures](../figures/task24/)
- [Strength-matched ablation figure](../figures/task24/05-strength-matched-ablation.pdf)
- W&B aggregates: [inference](https://wandb.ai/tatsu432s/self-play-opsd-coding-agent/runs/c8ba3381ac1fad21516ba561), [training](https://wandb.ai/tatsu432s/self-play-opsd-coding-agent/runs/a95cc0500e2632fd8e0c31ee), [offline](https://wandb.ai/tatsu432s/self-play-opsd-coding-agent/runs/971cddffed5ade01e709c11d). Cloud files and artifact names were listed; history values were not independently verified.
