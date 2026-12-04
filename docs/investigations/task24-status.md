# Task 24 execution status

The archived Original-budget analysis and the release-level sensitivity check
are reproducible. New Yale allocations are pending authentication. The Yale host
responded to SSH and required keyboard-interactive authentication. No Task 24
job was submitted in this implementation session.

| Work | Evidence available |
| --- | --- |
| Original-budget reanalysis | Task-level Initial, Control, A, and B receipts for both seeds and four frozen splits |
| Original-to-relaxed interaction | Point estimate reproduced from released counts. Joint family interval awaits the matched relaxed receipts |
| Generous and additional inference | Frozen evaluator, historical parity check, context probe, and resumable timing tranches implemented. H200 validation pending |
| Anytime repair | Private trace writer and isolated offline replay implemented. No new trajectories collected |
| A′ | Calibration replay and two matched training controls implemented. No calibration or training allocation recorded |
| Proposer utility | Stretch experiment pending an independent diagnostic probe and archived snapshot inventory |

See the [preliminary report](../report/task24-results-and-discussion.md) and
[Task 24 specification](../task/24-final-scientific-refinement.md).

## Reproduction and launch

The final analysis consumes the original Task 21/22 controller receipts and
fetched artifacts, the frozen PDB repository, and the Task 23 and Task 24 ledgers.
The paths below are defaults when the inputs are available in this checkout.
Keep bulk archives on Yale or use explicit paths to existing verified copies.

```bash
uv run selfplay hpc inspect
uv run --frozen python scripts/fetch_task23.py
uv run --frozen python scripts/fetch_task23.py --task24
uv run --frozen python scripts/analyze_task24.py \
  --dataset data/task21/pdb-solver-v1 --output docs/figures/task24
uv run --frozen python scripts/plot_task24.py \
  docs/figures/task24/statistics.json --output docs/figures/task24
```

Use the normal immutable Yale checkout sync. Select prior controller IDs from the
original completed Task 21/22 training manifests and reconcile current queue and
quota. Evaluation staging takes a verified source receipt, frozen control, method,
and budget. For the parity tranche, use Original with `--limit 8 --parity-archive`
pointing to the matching private historical task receipts. This records only
parity hashes in the manifest. For Generous, submit the context probe at 40,960
with `--stage probe`. Use 32,768 and then 24,576 if the frozen runtime cannot fit
the higher limit. Keep the selected context cap fixed across paired cells. Then
submit eight tasks per cell with `--stage eval --limit 8` and expand with
`--stage eval` after reconciling the tranche. Submit `--stage offline` against the
same manifest and identity after the inference receipt is complete.

Use `scripts/stage_task24_training.py --stage calibrate` with the completed B
training template. Fetch and freeze its calibration receipt before staging
`--stage train` for seeds 2026 and 2027, each with its completed A template.
The A′ checkpoint receipt and control are fetched by `fetch_task23.py --task24`.
When staging an A′ evaluation, pass the new receipt and control plus the historical
A receipt as `--template-receipt`. Use the same logical cell on recovery.

Task-level traces, calibration groups, program fixtures, and checkpoints stay
in private ignored storage. Aggregate W&B publication uses
`scripts/publish_task24.py docs/figures/task24` after reconciliation.
