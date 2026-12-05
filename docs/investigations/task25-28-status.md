# Tasks 25–28 execution

## December 5, 2026 launch

The operational baseline is main commit `801cc953`. All 12 existing
512-episode endpoint markers and their declared checkpoint files were present
on Yale. Original C/D evaluation receipts for both historical seeds were
reverified, and the paired analysis reproduced the published original-budget
counts from the historical task-level records. This check contains the two
original training seeds.

| Logical cell | Slurm job | Immutable execution |
| --- | ---: | --- |
| Control seed 2028 | 35833766 | `47391c3` |
| B seed 2028 | 35833768 | `47391c3` |
| A′ seed 2028 | 35833835 | `47391c3` |
| A seed 2028 | 35834551 | `47391c3` |
| C seed 2028 | 35834562 | `47391c3` |
| D seed 2028 | 35834565 | `47391c3` |
| CPU cohort qualification | 35834359 | `e7b7fd7` |
| A′ Original source transfer 2026 / 2027 | 35834601 / 35834603 | `e7b7fd7` |
| A′ Original complexity transfer 2026 / 2027 | 35834602 / 35834604 | `e7b7fd7` |
| Gating replay pilot, B seed 2026 at 128 episodes | 35834742 | `a1c776d` |

One rejected CPU submission used an evaluation controller ID as its worker
template. It allocated no resources. The accepted submission reused the
verified B training controller and the exact same staged candidate identity.
The CPU scan started from 27 fresh same-source, 56 cross-source, and 118
potential double-mutation families. These are compatibility candidates.
The worker and the prior-family audit determine final cohort counts.

The project filesystem briefly showed 227 free file slots. Twenty clean,
inactive deployment copies were removed after confirming their Git objects
locally and verifying that their data and run links led to preserved stores.
The next live check showed more than 10,000 free slots. The preliminary
288 MiB local candidate serialization was superseded by a verified 43 MiB
staged bundle. The earlier locally generated inventory and digest are retained.

Use `scripts/refinement_status.py --task 25 --verify-endpoints` to fetch the
small endpoint, milestone, and scheduler receipts. Task 26 uses the same
status script with `--task 26`. The immutable execution commits above must
be retained while their allocations are active. Reconcile successful main
steps, checkpoint records, and physical Slurm time before counting an endpoint.
The local status files under `runs/task25/` and `runs/task26/` contain the
accounting records. Bulk data remain in Yale course storage during this phase.

## Current evidentiary limits

No new seed endpoint is complete as of this entry. The new seed-level
pipeline reproduced the historical Original B−Control (+10.16 percentage
points), A′−B (+3.91), and A′−Control (+14.06) means across the two archived
seeds. These are historical-panel estimates. Test the seed extension and
the frozen fresh task families before revising the research claims. Training
or evaluation outcomes from interrupted and resumed logical cells count once.

## Live continuation

Control, A, B, and A′ registered the same seed-2028 initial adapter
with prefix `2a5e1bdd4771`. The authoritative full hash is in each cell's
health or checkpoint record. Development inference at zero
episodes has started in those four arms. C and D share the same pending
replication wave. No 512-episode result is available yet.

The audited follow-up execution is `05ad23e`. The local desktop service
`com.selfplay.task25-28.watcher` reconciles job and receipt state every three
minutes, preserves original code for verified training continuations,
stages fresh and endpoint evaluations when eligible, and writes
`runs/task25/watcher.log`. Historical worktree files provide the small
source receipts. Yale allocations continue independently if the desktop
watcher or SSH session stops. Check the existing ledgers before any manual
submission.

Final local validation for the implementation passed 514 CPU tests, with
19 skipped and 19 deselected. Ruff lint and formatting and mypy passed.
Four baseline charts were rendered and visually reviewed. The baseline-only
figures remain in ignored local storage while the new results are pending.
See the [workshop report draft](../report/tasks25-28-workshop-draft.md).
