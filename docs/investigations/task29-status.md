# Task 29 execution record

## Scope on December 25, 2026

The seed-2026 B and UG endpoints are complete at 512 attempted episodes.
Both checkpoint objects and final training traces passed exact S3 version,
size, encryption and SHA-256 checks. B/2027 is preserved at 96 episodes.
No training was dispatched. The six remaining arms require the seed-2026
comparison and a separate performance and compatibility decision.

The historical trainer is `0eab1ff`. The panel runs the unchanged evaluator
at `39fd3cf`. Preserve those source trees for historical resumes. Neither
the buffered decoder nor the shared-gradient class is enabled for the panel.
Use the [frozen protocol](../../configs/portable-online-matched-v1.json).
Private paths below are relative to `runs/preservation/aws-h100-pilot`.
Never commit this directory, result rows, model files or signed links.

## Resource reconciliation

The course account was available. Roberts scratch usage was 6,091/10,240
GiB and 4,858,701/15,000,000 files. Project storage was at 99% of its
file quota, so the new inputs went to scratch. The pinned images and
worker isolation canary passed. Yale job **38384058** remains held at
an obsolete 444 episodes. Never release it or execute dependency **38384068**.
An initial Slurm test estimated December 27 or later for a suitable L40S.
A later scavenge GPU test estimated December 29.

The AWS identity matched the archive. There were zero active instances,
project volumes or existing panel object versions before dispatch. Two
empty December 19 lane locks had no live owner and were preserved in
`t29/`. The general pause remains in effect. AWS fallback is scoped to
the frozen behavioral evaluation. No paid training or optimization runs.

Cost Explorer reported an estimated **$277.34 before credits** for November
through the inspection on December 25 Eastern, with billing lag possible.
The approved ceiling is $5,000. Reserve $500 for lag and the full $19.15
per panel allocation when checking headroom. This includes the $3/hour
Spot ceiling for 323 minutes ($16.15), $0.50 for CPU staging and a $2.50
storage and transfer allowance. The latter two are planning allowances.
At the observed $1.951/hour the first two full-duration GPU allocations
would cost $21.01 before credits. The global limit of 80 panel allocations
includes interruptions. Never equate a reservation or launch-to-receipt
duration with the final bill.

## Evaluation in progress

Two private packages, `panel-b2026-B-i000` and `panel-b2026-UG-i000`,
each cover [0, 20). CPU staging completed, both temporary CPU instances
terminated and both GPUs started on December 26 UTC. Each has a separate
isolated worker. Workload, worker, partition, supervisor and external
cutoff are 275, 290, 300, 295 and 323 minutes. Both exact-instance IAM
permissions, delete-on-termination disk flags and independent schedules
were verified. The first cutoff times are 07:33:41 and 07:33:46 UTC.

The first receipts in each arm matched the frozen manifests, endpoint
hashes, evaluator, FP32 L40S runtime, Original budget, tasks and seed
36001. The independent progress observer polls atomic files and saves
versioned cumulative evidence. It measures setup and estimates loading
time by subtracting the first task's wall time. GPU memory here is
sampled device usage, distinct from allocator peaks in training.

The local follower waits for both timing slices to settle. It requires
the same pause file, no `stop-panel` marker, verified receipts and
cleanup, billing headroom and no live project instances before the next
pair. It selects the next unclaimed contiguous offsets using measured
p95 task latency, 15% time margin and ten minutes for setup. It stops
starting new work at **2026-12-27 05:00 UTC** to reassess Yale availability.
This is a dispatch window, not a forecast of completion. The first
controller process and the local follower need a running Mac, connectivity
and valid AWS credentials. AWS shutdown and S3 uploads run independently.

Before any action inspect `panel-dispatch.json`, `t29/follower.pid`,
`t29/follower.log`, both live EC2 and S3 records and each package's
`stage-pending` and `gpu-prepared` pointers. Check the process command,
not just the PID. Never relaunch a pending record. A lost local monitor
can resume the original settlement script after reconciling which cleanup
steps have already executed. Missing terminal evidence, upload failure
or a Spot interruption requires reconciliation against the last versioned
progress snapshot. Never infer a zero offset from a missing final file.
A verified timeout prefix retains every completed attempt. Only the
remaining offsets may be reserved. `scripts/dispatch_panel.py` previews
without `--runner`. The wrapper requires the existing private transport
and IAM setup. Keep each allocation's actual EC2 and storage charges in
the private ledger.

## CUDA development qualification

Yale CPU job **38645134** completed in 22 seconds with zero GPUs. It
rechecked both image hashes and the archived UG checkpoint at 256
episodes followed by update 12, the batch retried after an L40S OOM.
The eight groups contain 32 attempts and 190 turns. Selected short,
median and long contexts have prompts of 935, 2,338 and 4,520 tokens.
The longest archived prompt plus completion spans 8,616 tokens.

Job **38645213** is the sole queued L40S generation diagnostic, with
35 minutes, no requeue and no training. Check Slurm and the private
`t29-bench/code-1` snapshot and job directory on scratch before doing
anything else. This first screen uses 32-token caps, a profiler sample,
warm-up and three timed repetitions at sizes 1, 2, 4 and 8 subject to
memory. Its baseline first event marks logits availability, so compare
end-to-end timings and treat first-token timing as approximate. The
tracked CLI records sampling completion in subsequent comparisons.
An archived context screen cannot establish full OOM, recovery or
behavioral parity.

For further qualification, run `scripts/benchmark_portable.py --help`
inside the pinned trainer. Pass a restored `resume/` plus successor
`iterations/` and `batches/` tree, marker and batch checksums, and the
FP32 control. Use `--workload update` for complete archived gradients and
AdamW displacement. Use `--workload repair` with the isolated remote worker
and verified PDB development data. Compare `--engines baseline buffered`.
The optional compile engine and padded batches are experimental.
`--bytes-per-token` requires measured memory before concurrent repairs.
Run `scripts/qualify_portable_training.py --candidate` only after training
is eligible. Check exact trajectory, optimizer state, RNG, cursor and
adapter parity after restore. No candidate is promoted by a microbenchmark.
Require three timed repeats, at least 10% improvement on the relevant
end-to-end work, full memory regression and separate checkpoint compatibility
review. Leave behavior-changing methods in a separate comparison.
