# Private research recovery

## Scope and retention

The frozen [submission](submission-freeze.md) stays immutable. The 17 December
inventory found no running user jobs. Yale reported 4,933,800 of 5,000,000
project file slots consumed. [Course accounts are temporary](https://docs.ycrc.yale.edu/clusters-at-yale/access/courses/).
[Bouchet scratch](https://docs.ycrc.yale.edu/clusters/bouchet/) has a 30-day purge.
Its 212 transport bundle commit IDs all exist in the restored Git mirror.
Scratch model caches are reconstructable. The only unresolved links in
the scoped scan were 43 W&B debug-log targets. No original was removed.

For this recovery P0 covers training lineage, retained optimizer checkpoints,
batches, evaluation evidence, accounting, Git history and the exact trainer
and worker images. P1 includes secondary diagnostics and exports. P2 includes
regenerable logs and caches. This is a working classification pending any
separate preservation specification. The size estimate covers the matched
PDB studies, not the full account or every earlier pilot.

| Reconciled source | Evidence |
|---|---|
| Tasks 25–28 | 162 distinct physical allocations, including canceled jobs. All have corresponding allocation files. |
| 26 training runs from Tasks 21–25 | 181 retained checkpoint payloads and 525 batches verified against their markers. 370 iteration positions lack retained state. |
| Transfer inventory | 187 state paths including qualification records, deduplicated to 162 SHA-256 objects. Four shards contain 7,421 small-file paths. Two SIF digests match the historical execution. |
| Exceptions | Initial checkpoints precede optimizer moments. Control has no archived teacher traces. Seed 2030 is partial and excluded. No inferred optimizer or teacher state. |

The private index includes source paths, times, modes, object digests, versions and
shard membership. Preserve the receipt separately. Never publish it or load
arbitrary pickled checkpoints. Dataset and probe sources with private fixtures
stay in their existing authorized local stores. They are separate recovery
dependencies. The account-specific billing details, PDF candidates, cache
logs and credentials are excluded. For the matched data, check that the
manifest digest is `58af9abb5c6e727312dfbc73b78364a6c8e5380a2760bbfaa7b84c5a6cfc8930`.
Use the private Task 26 audited cohort and Task 22 tokenized references for probes.

## How the transfer works

Use a private directory with umask 077. Run `scripts/recovery_inventory.py ROOT
--hashes` from the [transfer infrastructure](https://docs.ycrc.yale.edu/data/transfer/)
to write JSONL. Reconcile locally with `scripts/recovery_inventory.py SCAN
--submission SUBMISSION`. Review every source before marking it approved.
Never infer upload permission from priority. For small files, pass a reviewed
JSON array of path, sha256 and approved fields to `scripts/recovery_archive.py
pack NEW_DIR --root ROOT --review REVIEW`. Keep index.json and its digest.

The dedicated us-east-1 Standard bucket uses enforced ownership, blocked
public access, AES256 server-side encryption, TLS enforcement and versioning.
Research writes require [conditional creation](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html)
and deletion is denied by policy. Administrators can still change that policy.
No automatic research expiry. Interrupted uploads expire after seven days.
Working versions expire after 30 days current and 90 days noncurrent.
`scripts/recovery_bucket.py` is for initial provisioning, never restore.

Use `scripts/recovery_direct.py BUCKET_RECEIPT REVIEW RECEIPTS SENDER_COMMAND ...`
on the controller with Python 3.12, boto3 and an authorized session. The command
starts `scripts/recovery_sender.py` in the reviewed source directory via SSH.
The sender receives short-lived authorizations for individual, hash-bound
parts over stdin. It never needs an AWS profile. Run disjoint lists only.
Resume with the same review and receipt directory. Verify the completed
version's length, composite SHA-256 and encryption. If completion was ambiguous,
reconcile the existing object before retrying. For local shards use the archive
CLI upload and verify commands with a pinned index digest. Never delete a
source based on a transfer exit code.

## Restore without Yale

On a clean host with Python 3.12 and boto3, use a read-only identity with
s3:GetObjectVersion for the specific archive objects. Keep the trusted
`restore-receipt.json` outside Git. The command downloads the pinned index,
selects only the necessary objects and verifies every materialized file.
Allow free space for a shard (up to 2 GB) plus the recovered files. Each
state path is independent after restore, so restoring everything uses more
space than the deduplicated archive.

```sh
umask 077
run=runs/repair-selfplay-2026-task21-pdb-prompt-v2/B-seed2026
python scripts/recover_study.py "$RECEIPT" "$ROOT" \
  "$run/checkpoints/000006" "$run/iterations/000007.json" "$run/batches/000007.json" \
  local/self-play-research/runs/preservation/submission.bundle \
  local/self-play-task25-28/runs/task27/B-seed2026-128/manifest.json \
  local/self-play-task25-28/runs/task28/B-seed2026-128/complete-utility.json
git clone --branch v0.1.0-yale-cpsc5880 \
  "$ROOT/local/self-play-research/runs/preservation/submission.bundle" course
evidence="$ROOT/local/self-play-task25-28/runs"
PYTHONPATH=src python scripts/recovery_check.py "$ROOT/$run/checkpoints/000006" \
  "$evidence/task27/B-seed2026-128/manifest.json" course/configs/task21-main.json \
  "$DATA" "$ROOT/$run" "$evidence/task28/B-seed2026-128/complete-utility.json"
```

For CUDA, also restore the images prefix, mount the private inputs, verify
their original hashes, start the isolated worker and check the canary.
The CPU check reads archived CUDA RNG bytes without applying them. It tests
restored momentum with a zero-gradient step. It cannot prove GPU equivalence,
full policy replay or a successful training continuation. Never resume the
historical job. Use a separate output root and independent experiment identity.

## Observed recovery on 17 December

The version listing contained 172 object versions totaling 126,863,671,252
bytes and zero open multipart uploads. The pinned recovery index covers
7,740 logical paths and 169 data objects. The other three objects are two
indexes and a private recovery receipt. The Standard rate returned by AWS for us-east-1 was $0.023 per
GB-month in the first tier. Budget approximately $2.92 per month before
credits at the observed volume, excluding requests, transfers and growth.
The private receipt is in `runs/preservation/restore-receipt.json` in the
research worktree. A backup is under `research/catalog/` in the bucket.
Keep a trusted copy of the receipt digest separately and verify any retrieved
receipt against it before use. No GPU allocation was made.

The restored mirror passed full fsck and the annotated tag resolved to
the submission commit. B seed 2026 at 128 episodes passed CPU checks against
the original data manifest, adapter digest, 400 AdamW parameter states and
RNG records. Its successor contains three proposal groups and eight tasks
(32 episodes). Repeating the explicit zero-gradient step three times
produced 0.023338190078819772 each time. The archived H200 result was
0.023338190070426753. Absolute error 8.39e−12 exceeds the CPU repeat
range of zero. Preserve that discrepancy. No GPU parity claim follows.

`scripts/check_archived_signals.py HISTORY COMPLETE_GATES` reproduced all
28 candidate gap summaries exactly over three repetitions per group
(424,446 sampled tokens). Maximum absolute CPU sigmoid difference from
the archived gate values was 1.19e−7. These are recovery diagnostics.
The shared-step mechanism and behavioral endpoints await approved compute.

## Device compatibility test

In the CPU control, saving and reloading the recovered B optimizer and adapter
reproduced the same random draw, next zero-gradient displacement and adapter
digest as uninterrupted execution. The temporary test checkpoint was discarded.
This checks the local save boundary only.

After separate compute approval, mount the restored archive read-only, copy
the matching configuration from the frozen tag into the restore tree before
mounting it, and use an empty separate output location. Run inside the
recovered trainer environment with the original worker, image digests and
`SELFPLAY_WORKER_URL`. Use one visible GPU and the original model revision. The default target is
an H100. A separately identified compatibility diagnostic can select
`--device l40s` or `--device rtx-pro-6000`. The replay that expects historical
H200 results still checks the original runtime.

```sh
PYTHONPATH=src python scripts/device_pilot.py --root "$ROOT" --data "$DATA" \
  --manifest "$evidence/task27/B-seed2026-128/manifest.json" --output "$NEW_OUTPUT"
```

This diagnostic pins the B manifest and successor, checks sandbox isolation
and the canary, and repeats the archived shared step three times. It records
support exits, clipping, gradient and displacement metrics, snapshot equality,
peak memory and time. A private diagnostic checkpoint tests reload by comparing
the next explicit momentum step against uninterrupted execution. The test
does not resume course training. The initial training code and final course
code have different source digests. Both are recorded so any discrepancy
cannot be assigned to hardware alone. Compare the archived metrics with
each three-run range and inspect snapshot differences before interpreting
any later replay. No automatic promotion to training or historical equivalence.

### AWS verifier preflight

On Ubuntu 24.04 with Apptainer 1.6.1 and Slurm 23.11.4, a dedicated
one-task Slurm step initially exposed two hardware threads. The worker
correctly rejected the allocation on its CPU limit check. Apply a one-CPU
quota to the dedicated Slurm step scope and rerun the preflight. Run the
trainer outside that scope. The verified AWS setup passed all 18 checks,
including the deliberate memory-limit test and cleanup. Slurm reported
an OOM event for that test as expected. The separate PDB canary accepted
the reference repair and detected the defect in the original program.

Scope the download authorizations to exact archive object versions.
Verify the downloaded tar shard or standalone object and each restored
file before starting the model. Run the worker on loopback using the
recovered image and a transient token. Set the instance to terminate on
shutdown, start the deadline at boot, and confirm termination after
collecting the diagnostic records.
