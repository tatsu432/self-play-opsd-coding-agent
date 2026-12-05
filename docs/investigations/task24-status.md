# Task 24 execution status

## Completed reconciliation · December 5

All planned core evaluations, both strength-matched A′ training runs and their
Original and Generous evaluations, and all corresponding offline verifications
are complete. The final Generous seed-2026 A′ job 35807686 completed its main
step and full receipt (35/64); its separate helper was cancelled at shutdown.
CPU-only offline replay 35825762 completed exit 0. Generous A′ results are
35/64 and 38/64 in seeds 2026 and 2027, respectively. No further GPU job is
needed. The final accounting includes all failed and resumed allocations and
reused timing tranches: 521,810 H200-seconds (144.9472 H200-hours). The
[completion record](../task_completion/24-scientific-refinement.md) and
[results](../report/task24-results-and-discussion.md) describe the findings,
limitations and validation. Private data and trajectories remain ignored.
The final W&B [inference](https://wandb.ai/tatsu432s/self-play-opsd-coding-agent/runs/c8ba3381ac1fad21516ba561),
[training](https://wandb.ai/tatsu432s/self-play-opsd-coding-agent/runs/a95cc0500e2632fd8e0c31ee)
and [offline](https://wandb.ai/tatsu432s/self-play-opsd-coding-agent/runs/971cddffed5ade01e709c11d)
runs report finished. The cloud API lists the expected table artifacts and
figure files; its history scan returned no rows, so the hosted history display
and individual table contents have not been independently verified.

## Earlier December 5 snapshot

As of the latest December 5 reconciliation, all four Generous and all four
longer-interaction primary cells and their offline verifications are complete.
All three 24-family decoding replications and the advertised/enforced factorial
are complete. A′ seed 2027 job 35682486 stopped safely at checkpoint 20
and 512 attempted episodes without a completion marker; finalization continuation
35789398 completed and wrote the marker. Checkpoint 20 identity and its three
checksums were verified. Original and Generous eight-task timing jobs 35792924
and 35792928 were submitted once. Original timing 35792924 completed;
its full continuation 35794667 completed, reusing the eight records; it verified
30/64 tasks. Offline verification 35803906 completed successfully.
Generous timing 35792928 and full continuation 35795654 completed, reusing
the eight timing records; A′ verified 38/64. Its main evaluation step exited
0, while separate helper step 0 was marked out of memory. Offline verification
35809019 completed successfully. Seed 2026 job 35682487 timed out with its verifier
connection closing; its last complete checkpoint 19 recorded 460 attempted
episodes. Continuation 35789402 completed at 512 episodes and wrote its
completion marker; checkpoint 21 identity and all three checksums verified.
Original and Generous timing jobs 35805813 and 35805814 were submitted once.
Original timing and full continuation 35807447 completed, reusing the eight
records. A′ verified 31/64; offline verification 35816775 completed successfully. Generous timing 35805814 completed; full
continuation 35807686 was submitted once and reuses its eight records.
Inspect their ledgers and never duplicate them. Source-transfer jobs 35747042,
35747052, 35747345 and 35747830
completed, as did their offline verifications 35767162, 35767804, 35767836
and 35768773. All four complexity-transfer evaluations 35750635, 35751130, 35751356 and
35751358 completed. Offline verifications 35775154, 35775329, 35776494 and
35777566 completed. The latest fetched terminal total was 507,587 H200-seconds,
including both A′ training continuations and completed evaluation allocations,
excluding active jobs.
Check the live scheduler, storage quota and each immutable allocation ledger
before continuation; never duplicate an active or completed job.
To relieve shared file-count pressure, the clean, inactive checkout
`0138dbccae60d7b3f2d09fe697094e91b998996e` was removed after verifying its
exact commit is retained locally and its `runs` entry is a symlink to the
preserved run storage. Shared quota is affected by other project activity.
The same checks preceded removal of clean inactive checkouts
`029d184cf40f81a24941ee7014b959ee0b1aa2d9`,
`0331bfc9c72c7bbe6186f31cea059af7a5e3cd94` and
`0465b20cc8bd47fac72c99b912e67a5232050796`; their local data directories
contained no files and their run-storage symlinks were preserved at target.
The same verified cleanup was performed for inactive checkouts
`080e33da0760553817346993a723072dfde4d639`,
`0ac77cde4bc5f70ba2b3eb9e457749e3106a2bc5` and
`0d44bbdfe01d5c20cf959553f9f927f1f85d4def`.
After the same checks, inactive clean copies of
`0d552977fd0fc6f55975df7771a9f8d50294d45f`,
`0ded64525af17e3ebf46001a2cee066d09953640` and
`122604ebbe432da8225aab3eb4315fbbbeeeff12` were removed.
The same verified cleanup removed inactive copies of
`126966be1b6d5945de1ad48700615b492bab6ab7`,
`1413994815ffc954a0153480b40b24d2c0ba17e8` and
`1528a73a026161ea7fe56075afdd1201e778d166`.
The same checks preceded removal of inactive copies of
`15989f41dfe32b1eda946058fc5ab623d33c5a4e`,
`1894c9339f7691d4c918901050444643efa92a87` and
`1a251f62cc6a82508d2f97d8a0a62cd52e195a2d`.
The same checks preceded removal of inactive copies of
`1bc5fbeda81d4f74b7175b9be93aa5f13fec4456`,
`1cdc9f8b856c91a7532f88d21cb440d115fc1b57` and
`213647ab03e70ad94cc196cf4e1bb1a6f66c9f9c`; the last had an untracked
`runs` symlink pointing to the preserved shared run directory.

## Earlier December 4 snapshots

As of December 4, the four full Generous cells and their offline verifications
are complete. B verified 34/64 and 32/64 tasks across seeds 2026 and 2027;
Control verified 27/64 and 29/64. Calibration job 35675594 completed and fixed
the A′ coefficient at 0.04477905977177654. A′ training jobs 35682487 and
35682486 are running and have committed iteration 4. The first four independent
decoding evaluations (35703390–35703393) are running; their paired Original
cells, further decoding seeds, interaction timing, advertised-budget factorial,
and transfer timing cells are queued. Reconcile Slurm and each immutable ledger
before any continuation; never duplicate a completed or active allocation.
The four 24-task Generous decoding cells for inference seed 24021 completed
with all receipts present; their four Original partners are running. The main
evaluation step of job 35703390 completed successfully, while Slurm recorded an
out-of-memory state for its separate helper step 0; retain that detail when
interpreting accounting. The latest completed allocations total 91,464
H200-seconds, excluding active jobs. Shared project storage has approximately
2,700 free file slots and needs
continued monitoring. The analysis and report remain preliminary until the
queued evaluations and A′ controls have been reconciled.

Later on December 4, both A′ jobs reached iteration 6. All four eight-task
interaction timing jobs completed, and their full continuations were submitted
once as 35713874, 35714549, 35714818 and 35714834. The seed-24021 decoding
replication completed all eight 24-task cells. Three Original cells for seed
24022 also completed; terminal Task 24 allocations totaled 120,679
H200-seconds at the last accounting fetch. The Yale VPN then disconnected and
Cisco could not verify its server certificate; the security warning was not
bypassed. The last observed jobs were running or pending. Reconnect securely,
then reconcile Slurm and the immutable ledgers before submitting anything.

After reconnection, Slurm and the ledgers were reconciled: the A′ runs had
reached iterations 8 (2026) and 7 (2027), with six jobs running and 26 pending.
Three additional decoding cells completed successfully during the outage.
Terminal allocations total 134,453 H200-seconds, excluding running jobs. The
shared project filesystem had 2,194 free file slots at that check.

## Historical launch notes

The archived Original-budget analysis and the release-level sensitivity check
are reproducible. Yale authentication succeeded on December 4. The matched Task 23 receipts
were recovered and the interaction estimate is −9.375 points with a paired
conditional family-bootstrap 95% interval of [−21.875, +3.125]. The project
file-count limit was reached. Four clean historical checkouts were removed
after verifying their Git commits were retained locally, and regenerable
Python bytecode and three verified transport bundles were removed.

Jobs 35673637 and 35676579 failed with H200 out-of-memory at 40,960 and
32,768 context tokens after 60 and 64 GPU-seconds respectively. Context probe
35677860 completed at 24,576 in 67 seconds. Calibration 35675594 remains active. Parity replay 35678170 completed exit 0
at eight matched tasks in 1,204 GPU-seconds. Generous eight-task timing cells
35679407, 35679410, 35679411 and 35679412 were each submitted once and are
running from immutable commit 0e682629c66f40b5dd56d2e36d5fe11939a5f40b. Inspect their ledgers and
Slurm before taking further action, and never submit duplicates.

| Work | Evidence available |
| --- | --- |
| Original-budget reanalysis | Task-level Initial, Control, A, and B receipts for both seeds and four frozen splits |
| Original-to-relaxed interaction | Matched task-family interaction interval reproduced |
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

## Live work · December 4

Calibration job 35675594 completed exit 0 in 3,938 H200-seconds, with 24
training-only paired records and fixed coefficient 0.04477905977177654.
Its archived receipt is under ignored `runs/task24/evaluations/calibration/`.

The 24,576-token context cap passed. Timing cells for Control/B 2026 and B
2027 completed and their full cells were submitted as jobs 35681873,
35682399 and 35682415. Control 2027 timing job 35679411 remains running.
A′ training jobs 35682487 and 35682486 were submitted once for 2026 and 2027.
Inspect the existing Slurm jobs and private allocation ledgers before every
continuation. Reuse timing records. All these runs use immutable commit
0e682629c66f40b5dd56d2e36d5fe11939a5f40b.

## Generous paired endpoints and follow-up queue

All four 64-task Generous cells completed, and all four isolated offline
trajectory verifications completed. Under the shared 24,576 context cap,
B verified 34/64 and 32/64, versus Control 27/64 and 29/64. B-minus-Control
is +7.8125 percentage points with conditional family-bootstrap interval
[−1.5625, +17.96875]. The Generous-versus-Original interaction is −2.34375
points [−13.28125, +8.59375]. The completed historical Original-versus-relaxed
interaction is −9.375 [−21.875, +3.125] points. These intervals condition on
two training seeds and the common task set. See the Task 24 report and
aggregate figures.

The More-interactions timing jobs are 35703736–35703739. The first independent
decoding-seed block is 35703390–35703397. Further independent-seed blocks use
35704794–35704809 and 35704892–35704893, with some unused Slurm IDs in those
ranges. Advertised/enforced diagnostics use 35704896, 35704898–35704900,
35704902, 35704912, 35704914 and 35704915. Exact cell-to-job associations and
all reservations are authoritative in each private `allocations.json`.
Never duplicate an active or completed logical cell.

The four full longer-interaction cells completed: B verified 27/64 and 29/64,
and Control verified 23/64 and 27/64. The pooled contrast is +4.6875 points
[−4.6875, +14.0625]; its interaction with Original is −5.46875 points
[−17.96875, +7.03125]. Offline verification is complete for all four cells,
including job 35767118. Cross-source and complexity transfer
cells are running or queued under their existing allocation ledgers.

The two A′ training jobs 35682487 and 35682486 remain active. The published
aggregate accounting reports reconciled completed allocations only. Include
every live and resumed allocation when producing the final total.

Aggregate W&B SDK delivery completed for inference run
`9da35f76ff99bf62b4dedd27`, training run `edea34c9ff3a40a075d78133`,
and offline diagnostics run `123ec5849146b01e74f4d13f`. These contain
aggregate tables from the completed Generous analysis. Cloud table values
have not yet been independently downloaded and checked.
