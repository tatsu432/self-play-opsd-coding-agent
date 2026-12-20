# Portable optimizer replay

The [AWS compatibility pilot](aws-device-pilot.md) supports a paired
exploratory replay on the L40S. Each intervention fixes the original
behavior probabilities, proposal groups, reward and optimizer state
within the same archived batch. The [protocol](mechanism-protocol.md)
defines the full update and the marginal displacement after subtraction of
the shared RL-plus-proposer baseline.

## B seed 2026 at 128 episodes

The run reconstructed all eight task groups, with 32 repair attempts.
The 32 frozen verified-edit probes passed preparation. The table uses
restored AdamW moments and includes the proposer. Probe gain is the
decrease in mean verified-edit cross-entropy from the original state,
in nats per edit token, with equal weight per task.

| Auxiliary intervention | Weighted gradient norm | Marginal displacement norm | Marginal cosine to gated | Full cosine to gated | Probe gain |
|---|---:|---:|---:|---:|---:|
| Gated | 0.002440 | 0.001465 | 1.00000 | 1.00000 | 0.00252183 |
| Norm-matched ungated | 0.002440 | 0.001487 | 0.95848 | 0.99985 | 0.00253621 |
| Fixed attenuation | 0.001864 | 0.001137 | 0.95847 | 0.99979 | 0.00241626 |
| Nominal ungated | 0.007147 | 0.004256 | 0.95172 | 0.99315 | 0.00347539 |
| Amplified gated | 0.007147 | 0.004188 | 0.99392 | 0.99390 | 0.00343275 |
| RL plus proposer baseline | 0 | 0 | | 0.99820 | 0.00202477 |

The norm-matched marginal step differed from the gated step by 29.1% of
the gated marginal norm. The corresponding change in the full update
was 1.75%. The matched ungated step decreased cross-entropy by about
0.0000144 nats per edit token more than the gated step. At the larger
auxiliary magnitude, both directions produced greater probe gain in
this batch. The direction contrast averaged over both magnitudes was
−0.0000285 nats per token for gating. This one batch gives evidence that
the gate changes the marginal update, with little difference in its
measured edit likelihood at matched magnitude.

The run used the frozen action contexts. It measured no new repair
outcomes, shuffled-gate effects or sustained training effects.
Gradient reconstruction took 2,482 seconds and evaluating the paired
updates and probes took 1,051 seconds. Peak Torch allocation was 36.07 GB.
The scope was the prespecified core-only replay on the L40S. The
course results remain on their original H200 lineage.

## Early snapshot replication

Both seed-2026 and seed-2027 snapshots used the same 32 prepared probes.
Each table row compares gated and dynamically norm-matched ungated
updates on one archived batch, with restored moments and the proposer.

| Seed | Attempted episodes at checkpoint | Repairs in successor | Marginal cosine | Marginal relative difference | Full cosine | Gated minus matched ungated probe gain |
|---|---:|---:|---:|---:|---:|---:|
| 2026 | 128 | 32 | 0.95848 | 29.08% | 0.99985 | −0.00001438 |
| 2027 | 128 | 20 | 0.95232 | 31.36% | 0.99934 | −0.00002137 |

Both batches show appreciable directional differences in the marginal
auxiliary displacement and small differences in edit likelihood after
norm matching. Amplifying gated or using nominal ungated increased the
gain in both early batches. For seed 2027, the respective gains were
0.00642485 and 0.00646892 versus 0.00498975 for gated and 0.00501113
for matched ungated. The second replay spent 1,234 seconds reconstructing
gradients and 1,054 seconds evaluating paired updates and probes. These
two batches reuse the same probe tasks and support a descriptive result.

Regenerate the aggregate table with
`PYTHONPATH=src python scripts/summarize_portable_replay.py`.
Pass `--snapshot RESULT_DIR MANIFEST` for each private replay. The script
checks the frozen result identity, snapshot, device evidence and prepared
probe digests, then emits comparable records for the restored optimizer.

## Exposure comparison

The later snapshots used the same frozen probe panel and added 60 archived
repair attempts for 112 across the four replayed batches. Each row still
compares interventions within a single batch.

| Seed | Attempted episodes at checkpoint | Repairs in successor | Marginal cosine | Marginal relative difference | Full cosine | Gated minus matched ungated probe gain |
|---|---:|---:|---:|---:|---:|---:|
| 2026 | 384 | 28 | 0.93799 | 38.05% | 0.99969 | +0.00001774 |
| 2027 | 384 | 32 | 0.92853 | 37.42% | 0.99965 | +0.00007589 |

![Full and marginal update differences and verified-edit likelihood over four snapshots](../figures/portable-replay.png)

Across all four snapshots, the marginal distance between matched updates
was 29.1–38.1% of the gated marginal norm. Full displacement distance
was 1.7–3.6% of the gated full norm. The raw gated gradient residual
after projecting onto the ungated gradient accounted for 8.5–9.6% of
gated gradient energy at 128 episodes and 15.5–23.9% at 384 episodes.
The matched likelihood contrast changed sign in both seeds at the later
exposure. Removing the proposer or using fresh AdamW moments preserved
the sign in all four snapshots. Fresh moments increased the absolute
likelihood contrast, so its size depends on optimizer state.

For restored moments with the proposer, the factorial comparison favored
the higher auxiliary norm in all four snapshots. Changing magnitude
raised average likelihood gain by 0.00066–0.00145 nats per token. The
absolute main effect of changing direction averaged over magnitudes
was 0.000029–0.000182. The interaction was largest on seed 2027 at the
later exposure. These are descriptive effects on a reused panel from two
seeds. The evidence supports changes in the marginal direction and an
exposure-dependent likelihood contrast. The shuffled controls below test token placement. The fixed probes
measure edit likelihood on archived contexts. Verified repair and
sustained learning require separate evaluations.

The nominal gated L40S replay matched the historical H200 clipping
decision in all four batches. The absolute difference in full update
norm was at most 5.30e−7. Original adapter hashes and direct device
equivalence remain subject to the [pilot limits](aws-device-pilot.md).
Later batch reconstruction took 2,038 and 2,189 seconds, followed by
1,066 and 1,065 seconds to evaluate paired updates and probes.

All replay receipt files were restored from versioned S3 objects and
compared byte for byte. The private catalog records all eight versions.
The Spot instance was terminated after recovery. From launch through
the termination request, the measured time was 22,330 seconds,
including setup and time awaiting reconnection. Integrating the observed
Spot prices puts the GPU subtotal near $13.92 before credits. Final
billing and minor CPU, disk and network charges are separate.

To reproduce the figure, pass the four-snapshot summary to
`PYTHONPATH=src python scripts/plot_portable_replay.py SUMMARY OUTPUT`.

## Shuffled gating and RLSD at 128 episodes

The complete follow-up replay used the same B seed-2026 checkpoint, eight
archived groups of four attempts and 32 fixed edit probes. With the proposer
and restored AdamW moments, all five norm-matched shuffles had slightly
higher edit-likelihood gain than the original gate. The gap ranged from
0.00001190 to 0.00001456 nats per token. Shuffling changed the marginal
optimizer displacement by 28.8–29.4% relative to the gated marginal norm.
The comparable norm-matched ungated difference was 29.1%. These five
permutations share one training batch and provide descriptive evidence.

![Marginal displacement and edit-likelihood differences between gating and its norm-matched controls](../figures/portable-shuffle-controls.png)

Regenerate this figure with `scripts/plot_portable_replay.py SUMMARY OUTPUT
--shuffles`. Each point compares a norm-matched intervention with the
gated update on the same batch. The vertical spacing separates the five
permutations for readability.

| Intervention | Edit cross-entropy reduction, nats per token |
| --- | ---: |
| Joint RL and proposer baseline | 0.00202477 |
| RLSD with proposer | 0.00245003 |
| Gated OPSD with proposer | 0.00252183 |
| Norm-matched ungated OPSD with proposer | 0.00253621 |

Removing the gated contribution from the one all-failed group reduced the
fixed-probe gain by 0.00005431 nats per token. Removing it from the two
all-successful groups reduced the gain by 0.00009736. The batch had no
two-success groups. These omissions change the shared optimizer input and
measure probe likelihood. They do not count new verified repairs.

The run completed in 8,391 seconds inside the supervisor. The Spot compute
estimate from launch through the terminal receipt is $5.34 before credits.
An earlier startup failure shut itself down before running the model and
adds about $0.08 in GPU compute. CPU staging, storage and network are
separate. The three versioned results passed SHA-256 verification. No
project instance or temporary volume remained during reconciliation.

## Extended controls at 384 episodes

Both later B snapshots completed the full shuffled-gating, RLSD and
reward-stratum replay. They reuse the 32 fixed edit probes. With restored
moments and the proposer, all five norm-matched shuffles trailed gating
at 384 episodes in each seed. This reverses the likelihood ordering in
the seed-2026 batch at 128 episodes. No new shuffle result is available
for seed 2027 at 128 episodes.

| B snapshot | Archived attempts | Gated minus shuffled range | Shuffled marginal distance | RLSD minus joint baseline | RLSD minus gated |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2026 at 128 | 32 | −14.56 to −11.90 | 28.8–29.4% | +425.26 | −71.80 |
| 2026 at 384 | 28 | +14.76 to +25.13 | 37.7–38.7% | +74.95 | −298.32 |
| 2027 at 384 | 32 | +69.94 to +75.94 | 36.0–37.4% | +127.13 | −143.30 |

Likelihood differences are in millionths of a nat per edit token.
Marginal distance is relative to the gated auxiliary displacement. The
five shuffles share an optimizer batch within each row. Their range
describes sensitivity to the five permutations.

Omitting the all-successful groups reduced fixed-probe gain by 0.000166
and 0.000130 nats per token in the later batches for seeds 2026 and 2027,
respectively. Omitting the two all-failed groups in seed 2026 reduced
gain by 0.000109. Seed 2027 had no all-failed group. Seven of eight
attempts in the seed-2026 all-failed stratum had invalid calls, and
seven had truncated thinking. These are properties of the archived
training attempts. The omission outcomes measure edit likelihood.

The two later runs passed checksum and exact S3 version verification.
The separate seed-2027 verifier run at 128 episodes reached its four-hour
workload timeout and uploaded a versioned terminal receipt with exit 124.
The run yielded no complete paired verifier outcome. The earlier
bootstrap attempts for these three jobs stopped before model execution
on a staged source-commit check. They retained failure receipts, and
the corrected runs used the intended code pin.

From the corrected launches through closure of their Spot requests,
the allocations were 8,447 and 8,610 seconds for the later replays, and
14,952 seconds for the timed-out verifier job. At the observed Spot
price of $2.2398 per hour, their estimated total GPU cost was $19.91
before credits. Request closure can lag instance termination. This
estimate excludes the three brief bootstrap attempts and separate CPU,
storage and transfer charges. The GPU instances and their temporary
disks were absent at reconciliation.

## Paired verifier and four-batch continuations

The seed-2027 B checkpoint at 128 episodes completed the 36-attempt
paired verifier retry. The joint RL-plus-proposer baseline, gated
OPSD and dynamically matched ungated OPSD each solved **3/12** tasks
with full public and hidden verification. The gated and joint-baseline
branches solved the same three tasks. Each distillation branch solved
one task the other missed. All branches used the same inference seeds.

| One-step branch | Verified | Attempts with invalid calls | Attempts with truncated thinking | Sampled tokens |
| --- | ---: | ---: | ---: | ---: |
| Joint RL plus proposer | 3/12 | 9 | 8 | 74,865 |
| Gated | 3/12 | 6 | 5 | 65,989 |
| Norm-matched ungated | 3/12 | 7 | 6 | 70,009 |

These are outcomes from one optimizer batch and a small development
probe. The count tie leaves the effect on verified repair uncertain.

A separate fixed-data comparison used the seed-2026 B checkpoint at
64 episodes. Both arms made four optimizer updates over the same 96
archived training attempts. With the original behavior probabilities,
gated and matched ungated reduced fixed-edit CE by 0.011009 and
0.010693 nats per token, respectively. Forward KL on the fixed edit
contexts was 0.000355 and 0.000332. Of 291,106 active student ratios per
arm, gated had zero support exits or clipped ratios. Matched ungated
had three support exits and one clipped ratio. The fixed-data run
measured no additional verifier outcomes. These small support losses
over four batches justify checking whether the difference persists
under further fixed-data updates.

The four-batch checkpoints are each 731,863,040 bytes in encrypted,
versioned S3 storage. Their SHA-256 checksums and exact object versions
match the durable receipts. The two continuation jobs and the verifier
retry completed, and their temporary EC2 resources were reconciled.
Launch through receipt covered 4,425, 8,419 and 15,195 L40S-seconds for
gated, matched ungated and the verifier retry, respectively. Integrating
the regional Spot prices over those intervals estimates **$17.33** in
GPU time before credits. This excludes CPU staging, storage, shutdown
latency and two aborted continuation launches. Both aborted launches
were terminated at the cutoff check before model execution.

### Sixteen-batch endpoint

The two continuations each restored the versioned four-batch
checkpoint and completed all 16 updates over the same 440 archived
attempts. Both used the original behavior probabilities and kept the
four-batch probe scores intact.

| Updates | Gated edit CE decrease | Matched ungated edit CE decrease | Gated minus matched ungated |
| ---: | ---: | ---: | ---: |
| 4 | 0.011009 | 0.010693 | +0.000316 |
| 16 | 0.045679 | 0.044461 | +0.001218 |

Values are nats per edit token on the 32 archived contexts. At 16
updates, forward edit KL was 0.005999 for gated and 0.005707 for
matched ungated. Of 1,225,415 active student ratios per arm, gated
had 10 support exits and 5 clipped ratios. Matched ungated had 71
support exits and 97 clipped ratios. The positive CE gap persisted
along this sequence in one seed. Verifier success after the
continuations was unmeasured.

Both final checkpoints matched their exact encrypted S3 versions and
SHA-256 receipts. Launch through terminal receipt covered 15,226
L40S-seconds for gated and 29,297 for matched ungated in the second
segment. That timing includes setup and checkpoint upload. Both
instances, disks and cutoff resources were reconciled.

The subsequent on-policy qualification retry reproduced the same batch,
adapter and joint optimizer metrics after resume. An independent
streaming read of its exact 733,122,560-byte S3 archive verified all
four members, including the committed trajectory. Neither this check
nor the continuation restore retained a large archive on the Mac.
Launch through terminal receipt was 2,841 L40S-seconds for the retry.
Using observed Spot prices, the two 16-batch continuation segments
and both qualification attempts cost an estimated **$30.79 in GPU
time before credits**. CPU staging, storage, data transfer and
shutdown latency are separate.
