# Does denser supervision improve coding-agent self-play?

**Workshop draft.** The course study stopped at the 12 December 2026
deadline. Endpoint comparisons use its four completed core seeds and
exclude the incomplete fifth seed. The December follow-up adds archived
optimizer replay and verifier feasibility evidence.

## Abstract

Privileged self-distillation supplies dense learning signals during coding
agent self-play. We ask whether selectively gating those signals improves
verified repair after accounting for gradient strength. Using Qwen3.5-4B
with a shared student and proposer adapter, the gated objective improved
the observed 64-task repair rate over the RL control by 6.25 percentage
points across four training seeds. The seed-level interval included zero,
and the strength-matched ungated objective scored similarly on average.
In four archived optimizer batches, matching the auxiliary norm left a
29–38% difference in marginal displacement and a 2–4% difference in full
displacement. The small difference in verified-edit likelihood favored
ungated at 128 episodes and gated at 384 episodes in both replayed seeds.
Changing auxiliary magnitude had a larger likelihood effect in all four
batches. The fixed-context results motivate separating direction from
strength in future studies of independent repair and sustained training.

## Research questions

1. How does privileged on-policy self-distillation change verified repair and
   the cost of producing a verified repair?
2. How much of the observed difference between gated and ungated distillation
   is associated with auxiliary gradient strength, and what remains when
   strength is matched?
3. Does a proposer score based on a denser gradient rank tasks by their
   realized learning utility on an independent probe?

The work builds on self-play, privileged teacher supervision, and
controlled executable debugging benchmarks. The intended contribution is
a matched analysis of objective strength, inference cost, and realized
candidate utility. [Absolute Zero](https://arxiv.org/abs/2505.03335),
[On-Policy Self-Distillation](https://arxiv.org/abs/2601.18734),
[Precise Debugging Benchmark](https://arxiv.org/abs/2604.17338)

[CompassPlay](https://arxiv.org/abs/2609.32228) motivates scoring proposed
tasks by alignment with a reference gradient; our C/D variants compare RL
and hybrid candidate directions. [SDAR](https://arxiv.org/abs/2605.15155)
uses a sigmoid gate for distillation, while [SIPO](https://arxiv.org/abs/2609.36742)
combines verifier rewards and self-distillation with a contrastive teacher.
These ingredients are prior work. The present contribution is their controlled
comparison in this repair setting, including attenuation and realized utility.

Zhou et al. use shuffled per-turn credit at matched concentration to test
targeting on multi-turn agent tasks. Yu et al. study conflict between RL and
distillation gradients before the optimizer acts. Our replay shuffles token
gates within turns, matches auxiliary gradient norms and measures changes
after joint clipping and AdamW with a shared student and proposer adapter.
[Coverage, Not Targeting](https://arxiv.org/abs/2609.02417) ·
[CORD](https://arxiv.org/abs/2610.29965)

## Setup and historical observations

Qwen3.5-4B uses a shared rank-32 FP32 LoRA adapter for student and proposer.
Each training step uses verified groups of four repair attempts. Control
uses the difficulty proposer and Dr. GRPO. A and B add nominal ungated
and gated OPSD, respectively. A′ uses the historical approximately
strength-matched ungated coefficient. C and D retain B's student objective
and change the proposer reward to RL alignment or hybrid alignment.
See the [implemented methods](../methods.md) and the
[Task 23 results](task23-results-and-discussion.md).

| Original, 64 tasks | 2026 | 2027 |
| --- | ---: | ---: |
| Initial | 21 | 20 |
| Control | 22 | 21 |
| A | 26 | 21 |
| B | 28 | 28 |
| A′ | 31 | 30 |
| C | 33 | 24 |
| D | 25 | 31 |

At the original budget the paired B−Control differences were +9.38 and
+10.94 points. A′−B was +4.69 and +3.13 points. A′−Control was +14.06 points
in each seed. Equal observed differences in two runs give a sample SD of zero
but reveal little about how the effect will vary across more training seeds.
The Generous comparison kept a descriptive B advantage and A′ scored
35/64 and 38/64. The historical inference-efficiency comparison includes failed
attempts in the cost numerator. Retrieved results also show signs of limited
transfer to two-bug repair. [Task 24 results](task24-results-and-discussion.md)

### Four-seed endpoint summary

The comparable four-seed endpoint covers the Control, B and A′ arms on the
same 64 Original-budget tasks. Score each attempt by whether the repair passes
both public and hidden checks.

| Method | Seed 2026 | Seed 2027 | Seed 2028 | Seed 2029 |
|---|---:|---:|---:|---:|
| Control | 22 | 21 | 22 | 32 |
| Gated B | 28 | 28 | 25 | 32 |
| Fixed attenuated ungated A′ | 31 | 30 | 19 | 31 |

B minus Control averaged +6.25 percentage points across seeds
(95% seed-level t interval −1.61 to +14.11). A′ minus B averaged −0.78
points (−10.83 to +9.27). Both intervals are wide, and the tasks were
already used during development.

## Design and measurement

The frozen replication matrix adds seed 2028 for all six trained methods
and seeds 2029 and 2030 for Control, A, B, and A′. The main training endpoint
is 512 attempted student episodes; the 24-task development panel is evaluated
at 0, 64, 128, 256, 384, and 512. The primary endpoint uses the same 64
previously inspected held-out tasks, while the newly qualified families form a
separate evaluation. Initial adapters are matched across methods within seed,
but generated tasks are endogenous to each method's self-play curriculum.
The fixed A′ coefficient is 0.04477905977177654; it is not recalibrated per
seed. The original model revision, optimizer, prompts, verifier, and worker
are pinned by the private execution identities.

The primary contrasts were frozen as B−Control, A′−B, and A′−Control;
A′−A and B−A are secondary, and C−B and D−C exploratory. Methods are paired
within each training seed on the same tasks and decoding configuration. The
primary estimate averages the within-seed percentage-point differences.
The seed t interval uses the sample variation of those paired differences;
the family bootstrap conditions on the observed checkpoints; crossed seed
and family resampling is a sensitivity analysis, not a substitute for more
independent training runs. Additional decoding replications do not count as
new training seeds.

Correctness is the final verifier's full public-and-hidden pass. For inference
cost per verified repair, failed attempts remain in the cost numerator. Token
and elapsed-time summaries are reported with their observed coverage, since
missing timings cannot be treated as zero. Cost comparisons include the chosen
inference budget and should not be read as a universal efficiency ranking.
The [seed replication](../task/25-multiseed-replication-spec.md) and
[independent evaluation](../task/26-independent-generalization-spec.md)
protocols define the fixed comparisons and data separation.

## Interim replication and utility observations

The first two new training seeds completed their core endpoint
evaluations. Under the Original budget, full public-and-hidden verifier
passes out of 64 for Control, A, B and A′ were respectively 22, 29, 25
and 19 for seed 2028, and 32, 26, 32 and 31 for seed 2029. C and D scored
27 and 30 for seed 2028. Seed 2030 was stopped before the required endpoint evaluations and is excluded from the four-seed endpoint comparisons; its partial training and cost are retained.
The full verifier outcome differs from hidden-test passes alone; in particular,
a hidden-only pass can still fail public cases.
On the four completed seeds, B−Control averages +6.25 percentage points
(seed-level 95% t interval −1.61 to +14.11); A′−B averages −0.78 points
(−10.83 to +9.27). These intervals describe seed variation on the fixed
primary panel and do not establish equivalence or generalize across tasks.
Stopping with four completed seeds leaves lower precision than planned.

The counterfactual study uses restored student and optimizer states at 128
and 384 episodes for two training seeds. Each of the four snapshots has a
32-example family-disjoint probe, and 10–12 candidate groups with deliberately
selected rollout outcome categories. The within-snapshot Spearman correlation
between D score and immediate probe cross-entropy improvement ranges from
0.65 to 0.83; the corresponding C correlation ranges from −0.77 to −0.17.
These are small, selected candidate sets measured after one intervention, not
independent full training runs or proof that D improves final repair. Two
late-snapshot verifier probes contain only 12 tasks each and have mixed outcomes.
The snapshot-and-family bootstrap interval for D's within-difficulty rank
correlation is −0.36 to +0.94, and the analogous interval for C is −0.67 to
+0.81; these resampled intervals remain conditional on the selected snapshots
and candidate construction. On the 12 verifier tasks, D-top minus random was
+1/12 in seed 2026 and 0/12 in seed 2027. These results are imprecise and do
not establish an advantage in sustained training or verified repair.

## Statistical and mechanistic interpretation

The new analysis pairs methods within training seed on identical tasks and
matched decoding. Seed differences describe training variability. Conditional
family intervals hold the observed checkpoints fixed, and crossed resampling
is a sensitivity analysis over seeds and task families. The historical decoding
replications stay attached to the 24-family panel on which they were collected.

The four historical A′−B Original-budget contrasts had a seed-level
standard deviation of 6.31 percentage points. Holding this estimate fixed
for planning, the two-sided 95% t interval would have a half-width of
10.05 points with four paired seeds, 6.63 with six and 4.85 with nine.
This is a sensitivity calculation on the observed variance. A larger
independent task panel improves task-family coverage, and uncertainty
across newly trained policies still needs paired seeds.

Task 24's attenuation match controls the median magnitude on a sample of
archived gradients. It leaves open update-level variation in magnitudes,
directions, and endogenous curricula. Task 27 uses matched archived rollouts
and restored optimizer state to measure those differences. Task 28 asks
whether candidate rankings predict realized independent utility after the
same gated-hybrid intervention. Reference CE, disjoint probe CE, and verified
repair measure different outcomes.

## Gating replay

Across the four restored B snapshots (two seeds and two exposures), 28
recorded candidate groups were replayed with five auxiliary variants. Mean
gated-versus-ungated raw auxiliary-gradient cosine ranged from 0.847 to 0.905
across snapshots. Mean AdamW displacement cosine to the gated update ranged
from 0.956 to 0.987 for nominal ungated, compared with 0.9975 to 0.9993
for dynamically norm-matched ungated and 0.9974 to 0.9993 for norm-controlled
shuffling. All recorded norm-matched and shuffled groups matched without bound
hits or near-zero cases. These results indicate similar local optimizer
directions after strength matching in this selected sample; they do not measure
the cumulative effect of token selection over an independently trained run.
The distributions and detailed receipt identities are in the execution record.

### Full-batch follow-up

The portable follow-up reconstructs the shared update for a complete archived
batch and subtracts the RL-plus-proposer baseline displacement. This isolates
the marginal effect of the auxiliary term under the restored optimizer
state. We compare equal auxiliary gradient norms before the shared clipping
operation. The [device pilot](../investigations/aws-device-pilot.md)
established repeatability on the L40S and measured a small discrepancy from
the archived H200 step.

At the B seed-2026 checkpoint after 128 attempted episodes, gated and
norm-matched ungated updates had a full displacement cosine of 0.99985.
The marginal cosine was 0.95848. Matching the norm therefore preserved
a detectable directional difference that was mostly obscured in the full
displacement. The matched ungated change improved verified-edit likelihood
by 0.0000144 nats per token more than gating across the 32 probes. Both
directions yielded greater likelihood gains at the larger, nominal ungated
gradient norm. The second early snapshot, B seed 2027 at 128 attempts,
showed a full displacement cosine of 0.99934 and marginal cosine of
0.95232. The matched ungated likelihood gain was higher by 0.0000214
nats per token. Both fixed-context comparisons used the same 32 probes.
At 384 attempts, the marginal cosines were 0.93799 and 0.92853.
The likelihood contrast changed sign in both seeds, favoring gating by
0.0000177 and 0.0000759 nats per token. In the factorial comparison,
increasing the auxiliary norm yielded a larger change in likelihood
than switching between gated and ungated directions in all four batches.
The study provides descriptive evidence on these snapshots. Independent
verifier outcomes and a sustained training effect remain open.
The [paired replay record](../investigations/aws-portable-replay.md)
reports the magnitude and optimizer controls and their limitations.

![Matched gradient strength leaves larger marginal than full update differences. The edit-likelihood contrast changes sign by exposure.](../figures/portable-replay.png)

Across the three replays with extended controls, all five norm-matched
shuffles exceeded gated OPSD on fixed-edit likelihood in the seed-2026
batch at 128 episodes. At 384 episodes, the original gate exceeded all
five shuffles in both seeds by 0.00001476–0.00007594 nats per token.
RLSD improved on the joint baseline and trailed gated OPSD in all three
batches. Omitting all-successful groups reduced probe gain in both later
batches. Each set of five shuffles reused a single archived batch.
The paired verifier retry completed on 12 development tasks. Gated OPSD,
matched ungated and the joint RL-plus-proposer baseline each solved 3/12.
The two distillation branches exchanged one successful task. In a
separate fixed-data continuation, the gated advantage in fixed-edit
likelihood was 0.000316 nats per token after four updates and 0.001218
after 16 updates on 440 archived attempts. These comparisons used one
checkpoint and archived batch sequence each. Verified repair after
sustained on-policy training remains open.
[Paired verifier and continuation results](../investigations/aws-portable-replay.md#paired-verifier-and-four-batch-continuations)


## Generalization limits

Qualification and a prior-family audit yielded 24 fresh single-bug tasks and
two fresh cross-source tasks; no candidate qualified for the fresh two-bug
cohort. The 664 verification rejections are part of the selection record, not
evaluation failures. The two-task cross-source results are exploratory, and
the previously inspected 32-task two-bug panel is historical rather than a new
confirmation set. Fresh single-bug comparisons hold task families fixed across
methods within each seed and should not be mistaken for broad coverage of
coding problems. On the four completed seeds, Original-budget fresh-single
B−Control averaged +3.12 points (seed t interval −11.58 to +17.83) and
A′−B averaged +1.04 points (−8.90 to +10.99); these are final available four-seed, fixed-panel
estimates, not evidence of equivalence. The dataset construction receipt and
audit are preserved in private storage.

The follow-up froze a 200-task repair panel before policy evaluation.
It contains 91 CodeChef, 12 HackerRank and 97 Codeforces parents that
passed executable mutation qualification, a source-overlap screen and
portable worker checks. Four initial candidates failed the portable
check, and four screened reserves replaced them before policy evaluation.
Because the source problems are public, their availability during model
pretraining remains unknown. The new panel contributes coverage for a
future evaluation and supplies no policy outcomes in this draft.
[Panel construction and audit](../investigations/independent-panel-sources.md)

## Failure modes and reproducibility

The evaluation counts failed or truncated attempts in its fixed denominator;
a hidden-only pass does not override a public-test failure. Training episodes
and evaluation decodes are distinct units, and repeated development inspection
makes that panel useful for monitoring rather than untouched confirmation.
The matched objectives also change the generated curriculum, so the endpoint
comparison alone cannot isolate a gate's direct token-level effect. The
small replay and one-step utility probes address parts of that mechanism but
do not establish a sustained effect or convergence. The shared proposer/student
adapter also means these results do not compare self-play against a genuinely
frozen proposer or fixed curriculum.

Training and evaluation use immutable execution revisions `47391c3` and
`05ad23e`, respectively. Continuations retain their original scientific
identity and require verification of the saved checkpoint and batch state;
a stopped allocation is not treated as a separate training seed. Slurm
receipts preserve failures, timeouts, and resumed physical allocations, which
must all be charged in the final H200-hour accounting. Dataset bundles,
checkpoints, and detailed trajectories remain in private storage. The
[execution record](../investigations/task25-28-status.md) lists their identities
and the aggregate-regeneration commands; versioned analysis and plotting
scripts produce tables and vector and raster figures from the receipts. W&B
tracking supplements these local records and is not a replacement for them.
The six remaining queued jobs were canceled without allocation at the project deadline. The Task 25–28 ledgers record 1,554,706 H200-seconds (431.863 hours), including interrupted and resumed allocations and the incomplete 2030 runs; historical Tasks 21–24 are outside this total. No final primary evaluation is claimed for 2030.

## Claim status

| Claim | Current status |
| --- | --- |
| B improved the observed primary repair and inference-cost trade-off over Control | Supported descriptively on the two historical checkpoints and tasks |
| A′ scored higher than B on the original two-seed comparison | True for seeds 2026 and 2027. Across all four seeds the mean A′−B contrast was −0.78 points, with a wide interval. |
| Selective gating improves learning beyond attenuation | Unresolved |
| D recovers gradient directions on uniformly rewarded groups | Supported on historical matched candidate records |
| D ranks independently useful candidates better than C | Suggestive in selected one-step CE probes; verified-repair and sustained-training effects remain uncertain |
| Improvements generalize to independent tasks and greater debugging complexity | Fresh single-bug evidence covers four completed seeds; the fresh two-bug cohort has no qualified tasks |

The experimental protocols, current Slurm allocations, private receipt
locations, and evidence needed for the final report are maintained in the
[execution record](../investigations/task25-28-status.md). Compute
accounting includes each recorded failed and resumed allocation. Historical
reports and published aggregate figures retain their original interpretation.
