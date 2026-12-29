# Self-play and self-distillation for coding agents

Can a coding agent learn to repair programs by practicing on bugs it creates?
We study how two choices affect this process: the **student's learning
objective** and the **proposer's reward** for creating repair tasks. Our
student edits Python programs, runs public tests, and receives a binary reward
from an isolated verifier. The proposer and student share a LoRA adapter.

The [course submission freeze](docs/investigations/submission-freeze.md) records the immutable tag, execution identities and private Git recovery test.

## Does gating help beyond matching gradient magnitude?

The [Task 29 workshop study](docs/report/task29-workshop.md) compares gated
OPSD (B) with ungated OPSD (UG) scaled at **each update** to the gated
auxiliary gradient norm computed on UG's own rollout batch. Both seed-2026 policies reached 512 training attempts.
Both verified **65/200** independent repairs, with 19 families solved
only by each policy. The seed-2026 effect was **0.0 percentage points**
with a conditional 95% family interval of **−6.0 to +6.0 points**.
At seed 2029, B verified **76/200** repairs and UG verified **81/200**.
The paired effect was **−2.5 percentage points** with a conditional
95% family interval of **−9.0 to +4.0 points**. The two completed pairs
account for **800 of 1,600** planned attempts. Their intervals still
leave uncertainty about the prespecified ±5-point practical threshold.
All gated endpoints are verified. The seed-2027 and seed-2028 ungated
continuations start from verified checkpoints at 448 and 368 episodes.
Further training allocations wait for end-to-end efficiency checks. The
original replication below used a fixed coefficient for A′.

Generation consumed 60.43 of 79.58 hours in committed seed-2026 updates.
B and UG spent 5.01 and 10.07 hours on student backward work. The
[benchmark](scripts/benchmark_portable.py) tests buffered decoding and
a shared scoring pass for the two auxiliary gradients. On a short AWS L40S test,
buffered decoding was **1.04× faster** with the same sample digest at batch
size one. A longer repeat measured **1.08×** with matching samples.
A CUDA graph screen reached **1.46×** with matching sampled tokens and
stopping but different behavior probabilities.
Across three timed repeats, graphs also ran three development attempts
through tools and verification **1.43×** faster. Both paths verified zero
repairs on those cases and produced different trace digests.
Dispatching the first two frozen slices concurrently finished 40 attempts
in 1.95 elapsed GPU-window hours, **1.90×** the pace of the same two
allocations in sequence. The full 400-attempt panel took **14.47 elapsed
hours** versus **38.54 summed GPU-window hours**, a **2.66×** scheduling
gain. The smaller L40S host sustained 16.74 tokens per second across 24
attempts and uses half as many regional Spot vCPUs per worker. The six
workshop continuations use that host with independent shutdown deadlines.
Later evaluations share up to six slots across ready pairs as Spot
capacity becomes available. Each pair keeps its own frozen offsets.
Seed 2029 verified all 400 attempts in **8.88 elapsed hours** over
**31.13 summed GPU-window hours**, a **3.50×** scheduling gain.
The first six workshop training allocations committed 172 attempts in
**4.84 elapsed hours** over **15.58 summed GPU-window hours**, a **3.22×**
scheduling gain with the historical trainer. The December 27 interim
measurement covered 1,720 committed attempts across 33 settled AWS
allocations at **5.34×** the elapsed pace of those allocations in sequence.
The 45 reconciled continuation allocations committed **2,448 attempts**
at **5.17×** the elapsed pace of the same windows in sequence.
The four-update scheduling window was verified live on B/2029, where it
committed 28 more attempts before handing off to a fresh allocation.
The shared-gradient replay ran a full archived update **1.29×** faster
with exact optimizer evidence in all three repeats. Applying the gain to
historical UG non-generation time projects **1.067×** whole-training
throughput. Buffered generation and shared gradients together reached
**1.142×** end-to-end throughput on three matched four-attempt UG updates,
with exact sampled and optimizer evidence and exact checkpoint recovery.
The larger matched update completed 24 attempts per engine with exact
evidence and **1.119×** throughput. On the three-case development repair
benchmark, Blackwell reached **1.730×** serial attempt throughput versus
L40S. Overlapping turns improved Blackwell throughput a further 15.4%
and slowed the L40S workload. See the
[execution record](docs/investigations/task29-status.md) for the pinned
evaluation, allocation limits, cutoff timing replay and recovery instructions.

![Training curves and independent seed-2026 endpoint scores](docs/figures/task29/panel-2026.png)

## Historical replication results (December 2026)

The course study ended on December 12 with four complete core training seeds (2026–2029). On the 64-task Original evaluation, full verifier passes for Control were 22, 21, 22, 32; for gated OPSD B they were 28, 28, 25, 32; and for strength-matched ungated A′ they were 31, 30, 19, 31. B minus Control averaged **+6.25 percentage points**, with a seed-level 95% t interval of **−1.61 to +14.11**. A′ minus B averaged **−0.78 points** [−10.83, +9.27]. These results do not establish a winner or equivalence; the same previously inspected tasks were reused across seeds.

![Four-seed primary outcomes and paired comparisons](docs/figures/task25-28/02-multi-seed-results.png)

On 24 newly qualified single-bug tasks, B minus Control averaged +3.12 points [−11.58, +17.83] and A′ minus B +1.04 points [−8.90, +10.99], using seed t intervals. Only two new cross-source tasks qualified and no new two-bug tasks qualified. Local replay and one-step candidate probes suggest strength matching makes optimizer directions similar and that the D score can rank probe improvements, but neither establishes a sustained training advantage. Seed 2030 was stopped before its endpoint evaluation; it is excluded from comparisons, with its partial checkpoints and compute retained. The Task 25–28 ledger records **431.863 H200-hours**, including failures, continuations and partial runs; prior studies are additional.

The [final project report](docs/report/tasks25-28-workshop-draft.md) describes methods, results, limitations and reproducibility. The [execution record](docs/investigations/task25-28-status.md) preserves job and artifact identities. The sections below describe earlier two-seed studies and should be read as historical evidence, not the final four-seed estimate.

## Related work

- **Absolute Zero** uses a proposer and solver with executable feedback to
  generate a self-play curriculum. We adapt this idea to bugs introduced into
  existing programs and use a difficulty-based proposer as our control.
  [Absolute Zero](https://arxiv.org/abs/2505.03335)
- **CompassPlay** rewards proposed tasks according to how their student
  gradients align with a target direction. Our C and D experiments compare
  two candidate gradients against the same reference-repair direction.
  [CompassPlay](https://arxiv.org/abs/2609.32228)
- **On-policy self-distillation (OPSD)** scores student-generated tokens
  using a teacher given privileged information. **SDAR** adds a sigmoid gate
  to that feedback. We test ungated and gated OPSD using the correct repair as
  privileged teacher context. [OPSD](https://arxiv.org/abs/2601.18734) ·
  [SDAR](https://arxiv.org/abs/2605.15155)
- Prior agent studies use matched-concentration shuffled credit and analyze
  conflict between RL and distillation gradients. Our archived-batch replay
  measures the combined update after shared clipping and AdamW.
  [Coverage, Not Targeting](https://arxiv.org/abs/2609.02417) ·
  [CORD](https://arxiv.org/abs/2610.29965)

These are influences on our experiments. The results below are from our own
adapted repair setting.

## Experimental setting

| Component | Setting |
| --- | --- |
| Model | Qwen3.5-4B with a shared proposer/student FP32 LoRA adapter, rank 32 |
| Training data | Adapted [Precise Debugging Benchmark](https://arxiv.org/abs/2604.17338) (PDB). The shared proposer generates bugs from **12 training parent programs**. The frozen bundle also contains 12 solver-training tasks for a separate fixed-curriculum pilot. |
| Training budget | **512 attempted student episodes per method per seed**, four student rollouts per generated task, seeds 2026 and 2027. This produced 19–22 optimizer steps. |
| Validation | **24 fixed development tasks**, evaluated at 0, 64, 128, 256, 384, and 512 episodes. This set was inspected repeatedly. |
| Primary evaluation | **64 held-out single-bug repair tasks**, the same tasks for each method and seed. Success means passing the final verifier. |
| Transfer evaluation | Original sets contain 8 PDB-Multi tasks, 1 PDB cross-source task, and 9 BigCodeBench-derived mutants. An additional independent evaluation contains **17 BigCodeBench-derived single-bug** and **32 LiveCodeBench-derived two-bug** tasks. |
| Original inference budget | Eight turns, 4,096 generated tokens per turn, and 12,288 per episode. |

The teacher sees the correct repair during training. The student does not
receive that privileged context during evaluation. The generated training
tasks vary across methods, so equal episode counts do not imply identical data
or compute.

| Method | Student objective | Proposer reward | Comparison it helps test |
| --- | --- | --- | --- |
| **Initial** | Initial model, without self-play training | — | Starting repair performance |
| **Control** | Verifier-driven Dr. GRPO | Difficulty, favoring tasks with mixed success | Baseline for the trained methods |
| **A** | Dr. GRPO + ungated OPSD | Difficulty | A vs Control tests adding ungated distillation |
| **B** | Dr. GRPO + gated OPSD | Difficulty | B vs A tests gating; B vs Control tests gated distillation against RL |
| **C** | Dr. GRPO + gated OPSD | Alignment of the student's **RL gradient** with a reference-repair gradient | C vs B tests gradient-aligned rather than difficulty-based proposals |
| **D** | Dr. GRPO + gated OPSD | Alignment of the **RL + gated OPSD gradient** with the same reference direction | D vs C tests including distillation in the proposer signal |

## Primary results

![Held-out repair accuracy by method and seed, with paired task-family intervals](docs/figures/task23/02-primary.png)

| Method | Seed 2026 | Seed 2027 | Mean pass@1 | Seed SD |
| --- | ---: | ---: | ---: | ---: |
| Initial | 21/64 | 20/64 | 32.03% | 1.10 pp |
| Control | 22/64 | 21/64 | 33.59% | 1.10 pp |
| A | 26/64 | 21/64 | 36.72% | 5.52 pp |
| B | 28/64 | 28/64 | 43.75% | 0.00 pp |
| C | 33/64 | 24/64 | 44.53% | 9.94 pp |
| D | 25/64 | 31/64 | 43.75% | 6.63 pp |

SD is the **sample standard deviation across two training seeds**, in
percentage points (pp). The same 64 tasks were reused across seeds. An SD of
zero for B reflects two equal observed scores and does not establish
stability across training runs.

At the original budget, B exceeded Control by **10.16 pp** and A by **7.03 pp**
on average. A paired task-family bootstrap gives B minus Control
**+10.16 pp [0.78, 20.31]** and B minus A **+7.03 pp [−3.13, 16.41]**.
These intervals describe task variation conditional on the two trained
checkpoints. They do not measure uncertainty across training seeds.

C and D reversed order across seeds. C exceeded D by 8 repairs in 2026,
while D exceeded C by 7 in 2027. Their mean difference is too small and
seed-dependent to identify a reliable proposer-reward winner.

## What else did we learn?

**Gating changes both direction and strength.** A and B use the same
nominal OPSD coefficient, but B's median weighted distillation-to-RL gradient
norm was substantially smaller: 0.177 vs 0.674 in 2026 and 0.214 vs 0.758
in 2027. The strength-matched A′ follow-up below tests this confound, but its
approximate matching and two training seeds limit causal attribution.

**D produces a denser proposer signal.** On identical candidate tasks,
rollouts, and model snapshots, C's candidate gradient was near zero on
264/512 records and D's on 0/512. This shows a change in gradient availability
on the observed tasks. It does not establish an accuracy benefit.
[Gradient analysis](docs/figures/task23/06-alignment.pdf)

**The inference budget affects the ranking.** Increasing the per-turn cap
from 4,096 to 6,144 tokens, while keeping the other episode limits fixed,
left total repairs at 300/768 across all checkpoint-task outcomes. B's mean
advantage over Control narrowed from +10.16 to +0.78 pp. The agent also sees
the changed budget in its prompt.
[Budget comparison](docs/figures/task23/08-failure-and-budget.pdf)

**Transfer results depend on the task shift.** On the 17 new cross-source
tasks, B averaged 79.41% and Control 73.53%. On the 32 two-bug tasks,
Control averaged 37.50% and B 34.38%. These are small cohorts and task-family
intervals remain conditional on the observed checkpoints.
[Transfer results](docs/figures/task23/03-transfer.pdf)

**Development curves fluctuate.** D finished highest on the repeatedly
inspected development set in both seeds, while its held-out results varied.
[Compare learning curves](docs/figures/task23/04-development.pdf)

## Task 24 follow-up

The reanalysis pairs the Original-budget outcomes by task family.
Across both seeds, B verified 56/128 versus Control's 43/128 and used 1,478
fewer sampled tokens and 44.5 fewer measured seconds per attempt on average.
The prior cap intervention narrowed the B-minus-Control accuracy gap by
9.375 percentage points. At Generous, B verified 66/128 versus Control's 56/128, with a paired
task-family interval of −1.56 to +17.97 percentage points. Under the
longer-interaction policy, B verified 56/128 versus 50/128 for Control; the
paired interval was −4.69 to +14.06 points. Three decoding replications on
24 families give variable, uncertain budget interactions. Strength-matched
A′ training has completed for both seeds. At Original, A′ verified 61/128
versus B's 56/128, with a paired B-minus-A′ interval of −13.28 to +5.47 points.
At Generous, A′ verified 73/128 versus B's 66/128; the paired interval was
−14.84 to +3.91 points. These comparisons do not resolve whether selective
gating improves learning beyond uniform attenuation. On the 17-task
source-transfer cohort under Generous, B verified 23/34 versus Control's 27/34;
the paired interval for B minus Control was −26.47 to +2.94 points. On the
32-task two-bug cohort B verified 20/64 versus 24/64 for Control, with an
interval of −15.63 to +3.13 points.
[Results and discussion](docs/report/task24-results-and-discussion.md) ·
[Execution status and reproduction](docs/investigations/task24-status.md)

## Limitations and future work

The study has two training seeds, a short optimization horizon, high
truncation rates, and limited transfer cohorts. Shared parameters and
different generated curricula also complicate attribution. Useful next steps
are additional training seeds, matched longer training, broader independent
repair evaluations, and a separately qualified proposer-utility probe. The
GRPO control uses a self-play proposer, so these experiments do not measure self-play against a
fixed-curriculum GRPO baseline.

## Important files

- [Representative Codex prompts](docs/representative-prompts/README.md)
- [Report-ready results and discussion](docs/report/task23-results-and-discussion.md)
- [Five-minute presentation outline](docs/report/task23-presentation.md)
- [Editable PowerPoint figures and panels](docs/figures/task23/powerpoint/README.md)
- [Methods and objective definitions](docs/methods.md)
- [Results, figures, tables, and underlying aggregate statistics](docs/figures/task23/)
- [Execution, accounting, and reproducibility](docs/investigations/task23-status.md)
- [Analysis script](scripts/analyze_task23.py) and
  [W&B aggregate run](https://wandb.ai/tatsu432s/self-play-opsd-coding-agent/runs/task23-final-aggregates)

For local setup and execution, see the [operations guide](docs/operations.md).
Private datasets, trajectories, and checkpoints remain in ignored storage.

## Research follow-up

The [private recovery guide](docs/investigations/recovery.md) documents
the S3 inventory, independent Git and checkpoint restore, and the small
CPU versus H200 optimizer discrepancy. No new training run is included.

The [exploratory protocol](docs/investigations/mechanism-protocol.md) tests whether
gating changes which tokens receive useful credit after matching gradient
magnitude. Its unit of comparison is the entire shared AdamW update. The
course results above remain the historical baseline.

The [reward saturation recount](docs/investigations/reward-saturation.md)
found exactly zero RL gradients in all 264 saturated groups from the
earlier C/D comparison and in all 133 saturated groups from seed 2028.
None of the 371 mixed groups across these runs had a zero RL gradient.
This identifies where an auxiliary signal can contribute. Its effect on
independent repairs remains unknown. [Batch replay](scripts/replay_batch.py)
and [optimizer diagnostics](src/selfplay_opsd/mechanism.py) implement the
planned comparisons. No new GPU outcomes are reported.

The [AWS compatibility pilot](docs/investigations/aws-device-pilot.md)
reproduced the same shared update across three L40S restores and passed
checkpoint reload. Its optimizer displacement norm was 0.00217% higher
than the archived H200 value. The exact adapter digests differed.
These results support paired exploratory replay on the L40S.

The [four portable optimizer replays](docs/investigations/aws-portable-replay.md)
compared gated and norm-matched ungated updates at two exposures in each of
two seeds. Matching the norm left a 29–38% difference in marginal displacement
and a 2–4% difference in full displacement. The small verified-edit likelihood
contrast changed sign at the later exposure in both seeds.

![Paired optimizer displacement and verified-edit likelihood](docs/figures/portable-replay.png)

The [independent panel source screen](docs/investigations/independent-panel-sources.md)
qualified 275 repair tasks from TACO and CodeContests before screening
near-duplicates. The portable verifier qualified the revised 200-task
panel, with 91 CodeChef, 12 HackerRank and 97 Codeforces parents. Four
initial cases failed portable qualification and were replaced before any
policy evaluation. The APPS Kattis sample yielded no qualified cases.
The portable evaluator and paired analysis support bounded slices under
the Original inference budget.

In the [full-control replays](docs/investigations/aws-portable-replay.md#extended-controls-at-384-episodes),
five norm-matched gate shuffles slightly improved fixed-edit likelihood over
gating in the seed-2026 batch at 128 episodes. All five trailed gating
at 384 episodes in each of two seeds. RLSD improved on the joint baseline
and trailed gated OPSD in all three batches. The paired verifier retry
completed on 12 tasks. The joint baseline, gated and matched ungated
each solved 3/12 tasks. The two distillation branches exchanged one task.
The replay controller saves completed attempts for checksum-verified
resume from the same branch adapters. A live AWS CPU
test verified versioned S3 uploads, instance
termination and root disk deletion. The
[AWS procedure](docs/investigations/mechanism-protocol.md#bounded-aws-follow-up)
documents bounded staging and compute, automatic shutdown and session reuse.
The same protocol records verified four- and sixteen-batch archive windows
and a continuation path with a CPU-tested checkpoint restart. The
[continuation analyzer](scripts/summarize_fixed_replay.py) checks that both
arms used the same archived behavior sequence before comparing edit
likelihood and policy-ratio coverage. A portable on-policy checkpoint
archive also carries the checksummed rollout batch required for resume.
Over the same fixed-data sequence, gated improved fixed-edit likelihood
by 0.000316 nats per token more than matched ungated at four updates
and 0.001218 more at 16 updates. Both arms consumed 440 archived
attempts and published verified S3 checkpoints. The portable on-policy
qualification reproduced the next group and optimizer update exactly
after reloading its checkpoint. The retry also published a verified
versioned archive with the committed rollout batch.
[Paired verifier and continuation results](docs/investigations/aws-portable-replay.md#paired-verifier-and-four-batch-continuations)

The [matched online protocol](docs/investigations/mechanism-protocol.md#matched-online-study)
specifies paired B and UG continuations to 512 episodes and the frozen
200-task evaluation. Its first AWS segments measure normal-batch
throughput and durably archive a checkpoint before scheduling more
work. Both first seed-2026 arms reached 88 episodes. CloudTrail showed
both instances had already terminated when the independent cutoffs ran. New allocations
request EC2 termination directly after publishing the terminal receipt
and retain an independent AWS shutdown deadline.
The [panel evaluator](scripts/evaluate_independent_panel.py) checks the
portable 512-episode endpoint against its original seed and study
protocol before accepting a policy for evaluation. Each multi-update
training segment can retain every committed behavior batch in a
separate private S3 archive.

After all four seed pairs complete, [the online plotting command](scripts/plot_portable_online.py)
uses the verified training and panel summaries to show training
trajectories and paired independent repair rates.
