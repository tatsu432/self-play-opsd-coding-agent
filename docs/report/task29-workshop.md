# Does token-level gating help beyond gradient magnitude?

**Abstract.** We evaluated token-level gating against ungated OPSD with
its auxiliary gradient norm matched on every update. Four paired training
seeds reached 512 attempts per arm and completed 1,600 evaluations on
200 fixed repair families. Ungated verified 285/800 repairs and gated
verified 269/800. The mean paired gated-minus-ungated effect was −2.00
percentage points. The 95% training-seed interval was −4.34 to +0.34
points and the crossed seed–family interval was −6.50 to +2.50.
The experiment leaves the benefit of gating unresolved. A matched
24-attempt engineering benchmark improved on-policy throughput by 11.9%
with identical sampled trajectories and optimizer evidence.

An agent repairs Python programs by editing source and using public tests.
The verifier also checks hidden tests. Gated on-policy self-distillation (B)
uses a privileged teacher's token-level advantage over the student to
weight the distillation signal. The ungated comparator (UG) computes
the gated reference on its own rollout batch and rescales its auxiliary
gradient to that reference norm before joint clipping. The comparison asks
whether token weighting improves verified repair when this same-batch
reference controls auxiliary magnitude. The proposer shares the adapter,
so each arm can induce a different curriculum as training proceeds.

OPSD supplies the privileged teacher context on student-sampled trajectories.
SDAR uses a detached sigmoid gate for multi-turn agents. The dynamic norm
control here tests whether token selection contributes beyond the size of
the auxiliary gradient. [Self-Distilled Reasoner](https://arxiv.org/abs/2601.18734) ·
[Self-Distilled Agentic Reinforcement Learning](https://arxiv.org/abs/2605.15155)

The executable proposer–solver loop draws on self-play with verified
tasks. The repair benchmark adapts PDB's construction of faulty programs
from verified edits. [Absolute Zero](https://arxiv.org/abs/2505.03335) ·
[Precise Debugging Benchmark](https://arxiv.org/abs/2604.17338)

## Evidence before this comparison

The [historical study](tasks25-28-workshop-draft.md) used a **fixed**
ungated coefficient. Across four seeds the fixed arm minus B was −0.78
percentage points on 64 development tasks (95% seed t interval −10.83
to +9.27), and +1.04 on 24 additional single-bug cases (−8.90 to +10.99).
The [same-data replay](../investigations/aws-portable-replay.md) found
a 0.001218 nats/token advantage for B in edit cross-entropy reduction
after 16 updates on 440 archived attempts. That measures likelihood
on 32 edit contexts. Neither comparison establishes a behavioral advantage
over dynamically matched UG.

## Frozen online comparison

For seeds 2026–2029, both arms start at the seed-specific 64-episode B
anchor with the shared Qwen3.5-4B LoRA, optimizer state and proposal cursor.
Each adds 448 on-policy training attempts. Both use FP32, sampled behavior
log probabilities, a difficulty-based proposer, joint clipping and AdamW.
The [independent panel](../investigations/independent-panel-sources.md)
contains 91 CodeChef, 97 Codeforces and 12 HackerRank families. Each arm
attempts each family once with the Original budget and matched inference
seed 36001. Training choices remain independent of these outcomes.

### Dynamic same-batch norm control

For each sampled token, the frozen teacher and student log probabilities
give a detached gap $d_t = \log p_T(t) - \log p_S(t)$. The auxiliary
loss multiplies the negative current student log probability by
$\operatorname{clip}(d_t,-5,5)$ and a token weight. B uses the detached
weight $\sigma(d_t)$ and UG uses 1. Both paths use the same token and
group normalization. RL separately uses the logged behavior probabilities
of the sampled trajectory in the importance ratio.

For a UG optimizer batch let $g_g$ and $g_u$ be the averaged auxiliary
gradients calculated on those same rollouts with gated and ungated weights.
With the prespecified B coefficient $\lambda$, the update uses the
auxiliary term $\lambda (\lVert g_g\rVert_2 / \lVert g_u\rVert_2) g_u$.
When $\lVert g_u\rVert_2 \leq 10^{-12}$, the code uses coefficient zero
and records whether matching was undefined. The student RL and proposer
gradients are then combined with that auxiliary term before joint clipping
and AdamW. The matched norm is a counterfactual quantity on the UG batch.
The independently collected B batch, the combined gradient and the resulting
adapter displacement can each have different norms.
[Token loss at the pinned trainer](https://github.com/tatsu432/self-play-opsd-coding-agent/blob/0eab1ffc4d4f6d77cdadd148c3d27fc7d704a6c8/src/selfplay_opsd/task19.py#L105) ·
[Batch norm matching at the pinned trainer](https://github.com/tatsu432/self-play-opsd-coding-agent/blob/0eab1ffc4d4f6d77cdadd148c3d27fc7d704a6c8/src/selfplay_opsd/portable_study.py#L30)

### Completed seed-2026 training

| Committed work | B | UG |
|---|---:|---:|
| Updates | 17 | 18 |
| Verified training attempts | 282/448 | 259/448 |
| Student generation, hours | 29.31 | 31.12 |
| Student backward, hours | 5.01 | 10.07 |
| Teacher scoring, hours | 1.50 | 1.55 |
| Tools and verification, hours | 0.11 | 0.12 |
| Total update hours | 36.35 | 43.23 |
| Peak allocated GB | 38.42 | 44.48 |
| AdamW displacement norm range | 0.0187–0.0316 | 0.0170–0.0316 |

![Seed-2026 cumulative training success and update hours](../figures/task29/training.png)

Training cases differ across arms. Success on those cases cannot estimate
paired repair accuracy. Neither trace recorded joint clipping or active
student support exits. The dynamic coefficient ranged from 0.03885 to
0.06551. Student generation accounted for 76% of combined committed time.
The historical UG path computes the RL gradient twice. Sharing the forward
graph removes this redundancy.
The totals exclude startup, checkpoint handling outside updates and failed
work. An earlier memory failure motivates the full-update regression.

### Completed training across all seeds

Each seed and arm added 448 training attempts after its anchor.
The counts measure verification on the arm's own on-policy task stream.

| Seed | Updates B / UG | Verified training attempts B / UG | Committed hours B / UG | Student generation hours B / UG | Peak allocated GiB B / UG |
|---|---:|---:|---:|---:|---:|
| 2026 | 17 / 18 | 282 / 259 | 36.35 / 43.23 | 29.31 / 31.12 | 35.78 / 41.43 |
| 2027 | 17 / 18 | 271 / 297 | 34.97 / 37.37 | 27.39 / 24.20 | 41.91 / 42.81 |
| 2028 | 18 / 18 | 287 / 271 | 37.74 / 42.39 | 30.56 / 30.54 | 39.05 / 41.72 |
| 2029 | 20 / 20 | 299 / 305 | 30.09 / 34.08 | 23.86 / 23.45 | 37.50 / 42.33 |

All eight traces recorded zero joint clipping and zero student support exits.
The UG coefficient remained positive across all 74 committed updates and
ranged from 0.03720 to 0.06551. Its realized AdamW displacement norm ranged
from 0.01695 to 0.03243.
The 48 new continuation allocations completed 2,656 training attempts
and used 226.52 GPU-window hours over 65.06 elapsed hours, a **3.48×**
scheduling gain relative to the same windows in sequence.

![Verified training trajectories and committed update hours across four seeds](../figures/task29/workshop-training.png)

## Generation benchmark

A fixed CUDA microbenchmark used three archived prompt lengths, a
32-token limit, a warm-up and three timed repeats per setting. All
settings used the same 24 requests on one L40S. Median time includes
prefill and decoding. Memory is peak PyTorch allocation over timed repeats.

| Engine | Batch size | Median seconds | Speedup | Peak GiB | Exact sample digest |
|---|---:|---:|---:|---:|---|
| Historical | 1 | 74.33 | 1.00× | 21.2 | Reference |
| Buffered | 1 | 71.44 | 1.04× | 21.2 | Match |
| Buffered | 2 | 57.89 | 1.28× | 20.5 | Differs |
| Buffered | 4 | 51.77 | 1.44× | 23.4 | Differs |
| Buffered | 8 | 48.13 | 1.54× | 29.3 | Differs |

![Decode throughput and allocated memory by batch size](../figures/task29/decode-32.png)

Gray marks the historical reference, blue marks the exact match and orange marks differences.

The profiler's eight-token probe recorded 25 stream synchronization calls
in the historical path and five in the buffered path. Kernel launches were
similar at roughly 42,000. At batch size one the measured speedup falls below
the prespecified 10% promotion gate. The larger batches fail exact sample
matching, which covers tokens, behavior probabilities, visible output and
stopping. The short benchmark cannot identify which sample field changed.
Cold loading took 86.53 seconds. Launch through terminal receipt took 1,552
seconds, or about $0.84 at the observed Spot rate before staging, storage
and final billing reconciliation.

A longer 256-token-cap screen recorded three matching sample digests at
batch one (median 123.12 s versus 132.75 s for historical decoding, 1.08×).
Batches two and four reached 1.42× and 1.95×. Sampled IDs and stopping
matched in all three comparisons at both sizes. Behavior probability
digests differed in all three comparisons.

![Long-context buffered throughput and allocated memory](../figures/task29/decode-256.png)

The compiled decoder exited before completing its warm-up. The allocation
terminated, the completed comparisons passed receipt verification and
all attached disks and cutoff resources were reconciled. This allocation
recorded mean sampled utilization of 76.0% across 351 device samples.
Cold loading took 224.67 seconds on the restored volume. Launch through
terminal receipt took 2,524 seconds, about $1.39 at $1.9864/hour before
CPU staging, storage and final billing. A CPU probe of the same pinned
trainer image confirmed that no usable C++ compiler was installed.
The read-only Debian GCC overlay and a separate writable compiler cache
passed the CPU probe and ran the CUDA retry. On the same three archived
contexts used by the graph screen, compilation reduced median steady
time from 48.31 to 33.14 seconds, or 1.46× throughput. The three repeats
matched sampled tokens and stopping across all 789 sampled positions
per repeat. Behavior probabilities differed by at most 0.0000151 nats
on the common prefixes. The compiled warm-up took 123.85 seconds
versus 49.07 for eager, so the short workload needs about five comparable
steady repetitions to recover that warm-up overhead. Launch through
receipt took 1,529 seconds, about $0.86 at $2.0179/hour before staging,
storage and billing reconciliation. The allocation and temporary
relocation copies are reconciled.

The final arithmetic screen tested eager division rounding, IEEE FP32
dot inputs, and disabling default floating-point fusion, online softmax
and split reductions together. Median decode time was 33.05 versus 48.04
seconds, or 1.45× throughput. All three repeats again matched token
sequences and stopping. The maximum behavior log-probability difference
was 0.0000178 nats across 789 common-prefix token positions per repeat.
The eager references matched the previous compile run exactly. A quota
rejection created no GPU. The reconciled allocation took 1,477 seconds
from launch to receipt, about $0.83 at the observed $2.0179/hour Spot
rate before storage and final billing. The faster graph and compiled
decoders remain separate research results. The historical decoder is
selected for the primary training comparison based on the exact behavior
gate. [Pinned PyTorch configuration](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/_inductor/config.py)

A separate static-cache CUDA graph screen used the same three archived
contexts and up to 512 new tokens. The median fell from 48.24 to 33.08
seconds across three timed repeats, a 1.46× throughput gain from 16.35
to 23.85 tokens per second. Peak allocation fell from 21.2 to 19.1 GiB.
All three repeats matched sampled IDs and stopping. All three differed
in behavior probabilities. This requires a separate experimental runtime.

![Static-cache CUDA graph throughput and allocated memory](../figures/task29/decode-512-graph.png)

Cold loading took 80.47 seconds with the CPU-staged model cache. Launch
through terminal receipt took 632 seconds, about $0.35 at $1.9864/hour
before CPU staging, storage and final billing. The frozen panel uses the
historical decoder.

### Development attempts with tools and verification

Three development tasks spanning short, median and long starting programs
were replayed in each timed sample. Across three repeats per path, median
time fell from 1,674.80 to 1,172.97 seconds with CUDA graphs. This is a
**1.43×** gain in attempted repairs per GPU-hour, from 6.45 to 9.21, and
a 30.0% reduction in timed GPU seconds for the same three cases. Peak
allocated memory fell from 19.76 to 19.15 GiB. Both paths verified zero
repairs in every repeat. All graph repeats generated 27,260 tokens and
reproduced the graph trace digest across the two allocations. That digest
differed from the historical path's digest.

![Development attempt time and allocated memory](../figures/task29/repair.png)

The first allocation completed all historical repeats and one timed graph
repeat before reaching its workload limit. The continuation measured the
two missing graph repeats. Both allocations were reconciled. Cold loading
took 80.48 and 80.54 seconds. Their GPU launch-to-receipt windows totaled
14,284 seconds, or 3.97 hours, with an estimated $7.89 in Spot charges at
the observed rates. CPU staging, storage and final billing are separate.
Mean sampled utilization was 74.2% for the mixed allocation and 98.0%
for the graph-only continuation. The speedup applies to attempted work on
these development cases. The trace difference fails the primary study's
exact behavior gate.

## Shared gradient benchmark

The full archived update replay used 32 attempted episodes and 190 turns,
including a context of 8,616 tokens from the earlier memory-pressure case.
The shared path scores each sampled turn once and computes the RL gradient
once while retaining separate gated and ungated auxiliary gradients. A
warm-up and three timed repeats restored the same state for each path.

| Archived optimizer update | Historical | Shared |
|---|---:|---:|
| Median total seconds | 3,465.09 | 2,687.29 |
| Median scoring seconds | 597.27 | 308.29 |
| Median backward seconds | 2,847.44 | 2,366.86 |
| Peak allocated GiB | 41.43 | 41.56 |

![Archived optimizer update time and allocated memory](../figures/task29/archived-update.png)

The shared update delivered **1.29×** throughput and a **22.4%** reduction
in timed GPU seconds. All three repeats reproduced the historical gradient
components, norm coefficient, support and clipping evidence, optimizer
state and adapter displacement. Both paths fit the archived memory case.
Cold loading took 88.65 seconds. The verified GPU window was 25,328 seconds
(7.04 hours), equivalent to about $13.12 at the observed Spot rates before
staging, storage and final billing. Sampled GPU utilization averaged 91.3%
over 4,923 readings across the allocation.

This benchmark holds trajectories fixed and measures the optimizer-side
work. Applying its speedup to all 12.11 non-generation hours of the
historical UG run projects **1.067×** whole-training throughput. The
projection falls below the 10% promotion threshold. Applying the longer
buffered-decoding speedup (1.078×) to all 31.12 hours of student generation
as well gives an optimistic **1.13×** combined throughput projection.
The primary runs use the historical trainer.

### Matched on-policy update timing

From the same verified 64-attempt seed-2026 anchor, we ran three paired
on-policy UG updates with four student attempts per update. The historical
runtime used serial generation and separate gradient passes. The candidate
used buffered serial generation and one shared scoring pass. Each timing
includes generation, the optimizer step and checkpoint writing.

| Full update with four attempts | Historical | Candidate |
|---|---:|---:|
| Wall seconds, three repeats | 1,095.26 · 1,094.91 · 1,095.39 | 959.16 · 957.12 · 959.81 |
| Median attempts per GPU-hour | 13.15 | 15.01 |
| Peak allocated GPU memory, GiB | 27.69 | 27.50 |

The candidate delivered **1.142×** throughput and a **12.4%** reduction
in median update time. Each paired update matched the sampled batch,
gradient diagnostics, norm coefficient, adapter and optimizer evidence.
The candidate reproduced the next update after checkpoint restore exactly.
The allocation used 7,844 GPU-window seconds. This result clears the 10%
performance gate for the four-attempt benchmark. A separate matched
update requested eight rollout groups and completed six, for 24
attempts per engine. Wall time fell from 7,387.21 to 6,600.79 seconds,
a **1.119×** throughput gain and **10.6%** less update time. The sampled
batch, adapter, optimizer state and update diagnostics matched. This
larger comparison used one timing per engine on separate L40S
allocations of the same instance type. The exact candidate cleared the
10% promotion threshold on these workloads. Measured on-policy throughput
remained below the 2× engineering target.

### Hardware and complete repair attempts

Serial runs on L40S and RTX PRO 6000 Blackwell each completed three timed
repeats of the same three development cases after one warm-up. Every
repeat generated 27,260 tokens. No attempt verified a repair, so the
comparison measures attempts per GPU-hour.

| Complete serial repair workload | L40S | RTX PRO 6000 |
|---|---:|---:|
| Median seconds for three attempts | 1,604.59 | 927.58 |
| Median generated tokens per second | 16.99 | 29.39 |
| Median attempts per GPU-hour | 6.73 | 11.64 |
| Peak allocated memory, GiB | 19.76 | 19.76 |

Blackwell gave **1.730×** serial attempt throughput. Trace digests matched
within each device and differed across devices, so this timing result
supports a separate execution identity. The initial concurrent variants
hit a verifier-interface error after the serial runs. The corrected
variants reused those serial measurements. Across three repeats, two
overlapping turns matched each device's original serial traces. The
L40S median rose to 1,763.91 seconds (0.910× throughput). The Blackwell
median fell to 803.73 seconds (1.154× throughput on that device). The
fastest measured repair configuration achieved 2.00× the L40S serial
attempt throughput on these development cases. The vLLM screen retained
three matched PyTorch reference timings.
Its first two precision configurations exited during compiler startup,
with a temporary-filesystem capacity error confirmed in the logs. The
disk-backed retry retained the same development workload. AWS refused
the requested placements before allocating a GPU, so the benchmark
has PyTorch reference timings and no comparable vLLM measurement.

## Measured training scheduling throughput

The first six workshop training allocations committed 172 attempts.
Their verified GPU windows totaled **15.58 hours over 4.84 elapsed
hours**, for **3.22×** throughput relative to the same allocations in
sequence. The concurrent jobs used the pinned historical trainer.
The recorded Spot rates imply **$30.32** for these GPU windows before
ancillary costs and final billing.

The five jobs starting at the 64-episode anchors committed 120 attempts
in 2.90 elapsed hours over 10.74 summed GPU-window hours, a **3.71×**
scheduling gain for that subset. The sixth job, seed-2027 B, resumed from
episode 96 and advanced to episode 148. The
[execution record](../investigations/task29-status.md) lists individual
checkpoints and update times.

By December 27 at 23:05 UTC, **33 settled AWS allocations** had committed
**1,720 attempts** in **29.29 elapsed hours** over **156.49 summed
GPU-window hours**, a **5.34×** scheduling gain against the same windows
in sequence. This interim measurement includes gaps and failed allocations
in the settled cohort. Six launched allocations were still open.

The December 28 reconciliation covered all **45 AWS continuation
allocations** and **2,448 committed attempts** in **40.48 elapsed hours**
over **209.10 summed GPU-window hours**, a **5.17×** scheduling gain.
The cohort includes failed windows and scheduling gaps. At that
reconciliation, the two remaining ungated arms needed 208 more attempts.
They both reached 512 under the authorized continuation. The final
training ledger covers 66 AWS allocations and **313.27 GPU-window hours**
across historical and Phase III work. Spot price histories and on-demand
quotes imply **$633.63** in GPU-window charges before ancillary charges,
credits and final billing.

Allowing a fourth update under the same deadlines also reduced handoffs
in a live B/2029 segment. It verified 88 attempts from episode 356 to 444.
The fourth update itself committed 28 attempts. Under the previous limit
those 28 attempts would have required a new allocation.

## Independent outcomes and uncertainty

Each arm attempted all 200 frozen families after training. Discordances
count families verified by exactly one arm of the matched seed.

| Training seed | B verified | UG verified | Both verified | B only | UG only | B−UG, pp | Conditional family 95% interval, pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2026 | 65/200 | 65/200 | 46 | 19 | 19 | 0.00 | −6.00 to +6.00 |
| 2027 | 63/200 | 70/200 | 44 | 19 | 26 | −3.50 | −10.00 to +3.00 |
| 2028 | 65/200 | 69/200 | 44 | 21 | 25 | −2.00 | −8.50 to +5.00 |
| 2029 | 76/200 | 81/200 | 58 | 18 | 23 | −2.50 | −9.00 to +4.00 |

![Training trajectories and independent endpoint scores for all four seeds](../figures/task29/workshop-panel.png)

The mean paired B−UG effect was **−2.00 points**. The 95% Student t
interval across the four seeds was **−4.34 to +0.34 points**. The
crossed seed–family bootstrap sensitivity interval was **−6.50 to
+2.50 points**. Both include zero. The seed interval lies inside the
prespecified ±5-point practical range, while the crossed interval
extends below it. The evidence leaves practical equivalence across
training seeds and tasks unresolved.

![Paired B minus UG effects and the prespecified practical range](../figures/task29/workshop-effects.png)

| Source | Families | Attempts per arm | B verified | UG verified | B−UG, pp |
|---|---:|---:|---:|---:|---:|
| CodeChef | 91 | 364 | 123 | 131 | −2.20 |
| Codeforces | 97 | 388 | 121 | 125 | −1.03 |
| HackerRank | 12 | 48 | 25 | 29 | −8.33 |

The source totals reuse the same families across seeds. The HackerRank
estimate comes from 12 distinct families.

| Seed | Truncation B / UG | Public pass, hidden fail B / UG | Other failures B / UG | Invalid calls on B / UG attempts | Generated tokens B / UG | Median task seconds B / UG |
|---|---:|---:|---:|---:|---:|---:|
| 2026 | 130 / 129 | 5 / 6 | 0 / 0 | 119 / 118 | 1,071,911 / 1,142,432 | 306.4 / 339.0 |
| 2027 | 130 / 120 | 7 / 9 | 0 / 1 | 100 / 86 | 976,914 / 790,575 | 296.0 / 228.0 |
| 2028 | 124 / 124 | 9 / 6 | 2 / 1 | 89 / 105 | 1,032,433 / 1,011,905 | 294.2 / 299.6 |
| 2029 | 120 / 113 | 3 / 6 | 1 / 0 | 112 / 91 | 907,626 / 866,733 | 253.7 / 245.7 |

Truncation accounted for 990 of the 1,046 failures. Another 51 attempts
passed public tests and failed hidden tests, and five had a semantic or
runtime error after an edit. Invalid calls can occur on attempts in any
outcome category.

## Evaluation throughput and cost

In the first timing wave, two independent workers verified 40 attempt
receipts in 1.95 elapsed hours over 3.72 summed GPU-window hours, a
**1.90×** scheduling gain. The smaller L40S host sustained 16.74 tokens
per second across 24 B attempts and used half as many regional vCPUs as
the original host. The dispatcher kept the 1.15 slice-sizing multiplier
because relaxing it saved time in some seed-2026 replays and increased
slow-tail risk on seed 2029. The [execution record](../investigations/task29-status.md)
preserves the slice-timing and recovery evidence.

| Seed | Allocations | Summed GPU-window hours | Elapsed hours | Scheduling gain | GPU-window estimate |
|---|---:|---:|---:|---:|---:|
| 2026 | 19 | 38.54 | 14.47 | 2.66× | $74.98 |
| 2027 | 16 | 32.15 | 27.17 | 1.18× | $84.20 |
| 2028 | 17 | 35.53 | 8.07 | 4.40× | $97.81 |
| 2029 | 19 | 31.13 | 8.88 | 3.50× | $60.12 |

The full seed-2027 elapsed span includes the pause after the first 40
attempts. Its remaining 360 attempts used 14 allocations and 28.63 summed
GPU-window hours over 7.11 elapsed hours, for a **4.03×** scheduling gain
after AWS access resumed. Each speed ratio divides summed
launch-to-receipt windows by the elapsed span of those same windows.

| Seed | Sampled GPU utilization % B / UG | Peak sampled GPU memory MiB B / UG | Generation tokens/s B / UG |
|---|---:|---:|---:|
| 2026 | 64.4 / 64.1 | 43,387 / 45,433 | 16.83 / 16.88 |
| 2027 | 64.4 / 63.5 | 45,309 / 45,379 | 16.75 / 16.45 |
| 2028 | 65.1 / 63.9 | 44,777 / 43,811 | 17.11 / 16.97 |
| 2029 | 64.8 / 64.6 | 41,059 / 44,467 | 16.94 / 16.93 |

All 1,600 attempts settled across **71 evaluation allocations** and
**137.34 GPU-window hours**, for an estimated **$317.10**. The 66
training allocations add **313.27 GPU-window hours** and **$633.63**.
Together these launch-to-receipt GPU windows total **450.61 hours** and
**$950.74**. The price estimate uses historical Spot prices and
on-demand quotes. CPU staging, storage, separate benchmarks, credit
application and final billing are outside this estimate. Both AWS
regions reported zero active project allocations at final reconciliation.

### Evaluation startup on copied staging disks

Four Ohio L40S workers launched from verified input snapshots in the same
wave. Each initialization setting included one B and one UG worker.
The two workers with normal snapshot initialization took an estimated
709.10 and 749.89 seconds to start their first attempts. The two workers
with 300 MiB/s initialization took 292.72 and 322.17 seconds. The median
fell from **729.49 to 307.44 seconds**, a **2.37× startup gain**. We
estimated startup from the versioned first progress upload minus launch
time and the recorded first attempt duration. The estimate includes the
upload delay. Each setting had two observations, and the gain applies
to startup on this snapshot path. Later Ohio slices use the faster
initialization. [AWS EBS initialization](https://docs.aws.amazon.com/ebs/latest/userguide/initalize-volume.html)

## Limitations

The unit of replication for the mean effect is the training seed. The
four seeds reuse the same 200 families and one inference seed per family.
The conditional family intervals reflect task variability within each
trained pair. The crossed bootstrap resamples training seeds and the
shared task families. With four trained pairs it is a sensitivity check
with limited information about variation between training runs.

The arms learn on their own sampled tasks. The shared proposer can take
different paths as its adapter changes, so the estimate includes the
effects of each objective on its ensuing curriculum. Gradient norm
matching applies to the auxiliary term computed on each UG batch before
RL, proposer gradients, clipping and AdamW. The archived replay holds
trajectories fixed and informs a different mechanism question.

The panel measures one attempt per family from Qwen3.5-4B under the
Original budget with Python repairs and an isolated verifier. Truncation
and invalid calls contribute to performance under that interface. Public
problems leave prior model exposure uncertain, and the 12 HackerRank
families give limited source-specific precision. Replication with more
training seeds, additional held-out families and another model or
inference budget would establish how broadly the result transfers.

Timing ratios come from matched workloads or from the measured overlap
of identical allocation windows. The matched engine timings cover
a small number of updates. The Blackwell and CUDA-graph screens use
separate execution identities and a small development workload. AWS
prices give launch-to-receipt GPU-window estimates before ancillary
charges, credits and final billing.

## Reproduction

The [execution record](../investigations/task29-status.md) gives input,
allocation and recovery checks. The trainer is pinned at `0eab1ff`
and the evaluator at `39fd3cf`. The private archive contains endpoint
identities, versioned SHA-256 receipts, bounded dispatch reservations and
diagnostics. The ledger analyzer verifies both full 200-offset arms
for each requested seed and checks that the same task, family, source
and inference seed appear in every cell.

From the research worktree with the private archive available, run the
four-seed analysis and recreate the aggregate figures.

```bash
p=runs/preservation/aws-h100-pilot
out="$p/t29/reproducibility-check"
mkdir -p "$out"
uv run python scripts/summarize_independent_panel.py --ledger-root "$p" --compare B UG > "$out/independent-panel.json"
uv run python scripts/summarize_portable_training.py "$p" --seeds 2026 2027 2028 2029 > "$out/learning-curves.json"
uv run python scripts/plot_portable_online.py "$out/learning-curves.json" "$out/independent-panel.json" "$out/workshop-panel.png" --effects-output "$out/workshop-effects.png"
for seed in 2026 2027 2028 2029; do
  uv run python scripts/panel_accounting.py "$p" --seed "$seed" > "$out/accounting-$seed.json"
done
```

Use `--training-seeds 2026` with the panel analyzer to reproduce the
single-seed comparison. It reports the conditional family interval, and
the seed-level and crossed intervals require at least two complete seeds.
The [historical runtime and engineering benchmark entry point](../../scripts/benchmark_portable.py)
document the separate timing identities. The repository contains the
sanitized aggregate figures. The task data, checkpoints and per-attempt
evidence remain in the private archive.
