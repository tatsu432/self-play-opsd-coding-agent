# Inference efficiency and distillation strength in coding-agent self-play

## Existing evidence

Task 24 extends the [matched Task 23 study](task23-results-and-discussion.md).
The comparison uses frozen Qwen3.5-4B checkpoints for seeds 2026 and 2027 on the
same 64 primary single-bug repairs. Control uses verifier-driven Dr. GRPO.
B adds gated on-policy self-distillation. Both use the difficulty proposer.

At the original inference budget, B verified **56/128** repairs, versus
**43/128** for Control. Joint task-family resampling over both seeds gives
a **+10.16 percentage-point** difference with a conditional 95% interval of
**[+0.78, +20.31]**. B also used fewer realized tokens and fewer measured
generation, tool, and verifier seconds. The original archived task records
give these per-seed values. [Aggregate cost and contrast tables](../figures/task24/)

| Training seed | Method | Verified | Mean tokens per attempt | Mean seconds per attempt | Tokens per verified repair | Seconds per verified repair |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2026 | Control | 22/64 | 5,794 | 170.5 | 16,855 | 496.0 |
| 2026 | B | 28/64 | 4,903 | 142.6 | 11,207 | 326.0 |
| 2027 | Control | 21/64 | 5,618 | 167.4 | 17,120 | 510.1 |
| 2027 | B | 28/64 | 3,552 | 106.3 | 8,119 | 243.1 |

Cost per verified repair includes every attempt, including failure. The
paired B-minus-Control differences averaged **−1,478 sampled tokens** per
attempt (95% interval **[−1,950, −1,020]**) and **−44.5 measured seconds**
(**[−58.6, −30.6]**). Conditioning on a successful repair changes which
tasks contribute, so the report uses those distributions as diagnostics.
Allocated accelerator time is a separate quantity. [Observed accuracy and cost](../figures/task24/02-accuracy-cost.pdf)

Raising both the advertised and physical per-turn cap from 4,096 to 6,144
narrowed B's advantage to **+0.78 points**, for a reproduced interaction
estimate of **−9.375 points**. Across all historical methods and both seeds,
each budget verified **300 of 768** outcomes. The relaxed condition gained
89 successes and lost 89. B used **31.2% less measured time per attempt**
than Control under the relaxed configuration. Joint family bootstrap on the matched receipts gives a 95% interval of **[−21.875, +3.125] points** for the interaction. [Budget figure](../figures/task24/01-accuracy-by-budget.pdf) · [Task 23 sensitivity counts](../figures/task23/sensitivity.csv)

## Generous inference and intermediate repairs

All 256 frozen Control and B episodes finished under the Generous policy,
with 8,192 per-turn tokens, 16 turns, 24,576 total generated tokens, and a
24,576 student context cap. Full-context probes at 40,960 and 32,768 exceeded
H200 memory. The lower cap is shared by all four cells and may constrain
long histories.

| Method | Seed 2026 | Seed 2027 | Mean success | Mean tokens per attempt | Mean measured seconds per attempt |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 27/64 | 29/64 | 43.75% | 9,296 | 261.4 |
| B | 34/64 | 32/64 | 51.56% | 7,054 | 208.1 |

The paired B-minus-Control difference is **+7.81 percentage points** with a
conditional task-family 95% interval **[−1.56, +17.97]**. Its change from
Original is **−2.34 points [−13.28, +8.59]**. B used **2,242 fewer sampled
tokens per attempt [−3,314, −1,249]** and **53.3 fewer measured seconds
[−83.8, −25.3]**. These intervals condition on the two frozen training
runs. They do not estimate variability over independent training runs.
The larger joint allowance changes multiple limits and the advertised budget.
[Accuracy and cost](../figures/task24/02-accuracy-cost.pdf)

For decoding replication, inference seed 24021 was evaluated on
the same 24 selected task families for each method, training seed and budget.
Pooled B-minus-Control success was +8.33 points under Original and +6.25 under
Generous; the Generous-minus-Original interaction was −2.08 points with a
conditional family-bootstrap interval of [−20.83, +14.58]. For decoding seed
24022, the corresponding contrasts were −6.25 and +2.08 points, with an
interaction of +8.33 [−8.33, +25.00]. For seed 24023 they were +10.42 and
+2.08 points, with an interaction of −8.33 [−27.08, +10.42]. These are
24-family subset results conditional on the two training runs. The three
interaction estimates vary in sign and their intervals all include zero.

The advertised/enforced factorial also completed on these 24 families. At a
fixed 4,096-token enforced per-turn cap, advertising 6,144 rather than 4,096
changed pooled Control success by +12.50 points [2.08, 25.00] and B success
by −6.25 [−18.75, +6.25]. These are separate conditional family intervals,
not a direct test of the difference between methods. Raising the enforced cap
while advertising 4,096 changed success by +2.08 points for each method;
both intervals include zero. Results remain conditional on these tasks and
two trained models.

The longer-interaction policy completed all 64 tasks per cell. Control verified
23 and 27 tasks in seeds 2026 and 2027; B verified 27 and 29. The pooled
B-minus-Control difference was +4.69 percentage points, with a conditional
family-bootstrap interval of [−4.69, +14.06]. Its change from Original was
−5.47 points [−17.97, +7.03]. As with Generous, these are paired task-family
intervals conditional on two trained models, rather than uncertainty across
independent training runs.

On the 17 independent source-transfer tasks under Generous, Control verified
13 and 14 tasks in seeds 2026 and 2027, while B verified 12 and 11. The pooled
B-minus-Control difference was −11.76 percentage points, with a conditional
family interval of [−26.47, +2.94]. This small cohort does not establish a
reversal across training runs, but the observed result does not reproduce B's
primary-task advantage under this policy.
On the 32 independent two-bug tasks, Control verified 12 in each seed;
B verified 8 and 12. The pooled B-minus-Control difference was −6.25 points
[−15.63, +3.13]. These transfer intervals condition on the same two trained
models and small fixed task cohorts.
[Transfer by repair complexity](../figures/task24/08-transfer-by-repair-complexity.pdf)

Offline hidden verification reconstructed every accepted edit, with results
kept invisible to the agent. Among episodes that reached a correct source
state, the median token count at the first correct state was 2,690 for B
versus 3,663 for Control in 2026, and 1,744 versus 3,193 in 2027. These
are success-conditioned diagnostics with different contributing episodes.
The oracle first-hit curve assumes hidden verification and ideal stopping.
Current-state success follows the actual source along the generous trajectory,
and neither curve substitutes for a separately sampled budget-conditioned
evaluation. [Anytime curves](../figures/task24/03-anytime-repair.pdf) ·
[Repair timing](../figures/task24/04-repair-timing.pdf)

## Interpretation and open tests

The observed results support a descriptive inference-efficiency advantage
over Control on these tasks and policies. The advertised budget and physical
per-turn allowance changed together, and both policies shared the same episode
token and turn caps. The Generous comparison retains an observed B advantage
while its interval includes zero. The decoding replications show substantial
variability, and the contribution of selective gating remains unresolved.
Task-family intervals describe reused tasks conditional on the two observed
training seeds. The previously inspected development trajectories
describe training cost and learning dynamics. [Development curves](../figures/task24/06-development-training-cost.pdf)

The two-seed A′ comparison tests whether gated OPSD adds value beyond reducing
the strength of ungated distillation. Replay of 24 archived groups across
early, middle and late snapshots in both seeds gave a median gated-to-ungated
gradient-norm ratio of 0.2608 (range 0.1552–0.3855). This fixes A′'s ungated
coefficient at 0.04478, compared with the nominal 0.17172. Matching the median
norm on these groups does not ensure equal gradient direction or strength on
the new training trajectories. On logged updates with a defined RL-norm
denominator, the median weighted OPSD-to-RL norm ratios for A′ were 0.153
and 0.167 across seeds 2026 and 2027, versus 0.177 and 0.214 for B. These
descriptive ratios use each run's own batches and do not imply exact matching.
Shared proposer/student parameters, endogenous curricula and a short
optimization horizon limit attribution even with similar realized gradient
strength. Structural screening does not rule out semantic overlap between
task sets, and the primary and transfer sets were inspected previously.
Token counts are a proxy for inference work, not a measurement of FLOPs.
The completed Task 23 C/D analysis establishes a denser D candidate gradient. Counterfactual learning utility remains unresolved.
At Original, A′ verified 31/64 and 30/64 across seeds 2026 and 2027,
compared with B's 28/64 in each seed. The pooled paired B-minus-A′ difference
is −3.91 points [−13.28, +5.47], conditional on the same 64 families and two
trained runs. Under Generous, A′ verified 35/64 and 38/64 versus B's
34/64 and 32/64, respectively. Pooled B minus A′ was −5.47 points
[−14.84, +3.91]. These intervals do not estimate uncertainty across training
seeds or establish the effect of selective gating across runs.
[Strength-matched comparison](../figures/task24/05-strength-matched-ablation.pdf)
The Task 22 reference qualification consumed the non-curriculum feasibility
reserves in its frozen alignment reference; the remaining candidate reserves
can overlap the training curriculum. We have not established a separate,
family-disjoint diagnostic probe and therefore cannot treat a replay on those
same reference examples as independent evidence of proposer utility.

The primary observations are consistent with an inference-efficiency advantage
on this fixed task set: B uses fewer realized tokens and measured seconds per
attempt while reaching more verified repairs than Control at Original and
Generous. They do not establish a general capability gain or an asymptotic
ceiling. The changes across budget configurations and decoding seeds are
consistent with sensitivity to the inference protocol, but their uncertainty
is too large to assign a definitive mechanism. The strength-matched comparison
does not establish that selective gating improves repair accuracy beyond
uniform attenuation. Densifying the proposer gradient also does not establish
that its selected tasks improve downstream learning.

The [execution status](../investigations/task24-status.md) records provenance,
compute accounting, missing archives, and analysis reproduction.
