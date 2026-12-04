# Task 24: Final Scientific Refinement of Coding-Agent Self-Play with On-Policy Self-Distillation

## 1. Overall objective

We are approaching the completion of our Yale CPSC 5880 Advances in Frontier AI Models final research project.

Repository:
https://github.com/tatsu432/self-play-opsd-coding-agent

The existing experiments are largely complete. However, several important scientific questions remain unresolved. Our objective is to strengthen the project into a rigorous, meaningful, and potentially workshop-level research study rather than simply demonstrate that one training method achieves higher accuracy than another.

The primary research questions are:

1. **Inference-time efficiency:** Does gated OPSD improve coding-agent capability, improve the efficiency with which existing capabilities are exercised, or primarily improve performance under a particular inference-budget configuration?
2. **Gating mechanism:** Does selective token-level gating itself improve learning, or is its apparent benefit primarily explained by reducing the effective strength of the distillation gradient?
3. **Proposer valuation:** Does incorporating OPSD into gradient-aligned proposer rewards improve the actual learning value of generated tasks, or merely increase gradient availability?

The first two questions are the highest priorities. The third is a secondary mechanistic investigation.

You should implement, execute, monitor, and analyze the experiments described below, not merely produce another implementation plan.

Do not restart the project from scratch. Reuse existing checkpoints, datasets, evaluation records, training infrastructure, isolated verifiers, and HPC execution mechanisms wherever possible.

We have already spent substantial time debugging and approximately 373.109 H200 GPU-hours across Tasks 21–23. We must maximize additional scientific value per GPU-hour and per unit of engineering effort.

---

# 2. Understand the existing project before making changes

Read the latest repository state, particularly:

- `README.md`
- `docs/methods.md`
- `docs/report/task23-results-and-discussion.md`
- `docs/report/task23-presentation.md`
- `docs/investigations/task23-status.md`
- `docs/investigations/task22-mechanistic-analysis.md`
- `docs/figures/task23/statistics.json`
- `docs/figures/task23/sensitivity.csv`
- `docs/figures/task23/independent-transfer.csv`
- `scripts/analyze_task23.py`
- `scripts/task23_experiment.py`
- `scripts/task23_submit.py`
- `src/selfplay_opsd/task19_rollout.py`
- `src/selfplay_opsd/task19_protocol.py`
- `src/selfplay_opsd/task19_policy.py`
- `src/selfplay_opsd/task21.py`
- `src/selfplay_opsd/task22.py`
- Relevant frozen configurations, tests, execution manifests, and archived HPC records.

Treat the actual executed configurations and checkpoint identities as authoritative. Some earlier documentation describes historical implementations that differ from the final matched PDB experiments.

Inspect the latest commits to identify any work completed after Task 23. Do not duplicate completed work.

## 2.1. Existing experimental setup

The main matched study uses:

- Qwen3.5-4B.
- Shared proposer/student FP32 LoRA adapter, rank 32 and alpha 64.
- Twelve training parent programs derived from adapted PDB.
- Four student rollouts per generated repair task.
- 512 attempted student episodes per method and training seed.
- Approximately 19–22 optimization steps.
- Training seeds 2026 and 2027.
- Twenty-four repeatedly inspected development tasks.
- Sixty-four held-out primary single-bug repair tasks.
- Seventeen additional independent BigCodeBench-derived single-bug tasks.
- Thirty-two additional independent LiveCodeBench-derived two-bug tasks.
- Native exact-text editing and isolated executable verification.
- Privileged correct-repair information available only to the teacher during training.

The methods are:

| Method | Student objective | Proposer reward |
|---|---|---|
| Initial | Untrained initial model | None |
| Control | Verifier-driven Dr. GRPO | Difficulty |
| A | Dr. GRPO + ungated OPSD | Difficulty |
| B | Dr. GRPO + gated OPSD | Difficulty |
| C | Dr. GRPO + gated OPSD | RL-gradient alignment |
| D | Dr. GRPO + gated OPSD | RL+gated-OPSD gradient alignment |

Control, A, and B use the difficulty reward `4p(1-p)`.

The executed student objective uses the detached teacher–student log-probability gap, clipped to [-5, 5]. A uses unit weights, while B/C/D use sigmoid weights based on the raw detached gap.

The nominal OPSD coefficient is 0.1717172, and the proposer coefficient is 0.3035281. Confirm all objective details from the executed Task 21/22 implementation.

## 2.2. Existing primary results

| Method | Original budget | Relaxed per-turn budget |
|---|---:|---:|
| Initial | 32.03% | 32.03% |
| Control | 33.59% | 39.06% |
| A | 36.72% | 34.38% |
| B | 43.75% | 39.84% |
| C | 44.53% | 42.97% |
| D | 43.75% | 46.09% |

The original inference budget is:

- 4,096 generated tokens per turn.
- 8 interaction turns.
- 12,288 total generated tokens per episode.
- 20,480 student context tokens.

The relaxed-budget experiment changed only the per-turn limit from 4,096 to 6,144, including the budget information shown to the model.

Important observations:

- B exceeds Control by 10.16 percentage points at the original budget.
- B exceeds Control by only 0.78 percentage points at the relaxed budget.
- Across all 768 paired checkpoint-task outcomes, both budgets produce 300 verified repairs.
- Relaxing the budget recovers 89 previously failed outcomes but loses 89 previously successful outcomes.
- Original evaluations contain 404 truncation failures, including 243 per-turn token-limit failures, 160 turn-limit failures, and one episode-token-limit failure.
- Relaxing the per-turn cap increases average episode time by approximately 15%.
- At the relaxed budget, Control and B achieve nearly identical accuracy, while B consumes approximately 31% less measured generation, tool, and verifier time.
- B's advantage is positive on independent single-bug source transfer but not on the independent two-bug cohort.
- C and D reverse their primary ranking across training seeds.
- On 512 paired candidate-gradient records, C produces 264 near-zero gradients and D produces none.

Verify these numbers against the actual artifacts before using them in any report.

---

# 3. Research hypotheses

We want to distinguish three explanations for B's observed improvement.

### H1: Capability improvement

Gated OPSD increases the model's repair capability, and its advantage persists when inference constraints are substantially relaxed.

### H2: Inference-efficiency improvement

Gated OPSD enables the model to achieve similar or better accuracy using fewer generated tokens, fewer unnecessary interactions, less reasoning time, or less total computation.

The advantage may shrink at generous inference budgets because the Control can compensate through additional inference-time reasoning and exploration.

### H3: Budget-specific adaptation

The observed advantage depends on the particular inference harness, advertised budget, physical constraints, or interaction protocol rather than a broadly improved capability–compute frontier.

These explanations are not necessarily mutually exclusive.

Do not assume that H1 or H2 is true. The purpose of Task 24 is to distinguish them empirically.

We should also distinguish:

- Selective gating versus uniform attenuation of OPSD.
- Gradient availability versus actual downstream learning utility.
- Improvements in training efficiency versus inference efficiency.
- Within-distribution improvement versus generalization.

Negative or inconclusive results are scientifically acceptable. Do not optimize the experimental design to favor our proposed methods.

---

# 4. Phase I — Reanalyze existing results before spending more GPU compute

**Priority: P0 — required.**

First, recover and analyze all available existing Task 21–23 evaluation artifacts.

Use archived task-level records and complete trajectories where available. Note that the Task 23 follow-up evaluator may only have saved aggregate episode metrics. Do not assume missing trajectory information exists.

## 4.1. Accuracy and inference cost

For each method, training seed, dataset, and inference-budget configuration, calculate:

- Verified repair accuracy.
- Mean and median generated tokens.
- Generated-token quantiles.
- Reasoning tokens.
- Tool-call tokens.
- Other sampled assistant tokens.
- Input/prompt tokens processed.
- Number of interaction turns.
- Number of accepted edits.
- Number of reads and test calls.
- Invalid and rejected tool calls.
- Generation time.
- Tool-execution time.
- Final-verification time.
- Measured total episode time.
- Success and failure termination categories.
- Truncation frequency.

Use actual denominators and distinguish missing metrics from zero-valued metrics.

Report the following deployment-oriented aggregate quantities:

`total generated tokens / number of verified repairs`

`total measured episode time / number of verified repairs`

These ratios must include computation consumed by failed episodes. They represent aggregate cost per successful repair, not the mean duration of successful episodes alone.

Also report successful and unsuccessful episode distributions separately for diagnostic purposes, while acknowledging that conditioning on success creates selection effects.

Do not confuse:

- Generated tokens with actual GPU FLOPs.
- Episode-time sums with allocated GPU-hours.
- End-to-end wall-clock latency with generation time.
- Maximum allowed computation with realized computation.

## 4.2. Directly estimate the method–budget interaction

Let S denote verified repair accuracy.

Calculate:

`Interaction = (S_B,relaxed - S_Control,relaxed) - (S_B,original - S_Control,original)`

The currently observed interaction is approximately -9.375 percentage points.

Estimate a paired task-family bootstrap confidence interval for the interaction itself.

For each bootstrap replicate, jointly resample the same task families across:

- Both methods.
- Both budget conditions.
- Both training seeds.

Preserve within-family dependence and all relevant matching.

Do not infer statistical significance by comparing separate confidence intervals.

Also compute paired differences for:

- Generated tokens.
- Measured episode time.
- Truncation probability.
- Cost per verified repair.

Use sufficient bootstrap replicates, for example 10,000, with a fixed analysis seed.

## 4.3. Existing failure-mode analysis

Determine whether the current apparent efficiency advantage is associated with:

- Less overthinking.
- Earlier accepted edits.
- Fewer invalid tool calls.
- Fewer repeated failed tests.
- Fewer unnecessary interactions.
- Different truncation behavior.
- Premature termination or giving up.
- More effective error recovery.

Use available existing evidence first. Do not reconstruct unavailable data through unsupported assumptions.

Produce preliminary figures and tables before launching new experiments.

---

# 5. Phase II — Rigorous inference-time compute investigation

**Priority: P0 — required.**

Freeze all existing model checkpoints. This phase must not update model parameters.

## 5.1. Understand the budget confound

The current generation allowance is approximately:

```python
maximum = min(
    limits.max_turn_generated_tokens,
    limits.max_generated_tokens - tokens,
    limits.max_student_sequence_tokens - len(prompt),
)
```

The agent is also informed of its budget in the initial prompt and subsequent interaction messages.

Therefore, changing the budget changes both:

1. Physically available computation.
2. The model's conditional generation distribution through changed prompt information.

Furthermore, increasing the per-turn allowance while retaining the same total episode budget can change compute allocation rather than simply increase total computation.

An agent may spend more tokens thinking in one turn while leaving fewer tokens for later edits, tests, and recovery.

The existing 4,096-versus-6,144 experiment is a valid budget-configuration sensitivity experiment, but it is insufficient to establish inference scaling or inference efficiency.

## 5.2. New budget configurations

Implement a configurable evaluation sweep that supports the following:

| Configuration | Per-turn tokens | Turns | Total generated tokens | Student context cap |
|---|---:|---:|---:|---:|
| Tight | 2,048 | 8 | 8,192 | 20,480 |
| Original | 4,096 | 8 | 12,288 | 20,480 |
| Per-turn relaxed | 6,144 | 8 | 12,288 | 20,480 |
| More interactions | 4,096 | 16 | 12,288 | 20,480 |
| More total computation | 4,096 | 16 | 24,576 | 40,960 |
| Generous | 8,192 | 16 | 24,576 | 40,960 |

Original and Per-turn relaxed already exist and must be reused rather than unnecessarily rerun.

The 40,960 context limit is a proposed value, conditional on actual model/runtime compatibility and memory feasibility. Verify it using a small pilot. If it is impractical, choose a feasible alternative and clearly disclose the remaining constraint.

Treat Tight and Generous as joint budget interventions rather than isolated changes in a single variable.

The priorities for new configurations are:

1. Generous.
2. More interactions.
3. More total computation.
4. Tight.

The principal comparison is **Control versus B**.

Initially evaluate both methods using:

- Both existing training seeds.
- All 64 primary evaluation tasks.
- Identical checkpoint weights.
- Identical task identities.
- Identical tool interfaces.
- Identical executable verifiers.
- The existing recorded sampling configuration.

Expand to A, A′, C, D, and Initial according to scientific value and compute availability.

For the highest-priority configurations, include A or A′ where practical so that the efficiency claim can be contextualized against ungated distillation, not just GRPO.

Do not automatically execute the complete Cartesian product of all methods, budgets, seeds, and datasets.

Use a staged strategy: first resolve the primary research question, then expand only where additional comparisons are informative.

## 5.3. Preserve evaluation comparability

The only intended changes should be the explicitly declared inference constraints.

Keep the following fixed:

- Model and tokenizer revisions.
- Checkpoint weights.
- Precision.
- Sampling temperature and top-p.
- Native tool protocol.
- Public and hidden test fixtures.
- Environment implementation.
- Final verification semantics.
- Observation handling.
- GPU model where practical.

Do not introduce a new reasoning instruction, decoding strategy, stopping heuristic, or tool interface into the main comparison.

If an implementation change is required for longer contexts or instrumentation, verify that it does not alter original-budget scientific behavior on a small deterministic replay or matched subset.

If a faster inference backend is available, use it only after checking scientific comparability. Do not undertake a major inference-engine migration solely to complete this project.

## 5.4. Decouple advertised and physically enforced budgets

Implement separate configuration fields for:

- Physically enforced episode limits.
- Budget limits advertised to the agent.

Keep the default behavior truthful: advertised and enforced limits should match.

For a secondary diagnostic, evaluate this factorial design:

| Condition | Advertised per-turn limit | Enforced per-turn limit |
|---|---:|---:|
| P1 | 4,096 | 4,096 |
| P2 | 4,096 | 6,144 |
| P3 | 6,144 | 4,096 |
| P4 | 6,144 | 6,144 |

Other budget constraints remain fixed.

P1 and P4 already exist for the full primary set.

Run P2 and P3 initially on a preselected subset of approximately 24–32 primary tasks for Control and B across both training seeds.

Select this subset using task-family identities, fixed hashes, and optionally predefined structural characteristics. Do not select tasks based on which method succeeded.

Ensure that both initial and subsequent budget messages consistently follow the advertised-budget condition. Define explicit behavior when actual consumption exceeds advertised allowances.

Estimate:

- Effect of changing the physical allowance while holding advertised allowance fixed.
- Effect of changing advertised allowance while holding physical allowance fixed.
- Interaction between the two factors.

Treat inconsistent advertised/enforced budgets as diagnostic interventions, not realistic deployment configurations.

If GPU resources are limited, defer this factorial experiment until after the main generous-budget comparison.

## 5.5. Separate inference randomness from training randomness

The historical evaluation seeds are coupled to the training seeds.

Preserve historical results, but support an independent `inference_seed` for new evaluations.

Use deterministic task- and turn-keyed sampling seeds derived from the inference seed and task identity, without including method or budget identifiers in the random seed.

For a preselected primary-task subset, evaluate approximately three independent decoding seeds per frozen checkpoint, crossed with both training seeds.

Prioritize Control and B at Original and Generous budgets.

Use this experiment to quantify stochastic evaluation variability and to determine whether the observed budget sensitivity is larger than ordinary decoding variability.

Keep the historical single-sample evaluation as a separately labeled result. Do not silently pool incompatible evaluation definitions.

Additional decoding samples do not substitute for independent training seeds.

## 5.6. Independent generalization confirmation

If the primary inference-efficiency result is promising, evaluate Control and B under relevant additional budgets on the existing independent:

- 17-task BigCodeBench-derived single-bug cohort.
- 32-task LiveCodeBench-derived two-bug cohort.

This is particularly important because the two-bug cohort currently does not favor gated OPSD.

Investigate whether extra inference resources change the result on more complex repairs.

If a fresh, sufficiently independent task cohort can be constructed cheaply using the existing verified data pipeline, reserve it for confirmation of the principal inference-efficiency finding.

Do not spend substantial engineering time building a new benchmark. The original primary and previously inspected transfer sets should be described as follow-up evaluation sets rather than newly untouched confirmatory sets.

---

# 6. Phase III — Anytime repair and mechanistic inference analysis

**Priority: P1 — required where feasible, ideally integrated into Phase II.**

This phase should turn the inference-budget comparison into a meaningful investigation of agent behavior.

## 6.1. Record intermediate repair states

Extend the evaluator to persist sufficient private trajectory information for each evaluation episode:

- Task ID and family ID.
- Checkpoint identity.
- Training and inference seeds.
- Advertised and physically enforced budgets.
- Sampled token IDs and token categories.
- Cumulative generated tokens after each turn.
- Model-generated reasoning and visible tool actions.
- Tool-call results.
- Public test results.
- Accepted edits and corresponding source hashes.
- Reconstructable intermediate source states.
- Per-turn generation and tool timings.
- Final verification outcome.
- Termination reason.

Prefer compact event records and reconstructable patches over storing redundant full source files at every turn.

Keep raw trajectories and private verification data in appropriate ignored storage, not public GitHub artifacts.

## 6.2. Offline intermediate-state verification

After inference is completed, reconstruct the code state following every accepted edit.

Independently evaluate these states using the same isolated hidden verifier.

Intermediate hidden verification must:

- Remain completely invisible to the agent.
- Never affect its actions.
- Never affect the stopping policy.
- Never provide information to training.
- Be excluded from deployment inference-time measurements.
- Be accounted for separately as diagnostic verification cost.

Reuse verification results for identical source states under identical task and verifier identities where scientifically valid.

Do not execute arbitrary generated code outside the existing approved isolation mechanism.

## 6.3. Define anytime repair metrics

For each trajectory, define:

`T_first = cumulative generated tokens when the first fully correct repair state is reached`

Similarly define:

- Time to first correct repair.
- Number of interactions before first correct repair.
- Number of accepted edits before first correct repair.
- Number of public-test calls before first correct repair.

If a task never reaches a correct state, it must remain represented in the denominator of the relevant success metrics.

For token budget b, calculate:

`OracleFirstHit(b) = P(T_first <= b)`

Also calculate:

`CurrentStateSuccess(b) = P(code state available at budget b passes final verification)`

Distinguish these from:

`ActualFinalSuccess(b) = verified repair accuracy from a real budget-conditioned evaluation`

OracleFirstHit is an optimistic diagnostic that assumes access to hidden verification and perfect stopping. It is not deployable pass@1.

CurrentStateSuccess describes the state along a trajectory generated under a particular advertised configuration. It is not automatically equivalent to a separately generated budget-conditioned rollout.

## 6.4. Investigate overthinking, over-editing, and recovery

Compare Control, A, A′, and B where records permit.

Calculate:

- Reasoning tokens before the first tool action.
- Reasoning tokens before the first accepted edit.
- Probability of producing an accepted edit.
- Accepted actions divided by attempted actions.
- Frequency of repeated reads.
- Frequency of repeated failed tests.
- Frequency of invalid tool calls.
- Recovery after a failed public test.
- Probability of reaching a correct intermediate repair and subsequently breaking it.
- Computation consumed after the first correct repair.
- Probability of calling `finish` after reaching a correct repair.
- Probability of truncating after already producing a correct repair.
- Frequency of apparently premature termination.

Report both task-level and aggregate patterns.

Inspect representative trajectories using a transparent, predefined sampling rule. Do not cherry-pick only examples that favor B.

Also investigate whether trained models explicitly reference a correct solution or privileged information that is unavailable at evaluation time.

Distinguish observable references to unavailable information from evidence of actual train–test contamination.

## 6.5. Reuse generous trajectories for prefix-based budget analysis

Where valid, use generous-budget trajectories to evaluate smaller physical cutoffs without additional model generation.

This is valid only when the advertised prompt/history is fixed and the reconstructed cutoff faithfully follows actual execution semantics.

In particular:

- Preserve action parsing behavior.
- Handle partial tool calls correctly.
- Match the execution ordering around generation truncation.
- Match final verification and termination behavior.
- Do not execute actions that would not have been available at the cutoff.
- Do not assume all turns require a sampled EOS before a valid action can be executed.

Label this as a **fixed-prompt prefix-based analysis**.

Do not claim that it reproduces evaluations under different advertised budgets.

Use real independent budget-conditioned evaluations for the main accuracy claims.

---

# 7. Phase IV — Strength-matched ungated OPSD

**Priority: P1 — required new training experiment.**

This is the most important unresolved training ablation.

## 7.1. Scientific motivation

The existing A/B comparison uses the same nominal OPSD coefficient, but gated OPSD produces substantially weaker effective auxiliary gradients.

Median weighted OPSD-to-RL gradient norm ratios are:

| Training seed | A | B |
|---|---:|---:|
| 2026 | 0.674 | 0.177 |
| 2027 | 0.758 | 0.214 |

Thus, the observed A/B improvement cannot isolate selective token weighting from global attenuation.

Two explanations are possible:

1. Selective gating suppresses unreliable teacher guidance and preserves useful guidance.
2. Ungated OPSD simply receives excessive auxiliary gradient strength, and a smaller coefficient would perform similarly to gated OPSD.

We need to distinguish these explanations.

## 7.2. Introduce method A′

| Method | Distillation weighting | Nominal coefficient |
|---|---|---:|
| Control | None | 0 |
| A | Ungated | 0.1717172 |
| A′ | Strength-matched ungated | Calibrated |
| B | Sigmoid gated | 0.1717172 |

The repository already contains a paired initialization calibration:

- Ungated gradient norm: 0.11913.
- Gated gradient norm: 0.03275.

This implies:

`lambda_A_prime = lambda_B * norm(g_gated) / norm(g_ungated)`

An initial candidate is approximately 0.04720.

Do not assume the initialization calibration necessarily remains representative throughout training.

## 7.3. Calibrate using training-only data

Reuse archived training rollouts and available checkpoints to measure both gated and ungated auxiliary gradients on identical:

- Model parameters.
- Task groups.
- Rollout tokens.
- Teacher contexts.
- Student/teacher score positions.
- Loss normalization.
- Gradient coordinates.

Use a small representative collection of snapshots spanning early, intermediate, and late training where available.

Estimate the distribution of:

`norm(g_gated) / norm(g_ungated)`

Report the distribution across snapshots and task groups.

Choose a fixed coefficient for A′ using a clearly documented robust calibration rule, such as the median paired ratio multiplied by the original coefficient.

Freeze the coefficient before evaluating A′ on any primary or transfer tasks.

Avoid a large hyperparameter sweep. The goal is gradient-strength control, not tuning the strongest possible baseline.

Do not use primary, transfer, or repeatedly inspected development accuracy to select this coefficient.

## 7.4. Train A′

Run A′ for both existing training seeds, 2026 and 2027.

Match the original A/B configuration except for the ungated OPSD coefficient:

- Identical initial model.
- Identical LoRA initialization for the corresponding seed.
- Identical training parent dataset.
- Identical proposer reward.
- Identical task-generation rules.
- Identical student rollout count.
- Identical optimizer and clipping configuration.
- Identical training exposure endpoint.
- Identical checkpoint and evaluation schedules.
- Identical training infrastructure.

Use the same 512 attempted student episodes.

Start from the corresponding initial checkpoint, not a trained A or B endpoint.

Reuse the proven Task 21/22 training path. Do not modify the optimization algorithm, change model size, or introduce unrelated stabilization techniques.

Because proposer and student weights are shared, the generated curricula may diverge even under matched initialization. This is expected and must be acknowledged.

## 7.5. Evaluate A′

Evaluate A′ on:

1. Original primary evaluation.
2. Generous primary evaluation.
3. Existing relaxed per-turn evaluation where practical.
4. Independent transfer cohorts if resources permit.

Report:

- A′ versus A.
- B versus A′.
- A′ versus Control.
- B versus A.

Monitor realized gradient strengths throughout training:

- Raw RL gradient norm.
- Raw OPSD gradient norm.
- Weighted OPSD gradient norm.
- Weighted OPSD-to-RL gradient norm ratio.
- RL–OPSD cosine.
- Joint gradient norm.
- Gradient clipping events.
- Relevant token-level gap and gate distributions.

Uniform-reward groups may have zero RL gradient. Treat their gradient ratios carefully rather than dividing by zero or silently discarding them. Report the auxiliary signal in these groups separately.

If the fixed calibrated coefficient does not match B's realized strength throughout training, disclose this limitation.

Do not claim exact strength matching when only approximate matching has been achieved.

A dynamically norm-matched ungated method could be investigated as a stretch goal, but it is not required and should not delay the fixed-coefficient A′ experiment.

## 7.6. Interpretation

Consider the following possibilities:

- B outperforms A′, while A′ outperforms A: evidence that both attenuation and selective gating may help.
- B and A′ perform similarly and outperform A: consistent with attenuation explaining much of the improvement.
- A′ outperforms B: uniform attenuation may be preferable in this setting.
- Neither A′ nor B reliably outperforms Control: gated distillation may not provide robust improvements across budgets.

Do not equate an inconclusive difference with demonstrated equivalence.

Report effect sizes, uncertainty, and seed consistency.

The historical training allocations suggest approximately 42–56 H200 GPU-hours for both A′ runs, but actual resource use must be measured.

---

# 8. Phase V — Validate the usefulness of proposer gradient alignment

**Priority: P2 — secondary mechanistic investigation.**

Do not run another full C/D training campaign merely to obtain more favorable accuracy rankings.

The existing paired diagnostics show:

| Candidate group | Count | C near-zero | D near-zero |
|---|---:|---:|---:|
| All failed | 79 | 79 | 0 |
| Mixed success | 248 | 0 | 0 |
| All successful | 185 | 185 | 0 |
| Total | 512 | 264 | 0 |

D produces denser candidate gradients, but most recovered zero-gradient cases are already-successful groups.

A nonzero gradient, even one positively aligned with the reference gradient, does not prove that training on the corresponding task improves downstream capability.

## 8.1. Counterfactual task-utility experiment

Select approximately 32–64 candidate tasks from archived training data, stratified across:

- All-failed groups.
- Mixed-success groups.
- All-successful groups.

Use fixed, documented sampling rules. Include common early, intermediate, or late model snapshots where feasible.

For each candidate, calculate:

`score_C = cosine(g_RL, g_reference)`

`score_D = cosine(g_RL + lambda * g_gated_OPSD, g_reference)`

Also calculate relevant baseline valuation scores:

- Difficulty.
- Gradient norm.
- Gradient inner product.
- Random ranking.

Use the executed alignment conventions, including the actual handling of zero-norm gradients.

Do not silently replace undefined cosine values with a different reward convention.

## 8.2. Measure actual controlled learning utility

For each candidate or small candidate batch:

1. Restore an identical model and optimizer state.
2. Perform a small controlled update using the actual student training objective.
3. Measure the change on an independent diagnostic probe set.
4. Restore the original model and optimizer before evaluating the next candidate.

Use the same update objective when assessing the predictive quality of C and D scoring. Otherwise, differences in the update objective would confound the comparison of task-valuation scores.

Define:

`Utility = L_probe(theta_before) - L_probe(theta_after)`

The diagnostic probe set must be separate from:

- The reference set used to compute alignment scores.
- Candidate training tasks.
- The primary evaluation set.

Prefer existing reserved diagnostic resources if suitable.

The principal utility measurement may be reference-solution cross-entropy reduction, because verified accuracy differences after single updates can be noisy.

However, CE improvement is itself a surrogate. Where affordable, evaluate changes in executable repair accuracy after controlled updates on candidate batches.

Also distinguish raw-gradient alignment from the update actually induced by AdamW, gradient clipping, and shared proposer/student optimization.

## 8.3. Compare valuation quality

Report:

- Spearman rank correlation with realized utility.
- Kendall rank correlation where useful.
- Mean utility of top-quartile ranked candidates.
- Fraction of selected candidates with positive utility.
- Utility of candidates from different outcome groups.
- Fraction of candidates with undefined or near-zero alignment scores.
- Sensitivity to gradient magnitude.
- Actual optimizer-induced update norms.

Handle tied rankings and undefined correlations explicitly.

The main question is whether including OPSD improves the predictive quality of the task-valuation signal, not simply its density.

This phase should remain bounded and efficient. If the required records or independent diagnostic set are unavailable, document the limitation rather than building a new large experimental system.

---

# 9. Statistical analysis requirements

## 9.1. Define the estimands

For each method m and inference-budget configuration b, estimate:

`S_m(b) = expected verified repair success`

For realized inference cost, estimate:

`C_m(b) = expected computation consumed per attempted episode`

Compute both expected success at comparable inference allowances and computation required to achieve comparable observed success.

Because the agentic budget is multidimensional, do not collapse per-turn limits, total tokens, context windows, and turn counts into a single artificial scalar without explanation.

For matched-compute comparisons, distinguish:

- Same allowed compute.
- Same realized mean compute.
- Same target accuracy.
- Same hardware and measured latency.

Do not extrapolate a capability ceiling beyond measured budgets.

## 9.2. Accuracy–compute frontier

Produce plots comparing:

1. Accuracy versus allowed total generated tokens for otherwise comparable budget policies.
2. Accuracy versus realized mean generated tokens.
3. Accuracy versus realized mean episode time.
4. Accuracy versus allocated inference GPU-hours, where appropriate.
5. Oracle first-hit success versus cumulative generated tokens.
6. Current-state success versus cumulative generated tokens.
7. Truncation and failure rates versus budget.
8. Accuracy–cost Pareto frontiers.

Use observed experimental points.

Do not fit or impose monotonic scaling curves when the measured agent behavior is nonmonotonic.

If interpolation is used to estimate the cost required to attain a target accuracy, restrict it to supported ranges and clearly disclose the interpolation method.

## 9.3. Uncertainty and paired comparisons

Preserve the common-task experimental design.

Use paired task-family bootstrap intervals for task-level comparisons. Resample families jointly across relevant methods, budgets, and checkpoints.

Training seeds and inference seeds must remain distinguishable.

Report:

- Individual seed results.
- Mean across training seeds.
- Sample SD across training seeds.
- Conditional task-family confidence intervals.
- Decoding variability where additional inference seeds are available.

Do not present task-family confidence intervals as uncertainty over independently trained models.

With only two training seeds, do not overstate stability, statistical significance, or generality.

Treat B versus Control, B versus A′, and the method–budget interaction as the main planned contrasts.

Label the remaining comparisons exploratory. Account for multiple testing where formal significance claims are made.

Do not select favorable checkpoints or budgets after inspecting the results and then report them as prespecified primary outcomes.

## 9.4. Task heterogeneity

Analyze relevant effect modifiers where sample sizes permit:

- Independent Initial-model task difficulty.
- Bug type.
- Code length.
- Structural complexity.
- Single-bug versus two-bug repair.
- Source domain.

Define difficulty using independent baseline evaluations or predetermined task properties, not the observed success of the methods being compared.

Avoid overly granular subgroup analyses with tiny sample sizes.

If using regression, favor interpretable models and appropriately clustered uncertainty. Use descriptive stratification when the data do not support reliable interaction estimation.

---

# 10. Training and inference compute accounting

We must distinguish training efficiency from inference efficiency.

For training, account for:

- Student generation.
- Proposer generation.
- Teacher forward scoring.
- Gradient-alignment computation.
- Student and proposer backward passes.
- Optimizer updates.
- Environment validation.
- Failed or rejected proposals.
- Checkpointing and evaluation.
- Allocated GPU time.

For inference, account for:

- Generated tokens.
- Prompt tokens processed.
- Model generation time.
- Tool time.
- Final-verification time.
- Allocated GPU time.

Keep diagnostic offline verification costs separate from normal deployment inference cost.

Report equal-exposure comparisons and, where available, matched-training-compute comparisons.

Existing development checkpoint curves can be reused to plot progress versus cumulative training H200-hours, but the development set was repeatedly inspected. Do not present those curves as untouched held-out evidence.

Equal student episode counts do not imply equal training computation or identical curricula.

Use the existing reconciled Slurm accounting mechanisms.

Do not double-count resumed jobs, reused timing tranches, or cached evaluations.

Retain the distinction between physical project-wide compute consumption and logical experiment costs.

---

# 11. Execution strategy and resource management

## 11.1. Priority order

| Priority | Work | Status requirement |
|---|---|---|
| P0 | Existing-data reanalysis | Required |
| P0 | Generous-budget Control/B evaluation | Required |
| P0 | Direct method–budget interaction analysis | Required |
| P0 | More-interactions evaluation | Required if resources permit |
| P1 | Anytime repair instrumentation and analysis | Integrate into new evaluations |
| P1 | Strength-matched A′ for both seeds | Required new training experiment |
| P1 | Independent decoding-seed analysis | High priority |
| P1 | Advertised-versus-enforced budget experiment | High-value diagnostic |
| P1 | Independent transfer confirmation | Prioritize relevant findings |
| P2 | Counterfactual proposer valuation | Stretch mechanistic experiment |
| P2 | Third training seed for Control and B | If substantial resources remain |
| P3 | Longer training horizons | Defer unless essential |
| P3 | Fixed-curriculum baseline | Defer unless needed for a specific claim |

A fixed-curriculum baseline is necessary if we want to claim that self-play itself is superior to fixed training data. It is not required for the narrower student/proposer objective comparisons in this project.

Do not make the project completion contingent on all stretch goals.

## 11.2. Avoid unnecessary engineering work

We have previously spent excessive time on training readiness, infrastructure changes, and overly strict acceptance conditions.

Do not repeat those mistakes.

Specifically:

- Do not redesign the repository.
- Do not rewrite the working training pipeline.
- Do not introduce new distributed-training frameworks.
- Do not change model size.
- Do not restart completed experiments.
- Do not create elaborate new acceptance gates unrelated to scientific validity.
- Do not require perfect infrastructure before launching a bounded, meaningful experiment.
- Do not make a diagnostic failure block unrelated experiments.

Retain the existing required execution isolation, data integrity, checkpoint integrity, and scientifically relevant validation mechanisms.

When extending the system, prefer a small backward-compatible implementation.

Use lightweight tests and focused pilots to verify the changed behavior.

## 11.3. Run efficiently on Yale HPC

Inspect the actual available:

- GPU allocations.
- Slurm queue and scheduling constraints.
- Storage.
- Existing checkpoint locations.
- Data and trajectory archives.
- Current environment and software compatibility.

Use H200 resources where available and scientifically appropriate.

Use CPU-only jobs for offline data analysis, plotting, and suitable verifier diagnostics.

Run independent experiments concurrently within actual scheduler and allocation constraints.

For each new inference configuration, run a small timing tranche, approximately 8 tasks, selected using a frozen ordering.

Reuse these exact records in the full experiment rather than regenerating them.

Estimate total GPU requirements from measured timing, then expand the evaluation.

Use historical training costs to plan A′, but do not unnecessarily rerun a full training-readiness qualification for a coefficient-only ablation.

If a resource constraint prevents completing the proposed matrix, prioritize complete paired comparisons rather than scattered partial cells.

Maintain a durable execution ledger and resumable experiment state.

Proceed autonomously with scientifically sound bounded experiments using available authorized resources. Ask for user intervention only when there is a genuine access, authorization, safety, or resource blocker.

Do not stop after producing a plan.

---

# 12. W&B observability

Use the existing Weights & Biases project.

Create a clearly named Task 24 experiment group, separating training, inference evaluation, and offline diagnostic analysis.

For inference evaluation, log:

- Method.
- Checkpoint identity.
- Training and inference seeds.
- Dataset.
- Advertised and enforced budgets.
- Completed tasks.
- Verified repair counts and accuracy.
- Generated-token distributions.
- Reasoning-token distributions.
- Interaction counts.
- Tool-call errors.
- Truncation frequency.
- Generation and tool time.
- GPU usage.

For A′ training, log:

- Attempted and committed student episodes.
- Online binary reward.
- Proposer validity and difficulty.
- Distillation coefficient.
- Raw and weighted gradient norms.
- RL–OPSD cosine.
- Joint gradient clipping.
- Development repair accuracy.
- Training tokens.
- GPU-hour consumption.

Publish aggregate metrics and figures without exposing private evaluation fixtures, privileged contexts, or sensitive raw trajectories.

Do not treat W&B upload failure as a reason to discard valid completed local work.

---

# 13. Required deliverables

Create a Task 24 research output organized consistently with the current repository structure.

Suggested files:

```text
docs/task/24-final-scientific-refinement.md

docs/investigations/task24-status.md
docs/investigations/task24-inference-analysis.md
docs/investigations/task24-gating-ablation.md
docs/investigations/task24-proposer-utility.md

docs/report/task24-results-and-discussion.md

docs/figures/task24/
    statistics.json
    inference-budget-results.csv
    inference-cost-results.csv
    paired-budget-interactions.csv
    anytime-repair-results.csv
    strength-matched-ablation.csv
    proposer-utility-results.csv
    compute-accounting.csv
```

Adjust the file layout to match established repository conventions rather than creating redundant files.

Provide reproducible analysis scripts and tests for new scientific functionality.

Generate publication-quality PDF and PNG figures, with editable figure sources where practical.

## 13.1. Required figures

### Figure 1: Accuracy versus inference budget

Show Control and B across budget configurations and both training seeds.

Include A and A′ when available.

### Figure 2: Accuracy–compute Pareto frontier

Plot verified repair accuracy against:

- Realized mean generated tokens.
- Realized mean episode time.

Show uncertainty and distinguish different budget policies.

### Figure 3: Anytime repair performance

Plot oracle first-hit success and actual current-state success against cumulative generated tokens.

Clearly label their different interpretations.

### Figure 4: Agent behavior and failure modes

Show:

- Reasoning expenditure.
- Interaction usage.
- Truncation categories.
- Time to first correct repair.
- Unnecessary post-repair computation.
- Over-editing and recovery behavior.

Use the metrics supported by available trajectories.

### Figure 5: Strength-matched gating ablation

Compare Control, A, A′, and B.

Include verified repair results and realized auxiliary-gradient strength.

### Figure 6: Training and inference efficiency

Compare quality versus cumulative training cost and quality versus inference cost.

Do not combine these into one efficiency claim.

### Figure 7: Proposer score versus realized utility

If the counterfactual experiment is completed, show the relationship between difficulty, C alignment, D alignment, and measured utility.

### Figure 8: Transfer across repair complexity

Compare relevant methods on primary single-bug, independent source-transfer, and independent two-bug tasks.

Avoid overcrowding figures with every possible metric. Put secondary diagnostics in the appendix.

---

# 14. Final report and scientific claims

Update the README and final report after the experiments have been reconciled.

Preserve historical Task 23 results. Do not replace them with selectively favorable Task 24 results.

Use a research narrative centered on:

1. Sparse versus dense learning signals in coding-agent self-play.
2. Effective distillation strength versus selective token-level gating.
3. Inference-time computation and learned reasoning efficiency.
4. Gradient availability versus actual task learning utility.

A possible title is:

**Beyond Sparse Rewards: Disentangling Learning Signals and Inference Efficiency in Coding-Agent Self-Play**

Do not commit to a title or conclusion that assumes the new experimental results are positive.

Distinguish the following levels of claims:

### Supported descriptive claims

- Gated OPSD changes the magnitude and direction of auxiliary learning signals.
- Including OPSD changes candidate-gradient availability.
- Measured method rankings depend on inference-budget configuration.

### Claims requiring the new experiments

- Gated OPSD improves the accuracy–compute frontier.
- The model reaches correct repairs with less computation.
- Selective gating helps beyond uniform attenuation.
- Hybrid proposer gradients better predict learning utility.

### Claims that remain unsupported unless additional evidence is obtained

- Gated OPSD universally improves coding capability.
- Gated OPSD increases the asymptotic capability ceiling.
- C or D is generally superior to other proposer objectives.
- Self-play is better than a fixed curriculum.
- The results generalize to repository-scale software engineering.
- The system demonstrates recursive self-improvement.

The final report should explain not only whether methods work but also why they may work, when they work, and where the evidence remains inconclusive.

Explicitly discuss:

- Limited training seeds.
- Short optimization horizons.
- Shared proposer/student parameters.
- Endogenous generated curricula.
- Approximate strength matching.
- Previously inspected evaluation sets.
- Structural versus semantic dataset overlap.
- Limited transfer cohorts.
- Dependence on inference constraints.
- Limitations of token counts as compute proxies.
- Conditional statistical uncertainty.

Negative findings must be retained.

---

# 15. Definition of successful completion

The core Task 24 project is complete when we have:

- Reproduced and extended the existing Task 23 inference-cost analysis.
- Estimated the paired method–budget interaction and its uncertainty.
- Evaluated the frozen Control and B checkpoints under a meaningfully more generous inference configuration across both existing training seeds.
- Investigated actual inference efficiency rather than only maximum-budget accuracy.
- Collected sufficient trajectory evidence to examine how agents allocate inference computation.
- Trained and evaluated the strength-matched ungated A′ method for both existing seeds, unless a genuine resource blocker prevents it.
- Produced reproducible aggregate statistics and publication-quality figures.
- Updated the scientific narrative and limitations in the final report.
- Reconciled actual compute consumption and experiment provenance.

The advertised-budget diagnostic, additional inference seeds, independent transfer confirmation, and proposer-utility experiment should be completed according to priority and available resources.

Do not let incomplete stretch goals prevent delivery of the core results.

At completion, provide a concise summary of:

1. Experiments completed.
2. Main empirical findings.
3. Statistical uncertainty.
4. Which hypotheses are supported, contradicted, or unresolved.
5. Actual additional GPU-hours consumed.
6. Remaining limitations.
7. Relevant code commits, W&B runs, figures, and report locations.
8. Any decisions or deviations from this specification and their justification.

Most importantly, the goal is not to prove that our proposed method wins. The goal is to understand the mechanisms behind its behavior and establish scientifically defensible conclusions.

Begin by inspecting the current repository and archived artifacts, reanalyzing the existing data, and then proceeding with the highest-priority experiments. Execute the work rather than stopping at another research plan.