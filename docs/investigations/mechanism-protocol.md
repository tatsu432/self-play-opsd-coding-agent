# Exploratory mechanism protocol · 17 December 2026

Can a token gate change useful credit assignment when the size of the
auxiliary gradient is held fixed? The four-seed study and the candidate
replays are development evidence. This protocol precedes any new model
interventions. A diagnostic result cannot establish a policy advantage.

## Related work and overlap

| Work | Signal or control already studied | What this experiment must distinguish |
|---|---|---|
| [Self-Distilled RLVR, Algorithm 1](https://arxiv.org/html/2604.03128v2) | Signed likelihood ratios reweight an existing advantage. Additive OPSD is a comparator. | Contrast zero centered advantage with additive signal at both saturation extremes. |
| [SDAR](https://arxiv.org/abs/2605.15155) | Detached sigmoid gating for multi-turn agent distillation | Treat gating as prior work. Match strength and randomize positions to test selectivity. |
| [OPSD](https://arxiv.org/abs/2601.18734) | Student rollouts with privileged self-teaching | Use the same behavior tokens and teacher gaps in every branch. |
| [Absolute Zero](https://arxiv.org/abs/2505.03335) | Executable self-play with difficulty feedback | Freeze proposals and their rewards to avoid changing the curriculum. |
| [CompassPlay](https://arxiv.org/abs/2609.32228) | Reward task proposals by gradient alignment | Compare raw cosine with actual joint AdamW displacement and probe utility. |
| [GradNorm](https://proceedings.mlr.press/v80/chen18a.html) | Dynamic loss balancing via gradient norms and training rates | Match two counterfactual norms in the same optimizer batch without tuning learning rates. |
| [LESS](https://arxiv.org/abs/2402.04333) | Optimizer-aware influence for selecting training examples | Measure a paired finite step after restoring moments, including shared clipping and proposer interference. |
| [Don't Waste Mistakes](https://openreview.net/pdf?id=RppsCECZvP) | Confidence reweighting for groups without positive rewards | Report all-failed and all-passed separately and keep invalid attempts. |
| [Unmasking On-Policy Distillation](https://arxiv.org/abs/2605.10889) | Conditions under which distillation helps or hurts | Measure functional effects beyond auxiliary gradient size. |

The proposed contribution is a controlled test in shared-adapter repair.
Claims of priority would require a further literature review.

### Related work update · 18 December 2026

| Work | Control or mechanism | Relationship to this study |
|---|---|---|
| [Coverage, Not Targeting](https://arxiv.org/abs/2609.02417) | Compares progress-turn targeting, matched-concentration shuffled credit and uniform credit with shared rollouts. | Establishes precedent for randomized credit-placement controls. The repair replay permutes token gates within turns, matches the resulting batch gradient norm and measures the marginal AdamW displacement. |
| [CORD](https://arxiv.org/abs/2610.29965) | Projects conflicting RL and distillation gradients before the optimizer transformation. | Establishes precedent for analyzing their directional interaction at optimizer-batch scale. The repair protocol measures what remains after clipping, AdamW moments and the shared proposer gradient. |
| [StepOPSD](https://arxiv.org/abs/2605.27140) | Shapes GRPO advantages from hindsight-conditioned token scores under a per-step credit budget. | Prior work on controlling the strength of token credit within interaction steps. The replay uses detached gates in an additive auxiliary gradient and matches its full-batch norm. |
| [ADRS](https://arxiv.org/abs/2608.03223) | Gates privileged teacher scores by their association with verifier returns before incorporating them into RL credit. | The return-conditioned teacher provides a related treatment of reward sparsity. The archived repair batches let us measure the additive gradient's contribution across reward-saturation strata. |

The contribution concerns the paired optimizer analysis and repair
evidence. Shuffled credit controls and analyses of gradient conflict
already appear in prior work.

## E and F

Start with B seeds 2026 and 2027 at 128 and 384 attempted episodes, one
archived successor per snapshot. Pair every branch on that snapshot.
Then use compatible retained 64/128/256/384 checkpoints of A, A′, B, C, D and
Control from completed runs. Skip absent teacher traces, stale digests,
missing moments or incomplete groups and report each reason. No seed 2030.
Use first accepted proposal order since JSON sorts repair keys. Deduplicate
tasks within the batch. Keep every proposal slot and its original reward.
Use the existing student and proposer reductions and actual behavior denominator.

Use coefficients 0.1717172194518303 (nominal), 0.04477905977177654
(fixed A′) and 0.30352814071666645 (proposer). Let U and G be the mean
unweighted auxiliary gradients. Gate the original gap by its sigmoid and
clip only the multiplicative gap to [−5,5]. Test UU, UG, GU and GG, where
the first letter specifies direction and the second specifies norm before
joint clipping. Also test fixed A′, five shuffles keyed by snapshot and
replicate 0–4 (permute only the gate within each turn, match G after
averaging), RL-only, explicit zero AdamW and RLSD. Preserve exact zero step
skips elsewhere. Repeat with fresh moments and with proposer removed.

For each optimizer state s use the same baseline b (RL plus optional scaled
proposer) and compute d(k) = U_s(b + auxiliary(k)) − U_s(b), where U_s
returns the parameter change after global clipping. Primary statistic is
cosine of d(GG) and d(UG) with restored moments and proposer. Also report
norms, relative distance with GG denominator, alignment with negative
reference gradient, cancellation and full update similarity. Separate raw,
weighted, combined, clipped and displacement vectors. Treat norms ≤1e−12
as near zero. Report undefined ratios as null, skip impossible matches and
retain tiny nonzero steps. Report per snapshot and seed, without pooling
tokens as replications.

Decompose G into 0.5 U and a nonlinear remainder, and separately project
onto U. Report residual energy as squared residual norm over squared G norm.
For utility y, direction = ((GU−UU)+(GG−UG))/2, magnitude =
((UG−UU)+(GG−GU))/2, interaction = GG−GU−UG+UU. Compare GG−UG to
GG−fixed. If attenuation suffices, there should be little matched benefit.
If positional information matters, GG should also beat the matched shuffles.

## G and H

RLSD replaces the centered scalar A in the clipped surrogate by
A × (1 + λ × (clip(exp(sign(A) × gap), 0.8, 1.2) − 1)). Detach the whole
weight. Use λ = 0.5 max(0, 1 − completed optimizer steps / 50). Keep the
historical fixed episode-token denominator and PPO clip. Do not compress
the schedule to the shorter historical horizon. No additive OPSD in RLSD.
Recount Task 23 by proposal group and unique candidate, then separate
0, 1, 2, 3 and 4 successes in later batches. Distinguish observed norm
flags from zeros implied by reward centering. Report invalid and truncated
attempts in place. Attribute utility to a stratum only via a paired
intervention removing that stratum's gradient at the original denominator.

Freeze Task 28 probe identities, native masks and paired decode seeds before
the first change. Reject any family or parent overlap. Primary utility is
decrease in equal-task mean verified-edit CE. Report reference CE, policy
divergence, tool validity, locality, leakage, termination, tokens and
public-plus-hidden success separately. Use three identical restores to
estimate numerical range before interpreting differences. Check original
optimizer displacement against archived metrics and isolate runtime drift.
Only follow up with 4/16 fixed batches when lineage is intact, reporting
off-policy ratios and support loss. Short on-policy continuations need new
identities, matched budgets and separate compute approval.

A version-pinned S3 audit verified 88 archived iteration, batch and
checkpoint metadata records by SHA-256. The two B runs each have 64- and
128-episode checkpoints at iterations 3 and 6. The 64-episode checkpoints
have 17 and 18 archived successor batches in seeds 2026 and 2027. The
128-episode checkpoints have 14 and 15. Both anchors therefore support a
four-batch window. The 64-episode pair supports a sixteen-batch window.
The audit matched each iteration's batch checksum and exposure count,
and each anchor's policy snapshot to its first successor. Support and
optimizer behavior on counterfactual trajectories still require measurement.

The replay controller accepts `--fixed-plan` with `--fixed-plan-sha256`.
A private plan pins the anchor manifest, one branch (`baseline`, `GG` or
`UG`), and the checksums of four or sixteen ordered iteration and batch
records. It retains each archived behavior denominator and teacher trace.
The continuation reports the active student ratio count, clipping, zero
ratios and joint optimizer steps, with matched probes at the anchor and
the four- and sixteen-batch boundaries when available.

Use `--stop-after-batches` to bound a segment. At each four-batch boundary,
the controller records the adapter, optimizer, cursor and random number
state. A later allocation can use `--resume-fixed` and
`--resume-fixed-sha256` after verifying the checkpoint's `complete.json`.
Use the same frozen plan and runtime for each segment and verify the saved
checkpoint in durable storage before retiring the allocation. A CPU test
reproduced an uninterrupted continuation after checkpoint restore. The
model runs finished at 16 batches after restoring their exact
four-batch S3 checkpoints. Use
`scripts/summarize_fixed_replay.py --gated RESULT_DIR PLAN --ungated RESULT_DIR PLAN`
to compare the paired arms. It checks that both used the same archive
sequence and runtime, and reports edit likelihood, KL, and policy-ratio
coverage at the measured boundaries.

`scripts/archive_replay_checkpoint.sh` verifies the segment checkpoint
marker and payloads before a conditional S3 upload. The run role needs
object write and version read permissions for its single checkpoint key.
The receipt pins the version, size, checksum and original checkpoint
marker. For an on-policy checkpoint, pass the committed trajectory file
as the final argument. Its name and SHA-256 must match the checkpoint
metadata. When restoring, keep the three checkpoint files together and
place the trajectory in the restored study's `batches/` directory. A live test with a synthetic checkpoint verified an exact-version
restore and rejected a modified local payload. It also reconciled a
second conditional upload against the already verified object.
[S3 conditional writes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html)

## Matched online study

The [frozen control](../../configs/portable-online-matched-v1.json) pairs
gated B and dynamically norm-matched UG for seeds 2026–2029. Both arms
resume the same verified seed-specific 64-episode B checkpoint with its
AdamW state, proposal cursor and random state. The primary endpoint is
512 total attempted episodes. The 448 newly generated attempts per arm
test continuation from a common early gated policy. Report the
initialization explicitly when interpreting the comparison.

Use the frozen 200-task panel with the Original inference budget and
paired inference seed 36001. The primary outcome is full public and
hidden verifier success. Completed invalid, failed or truncated attempts
remain in the denominator. Reconcile infrastructure interruptions
under the same slice identity before analyzing outcomes. Analyze paired
seed differences with a 95% t interval. Conditional family bootstrap
intervals and crossed seed-family sensitivity accompany the seed
interval. A five-percentage-point difference is the prespecified
practical threshold. Report the observed interval and both signs of the
threshold. The 64/24 panels remain development evidence.

The first seed-2026 allocation per arm completed one optimizer batch of
24 attempts, taking both arms from 64 to 88 episodes. The gated update
took 6,411 seconds and peaked at 32.8 GB of allocated GPU memory. The
matched ungated update took 7,416 seconds and peaked at 34.0 GB.
Use these timings for segment bounds. Resume from the checksummed
checkpoints and keep the $5,000 authorized cap.
RLSD and shuffled online comparisons depend on the results and cost of
this primary comparison.

`scripts/run_portable_online.py` publishes the last committed batch
after each optimizer update. Its AWS wrapper preserves the latest
committed checkpoint and rollout in versioned S3, including after a
workload timeout if a prior batch completed. Instance shutdown follows
artifact upload. The independent EC2 cutoff remains active if the
upload or host fails. Both temporary disks delete on termination.
These controls do not depend on the local Mac staying awake.

`scripts/qualify_portable_training.py` prepares the training-resume gate
for L40S. It restores a verified early B checkpoint, collects a new
four-attempt on-policy group, and commits its optimizer state and batch.
It compares the next joint update with a second execution restored from
that checkpoint. The receipt matches the sampled batch and behavior
probabilities, adapter fingerprint and optimizer metrics. The first L40S
run reproduced a four-attempt group and the ensuing adapter and optimizer
metrics exactly after reloading the preceding checkpoint. Its archive
command failed before a durable receipt was created. A regression test
reproduced the relative path failure in tar and passes with an absolute
staging path. The bounded retry again matched batch semantics, adapter
fingerprint and joint optimizer metrics. It archived the checkpoint
and its committed batch in an encrypted, versioned S3 object and
verified the exact version and checksum. A streaming restore from that
version also reproduced every member checksum without storing the
archive on the Mac. Its first update took 1,077
seconds for four new attempts. The next update took 723 seconds
uninterrupted and 722 seconds after restore. These are single-group
qualification timings.
The optional `--objective UG` uses both auxiliary gradients on the
same newly sampled optimizer batch. It scales the ungated gradient to
the gated norm before adding the shared RL and proposer gradients and
clipping. The controller records both raw norms and the applied
coefficient. When matching is undefined, it records the condition and
the step uses the RL and proposer gradients. A CPU test verified the
match across two groups with different auxiliary directions.

## Execution boundary

The controller is `scripts/replay_batch.py`. Use --root for restored files,
--manifest for the frozen snapshot, --data for the matching PDB store,
--references for the Task 22 references, --cohort and --cohort-sha256 for
the Task 26 audited panel, and --output for a new directory. The Task 27
manifest's control path is relative to the restore root. Restore the
matching configuration there from the course tag. Use --verifier only
within an approved evaluation budget. The worker preflight and canary must
pass. The historical runtime check includes the actual CUDA device model.
A different device needs a separately identified compatibility study.

The implementation covers one-step batch replay, paired CE, forward KL
at the verified edit positions and optional paired verifier rollouts.
For a bounded behavioral comparison, pass `--verifier --verifier-variants
baseline GG UG` to evaluate the three restored-optimizer branches with
the proposer. The 12-task frozen panel gives 36 paired attempts across
these branches. Other branches retain their fixed-edit loss and KL
measurements. The run receipt records the selection and paired seeds.
The selected-branch controller writes an atomic progress receipt after
each completed attempt. A time-bounded
wrapper can publish it with the terminal status. Pass the version-verified
receipt with `--resume-verifier` and `--resume-verifier-sha256` when
continuing the same frozen run. Resume checks input identity, task family,
sampling seed and each reconstructed branch's adapter before reusing
completed attempts.
The training reference is separate from the held-out probe. The measured
KL is conditional on the frozen action contexts. The portable optimizer
replays measured that conditional KL. The paired verifier replay is
separate. For endpoint evaluation, the [independent panel](independent-panel-sources.md)
contains 200 family-disjoint tasks that passed the portable checker.
Policy evaluation on that panel remains pending.

### Portable exploratory replay

The historical replay still defaults to the recorded H200 runtime. A
portable replay can use an explicit `--device-evidence` directory and a
trusted `--device-evidence-sha256` for its `diagnostic.json`. The diagnostic
must include a verified reload, three matching adapter digests across its
own repeats, and the archived clipping decision and support exit count.
The new replay records the device, evidence hash and measured displacement
difference from the historical diagnostic. Interpret its counterfactuals
as paired observations on that platform.

Start with `--core-only` on the B seed-2026 snapshot at 128 episodes.
This estimates the full and marginal update comparison, the direction by
magnitude factorial and paired action likelihood. It omits the shuffled,
RLSD and reward-stratum variants. Enabling `--verifier` adds the frozen
behavioral panel and its inference cost. The core run leaves that unset.

### Bounded AWS follow-up

The full replay adds five norm-matched gate shuffles, RLSD and the
reward-stratum contrasts to the same pinned probe comparison. The
[completed controls](aws-portable-replay.md#extended-controls-at-384-episodes)
cover three B snapshots, with the verifier rollout option disabled.
Run the paired verifier probes under a separate workload deadline that
allows time to publish completed attempts.

Future GPU runs start from EC2 user data with independent deadlines for
staging and computation. Use `scripts/aws_run_and_terminate.sh`, set
the EC2 instance-initiated shutdown behavior to terminate, and set the
temporary root disk to delete on termination. Use a run-scoped instance
profile for conditional writes to the exact results prefix. The worker
must remain isolated from instance metadata and the network. Prepare and
checksum inputs before provisioning a GPU. Charge the staging time and
any partial or failed attempts to the same run record.

The supervisor publishes the result and terminal status to S3 and requests
shutdown on success, failure or interruption. For both first online
allocations, the EC2 API reported the instance was already terminated
when EventBridge invoked the backup cutoff. The newer supervisor also
calls EC2 termination directly after writing the terminal receipt, so
CloudTrail can record the request. The run role permits this call only
on its own instance. A CPU canary verified the S3 receipt and recorded
the resulting EC2 termination request five seconds after the receipt's
timestamp, before the backup deadline.
A host deadline is armed
before installing GPU dependencies. A one-time EventBridge schedule
independently targets the exact EC2 instance, with its own verified
termination deadline. The scheduler role can terminate only that
instance. Tighten the schedule after the host reports its workload
deadline. The running instance can save evidence and terminate while the
Mac sleeps or the AWS CLI session expires. The local queue waits for
valid credentials before making further allocations. Use the job's S3
receipt, instance state and disk inventory when reconciling after a
disconnect.
[AWS instance lifecycle](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-lifecycle.html) ·
[EventBridge schedules](https://docs.aws.amazon.com/scheduler/latest/UserGuide/managing-schedule.html)
 The shutdown paths passed local tests with mocked
system and S3 commands. A live CPU test in us-east-1 on December 18
verified all three versioned S3 objects against their SHA-256 checksums,
observed automatic EC2 termination, and confirmed that the root volume
was deleted. The temporary instance profile and security group were
removed after verification.

Stage archived inputs on an encrypted EBS data volume using a small CPU
instance. Verify the input checksums and the pinned source commit before
starting the GPU. The online queue has two lanes. Its allocation counts,
per-instance deadlines and $3/hour Spot price ceiling bound queued GPU
compute to approximately $3,078 before credits. CPU staging, storage and
past allocations are accounted for separately. Attach the staged volume in the same availability zone
and verify that both volumes are set to delete on GPU termination. Use
the job's S3 status receipt and the EC2 state to verify the terminal
outcome independently.

### Authentication

Reuse the `selfplay-research` AWS CLI profile for interactive work. The
CLI refreshes temporary credentials during the active login session.
For unattended launches, a repository-scoped GitHub Actions OIDC role
can obtain temporary credentials at job start. A running EC2 instance
uses its own role to publish results. [AWS CLI login](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sign-in.html) ·
[AWS trust for GitHub Actions](https://docs.aws.amazon.com/IAM/latest/UserGuide/id_roles_create_for-idp_oidc.html#idp_oidc_Create_GitHub)

For Yale preservation and recovery, the existing HPC controller reuses
the SSH connection for two idle hours. Renew it with Duo if the session
expires or the network path drops. [YCRC multi-factor authentication](https://docs.ycrc.yale.edu/clusters-at-yale/access/mfa/)
