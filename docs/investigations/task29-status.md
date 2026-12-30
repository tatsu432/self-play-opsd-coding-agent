# Task 29 execution record

## Four-seed study reconciled on December 30, 2026 UTC

The final seed-2028 UG slice completed offsets 176–199. All eight frozen
arms reconciled exactly 200 offsets; all eight training endpoints reached
512 attempts. The panel ledger contains 71 settled evaluation allocations
and 1,600 verified attempts. B and UG passed 65/65, 63/70, 65/69 and
76/81 repairs out of 200 per arm, ordered by seed 2026–2029. The mean
B−UG effect is −2.00 percentage points, with 95% intervals of −4.34 to
+0.34 across training seeds and −6.50 to +2.50 under crossed seed–family
resampling. The prespecified practical range was ±5 points. See the
[workshop report](../report/task29-workshop.md).

The final three Virginia slots reused verified input snapshots from the
same frozen reservations. They ran on single-L40S hosts in the zones
released by verified prior workers. Ohio replacements preserved the
original offsets after zero-allocation refusals. Each paid worker had an
independent exact-instance cutoff. The last allocation exited and its
versioned artifacts, shutdown and temporary staging cleanup passed
verification. Independent queries returned zero active project instances
in both regions. The global AWS pause remains active.

The private directory `t29/workshop-four-seed-analysis/` retains
`independent-panel.json`, `learning-curves.json` and
`verified-resource-reconciliation.json`. Verified launch-to-receipt
windows total 137.34 evaluation and 313.27 training GPU-hours. The
combined GPU-window estimate is $950.74 before ancillary charges,
credits and final billing. Zero-GPU rejected placements remain in
the operational record. The final local regression run passed 620 tests
with 19 skipped and five deselected. Ruff lint, Ruff formatting and
mypy for 77 source files passed.

## All training endpoints verified on December 30, 2026 UTC

Restored AWS access and reconciled the three elapsed GPU allocations.
UG/2028 committed 24, 28 and 12 attempts at iterations 19–21, reached
512 episodes, and exited 0. All three versioned checkpoint and trace
commits, the terminal archive, and the endpoint passed verification.
The final training reconciliation covers 66 AWS allocations with zero
unsettled, 313.27 GPU-window hours and an estimated $633.63 for GPU time.
The 48 new continuation windows committed 2,656 attempts in 226.52 summed
GPU-window hours over 65.06 elapsed hours. The full training receipt is
`t29/workshop-training-cost-final-20261230.json`.

Both seed-2027 initial workers completed offsets 0–19 and exited 0.
Their checksum-verified results brought the frozen ledger to 840
confirmed attempts. Reused tickets 041–044 each staged once. Their four
Spot placements were rejected before allocation. The original scopes
are retained while the verified staging disks are copied for on-demand
placement. The two seed-2028 initial slices use the bookable smaller
L40S price of $2.24208/hour under the existing per-allocation ceiling.
Both market paths use the same evaluator, checkpoints and isolated worker.

After repeated Virginia capacity refusals, we verified that each affected
request created zero GPU instances and preserved its exact reservation.
Two seed-2027 slices launched on on-demand L40S instances in Virginia.
The other two seed-2027 slices and both seed-2028 initial slices reused
their staged disk snapshots on on-demand L40S instances in Ohio. The
regions expose the same December 15 Deep Learning Base GPU AMI name,
owner, architecture and root device. Four additional slices staged
directly for Ohio. By 01:12 UTC, all ten workers had independently verified
cutoffs. No evaluator identity or disjoint task range changed.

Two of the four new Ohio workers requested 300 MiB/s initialization on
their 35 GiB input volumes. The other two use normal snapshot restore.
The catalog rate is $0.0036 per GB of snapshot data in Ohio, within the
existing ancillary reservation. The median estimated startup was
729.49 seconds under normal restore and 307.44 seconds with provisioned
initialization. Each setting contributed one B and one UG worker. Later
Ohio slices reuse the provisioned setting. The private acceptance receipt
is `t29/panel-ohio-provisioned-initialization-release.json`. [AWS EBS initialization](https://docs.aws.amazon.com/ebs/latest/userguide/initalize-volume.html)

After the first Ohio wave settled, the checksum-verified ledger held
1,077 frozen attempts. Tickets 051–058 continued eight disjoint slices
on six Ohio and two Virginia on-demand L40S workers. The larger Virginia
host exposed the same single L40S and used the same frozen inputs. The
next seven slices staged before their launch slots opened. A capped
wider Spot request in each region returned zero allocated GPUs. Those
exact reservations kept their offsets and their verified inputs for Ohio
on-demand placement. Ohio's 64-vCPU on-demand quota was full. A request
to match Virginia's 96-vCPU quota was opened without changing the
experiment's allocation cap or pre-credit spending ceiling.

The separate disk-backed vLLM retry received a Virginia on-demand
capacity refusal. Its exact EC2 request and versioned object prefix
showed zero GPU allocations and zero results. Its temporary access
resources were removed. We verified its retained encrypted snapshot
and removed its redundant detached 80 GiB staging disk. No vLLM speed
comparison is available.

## Seven verified endpoints on December 29, 2026 UTC

The training summaries reconstructed the complete curves at 512 attempts
for both 2027 arms. UG/2028 reached 448 attempts at iteration 18. The two
latest settled continuations raised the new training total to 2,592 of
2,656 planned attempts. Their exact checkpoints, trace archives and
terminal receipts passed verification before the next dispatch.

The 47 settled workshop continuations used 221.24 summed GPU-window
hours over 56.48 elapsed hours, a 3.92× scheduling gain. Across all 65
settled training allocations, including the pre-study recovery work,
307.99 GPU-window hours cost an estimated $621.81 at the observed
Spot rates and AWS's published rate for the launched on-demand host.
That includes $17.76 for one on-demand continuation. The original
reservation quoted a smaller host. These estimates cover launch through the
verified workload receipt. CPU staging, storage and final billing are
separate. The private accounting receipt is
`t29/workshop-training-cost-20261229T0500Z.json`.

Seed 2027 entered frozen evaluation after verifying both endpoints.
After a network interruption during CPU staging, the first gated slice
reused its verified staging disk and launched. The first ungated slice
restaged the same reserved offsets from its verified endpoint. Neither
CPU-only interruption created a GPU allocation or result object.
Both replacement workers began writing incremental evaluation receipts.
The final UG/2028 continuation restored its verified staging snapshot and
launched once at 04:50 UTC on an on-demand L40S with an independent cutoff.
It resumes from 448 attempts under the original trainer. The two incomplete
CPU staging volumes were deleted after their replacements passed verification.
Local CPU checks passed 615 tests, with 19 skipped and 5 deselected.
Ruff lint and format checks and mypy also passed.

The pooled dispatcher can start disjoint follow-up slices before the new
seed's first slices settle, after verifying the live cutoffs and finding
matching timing evidence from both completed panels. On the same smaller
L40S host and evaluator, the slower of the two seed-specific p95 task
latencies was 594.20 seconds for B and 572.49 seconds for UG. The existing
wall-time margin yields 23 and 24 tasks per slice. Seed-2027 tickets
041–044 already reserve those four disjoint slices. The AWS CLI session
expired during preflight. The four tickets have no local CPU or GPU
launch receipts and must be resumed in place. An authentication watcher
verifies the account, spend headroom and free regional vCPUs before
restarting the four reservations. The three already running GPU jobs
retain independent cutoffs.

## Seed-2026 panel complete on December 26, 2026

All 400 offsets reconciled across 19 AWS GPU allocations. Both arms verified
65/200 repairs. The paired difference was 0.0 percentage points with a
conditional 95% family interval of −6.0 to +6.0 points. There were 19
discordant families in each direction. The full evaluation took 52,089
elapsed seconds and 138,734 summed GPU-window seconds (2.66×). The observed
Spot rates imply $74.98 of GPU charges over those windows. CPU staging and
storage are separate. See the [workshop report](../report/task29-workshop.md)
for source breakdowns, failure modes and inference measurements.

The historical runtime release verified all 25 benchmark receipts and
the complete paired panel. The private release is `t29/training-release.json`.
The remaining seed lanes are released to run through their seed-specific
512-attempt endpoints. The scope keeps the global AWS pause and exact
reservations, including the 64-allocation overall and 32-allocation per-arm
limits. The controller verifies endpoint pairs before their frozen panels.

## Workshop training startup on December 26, 2026

Six scoped reservations use the qualified 8-vCPU L40S host. B/2027
resumes the verified 96-episode checkpoint. The other five arms start
from their seed-specific 64-episode anchors. The first anchor segments
are bounded to one update. Later segments retain the original trainer
and back up committed checkpoints and traces through versioned encrypted
archive objects while training continues.

AWS login expired during the first CPU staging wave. The two seed-2027
staging receipts had reached the controller. The two seed-2029 transfers
resumed on their original CPU instances. The two seed-2028 CPU instances
had terminated without verified receipts, so their inputs were restaged
under the existing reservations. No training GPU had launched at that
point. Before each launch the controller verified the stage and the
original reservation. Subsequent continuations wait for terminal GPU,
volume, cutoff and checkpoint reconciliation. All six instances launched
with independently verified termination schedules by 17:10 UTC. The wave
uses 48 regional Spot vCPUs. A shared evaluation controller can use up
to six qualified smaller L40S slots across ready seed pairs. It can start
the timing slices for a newly verified pair while an earlier panel is
still running. Each pair retains its own verified offsets and summary.
Dispatch checks live spare vCPUs, verified cutoffs, disjoint offsets and
the existing budget and allocation limits. It also accounts for the Spot
vCPUs already reserved for training in CPU staging or cutoff verification.

The continuation renderer accepts the timing and archival wrappers used in
the first segment. It restores the exact checkpoint marker and applies
the bounded continuation settings. All six next-segment commands passed
local offline rendering and shell validation. A read-only recovery check
verified the historical interrupted UG/2026 segment at 256 episodes by
checking the terminal result and both exact archive versions.

Before this wave, the 18 settled AWS training launches accounted for
86.75 GPU launch-to-receipt hours, including interrupted segments.
Observed Spot prices imply $185.68 over those windows. The tracked
record excludes CPU staging, storage and final billing. The cost snapshot
is private at `t29/workshop-training-spot-estimate-initial.json`.

## First verified continuations on December 26, 2026

Both seed-2029 arms completed their first bounded update, advancing from
64 to 76 attempted episodes. Each exited 0. The first B and UG updates took
4,630.49 and 5,209.13 seconds. Their GPU launch-to-receipt windows were
4,945 and 5,527 seconds. Both allocations and cutoff resources were
reconciled, and the controller verified the exact encrypted checkpoint
and trace archive versions. B resumed from episode 76 at 18:39:30 UTC
through its existing controller. UG's continuation staged the same
episode count from its own checkpoint. The paired panel starts after both
arms reach 512.

The local recovery observer tracks the existing training controllers and
settlement receipts. It can reattach to an abandoned settlement, verify a
checkpoint with a terminal workload receipt, or restart a controller once
its previous allocation has been reconciled. Live controllers retain
ownership of their allocations.

## Measured anchor-start training wave

All five anchor-start allocations exited 0 and passed checkpoint,
trace archive and cutoff reconciliation. B/2027 continues separately
from its previously verified 96-episode checkpoint.

| Seed | Arm | Committed attempts | Verified checkpoint | Update seconds | GPU-window seconds |
|---|---|---:|---:|---:|---:|
| 2027 | UG | 32 | 96 | 8,674.33 | 9,031 |
| 2028 | B | 32 | 96 | 8,663.83 | 8,975 |
| 2028 | UG | 32 | 96 | 9,890.70 | 10,197 |
| 2029 | B | 12 | 76 | 4,630.49 | 4,945 |
| 2029 | UG | 12 | 76 | 5,209.13 | 5,527 |

The five windows total 38,675 GPU-seconds over 10,435 elapsed seconds
from first launch through last terminal receipt. Running these same
windows concurrently gave **3.71×** elapsed throughput for 120 new
training attempts. They cost an estimated **$21.33** in GPU Spot charges
over those windows. The cumulative 23 reconciled AWS training launches
account for 97.49 GPU-window hours and an estimated $207.01 before CPU
staging, storage and final billing. Private receipts are
`t29/workshop-anchor-wave-summary.json` and
`t29/workshop-training-spot-estimate-anchor-wave.json`.

B/2027 completed three updates with 52 new attempts and advanced from
96 to 148 episodes. It exited 0 with a verified checkpoint at episode 148 and a retained archive covering all three updates. Its
launch-to-receipt window was 17,417 seconds. The full first wave therefore
committed **172 attempts** in 17,417 elapsed seconds and 56,092 summed
GPU-window seconds, a **3.22×** scheduling gain. The full wave's GPU
Spot estimate is $30.32. Across the 24 reconciled AWS training launches
the estimate is $216.00 over 102.33 GPU-window hours. The updated private
records are `t29/workshop-first-wave-summary.json` and
`t29/workshop-training-spot-estimate.json`.

An offline replay tested whether allowing later updates to start would
reduce AWS allocations. It replayed every cyclic rotation of each seed-2026
arm's measured update times, allowing up to three commits per allocation
within the 495-minute planning window. An interrupted update consumed the
remaining allocation time and was retried. Moving the B soft cutoff 30
minutes later reduced the simulated mean from 7.00 to 6.12 allocations
with zero interruptions. Moving it 45 minutes later reduced the mean to
6.00 but introduced interrupted updates. For UG, increments of 10 through
60 minutes left the mean at 7.17 allocations. The scenario uses one seed
and its rotations are dependent. Live windows retain the measured p90
policy while durations from the later seeds accumulate. The private replay
and output are `t29/replay-workshop-cutoffs.py` and
`t29/workshop-segment-cutoff-sensitivity.json`.

Keeping the same soft cutoffs and varying only the number of updates per
segment reduced the seed-2026 B replay from 7.00 to 6.12 mean allocations
at a limit of four updates, with no interruptions. A fifth update offered
no further reduction. The partial B/2027 timings showed a smaller gain.
The available UG timings showed no change. New ordinary B segments allow
four updates and UG segments allow three. First segments, one-update
recovery and the independent deadlines keep their existing limits. The
offline receipts are `t29/replay-workshop-update-limits.py` and
`t29/workshop-update-cap-sensitivity.json`.

UG/2029 reached episode 256 in three committed updates. Relative to the
estimated first update start, even its verified terminal receipt fell
133 seconds inside the existing soft cutoff. Replaying nine verified
UG/2029 updates reduced mean allocations from 3.33 to 3.00 at a limit of
four, with zero modeled interruptions. Regular UG/2029 continuations now
allow a fourth update under the same deadlines. The other UG lanes keep
three. The private timing receipt is `t29/2029-UG-update-cap-change.json`.

B/2029 subsequently exited successfully from the first live four-update
segment and verified its checkpoint and archives at episode 444. The
segment started at 356. Its first three updates advanced to 416 in
10,049.18 committed seconds, inside the 17,446-second admission cutoff.
The fourth took 8,595.36 seconds and committed 28 attempts that would
have needed a fresh allocation under the three-update rule. A replay of
all 17 measured B/2029 updates gave 6.00, 5.00 and 5.00 mean allocations
under caps of three, four and five, with zero simulated interruptions.
Keep the four-update cap and the original deadlines.

## Seed-2027 B memory recovery on December 27, 2026 UTC

B/2027 continuation s003 exited 1 in student auxiliary backpropagation.
The L40S reported 39.09 GiB in active PyTorch allocations, 2.68 GiB reserved
and unallocated, and 2.16 GiB free when the operation requested 5.37 GiB.
The allocation and cutoff were reconciled. It consumed 11,709 GPU-window
seconds and wrote a verified terminal status with zero committed updates.
Both the prior episode-148 checkpoint and the failure evidence remain
preserved.

The scoped s004 retry uses that exact checkpoint and keeps the pinned FP32
trainer. It moves selected contiguous saved activations to CPU between
forward and backward and uses the expandable allocator already used on the
UG recovery path. A separate CUDA witness on the restored model must
reproduce the RL and auxiliary gradients exactly and reduce allocated
memory before the trainer can start. The retry is bounded to one optimizer
update. This configuration is specific to B/2027 recovery.
The first retry render failed locally. The repaired render reused the
same reservation for its first CPU stage and GPU allocation. The CUDA
witness then passed the exact student-gradient check on a 2,093-token
archived turn with lower peak allocated memory. The retry proceeded to
the live update from episode 148. It exited 0 after 28 new episodes and
published a checksum-verified episode-176 checkpoint. The update took
12,300.45 seconds. On the separate gradient witness, peak allocated
memory fell from 20.65 to 20.03 GiB.
[PyTorch saved-tensor hooks](https://docs.pytorch.org/docs/stable/autograd.html#torch.autograd.graph.saved_tensors_hooks) ·
[PyTorch CUDA allocator options](https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-alloc-conf)

UG/2027 continuation s003 also exited 1 in the gated auxiliary backward
pass used for norm matching. It requested 5.09 GiB with 3.81 GiB free and
181.98 MiB reserved but unallocated. The failed launch consumed 11,471
GPU-window seconds. The terminal status was the only object version and
there were zero background checkpoint objects. The instance, cutoff and
volumes were reconciled. Both versioned archives from episode 148 passed
checksum readback. The failed allocation's resume receipt matched the
episode-148 checkpoint archive.

The one-update UG retry is scoped to that predecessor. Its CUDA witness
requires the original and offloaded paths to return identical RL and
auxiliary gradients with lower peak allocation for each of the gated and
ungated passes, before starting the historical update. The B retry keeps
its previously frozen wrapper hash. No objective, coefficient rule or
episode endpoint changes. The local renders passed for both objectives.
Spot capacity requests in the first zone created zero GPU allocations.
The existing reservation was staged in a second zone, the previous
temporary volume was deleted after verifying its replacement, and one
L40S launched with its independent cutoff. On that GPU both witness
passes reproduced exact gradients on the same 2,053-token archived turn
with lower peak allocation. The historical update then started from
episode 148 and exited 0 with a verified episode-176 checkpoint. It
committed 28 episodes in 13,403.81 seconds. On both separate gradient
checks, peak allocated memory fell from 20.62 to 20.01 GiB.

## December 27 continuation capacity

B/2029 and UG/2029 reached 220 and 192 episodes, respectively. A local
AWS session expiration interrupted the first CPU-only stage for UG/2029's
next segment. After reauthentication, the terminated stage, its detached
volume and access resources were reconciled, and the reservation was
staged again from the same checkpoint. Multiple Spot capacity refusals
for the two 2029 continuations and the next B/2027 continuation created
zero GPU allocations. Each successful relocation reused the original
reservation. The superseded staging volumes were deleted after their
replacements were verified.

Subsequent smaller-host segments prefer the preceding verified segment's
eligible zone. For a confirmed zero-allocation Spot refusal, the launcher
can restage the same reservation once per remaining eligible zone. It
checks the absence of a GPU and result objects, funding, vCPU capacity
and the detached staging disk before changing placement. All six local
continuation recipes and the zone preference were checked offline.

The next B/2028 and B/2029 reservations exercised automatic relocation.
All four smaller-host zones refused each reservation, and each refusal
was verified to have created zero GPU allocations. The existing B/2028
staging disk was reused on the previously qualified `g6e.4xlarge` L40S
host. Its reservation used 16 vCPUs under the same Spot-price and
shutdown ceilings. B/2029's reservation and verified staging disk were
parked pending regional capacity. Relocation logs, failed launch receipts
and the exact larger-host adjustment remain in the private ledger.

B/2027 resumed from 320 when another smaller-host placement became
available. B/2029 reused its verified staging disk once UG/2028 released
its allocation at episode 308. AWS's first request after release reported
its regional Spot quota still full and created zero GPUs. After confirming
the earlier cutoff cleanup and the released vCPUs, one retry launched the
exact B/2029 continuation at episode 356 with its own verified cutoff.

The current-lane timing replay projects about nine further UG windows
after the two active windows, against five remaining AWS allocations for
UG. This is a sensitivity estimate based on committed update durations.
The Yale fallback can use the existing UG/2029 stage or prepare a separate
UG/2028 stage. The transfer signer verified both archived checkpoints
against their exact S3 versions. An offline restore fixture checked both
seeds and rejected a wrong-seed transfer. The second stage requires Yale
authentication and a verified CPU-only setup job. AWS remains active
under the existing limits while Yale availability is unresolved.
Both AWS dispatchers verify the platform of continuation receipts when
checking the Spot allocation ceiling. A regression test covers a Yale
receipt alongside a fully reserved AWS allowance and rejects conflicting
AWS and Yale launch records.

At the 20:52 UTC accounting snapshot, the 30 settled Phase III AWS
allocations covered **1,504 committed attempts** and **139.21 summed
GPU-window hours** over **27.46 elapsed hours**, a **5.07×** scheduling
gain against the same settled windows in sequence. The elapsed span starts
at the first GPU launch and ends at the last verified terminal receipt.
It includes scheduling gaps. Four launched windows were still open and
are outside both timing totals. The private snapshot
`t29/workshop-training-spot-estimate-20261227T2052Z.json` records the cohort
under `phase_three_aws`.

At the 23:05 UTC snapshot, 33 settled Phase III AWS allocations covered
**1,720 committed attempts** in **29.29 elapsed hours** over **156.49
summed GPU-window hours**, or **5.34×** the elapsed throughput of the
same windows in sequence. The private snapshot is
`t29/workshop-training-spot-estimate-20261227T2305Z.json`. The six open
allocations were on eight-vCPU L40S hosts with individually verified
shutdown cutoffs. They occupied the full 48-vCPU regional Spot quota.

Including independently verified commits in those open windows, the
six Phase III continuations had advanced through 1,640 of their 2,656
remaining attempts. Both seed-2029 arms reached episode 384. The UG arm
exited and reconciled at that checkpoint. Its next continuation waits
for capacity while UG/2028 recovers a Spot placement from episode 308.

UG/2028 exhausted four smaller-host placements without allocating a GPU.
Its unused slot went to UG/2029, which resumed from 384 with a verified
independent cutoff. The UG/2028 stage stayed parked until UG/2027 exited
at 320. A retry in the parked stage's zone was refused without allocating
a GPU. Restaging the same checkpoint in UG/2029's recently successful
zone let UG/2028 resume from 308. Its cutoff passed verification and the
superseded detached disk was removed after the replacement stage passed.
B/2027 and B/2028 both exited successfully with verified 384 checkpoints.
The latter released its temporary 16-vCPU L40S reservation. Subsequent
continuations prefer the qualified eight-vCPU host so six GPU jobs can
fit under the regional quota when placements are available.

The next B/2029 segment resumed from 444 on the qualified larger L40S
once UG/2029's previous allocation ended at 464. The four smaller-host
requests and an initial larger-host quota refusal each created zero GPU
allocations. The successful retry reused the same verified stage and
passed the independent shutdown check. UG/2029 subsequently resumed from
464 on the final AWS ungated reservation, with its independent cutoff
verified. UG/2028 has a reconciled checkpoint at 368. Its next reservation
waits for additional authorized capacity. The AWS 32-allocation ungated
limit is fully used. The selected Yale route still requires login and
scheduler confirmation. Other authorized continuations are active.

At 03:45 UTC on December 28, 38 settled Phase III AWS allocations had
committed 2,076 attempts. Their GPU windows total **182.24 hours** over
**34.51 elapsed hours**, a **5.28×** scheduling gain for that settled
cohort against the same allocations in sequence. Four GPU allocations
were open. The private snapshot is
`t29/workshop-training-spot-estimate-20261228T0345Z.json`.

Both seed-2029 training runs exited successfully at episode 512 and
iteration 23. Their terminal receipts, checkpoint archives and frozen
evaluator identities passed verification. The private learning curves
are in `t29/learning-curves-2029.json`. The paired evaluator launched
the first 20 attempts per arm at 07:18 UTC on December 28. The two smaller
L40S workers have disjoint arm-specific scopes and verified independent
cutoffs. Follow-up slices use the observed timing and the same frozen
evaluator, Original inference budget and master seed.

The first gated slice exited during bootstrap because Ubuntu's unattended
package updater held the installer lock beyond the 90-second wait.
It produced zero evaluation attempts and consumed 146 GPU-window seconds.
The terminated allocation, verified status object and disk cleanup remain
in the panel ledger and count toward the 80-allocation ceiling. The same
gated offsets were retried once after the bootstrap check verified that
the failed worker published only its status. The retry uses a 300-second
package lock wait and passed cutoff and incremental attempt verification.
The ungated slice continued through the recovery. The pooled controller
is queued to restart from the reconciled ledger after its original
ungated worker returns. Local regression validation passed 613 tests,
with 23 skipped. Ruff checks and mypy also passed.

All 63 AWS training allocations were reconciled at 09:45 UTC. The final
B/2028 continuation committed eight attempts and verified its episode-512
endpoint. UG/2027 and UG/2028 are held at 448 and 368. Together those two
arms require 208 further attempts and additional authorized capacity.
Phase III committed **2,448 of 2,656** planned continuation attempts
across 45 settled allocations, with **209.10 summed GPU-window hours**
over **40.48 elapsed hours** for a **5.17×** scheduling gain. Across all
63 training allocations, the Spot estimate is **$596.54** for 295.85
launch-to-receipt GPU hours, before ancillary costs and final billing.
The private snapshot is `t29/workshop-training-spot-estimate-20261228T0945Z.json`.
Both held Yale fallbacks passed local input checks and S3 version checks
for their seed-specific 64-episode anchors and exact AWS checkpoints
at 448 and 368 episodes. The seed-2027 anchor uses the Task 21 history.
The Yale restore helper unpacked both checkpoint archives locally and
verified the checkpoint files, batch and exposure. The verified archives
remain in S3. The CPU staging is ready for a fresh Yale login.

The 40 seed-2029 timing attempts are reconciled. Five follow-up slices
cover disjoint ranges, with 26 attempts per gated slice and 24 per
ungated slice based on measured latency. The coordinator reattached to
the live workers after one reservation changed zones following a verified
zero-GPU refusal. A sixth reservation produced zero GPUs in both attempted
zones and was deferred. The same offsets remain available for dispatch.
The repeated refusal after the initial cooldown also created zero GPUs.
The coordinator reattached to the five workers with verified cutoffs.
A 90-minute cooldown on the repeatedly refused zone avoids repeated CPU
staging while the other zones and the existing workers remain eligible.
The scheduler can reconsider a zone sooner when a qualified smaller L40S
allocation in that zone subsequently terminates with verified results.
The reconciled UG slice at offsets 20–44 supplied that evidence for
`us-east-1d`. A gated slice at offsets 98–125 reused the zone and launched
**21.4 minutes before** the old cooldown would have expired. Its cutoff
was verified and the coordinator reattached without repeating offsets.

AWS reclaimed the gated worker at offsets 151–177 before it published
any results. The provider's interruption record and an empty version
listing for that exact result prefix verified the loss. Its 433-second
GPU window counts as an allocation. The dispatcher retained the receipt
and reopened those offsets after disk and cutoff cleanup. The coordinator
reattached to the other workers after verifying their cutoffs. The full
local suite passed 614 tests with 23 skipped. Ruff checks and mypy passed.
The final ungated range, 190–200, received two zero-GPU capacity refusals
on the smaller host. It launched on the qualified larger L40S with a
verified cutoff. The controller kept one reservation for those offsets
and verified the replacement stage before removing the two detached
staging volumes.

### Seed-2029 panel reconciled on December 28, 2026

All 200 offsets per arm passed the frozen evaluator checks. Gated verified
76 repairs and ungated verified 81. Their conditional paired difference
was −2.5 points, with a 95% family-bootstrap interval of −9.0 to +4.0.
The 19 allocations included one bootstrap failure and one worker reclaimed
by AWS before publishing results. They used 112,053 summed GPU-window
seconds over 31,983 elapsed seconds, a 3.50× scheduling gain. Historical
Spot prices imply $60.12 before CPU staging, storage and final billing.
No scoped evaluation instances or detached staging disks remained after
reconciliation. The second pair brings verified coverage to 800 of 1,600
attempts. Accepted results and all 38 settled evaluation allocations
remain in the ledger. Do not duplicate either finished panel.

Private receipts include `panel-2029-summary.json`,
`t29/panel-2029-spot-prices.json`, `t29/panel-2029-final-aws-reconciliation.json`
and `t29/seed-2029-panel-analysis/`. The [workshop report](../report/task29-workshop.md)
records both pairs and the interim crossed-bootstrap sensitivity. UG/2027
and UG/2028 remain held at 448 and 368 episodes under the current AWS
allocation limit. Resume only from the verified checkpoints once the
remaining scope is authorized on AWS or accessible on Yale.

## Efficiency qualification before additional training

The two exact workshop continuation reservations start from the verified
UG checkpoints at 448 and 368 episodes. Additional training reservations
are held while the efficiency check runs. Keep the fixed panel dispatch
and the existing scientific identities. The local approval record
preserves the preceding limits, scope and reservation calculation.
The UG/2028 continuation obtained an L40S through provider-selected
placement after fixed-zone refusals. It used an encrypted copy of the
verified staging volume and the original trainer, checkpoint and cutoff
protocol. Its replacement and the earlier UG/2027 worker have verified
independent shutdown schedules. UG/2027's first new durable commit reached
476 attempts at iteration 19. Its 28-attempt update took 7,487 seconds.
UG/2028's first new durable commit reached 384 attempts at iteration 16.
Its 16-attempt update took 6,285 seconds.
Only completed endpoint pairs enter the frozen evaluation dispatch.

The combined-engine benchmark compares buffered generation and shared UG
gradients with the historical path. It times matched on-policy updates
from the same anchor, checks sample and optimizer evidence, and compares
uninterrupted and restored continuation. The qualification records wall
time through checkpoint writing. Its promotion rule requires three exact
pairs, exact recovery and at least 10% wall-throughput improvement.
The L40S allocation completed exit 0 with 7,844 GPU-window seconds.
Three paired four-attempt updates reproduced the sampled batch and
optimizer evidence. The uninterrupted and restored next updates matched
across the adapter, diagnostics and full recovery state. Median update
time fell from 1,095.26 seconds to 959.16 seconds, through the verified
checkpoint write. Throughput increased from 13.15 to 15.01 attempts per
GPU-hour, a 1.142× gain. Peak allocated memory was 27.69 GiB and 27.50 GiB.
This passes the performance rule at the tested update size. The larger
check used one historical and one candidate allocation from the same
anchor. Each requested eight rollout groups and completed 24 attempts.
Wall times were 7,387.21 and 6,600.79 seconds, a 1.119× gain. The paired
benchmark evidence matched. Both allocations and their cutoffs were
reconciled. The additional-training gate was released for the frozen
workshop continuation on its historical execution identity. The
cross-region guard verifies the instance and cutoff for each scope and
accepts up to four active benchmark GPUs within the existing account
budget. The optional vLLM GPU allocation waits for capacity.

The development repair benchmark compares eager repair turns with
independent CUDA streams using the same repair tasks, actual behavior
probabilities, the same tool worker and a bounded cache budget.
The corrected L40S trial launched on a `g6e.8xlarge` with an independent
23:17:19 UTC cutoff on December 28 after smaller hosts lacked capacity.
Its maximum GPU charge is $23.40 at the verified On-Demand rate, with
the existing $3 allowance for ancillary charges. H100 and RTX PRO 6000
placement requests returned insufficient capacity in us-east-1. They
produced no hardware measurements. The RTX PRO 6000 trial then launched
on a `g7e.2xlarge` in us-east-2 using a verified encrypted copy of the
same staged inputs, with a 21:12:44 UTC cutoff and $10.09 maximum GPU
charge. Its bootstrap inherited the L40S device-name check and exited
before measuring a repair. The failed instance, both volumes and its
cutoff were reconciled. The corrected launch validates a single Blackwell
device and reuses the verified staging snapshot. Its cutoff is 22:50:07
UTC on December 28, with a $14.86 maximum GPU charge. Each warm-up
generated 27,260 tokens on the same three development repairs. L40S took
1,615 seconds and Blackwell took 943 seconds, a 1.71× warm-up wall-time
ratio. All six attempts failed verification and the repair-trace digests
differed across devices. All three timed serial repeats per device are
settled. Median times are 1,604.59 and 927.58 seconds, a 1.730× ratio,
with 6.73 and 11.64 attempts per GPU-hour. Within-device traces matched.
Both original stream variants failed on the verifier coordination
interface before a timed observation. The corrected stream-only scopes
reused the serial measurements and validated the patched source
checksum. Across three repeats, the concurrent traces matched the
serial traces within each device. Median concurrent wall times were
1,763.91 seconds on L40S (0.910× throughput) and 803.73 seconds on
Blackwell (1.154×). The two corrected allocations and cutoffs are settled.
The first stream benchmark stopped during worker startup before recording
any timed repairs. Slurm gives the isolated worker one execution slot.
The corrected benchmark queues tool requests locally and keeps independent
GPU turns eligible to overlap. Its benchmark inputs retain the same
development cases and worker identity.

The repository pins vLLM 0.11.0 for an earlier rollout path. Recent
versions document Qwen3.5 and LoRA support. A separate qualification
would need to load the pinned adapter, record the actual post-top-k and
top-p behavior probabilities, and compare the recurrent cache and sampled
rollouts. The existing rollout helper requests full-support sampling.
The separate `scripts/benchmark_portable_vllm.py` screen exports the
checksum-verified archived adapter and the 935-, 2,338- and 4,520-token
development prompts. It records processed behavior probabilities from
vLLM 0.34.0 and compares their hashes with the historical engine. The
screen stages the pinned image on a CPU before requesting a GPU. It has
its own runtime identity. The first allocation archived three PyTorch
reference timings before both vLLM configurations stopped during startup.
The terminal logs show a temporary-filesystem capacity error during
Triton compilation. The bounded retry moves temporary paths and caches
onto the attached disk and reuses the verified PyTorch results.
[Supported model architectures](https://docs.vllm.ai/en/v0.34.0/models/supported_models/) ·
[Behavior-probability semantics](https://docs.vllm.ai/en/latest/training/rollout_artifacts/sampling_mask/)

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
On December 26, a fresh dry test of `scavenge` estimated December 27
Eastern for a 12-hour L40S slot. The dedicated `scavenge_gpu` estimate
remained December 29. These are scheduler estimates. The CPU-only Yale
job 38687966 completed in 40 seconds. It verified the staged seed-2029
B anchor at 64 attempts, frozen training data, and the trainer and
worker image hashes for a potential later UG continuation. No Yale GPU
training job was submitted. The stage uses scratch and reuses the
existing data, model cache and images.

The AWS identity matched the archive. There were zero active instances,
project volumes or existing panel object versions before dispatch. Two
empty December 19 lane locks had no live owner and were preserved in
`t29/`. The general pause remains in effect. AWS fallback covers the frozen behavioral evaluation
and the bounded development benchmarks recorded below. Paid online training still
requires the study prerequisites.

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

Both original slices completed with **40 verified attempt receipts**.
Both GPU instances terminated and their disks and cutoff resources were
reconciled. B and UG accumulated 6,026 and 6,711 task-seconds respectively.
This yielded follow-up ranges [20, 46) for B and [20, 40) for UG. Both
follow-up slices have settled, bringing verified coverage to 86 attempts.
The handoff reserved [46, 70) for B on the smaller L40S host and [40, 60)
for UG with CPU model prefetch on the ordinary host. The evaluator and
policy configuration remain locked to their original identities.
Both slices settled with verified receipts and temporary resource cleanup,
bringing coverage to 130 attempts. The smaller host cleared the timing
gate at 16.74 tokens per second, compared with 16.70 for historical B
slices. CPU prefetch did not recover its staging time. The controller
reserved four nonoverlapping slices across four availability zones, with
B offsets [70, 93) and [93, 116) and UG offsets [60, 80) and [80, 100).
AWS rejected B [70, 93) for Spot capacity in `us-east-1b`. The exact
client token returned zero instances and the result prefix had zero
object versions. The failed role and security group were removed. The
existing reservation moved to `us-east-1c` with the same task range and
inputs. All four GPUs have verified cutoff and role receipts. The unused
35 GiB staging volume was deleted after the replacement passed verification.
The local coordinator restarted while the three original slice workers kept
running. The refill scheduler pauses `us-east-1b` for four hours after
a verified rejection and uses a 30-minute pause in previously qualified
zones. Later endpoint pairs can start their timings on the qualified
small hosts, using up to 16 available Spot vCPUs for two arms.
The four panel workers and two benchmark workers ran concurrently on six
small L40S hosts. Live EC2 accounting confirmed two each in `us-east-1a`,
`us-east-1c` and `us-east-1d`. The seed-2026 controller can reuse those
slots as the benchmarks settle, up to the 48-vCPU Spot quota and the
existing allocation and funding limits.
After the archived-update benchmark ended, AWS rejected the sixth panel
worker for B [162, 186) in `us-east-1a` and then `us-east-1d`. Both
requests produced zero GPU allocations and zero result objects. The two
unused staging disks and temporary launch resources were removed after
the endpoint archive verified. The failed reservation was released and
the supervisor now refills the five active slots while Spot capacity is
constrained. The uncovered B offsets remain eligible for reservation.
The first ten reconciled allocations covered 216 attempts over 36,650
elapsed seconds and 74,131 summed GPU-window seconds, a 2.02× elapsed
throughput gain. Later slices began staging before the remaining jobs in
their preceding wave had settled. Count the failed capacity request as a
CPU staging retry with zero GPU allocation.
The first 15 reconciled allocations covered 328 attempts, with 46,425
elapsed seconds and 116,579 summed GPU-window seconds (2.51×).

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
A handoff after the current wave moves the dispatch window to
**2026-12-28 05:00 UTC** and enables the smaller-host timing slice and CPU
model staging. It uses the original ledger lock, settles existing allocations
first and retains the pause file.

Before any action inspect `panel-dispatch.json`, `t29/follower.pid`,
`t29/follower.log`, both live EC2 and S3 records and each package's
`stage-pending` and `gpu-prepared` pointers. Check the process command,
not just the PID. Never relaunch a pending record. A lost local monitor
can resume the original settlement script after reconciling which cleanup
steps have already executed. Missing terminal evidence, upload failure
or a Spot interruption requires reconciliation against the last versioned
progress snapshot. Never infer a zero offset from a missing final file.
A verified timeout prefix retains every completed attempt. Only the
remaining offsets may be reserved. For seeds 2027–2029 the same controller
accepts a seed with no reservations once it verifies that seed's two
512-episode endpoints. It renders their first slices with the immutable
seed-2026 transport and the new endpoint markers, then retains each
seed's independent receipts. A private training reservation registry can
declare exact ongoing Phase III allocations and keeps their worst-case
spend in the panel budget. The panel controller verifies their GPU
cutoffs and available Spot capacity before starting another wave.
`scripts/dispatch_panel.py` previews
without `--runner`. The wrapper requires the existing private transport
and IAM setup. Keep each allocation's actual EC2 and storage charges in
the private ledger.

## Remaining training preparation

The original seed-2027 B launch draft staged its 96-attempt checkpoint
but omitted the resume flags. The corrected transport pins the exact
resume marker and fails if the staged checkpoint differs. A disposable
CPU render verified the resume command and bounded worker times. The
236 pending committed GPU-hours are a timing projection. A 510-minute
workload with 15 minutes reserved for setup and archival projects 44
additional allocations from seed-2026 timings. At least two of the
projected UG segments would need a compatible Yale allocation or higher
actual throughput to stay within the existing AWS per-arm limit of 32.

The [checkpoint retention wrapper](../../scripts/retain_portable_checkpoints.py)
keeps committed state, trajectories and iteration traces available if
the historical trainer prunes an older checkpoint. The AWS transport
retains the latest checkpoint under its existing key and publishes
earlier checkpoint state and iteration traces to one additional scoped,
checksummed S3 object. A CPU fixture verified retention through pruning
and checked the resulting archive layout. GPU transport and recovery
remain to be observed. No continued training is released during the
frozen panel or the outstanding CUDA comparisons.

For subsequent multi-update AWS segments, the wrapper also prepares a
versioned per-commit checkpoint and trace in the background. It verifies
both objects before publishing the recovery receipt. The IAM policy
scopes these writes to the allocated segment. Local tests verified the
archive, receipt order and readback checks, and a dry render verified the
policy. The already staged first wave retains its original transport.

The first live background backup was verified for B/2029 during its
continuation. Its 24-attempt update moved the checkpoint from 76 to 100
episodes in 6,513.26 seconds. The checkpoint and trace passed exact S3
version, encryption, length and checksum verification. A 64 KiB range
read verified the archived checkpoint marker and metadata. The separate
trace matched the metadata's study identity, batch checksum and metrics.
The update was durably available while the allocation continued.
UG/2029 subsequently published its own versioned backup at episode 100,
following a 24-attempt update that took 7,457.02 seconds. It completed its
second update at episode 128. The retained archive's earlier checkpoint
marker and trace matched the episode-100 backup byte for byte. The
terminal checkpoint marker and batch checksum matched the episode-128
backup, verifying the live and terminal archive paths on real training
state.

## CUDA development qualification

Yale CPU job **38645134** completed in 22 seconds with zero GPUs. It
rechecked both image hashes and the archived UG checkpoint at 256
episodes followed by update 12, the batch retried after an L40S OOM.
The eight groups contain 32 attempts and 190 turns. Selected short,
median and long contexts have prompts of 935, 2,338 and 4,520 tokens.
The longest archived prompt plus completion spans 8,616 tokens.

Yale job **38645213** remained pending without a start estimate on
December 26 UTC. The user authorized AWS when Yale would delay startup.
We held the Yale diagnostic and staged one AWS L40S generation benchmark
under `t29-decode-b001`, using source `dd56a9d`, the same archived input
checksums, 32-token caps, profiling, warm-up and three timed repetitions
at sizes 1, 2, 4 and 8 as memory allows. The workload limit is 47 minutes,
with an independent 92-minute termination deadline. The $3/hour Spot bid
caps GPU exposure at $4.60. CPU staging, storage and transfer carry a
$3 allowance. Cost Explorer estimated $278.16 in account usage before
credits when the benchmark scope was checked. Check the private
reservation, staging and GPU pointers and settle the original allocation
before revisiting Yale job 38645213. AWS CPU staging passed and the
instance terminated. The L40S Spot instance launched at 05:02 UTC and
both delete-on-termination disk flags, exact-instance termination
permission and the independent 06:34:35 UTC cutoff were verified.
It completed exit 0 with all result checksums verified, zero remaining
disks and cutoff cleanup complete. The [workshop report](../report/task29-workshop.md)
records the 1.04× exact match at batch one and 1.54× short-context
throughput at batch eight with a different sample digest.
An archived context screen cannot establish full OOM, recovery or
behavioral parity.

The separate archived-gradient benchmark `t29-grad-b001` uses the
same 32-attempt archived update. A `g6e.2xlarge` request in us-east-1b
returned insufficient capacity and created no GPU. We reconciled those
launch resources and restored the verified encrypted staging volume
in us-east-1d. The GPU launched at 05:47 UTC with verified independent
cutoff at 14:32:21 UTC. It ran one warm-up and
three timed comparisons per arm, measures complete replayed updates,
and records gradients, normalization, optimizer moments, adapter
displacement, support exits and peak GPU memory. Its 480-minute workload
limit and independent 525-minute cutoff capped GPU exposure at $26.25.
The GPU completed exit 0 with zero upload errors. Its two disks, exact
cutoff, original staging volume and relocation snapshot were reconciled.
Median times were 3,465.09 and 2,687.29 seconds for historical and shared
gradients (1.29×). All three shared repetitions matched the historical
optimizer evidence. Peak allocated memory was 41.43 and 41.56 GiB.
Launch through verified receipt took 25,328 GPU-seconds and an estimated
$13.12 at the observed Spot rates, before staging, storage and final
billing. The private measurement and projection records are
`t29/grad-completion-summary.json` and `t29/archived-update-decision.json`.
Applying the update gain to all historical UG non-generation time projects
1.067× whole-training throughput. The historical gradient path and decoder
are selected for the workshop comparison. The seed-2026 panel must settle
before the scoped training release is written.

A longer generation and compile benchmark `t29-long-b001` launched at
05:48 UTC on a `g6e.2xlarge` in us-east-1a after its encrypted disk
copy verified. It compares an eager baseline, buffered generation at
sizes 1, 2 and 4, and compiled decoding at size one with a 256-token
cap. It records separate digests for token IDs, probabilities and stops
and uploads interim receipts. Its 150-minute workload and independently
verified 09:03:24 UTC cutoff cap GPU exposure at $9.75 with a separate
$3 ancillary allowance. The exact-instance shutdown and both
delete-on-termination flags were verified for both allocations.
Reconcile their original staging volumes and regional snapshots under
the private `t29/clean-relocated-staging.sh` procedure once the terminal
receipts and cutoff cleanup are available. The long-generation run delivered all
three repeats in the eager and buffered cells. Compilation failed before
the warm-up completed. Its workload exit was 1 with zero upload errors.
The GPU and attached volumes were removed and the cutoff was settled.
See the [workshop report](../report/task29-workshop.md) for the verified
timing and exact sample-field comparisons.

The static-cache CUDA graph screen `t29-graph-b001` is staged in
us-east-1a for a 512-token generation comparison. The original receipt
polling window missed successful staging. A read-only mount of the exact
encrypted volume recovered the original receipt and verified the pinned
model cache. CPU staging loaded and checked 11 files totaling 9.34 GB
in 222 seconds. The inspection host and temporary staging resources were
reconciled. Future panel staging waits briefly for a receipt acknowledgment
before ending the CPU allocation. The graph GPU launched after the long generation instance and its cutoff
were reconciled. Its 42-minute workload and 92-minute maximum allocation
corresponded to a $4.60 GPU reservation and $3 ancillary allowance. The
instance completed exit 0 and the receipts, disks and cutoff were
reconciled. The graph workload reached 1.46× throughput with different
behavior probabilities. Report it under a distinct execution identity.

Yale CPU probe **38675398** failed after 33 seconds because the pinned
trainer lacked a working C++ compiler. Overlay build and validation
job **38675843** installed Debian GCC 12.2.0 but the first CPU compile
filled the container's temporary filesystem. Job **38676427** reused the
same overlay and a scratch-backed cache. It completed in 51 seconds and
confirmed CPU Inductor output on the original PyTorch 2.10.0 CUDA 12.8
build. All three allocations used zero GPUs. Any GPU compile retry must
use that verified overlay read-only and a separately bounded writable
cache. The historical trainer image is unchanged.
[Apptainer overlay documentation](https://apptainer.org/docs/user/main/persistent_overlays.html)

The development-repair benchmark `t29-repair-b001` uses the graph as a
distinct implementation and verifies the isolated development worker.
It excludes frozen panel cases. Its 170-minute workload is bounded by
a 225-minute independent cutoff. The maximum new allocation is $11.25
GPU and $3 ancillary. The private concurrent benchmark registry makes
this reservation visible to the panel controller before submission. The
first allocation verified the worker and staged runtime, then skipped
both single-request cells because the benchmark incorrectly applied a
concurrency memory requirement to batch one. It delivered zero repair
timings. Its instance, disks and cutoff were reconciled. The fixed CLI
requires an explicit memory estimate for concurrent repairs and returns
an error when every cell has been skipped. The repaired benchmark
`t29-repair-b002` launched with the same development scope and retained
the original accounting. Its exact-instance cutoff is **11:35:00 UTC**
on December 26. The workload timed out after three historical timed
samples and one completed graph timed sample. Verified terminal uploads
had exit 124 and zero artifact failures. The GPU and disks were removed.
`t29-repair-b003` ran just two additional graph samples after its warm-up,
with an 85-minute workload and **13:19:19 UTC** independent cutoff. It
completed exit 0 and its GPU, disks and cutoff were reconciled. Median
historical and graph sample times were 1,674.80 and 1,172.97 seconds
(1.43×). Graph traces matched across the two allocations and differed
from the historical trace. Both paths verified zero repairs in all timed
samples. Combined launch-to-receipt windows were 14,284 GPU-seconds and
an estimated $7.89 in GPU Spot charges. The private aggregate is
`t29/repair-completion-summary.json`.

The panel controller accepts up to three live GPUs from the declared
benchmark reservations after checking their independent cutoffs. It also
recognizes the exact CPU staging instances of those reservations.
All declared ceilings enter the budget check, and every wave checks the
live regional Spot vCPU limit before dispatch. The current panel jobs
settle through their original controller.

The validated compiler overlay was archived once as a versioned encrypted
object. The local manifest records its compressed and uncompressed
checksums. The bounded compile retry `t29-compile-b002` is reserved up to
$5.45 GPU and $3 ancillary. It stages after both GPUs in the next frozen
panel wave have verified cutoffs and starts subject to available Spot
capacity. The retry binds the overlay read-only and compiles on the
allocation's writable disk, with a 62-minute workload and 109-minute
independent cutoff. The paired historical decoder uses that same
allocation and overlay. The first zone lacked Spot capacity and created
no GPU. We reconciled its launch resources, finished the same encrypted
snapshot after the default waiter expired, and restored a verified copy
in us-east-1c. The compiler retry launched there with independent cutoff
at **10:01:36 UTC** on December 26. The cleanup watcher releases the original
staging disk and relocation snapshot only after the result and cutoff
are reconciled. The allocation exited 0 and those temporary resources
were removed. Compiled decoding reached 1.46× steady throughput with
matching tokens and stopping and maximum log-probability difference
0.0000151 nats. One final numerics screen, `t29-compile-b003`, uses a
verified clone of the same encrypted snapshot, the same compiler overlay
and five explicit arithmetic settings. The first attempt was rejected
by Spot quota and created no GPU. Its launch resources were reconciled
before the same staged volume was reused. The allocation used archived
development contexts with cutoff **10:44:40 UTC** on December 26 and a
reservation of $5.45 GPU plus $3 ancillary. It completed exit 0. The
verified speedup was 1.45× with different behavior probabilities. The
instance, both disks and the cutoff are reconciled. Retain the historical
decoder for the primary comparison and use the update replay to assess
shared-gradient acceleration independently.

The next panel wave includes one `g6e.2xlarge` timing slice. It uses
the same NVIDIA L40S, frozen protocol, container images and endpoint.
The smaller host needs 8 Spot vCPUs instead of 16. Record tokens and
task-seconds by instance type and compare startup, throughput and
cleanup. Account for different tasks in each slice. The observed
Spot prices at inspection were $2.0179 and $1.9510 per hour, respectively.
The established $3/hour ceiling and allocation limits still apply.
The next ordinary slice also tests CPU staging of the public model
snapshot. The staging helper verifies the pinned revision, raw file
sizes, blob checksums and the two weight shards before making the
cache visible. It uses the standard Hugging Face snapshot layout.
A seven-minute prefetch limit bounds staging time. If prefetch fails,
the evaluator fetches the same pinned revision as before. The smaller
host timing slice keeps its usual model download so the two changes
can be tracked separately. The first UG prefetch receipt recorded 205.31
CPU seconds and 73.55 estimated GPU loading seconds. Earlier UG slices
on the ordinary host recorded 80.16–82.46 estimated GPU loading seconds.
The controller repeats prefetch only if measured loading savings cover
the extra CPU staging time. This decision uses host and loading telemetry.
[Hugging Face cache documentation](https://huggingface.co/docs/huggingface_hub/guides/manage-cache)
After a comparable smaller-host run with at least ten attempts, the
controller can schedule disjoint slices within the observed Spot vCPU
limit. It can refill a free slot while other slices run,
after verifying their independent cutoffs and reserving disjoint task
offsets. The reservations use distinct availability zones to spread
demand. The launch record verifies the requested zone. Only generation
timing and resource evidence enter the host decision. The [continuation planner](../../scripts/plan_portable_continuation.py)
verifies the six archived starts. At historical timings it projects about
236 committed GPU-hours, excluding failures, staging and evaluation.
Seed-2026 observed p90 update times were 204 minutes for B and 221 minutes
for UG. In a 510-minute workload with 15 minutes reserved for setup and
archival, two updates fit at both measured p90 values. The longest
observed UG update took 253 minutes, so a segment approaching its
cutoff can finish with fewer updates. The historical timing replay
projects 44 further segments, including 24 UG segments. Eighteen prior
allocations leave 46 under the overall 64-allocation ceiling. The
legacy lane's separate 32-allocation counter leaves 22 AWS UG slots
after ten prior UG allocations. Under this projection, at least two UG
segments would need compatible Yale capacity or an improvement in segment
throughput. This is a one-seed planning estimate with two overall
allocations of headroom, so record live usage and stop before either
limit. Resume only after verifying the committed checkpoint and
reconciling the previous allocation. The private historical runner
`t29/submit-historical-segment.sh` uses these limits, the original trainer,
a scoped allocation reservation and the retained pause file. It passed
an offline render check. Its release requires verification of the first
complete pair and the archived CUDA decision.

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
