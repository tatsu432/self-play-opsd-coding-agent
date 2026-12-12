# Tasks 25–28 execution

## December 5, 2026 launch

The operational baseline is main commit `801cc953`. All 12 existing
512-episode endpoint markers and their declared checkpoint files were present
on Yale. Original C/D evaluation receipts for both historical seeds were
reverified, and the paired analysis reproduced the published original-budget
counts from the historical task-level records. This check contains the two
original training seeds.

| Logical cell | Slurm job | Immutable execution |
| --- | ---: | --- |
| Control seed 2028 | 35833766 | `47391c3` |
| B seed 2028 | 35833768 | `47391c3` |
| A′ seed 2028 | 35833835 | `47391c3` |
| A seed 2028 | 35834551 | `47391c3` |
| C seed 2028 | 35834562 | `47391c3` |
| D seed 2028 | 35834565 | `47391c3` |
| CPU cohort qualification | 35834359 | `e7b7fd7` |
| A′ Original source transfer 2026 / 2027 | 35834601 / 35834603 | `e7b7fd7` |
| A′ Original complexity transfer 2026 / 2027 | 35834602 / 35834604 | `e7b7fd7` |
| Gating replay pilot, B seed 2026 at 128 episodes | 35834742 | `a1c776d` |

One rejected CPU submission used an evaluation controller ID as its worker
template. It allocated no resources. The accepted submission reused the
verified B training controller and the exact same staged candidate identity.
The CPU scan started from 27 fresh same-source, 56 cross-source, and 118
potential double-mutation families. These are compatibility candidates.
The worker and the prior-family audit determine final cohort counts.

The project filesystem briefly showed 227 free file slots. Twenty clean,
inactive deployment copies were removed after confirming their Git objects
locally and verifying that their data and run links led to preserved stores.
The next live check showed more than 10,000 free slots. The preliminary
288 MiB local candidate serialization was superseded by a verified 43 MiB
staged bundle. The earlier locally generated inventory and digest are retained.

Use `scripts/refinement_status.py --task 25 --verify-endpoints` to fetch the
small endpoint, milestone, and scheduler receipts. Task 26 uses the same
status script with `--task 26`. The immutable execution commits above must
be retained while their allocations are active. Reconcile successful main
steps, checkpoint records, and physical Slurm time before counting an endpoint.
The local status files under `runs/task25/` and `runs/task26/` contain the
accounting records. Bulk data remain in Yale course storage during this phase.

## Current evidentiary limits

No new seed endpoint is complete as of this entry. The new seed-level
pipeline reproduced the historical Original B−Control (+10.16 percentage
points), A′−B (+3.91), and A′−Control (+14.06) means across the two archived
seeds. These are historical-panel estimates. Test the seed extension and
the frozen fresh task families before revising the research claims. Training
or evaluation outcomes from interrupted and resumed logical cells count once.

## Live continuation

Control, A, B, and A′ registered the same seed-2028 initial adapter
with prefix `2a5e1bdd4771`. The authoritative full hash is in each cell's
health or checkpoint record. Development inference at zero
episodes has started in those four arms. C and D share the same pending
replication wave. No 512-episode result is available yet.

The audited follow-up execution is `05ad23e`. The local desktop service
`com.selfplay.task25-28.watcher` reconciles job and receipt state every three
minutes, preserves original code for verified training continuations,
stages fresh and endpoint evaluations when eligible, and writes
`runs/task25/watcher.log`. Historical worktree files provide the small
source receipts. Yale allocations continue independently if the desktop
watcher or SSH session stops. Check the existing ledgers before any manual
submission.

Final local validation for the implementation passed 514 CPU tests, with
19 skipped and 19 deselected. Ruff lint and formatting and mypy passed.
Four baseline charts were rendered and visually reviewed. The baseline-only
figures remain in ignored local storage while the new results are pending.
See the [workshop report draft](../report/tasks25-28-workshop-draft.md).

## Qualified cohorts and dependent jobs

CPU job 35834359 completed in 1,541 allocated seconds with zero GPUs. Its
main step completed exit 0 and wrote the complete candidate receipt. The
separate helper was marked out of memory at shutdown. The subsequent
audit against the earlier EvalPlus family archive found no structural
collisions in the accepted cases.

| Audited cohort | Tasks |
| --- | ---: |
| Fresh single-bug repair | 24 |
| Fresh cross-source repair | 2 |
| Fresh two-bug repair | 0 |
| Independent utility CE | 32 |
| Independent utility verifier | 12 |

The native and supplemental candidate pool yielded 664 verification
rejections. The cross-source panel supports only exploratory coverage.
No fresh two-bug inference job is eligible. The previously inspected
complexity-transfer benchmark remains a separate historical cohort.

Four Task 28 CE/optimizer intervention cells were submitted as
35835753, 35835754, 35835758, and 35835759. Nine Original-budget evaluations
of the historical checkpoints on the fresh single-bug cohort were submitted
as 35835763, 35835765, 35835768, 35835770, 35835773, 35835774, 35835783,
35835790, and 35835792. These allocations use `05ad23e` and remain
pending at this update. The verifier-confirmation stage will use all
12 separately audited tasks once the corresponding late-snapshot utility
scores are available. Retain the candidate and audited cohort receipts.

## Shared-storage maintenance

On December 6, six inactive, clean deployment checkouts (`70a3e86`,
`4dda8c7`, `9d7cf7e`, `844af3d`, `d888af4`, and `74ed723`) were removed
after verifying their full commit objects locally, checking the live Slurm
queue for their identities, and confirming that their data and run paths
were symlinks to preserved stores. No run records or datasets were removed.
The shared filesystem subsequently reported approximately 13,300 available
file slots. The count is shared and can change independently of this project.

## Gating replay continuation

The Task 27 seed-2026 128-episode pilot (35834742) completed its main
step exit 0 in 1,723 allocated GPU-seconds. Its receipt contains eight
replay groups, each with all five prespecified gating variants and measured
gradient and optimizer-displacement quantities. The other snapshots were
submitted once from the same immutable execution `a1c776d`: seed-2026 at
384 episodes as 35943922, seed-2027 at 128 as 35943924, and seed-2027 at
384 as 35943926. Reconcile their ledgers and do not duplicate them.

## First verified replication and transfer follow-up

Seed-2028 A, C and A′ reached 512 attempted episodes and their checkpoint
files and identities were verified. Their final evaluations remain pending.
The four historical A′ transfer inference jobs and CPU offline trace analyses
completed successfully. Hidden-test repair counts for seed 2026/2027 were
11/17 and 14/17 on source transfer and 13/32 and 13/32 on complexity
transfer. These cohorts were inspected previously and do not constitute new
independent confirmation. Their original inference and offline receipts are
under `runs/task26/ood-*`.

An older transfer manifest included an explicit 512-episode exposure field;
regenerating it under current defaults produced unused draft cells. The
watcher now selects the uniquely scheduled cell and submits offline analysis
against its exact frozen identity; it still rejects multiple scheduled cells.
The four offline jobs 35944260–35944263 completed, with their original
inference records preserved. The unallocated draft manifests are retained in
`runs/task26/unstaged-manifests/`.

## Seed-2028 recovery allocations

Control 35833766 and B 35833768 reached their 24-hour Slurm limits before
512 attempts. Their recovery checkpoints passed the watcher's identity,
file-checksum and batch verification. Exactly one continuation per logical
run was submitted from the original `47391c3` execution: Control 35946272
and B 35946783. Inspect those existing scheduler and allocation records before
any further action; do not submit duplicates. Count both physical allocations
when reporting cost and each logical training run only once in analysis.
D 35834565 also timed out at 24 hours; its identity, recovery files and batch
passed verification, and its one original-code continuation is 35948498.
Do not duplicate it; include both allocations in final accounting.

## Completed gating replay panel

All four replay jobs completed their main steps successfully. The 2026/2027
snapshots at 128/384 episodes contributed 8/7 and 5/8 recorded groups,
respectively. Mean raw gated-versus-ungated gradient cosine by cell was
0.9021/0.8671 and 0.9053/0.8473. Mean realized AdamW displacement cosine
relative to gating was 0.9865/0.9825 and 0.9555/0.9725 for nominal ungated,
versus 0.9993/0.9988 and 0.9975/0.9989 for norm-matched ungated. The
norm-controlled shuffle was 0.9993/0.9988 and 0.9974/0.9989. All recorded
norm-matched and shuffled groups reported `matched`, with no bound hits or
near-zero cases among these groups. These are local replay measurements on
two training seeds, not a causal comparison of full training outcomes. The
complete token-level and per-group records are retained under `runs/task27/`.

After shared free file slots fell below 9,000, six more inactive deployment
copies (`0e68262`, `f9dd8c4`, `6a3d3f4`, `b44d858`, `f07d078`, `ef3e76a`)
were removed. Their commits were verified locally, no live queued job used
them, and their run and data symlink targets were verified before removal.
Their only other ignored contents were regenerable Python bytecode caches.

B's seed-2028 continuation 35946783 completed its main step successfully and
its endpoint was verified. After all four core seed-2028 endpoints were
verified, the watcher submitted the next matched core wave once from the same
training commit: Control 35977781, A 35977784, B 35977813 and A′ 35977815.
Inspect these existing jobs before any action and never duplicate them. The
cross-source follow-up contains only two audited families and is exploratory.

All six seed-2028 endpoints have since reached 512 attempted episodes and
passed checkpoint verification. The B and D continuations completed in 13,349
and 15,150 GPU-seconds respectively; the Control continuation also completed.
Do not duplicate any of these logical runs. Seed-2028 matched final evaluations
are incomplete, as are the later-seed waves and utility verifier confirmations.

Both late-snapshot utility verifier allocations returned exit 0, but the
seed-2026 verifier 35952209 received an early-stop signal and had not written
`complete-verifier.json`; its saved per-task records are retained. The watcher
submitted one continuation, 35983779, using those records. Seed 2027 has a
complete verifier receipt. Do not count scheduler exit alone as completion.

The interrupted seed-2026 verifier continuation 35983779 completed in 2,052
GPU-seconds and wrote its final receipt; both late-snapshot confirmations are
now present. On 12 verifier tasks for seed 2026/2027, hidden passes were
C-top 2/2, C-bottom 4/3, D-top 3/2, D-bottom 5/2, difficulty-top 3/3,
random 3/3, and untouched 2/5. These are tiny, paired, one-update probes,
not evidence that any reward wins full training. Preserve all candidate,
selection and per-task receipts and include both allocations for seed 2026.

The seed-2028 Original-budget primary inference and offline trace analyses
are complete for all six methods. Hidden-test passes out of 64 are Control
22, A 30, B 27, A′ 21, C 28 and D 32. These are one-seed observations;
the subsequent seed wave and paired analysis remain necessary. All four
seed-2029 core training jobs are active; do not duplicate them.

On December 7 the shared filesystem abruptly fell to 1,390 free file slots.
After checking the live queue, 29 clean, inactive deployment copies were
removed after their Git commit objects were verified locally and both data and
run links were verified against preserved stores. Active training and evaluation
commits `47391c3` and `05ad23e` were retained. Removed checkout prefixes:
`3396c8a`, `34c38d4`, `367e53e`, `36e8247`, `3798eea`, `3961fcf`,
`3a1619e`, `3aeadf8`, `3b4ee22`, `3c3546b`, `3ce83b6`, `3dfa361`,
`4376159`, `43f3a78`, `440451f`, `44ac098`, `44c001e`, `46ea87a`,
`47f9fda`, `49e7766`, `4a393df`, `4ae2ddf`, `4b1d446`, `4dd765e`,
`507ec96`, `53e494d`, `54f087f`, `55a8d15`, and `56ce3fe`. No scientific
run records, checkpoints, or datasets were removed.

After free slots dropped again to roughly 6,200, another 57 clean inactive
deployment copies were removed using the same local-object, clean-tree and
preserved-symlink checks. Active execution commits remained protected. The
full removed commit identities are:

- `577445bdc83fbd9be6973f4e9be5edf1240a232a`
- `5807b7ea04078816c6313cb96bebfc78d2afae26`
- `580ecb12052400103c1c8d6be6a8ff0ea72f4d79`
- `58fd25a5c21852d6fb6acf6f5da4d404423ba7a0`
- `5b131467aa90f0b096a5a8ca4fd415c281442cee`
- `5b1eb075c98411b499d15ba91a31dd917de6fe7e`
- `5d92eddf3299a9a0b6ad39bdbdcbca4a0910c559`
- `5e8a50a2bdd1f64b08af4beb643b2ca816ab92d3`
- `5ebd956ed25c8ba28a17113e35795bdbb9ac6d31`
- `5fe907c4a16dd17da74a38af35d9e9ed9ef3d64c`
- `61b545729705970bb4e8a66342d60cfca0cb3aaa`
- `61cb728b540a63d26ae92f1929b2b8814a56376d`
- `620efb1ede82dc99127247cfbf2e21ea50aacb6d`
- `6616306dfe4e260fc0ac12cf91844faea0b074b9`
- `662a7b74d91dc5bab7924c5bc911736e7918ea21`
- `666936768b5179f8c8db8b8176823ef4cd3ebc9d`
- `668f01d46136bcb072d9d05bc65512d333554238`
- `6768da28db1c1918beb74ca5e1a0d1c35cf8e85b`
- `6830d7a8744c04dd8389b37cc38b9cc3ea5207f9`
- `69bc3267c616662afb1c053900f6ec8c489bafb0`
- `6a41e5f3b18793c9b5cfd04db47712d29e2f4ff1`
- `6ad2412c962b302ac2c90a4b2795d3546a3e3d8d`
- `6af9fc31d432ce708ce25c6b5b2a0b8310af962d`
- `6d20e7186e13ee9aa477cf4a3054fa9787ecb0fe`
- `6df71fd4b3cd5fad8200ab23ca76041d249b80a3`
- `6ed8a55791e0646909b63d0f9780ece637a1a547`
- `7150a8b31cc94c876998c6f5362186596c59af29`
- `729e5ebb48b8824c0416fac2406ee824e38346d4`
- `755174d01d4e25e62bdaab2b85ee8e4e4f01d198`
- `7596b7409335293923efa7e5d62ba030d1fa3a42`
- `75f07689ed1d802cb0e2398a04713e2455faf03a`
- `783c3c37d2f855b46c513541a1eb21b4b1b0968c`
- `7866cad4a99e88f6c535bd3ba25c34f58aa3c914`
- `7a67d61320cbaec4aa401bd5c053647f05ec4b98`
- `7bb934bb618d178569aeeeac797f9f880a503f1e`
- `7cc62d3c22047e9311e1e5fdd8404dae9ec1b4e8`
- `7e11a39a6ffb7c9cb044ac681efd89538fc9054f`
- `7e14aadca861d04283296dbb7ea161673913e9bf`
- `7f45eaec27986057eac62643e9e55b2cab4dec31`
- `80a08c39979639172d2df453609a688c553c07fb`
- `8225245407687ea086cd778628d870249a4ee444`
- `82b9a4da88e997fd9959b0a3543056f49ff08961`
- `8406a397d388fec549f1b2176eb99de866c5e139`
- `843187f1fd33cafaae07662a005aba097bcec8f1`
- `8654b20e87e794709182da41770883458e082658`
- `87c3b27ef6c3694671a887a81faf65129017d621`
- `8a31d663739474649672e31b0660cf0e87bb3a5e`
- `8a5283bf2d3ee4b813044dafb369423017bd97c0`
- `8bb364be0d8521617777cda4ed568fc8ecfd558a`
- `8c7406bf43c446ef2e362cc404eeb919a32ba908`
- `8eed8c09aa4035c7e32a9f5c11744d78b3369cc2`
- `9047078377453b72c773e61d7fc922b05e3f3cb7`
- `925fa8a67867755e96caadb680d3aafeecfd27c0`
- `93a8533beeae26e54bb1510caa12991fb2471337`
- `93fae98f6975de563c6175a766a74e20e308a39a`
- `95fb2a99f8efccd8c1a19c982633089f21ef135d`
- `961e5738d6180b07b85e6ace3c39aba5ee976aef`

The next filesystem check reported approximately 19,800 free slots; this
is shared capacity and may change due to other work.

Seed-2029 A and B completed 512 attempted episodes and their endpoint
checkpoints passed verification; their evaluations were submitted. Control's
first allocation 35977781 timed out at 24 hours. Its recovery checkpoint
passed identity, file-checksum and batch checks, and exactly one continuation
was submitted as 36098333 from `47391c3`. A′ 35977815 remains in its first
allocation. Reconcile the live scheduler and ledgers before action; never
duplicate these runs, and count all physical allocations in final cost.
A′ seed-2029 first allocation 35977815 also timed out at 24 hours. Its
recovery checkpoint passed identity, file-checksum and batch checks; its one
original-code continuation is 36103906. Do not duplicate it, and account for
both physical allocations.

All four seed-2029 core endpoints are now complete and checksum verified.
Control continuation 36098333 completed in 4,546 GPU-seconds and A′
continuation 36103906 completed in 7,482 GPU-seconds; include their initial
24-hour allocations in cost. The watcher submitted the four seed-2030 jobs
once from `47391c3`: Control 36117548, A 36117549, B 36117552, and A′
36117553. Inspect their existing scheduler and ledger state; never duplicate.

On December 8, shared free inode headroom fell to approximately 5,800. After verifying each deployment was clean, inactive, and recoverable from locally available Git objects, the following 47 deployment copies were removed; linked data and run directories were preserved. Headroom then measured approximately 19,600 free slots.

- `983a6cf57ce5caf5c9aa7ddf53f5ad7f313b4e73`
- `9964937b0126553da576667a8636bd7b5caede77`
- `9980c78c425765068327ffdfe2d249f848cd455c`
- `9ba11127648a1a51c8cfc387a2eeaedb60c6efae`
- `9ce78ea013b42a04831586459556d45e176fd08f`
- `9d26c7bba77e147b22c67f4e508f6c31d58c3002`
- `9ec503fa9cae4f549aeb315b392acc03eba00cb1`
- `a0b78624a286c1eead3ef86389fa5a98f4fd5d7f`
- `a1169e4490f2ac58a6944ae4b771a28287446527`
- `a1ba8cb02a367d7f78377eea420ad18a1f640151`
- `a1c776da8bfad7849265241765a904fef1e17af0`
- `a291098452e995800095ea548865a5e833154ebe`
- `a3e5052723d071fe339c96348f6d345ec91d1ee4`
- `a3f9d0a446319e6e91bad1071ff89c360c8ec480`
- `a7046a4f4328d76e662cb5e9bcdbeab00ac20087`
- `a8b85991b0b7338c39b7f760251736a570d21203`
- `a96b3503062eab8c21559f44f6f81da51d03810f`
- `aa01dcf5781c5f6932eb51bbefc573fd72ca2c67`
- `aa76c71336bbebe1db9a7cdbbd4ab502b28fd1b6`
- `afd69368e095eb117b920ddf9a1ad1f451c551e4`
- `b14bd2f986cd8c1ee2281ed4482a992082358c46`
- `b27ed7e9306a97385908c94c1de6a2e410f1e379`
- `b5192d4d1b9fb7ddee3ce6da11563e39fcdf6aaf`
- `b5560f73ecc7bb7fb9510966e3e1d833693c386f`
- `b759b43ceb62ec93a3803ea1c2b4f11d71ed3f43`
- `b7da499afe1f30dd14ac5ce819f7071c31b60cdb`
- `b8144b0c06ece9a91fe4d720df7496f2cc351e6c`
- `b94770eede1838d70d60263d8001a3e5376b2b51`
- `bab208afb7fae18567a8d9f543b0a04c7af579d6`
- `bf95b59d6761444d9413e455188c600d023c426d`
- `c07dd4248d8a73f4adc91e19058c8073206fde57`
- `c187909b9afbff4c59b4fdc250ca01087447f859`
- `c307c9800d36a879a295dbaa2741cf5c18d6fa1b`
- `c613dc7d8eb4559e815f89354053c37e68b3b570`
- `c8507c380b094a4ca27257573fa592f336f9aa79`
- `ce39d132096d32fb7f114c6a1241eb060cf56f46`
- `cf1e64454dc9d5f7c72d9fa892b2ebd65e54264a`
- `d1d24c9904fc2e92870ad84412904abc36ad5e88`
- `d1d4a932b64d3285df90694c61c461bd27b77f0d`
- `d24c09664c3ec1b83598302bfa3aae1161867617`
- `d3ae88c51e2116562d69b74f0f50543df33e8879`
- `d45c2b852c74397ad68321be60aa7ea443434b3f`
- `d490a491711bba55c8c4d703f3924d45f098a856`
- `d655f24a5491850eb6083000e2111e5a5e1abc06`
- `db61aa0b846e40ec57dacadbc24cc70b916bd595`
- `dd068f00852322436f1ca42aede5ab568ccd68f7`
- `dd1064699132e16b0d0ca3f29ad36b4c4a6ef4cd`

The earlier seed-2028 counts above are **hidden-test passes**, not the main
verified-repair outcome. The historical analysis uses `success` (the final
verifier's full public-and-hidden pass), so the comparable seed-2028 Original
counts are Control 22, A 29, B 25, A′ 19, C 27 and D 30 out of 64. The
corresponding seed-2029 core counts are Control 32, A 26, B 32 and A′ 31.
Hidden-only passes can include files that fail public cases; retain them as a
separate diagnostic. A provisional run of `scripts/analyze_refinement.py`
validated 198 available historical and new evaluation cells, including the
receipt identities and paired evaluation seeds; it is incomplete while
seed-2030 training and evaluations remain outstanding.

For reproducibility, the provisional analysis used the Task 24 worktree's
`runs/task21`, `runs/task23`, `runs/task24`,
`runs/hpc/yale-hpc-cpsc4880`, and `data/task21/pdb-solver-v1`, with the
verified Task 22 receipt archive at `runs/task25/historical-task22`. The
first dry run omitted that Task 22 path; its incomplete outputs were replaced.
The final analysis must pass all these inputs explicitly.

From this worktree, the complete aggregate and figure pipeline can be rerun
with the following commands once the remaining evaluations are verified. The
outputs below are private staging artifacts until reviewed and published:

```bash
PYTHONPATH=src:scripts PYTHONDONTWRITEBYTECODE=1 ../self-play-task24-refinement/.venv/bin/python scripts/analyze_refinement.py \
  --task21 ../self-play-task24-refinement/runs/task21 \
  --task22 runs/task25/historical-task22 \
  --task23 ../self-play-task24-refinement/runs/task23 \
  --task24 ../self-play-task24-refinement/runs/task24 \
  --artifacts ../self-play-task24-refinement/runs/hpc/yale-hpc-cpsc4880 \
  --dataset ../self-play-task24-refinement/data/task21/pdb-solver-v1 \
  --output runs/task25/final-analysis
PYTHONPATH=src:scripts PYTHONDONTWRITEBYTECODE=1 ../self-play-task24-refinement/.venv/bin/python scripts/analyze_proposer_utility.py \
  --output runs/task25/final-analysis/utility.json
PYTHONPATH=src:scripts PYTHONDONTWRITEBYTECODE=1 ../self-play-task24-refinement/.venv/bin/python scripts/plot_refinement.py \
  runs/task25/final-analysis/statistics.json --gates runs/task27 \
  --utility runs/task25/final-analysis/utility.json \
  --output runs/task25/final-analysis/figures
```

The seed-2030 Control, A, B, and A′ runs have each reached 128 attempted
episodes in their fetched records; all four Slurm allocations remain running.
The watcher is active, and their final endpoint and evaluations remain pending.

The local Yale SSH master expired on December 8 during the seed-2030 wave.
The last successful scheduler check showed all four original jobs running;
SSH loss is not evidence that they stopped. A fresh interactive login was
started and a Duo push requested. After authentication, reconcile the same
job IDs and ledgers before any recovery or submission; never duplicate.

Yale authentication was restored on December 8. The original seed-2030 jobs
36117548, 36117549, 36117552 and 36117553 were all confirmed RUNNING; the
latest fetched episode counts were Control 256, A 256, B 252 and A′ 256.
Shared filesystem headroom was approximately 18,300 free file slots. The
watcher remains active; reconcile these jobs rather than submitting duplicates.

After the December 8 reauthentication and server restart, the same four
seed-2030 allocations remained RUNNING at approximately 19 hours. Their
latest fetched counts were Control 340, A 384, B 340 and A′ 384 attempted
episodes. Shared headroom was approximately 17,900 free file slots. The
watcher heartbeat is current; do not submit duplicate jobs.

Later on December 8, shared free file slots fell from about 17,900 to 12,000. The following 26 inactive checkout copies were removed after checking their local Git commit objects, clean worktrees, ignored-file inventory, and valid links to retained data and run stores. Active training and evaluation commits were excluded. The subsequent check showed about 15,950 free slots; all four training jobs were running.

- `dd5a06e22822410425eee04eedd40d5d8d38303a`
- `ddf8c6763294f96591f5211a923b8078aeef4863`
- `e0b23364f6bedbe43687e787f97844bdd75f00d9`
- `e0f43748f621c32da1d577141212517d80fc03c0`
- `e1836a0d946892ad6d616af11d365281d3077715`
- `e1d6cc34db4222a6c0fbcfbb0eec822e4bdeb936`
- `e21e04dae4ac3b168cb956228cc94f68f89d01fe`
- `e2de6fbde8b13ff39f109a506c85eec058f97c42`
- `e2fbe083a3c0aff7a20c8d8a7a2d6c5547910190`
- `e370083a6c19429217d464c9019c03a007ca40ef`
- `e408e11a470d5ac94deec7c78b364c4305dda190`
- `e56b1f12b18086e368f11ccf838d062c43f43589`
- `e6e7412715169090add451737f91d01c55283eea`
- `e70df4ad9d100d2cbe12794e046a0b527b13c3b4`
- `e7242cece309e306902a2d6ad4976517bb0a7c4f`
- `e74454225b274d9e3d93188b88b5b53a9133f15c`
- `e782e65d33e7304f63e43c142b020163595a4b89`
- `e9c768f4a2f4acbd37d6ae3d95e3cb79ed249d01`
- `ea409066c3e81785dcd46ee1e530390b79137293`
- `ebe93c35949ab96047590b02a81d33f948486611`
- `ec28f24568c34468ff4f4fc67567d1be508e3532`
- `edbc89a74c1b5fada5c5e7576dabacee0a2a5d03`
- `eebd4c0903a0c42619fe8b73127368113e362e2a`
- `f11de62a2a848e0c8819f50e313de32892c0a51c`
- `f19fc6763c1b7a67fb5ee961a7abea7533057264`
- `f3c290dc3d01af3af8df9b5ad926fd26b8bac850`

A further 15 inactive checkout copies passed the same checks and were removed as shared usage continued to rise. The next check showed approximately 17,700 free slots. Active deployments and linked scientific stores were retained.

- `f3dcca80939d8d129d6430fd30aa4c52363fa521`
- `f49334e6d02813716019d7312ddd481032cb3f21`
- `f70338eacb158754082728a2bc607b84c70ee85f`
- `f868b2eb58b873479bcf806e1a04c2178bfe92b5`
- `f99b4f491c3dfbc65c5d513169c3dd45e3b4255f`
- `fa1bf8ff5fb2ad9e6022cd3f7232ad716cb0b880`
- `fa29cd919d4a3b35a0c6f441a8f0ab6142f7adee`
- `fb3266bdeaf070456de9c7fe1d154076f7d9a821`
- `fb8586f866ec2ce126f7f7fb6cb5d097e41d12ef`
- `fc7e4fb8f976898bae0ada4a6b1edcbf3fc2cfdc`
- `fcbc69015a5e898b997d467e9318b95f544f7a0c`
- `fd53d2c69276ca1065de8d03f23f820a9e214644`
- `fd89d896774ec75e8a028b3890eb80a12ae9bc0c`
- `fd9a3e43fb24528c2806c61a6bf7add6fc86f790`
- `fe751cbe4d994a749582c62c9e10f24e4043da91`

Four additional inactive deployments were recoverable from local Git objects. Their only untracked or ignored entries were verified links to retained run and dataset stores and regenerable Python caches; these copies were removed. The next shared quota check showed approximately 12,000 slots.

- `543948799adfa246c1f97f867dba132790313b66`
- `71b736e136f66a385c47c7a945c0a7d09153a311`
- `7262dd7bdb605648aaba8cef9f3eee54771ef273`
- `e7b7fd7eb68eb9856c6fbac40a11b93975f56a51`

Seed-2030 A′ training job 36117553 completed exit 0 in 80,345 H200-seconds.
Its 512-episode endpoint checkpoint `000021` passed verification. The watcher
submitted its Original primary, Generous primary, and fresh-single Original
evaluations once as 36292416, 36292419, and 36292421 respectively; they were
pending at this check. Inspect their existing ledgers and never duplicate them.
Control, A, and B remain active in their original allocations.

Seed-2030 Control 36117548 and A 36117549 stopped cleanly near their 24-hour
scheduler limits, each with Slurm state COMPLETED and exit 0 but a stopped
health record rather than a final endpoint. Their original allocations lasted
86,241 and 86,249 seconds respectively. After checking the saved recovery
state, the watcher submitted exactly one continuation each from the original
training commit: Control 36297382 and A 36297383. Both were pending at this
check. A had reached 512 attempted episodes but still required endpoint work;
Control had not reached 512. B 36117552 remained in its original allocation.
Do not duplicate any of these jobs, and include both physical allocations in
final accounting.

Seed-2030 B job 36117552 reached its scheduler time limit with Slurm state
TIMEOUT after 86,421 allocated seconds. After verifying the saved recovery
checkpoint, the watcher submitted exactly one original-code continuation,
36297873. At reconciliation that continuation, the Control and A
continuations, and A′'s three evaluations were pending due to scheduler
priority. Do not duplicate them; account for both B allocations.

While the continuations were pending on scheduler priority, their wall limits
were reduced from 24 hours to improve backfill opportunities. A 36297383 was
set to 6 hours: it had already reached 512 episodes and needed endpoint work.
Control 36297382 and B 36297873 were set to 12 hours each; their latest saved
records were 416 and 440 episodes, leaving 96 and 72 respectively plus endpoint
evaluation. These limits retain substantial headroom compared with prior
throughput. The original 24-hour reservations and submission records remain
unchanged, and all actual allocations will be counted. Slurm confirmed each
change while the job was pending. Reconcile state and checkpoint identity
before any further adjustment or continuation.

Pending A′ fresh-single Original evaluation 36292421 had its wall limit
reduced from four hours to two hours to improve backfill opportunities. The
longest of 17 completed comparable fresh-single Original allocations was
3,666 seconds, so the new 7,200-second limit retains about 96% headroom.
The original reservation remains recorded; the scheduler confirmed the
change while pending. Preserve the same frozen evaluation identity and never
duplicate the job.

### Storage safeguard (2026-12-12)

At 00:17 Eastern the shared project filesystem had only 8 free file slots.
The watcher deferred new submissions, but six previously queued jobs could
still start. Their pending Slurm jobs 36292416, 36292419, 36292421, 36297382,
36297383 and 36297873 were placed on reversible user hold to prevent execution
against an exhausted filesystem; all six reported `JobHeldUser`. Do not submit
replacements. Inspect shared headroom and running jobs, restore adequate storage,
then release these exact jobs with `scontrol release` and verify their scheduler
states. The watcher does not automatically release these holds.

### Study closed at the project deadline (2026-12-12)

At the user's direction, the watcher was removed and held jobs 36292416,
36292419, 36292421, 36297382, 36297383 and 36297873 were canceled. Slurm
reported all six canceled with zero elapsed allocation and no account jobs
remaining. Do not release, resume, or replace them. Seed 2030 has no final
primary evaluation; retain its partial runs and checkpoint records but exclude
it from endpoint comparisons. Four core training seeds completed.

Refreshed Task 25, 26, 27 and 28 accounting records contain respectively
1,361,961, 120,801, 6,196 and 65,748 H200-seconds, a total of 1,554,706
seconds (431.863 hours). This includes the recorded failed, timed-out,
resumed and partial allocations; it excludes prior Tasks 21–24. The final
available aggregate is `runs/task25/final-analysis/` and the report is
`docs/report/tasks25-28-workshop-draft.md`. The pipeline above was rerun at
closure using the available verified results; it does not fill missing cells.
Historical instructions to release held jobs or continue seed 2030 are
superseded by this closure decision. Private records and checkpoints remain.
