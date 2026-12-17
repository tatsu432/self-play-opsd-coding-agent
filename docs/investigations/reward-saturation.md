# Reward saturation in archived candidate groups

The proposer studies scored both C (centered RL gradient) and D (RL plus
gated OPSD) on the same groups of four repairs. A group counts once per
unique accepted task within a proposal group, following Task 23. A
candidate is neither an independent training seed nor an optimizer step.

| Verified repairs | 2026–27 groups | Zero RL | 2028 groups | Zero RL |
|---:|---:|---:|---:|---:|
| 0 | 79 | 79 | 27 | 27 |
| 1 | 71 | 0 | 29 | 0 |
| 2 | 61 | 0 | 40 | 0 |
| 3 | 116 | 0 | 56 | 0 |
| 4 | 185 | 185 | 106 | 106 |
| Total | 512 | 264 | 256 | 133 |

Every flagged C gradient was exactly zero. D had no flagged gradient in
these 768 groups. The recount kept truncations, including 267 of the
316 attempts in the earlier all-failed groups and 102 of 108 in 2028.
These observations pool the C and D training curricula for description
only. They do not measure a treatment effect. The same all-failed or
all-successful rewards give equal centered advantages, so [RLSD](https://arxiv.org/html/2604.03128v2)
also gives zero RL gradient in those groups. A nonzero auxiliary gradient
can still hurt repairs. The protocol calls for independent probe utility
after removing each stratum's contribution at a fixed batch denominator.

Recount with `scripts/saturation.py INVENTORY LOCAL_HPC REPLICATION_JSONL`.
The private inventory holds the SHA-256 of each original archive. Task 22
batches were read locally, deduplicating repeated fetches by hash. The
replication export retains the source path and hash plus each proposal's
task and paired alignment, and each repair's success, failure, termination
and verifier status. Counts use recorded candidate norms and flags after
checking outcomes against the four repairs. No model was rerun.

A clean restore can instead use `scripts/saturation.py INVENTORY RESTORED_ROOT`
with the C/D batch directories under their original runs paths. This mode
reads the original records directly and requires no export or HPC login.
