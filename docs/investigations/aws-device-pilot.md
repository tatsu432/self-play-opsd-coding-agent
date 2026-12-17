# AWS compatibility pilot

On December 17, 2026, a short CPU instance on AWS restored the frozen B
seed-2026 checkpoint at 128 attempted episodes and both runtime images from
version-pinned S3 objects. It verified the sandbox after a CPU quota
adjustment and passed the PDB canary. See the [recovery guide](recovery.md).

AWS returned insufficient H100 capacity in all six N. Virginia zones for
both purchase options. Attempts to allocate an RTX PRO 6000 also failed.
A single L40S on a `g6e.4xlarge` Spot instance was available. The pilot
kept the course trainer, batch and verifier identities and used the
[pinned checkpoint and successor](mechanism-protocol.md). It ran no new
training episodes. Spent time was bounded by a boot-time shutdown.

| Quantity | Archived H200 | L40S after three restores |
|---|---:|---:|
| Student gradient norm | 0.014836063585 | 0.014836332903 |
| Proposer gradient norm | 0.033730988141 | 0.033764760735 |
| Joint gradient norm | 0.018090104726 | 0.018097126525 |
| Optimizer displacement norm | 0.024380539790 | 0.024381068912 |
| Student–proposer gradient cosine | 0.0076375961 | 0.0077485245 |
| Behavior support exits | 0 | 0 |
| Joint clipping applied | No | No |

All three L40S update metrics and adapter digests matched each other.
The final adapter digest differed from the archived H200. The displacement
norm differed by 5.2912e−7, or 0.00217%, outside the zero repeat range.
A save and reload reproduced the next AdamW momentum step, RNG draw and
adapter digest. The original successor state was pruned, so a direct
cross-device displacement cosine is unavailable. Use the measured
repeatability for exploratory comparisons within the L40S runtime.
The H200 equivalence criterion remains unmet.

The archived batch contains 32 repairs and 148,370 sampled tokens.
Repeated updates took 1,251.57, 1,247.22 and 1,248.48 seconds. Peak Torch
allocation was 35.36 GB. For this batch, update reconstruction took
about 1.95 times the archived 639-second sum of student backward, proposer
backward and optimizer time. This measures a fixed-batch update.
End-to-end generation and training throughput remain to be measured.
The observed Spot rate at launch was $2.2428/hour. From GPU launch to
pilot completion the estimated EC2 GPU subtotal was about $2.58 before
credits. Final AWS billing may differ.

Raw run receipts, state and billing details remain private. The
[portable exploratory protocol](mechanism-protocol.md#portable-exploratory-replay)
covers the next full-batch comparison.
