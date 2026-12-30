# Task 29 workshop study complete

Completed and reconciled on December 30, 2026. All eight training
endpoints passed version and checksum verification at 512 attempts.
Each endpoint attempted the same 200 frozen repair families once at
the Original budget. The 1,600 attempts cover four paired training
seeds and preserve the pinned FP32 trainer and evaluator.

| Seed | B verified | Norm-matched UG verified |
|---|---:|---:|
| 2026 | 65/200 | 65/200 |
| 2027 | 63/200 | 70/200 |
| 2028 | 65/200 | 69/200 |
| 2029 | 76/200 | 81/200 |

The mean paired B−UG effect was −2.00 percentage points. The 95%
seed-level t interval was −4.34 to +0.34 and the crossed seed–family
sensitivity interval was −6.50 to +2.50. The latter extends below
the prespecified −5-point practical threshold. The estimates leave
a gating advantage and broader practical equivalence unresolved.
The [workshop report](../report/task29-workshop.md) includes the
conditional intervals, discordances, learning curves, optimizer
diagnostics, source breakdown and failure analysis.

Buffered decoding and shared gradients improved matched on-policy
throughput 1.142× across three four-attempt repeats and 1.119×
on the 24-attempt benchmark. The sampled and optimizer evidence
matched and the candidate reproduced an update after checkpoint
restore. Measured on-policy acceleration remained below the 2×
engineering target. Blackwell and CUDA-graph measurements retain
separate development identities. The vLLM screen produced usable
PyTorch reference timings only.

Phase III training achieved 3.48× elapsed scheduling throughput over
the same windows in sequence. Seed-2028 evaluation achieved 4.40×.
Ohio provisioned snapshot initialization improved median estimated
startup from 729.49 to 307.44 seconds. The complete training and panel
ledgers cover 450.61 AWS GPU-window hours and an estimated $950.74
before ancillary charges, credits and final billing. Both regions
reported zero active project instances, and temporary staging copies
were removed after version and SHA-256 verification.

CPU validation passed 620 tests with 19 skipped and five deselected.
Ruff lint, formatting and mypy passed. The [engineering milestone](29-engineering-milestone.md)
preserves the intermediate implementation and verification record.
The [execution record](../investigations/task29-status.md) lists the
final private receipts and reproduction inputs.
