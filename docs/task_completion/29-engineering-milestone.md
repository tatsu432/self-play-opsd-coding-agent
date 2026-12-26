# Task 29 engineering milestone

**Task 29 remains open.** The first implementation milestone covers the
pair dispatcher, versioned progress observer, shared-gradient and buffered
decoding candidates, benchmark harness, training reconstruction and
single-seed analysis. See the [execution record](../investigations/task29-status.md)
and [interim report](../report/task29-workshop.md).

The local CPU tests compare behavior probabilities, tokens, individual
stops, isolated cache rows and random streams across different batch
orders. Tests also cover mixed and saturated rewards, zero auxiliary
signal, recomputation, AdamW displacement, interrupted offsets, mismatched
runtime and failed uploads. The first full test run could not reach Docker.
After starting Docker the suite passed 588 tests with 19 skipped and four
deselected. The expanded targeted run passed 48 tests. Ruff lint, format
and mypy passed. The remote CPU check verified images and archive inputs.

Pending evidence includes the full 400-attempt seed-2026 result, repeated
CUDA timings, long-context and full-batch memory checks, exact recovery,
and the other six endpoints and evaluations. The current decoder batches
turns and schedules independent repairs between calls. It keeps hybrid
cache rows fixed during a turn. Token-level slot replacement, static CUDA
graphs, vLLM, prefix sharing, fused projections and teacher batching remain
untested. No optimization has been adopted for historical continuation.
