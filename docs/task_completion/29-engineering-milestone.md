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

The full local suite passed 605 tests with 23 skipped. The initial
400-attempt panel is complete. Each arm verified 65 repairs, with a
conditional paired 95% interval of −6.0 to +6.0 percentage points. Scheduling
across the 19 reconciled GPU allocations delivered 2.66× elapsed throughput
relative to their summed GPU windows.

The archived full training update ran 1.29× faster with shared gradient
computation and exact checks across three repeats. Its projected whole-training
improvement was 6.7%, below the 10% adoption gate. Static CUDA graphs ran
development repairs 1.43× faster end to end and changed behavior probabilities.
Continuation therefore uses the pinned historical runtime. The remaining
six endpoints and their paired frozen evaluations are in progress.
