# Task 26 independent generalization

Freeze 128 new LiveCodeBench single-bug tasks, 64 cross-source BigCodeBench
single-bug tasks, and 64 two-bug tasks where the pinned adapters yield enough
verified families. Preserve a disjoint diagnostic reserve for Task 28. Build
one structural family index including all historical cohorts and upstream
source fixtures. Record eligible counts, adapter exclusions, verifier
rejections, and the selected family and task ordering. The isolated worker
must verify the reference and detect a semantic failure in the buggy program.
A two-bug construction also requires a distinguishable hidden-test failure
for each isolated component. Cohort sizes may fall short of the targets.

Run Original first on the frozen fresh single-bug cohort with Initial and
Control, A, B, and A′ for the three matched training seeds. Then evaluate
the two transfer cohorts, additional matched seeds, and C/D on fresh
single-bug tasks as resources permit. Use decoding seed 26001 across methods
and checkpoints for fresh tasks. For Generous, use the full fresh single-bug
cohort for Control/B/A′ or the predeclared 64-family source/bug-balanced
subset if the full allocation is infeasible. Complete historical transfer
for A′ on the separate Task 23 cohorts.

Keep private receipts in a compact resumable store. Use the same executed
verifier and budget definitions as Tasks 23–24. Report final correctness,
observed inference cost with failures in the numerator, and trace metrics
with coverage. Any canonical edit overlap proxy is separate from repair
correctness and must be identified as such.
