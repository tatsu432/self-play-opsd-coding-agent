# Task 28 counterfactual proposer utility

The primary intervention is one clipped student-only gated-hybrid AdamW
step. Restore model, optimizer, RNG, and curriculum state from B at 128 or 384
attempted episodes for each historical training seed. Use a verified archived
on-policy group first, with a bounded set of fresh groups from the same
frozen policy to fill category gaps. Aim for 12 per snapshot, four in each
outcome category, and report any gap. Freeze group selection before utility.

Measure candidate difficulty, transformed C and D rewards and raw cosines,
and gradient norms from identical rollout and teacher traces. Compare
untouched and zero-gradient Adam controls and report actual displacements.
Measure change in macro-averaged canonical action CE on the independent
probe and separately on the original alignment reference. Report replicated
no-update noise, category-specific utility, per-snapshot rank statistics, and
crossed snapshot/family sensitivity intervals.

For functional confirmation use the two 384-episode snapshots and the
independent verifier panel, targeting 16 tasks. Use all eligible tasks when
qualification falls short, recording the audited denominator. Use equal three-group training batches
with one group per difficulty category. Selection uses top and bottom C/D
scores, top difficulty, deterministic random, and untouched controls.
Break score ties with a frozen digest. Choose the batches from the scores
before evaluating repair and reuse trajectories when the selected batch is
identical. Treat incomplete cohorts and missing categories as coverage gaps.
