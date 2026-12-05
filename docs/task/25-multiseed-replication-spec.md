# Task 25 seed replication

The preregistered training cells are Control, A, B, A′, C, and D for seed 2028,
and Control, A, B, and A′ for seeds 2029 and 2030. Start the 2028 Control/B/A′
panel first, followed by A and the matched C/D pair as resources allow. Apply
the same resource-based priority throughout. The fixed endpoint is 512
attempted student episodes. The 24 development tasks are evaluated at 0, 64,
128, 256, 384, and 512 episodes.

Keep the matched Task 21/22 recipe and pin the Task 24 A′ coefficient at
0.04477905977177654. C and D share the original 11 verified action references.
Require the same initial adapter hash, model, runtime, and worker across arms
within each seed. Keep the completed 2026 and 2027 records as original evidence.

Evaluate the 64 original held-out tasks under Original for every complete
cell and under Generous for Control/B/A′, with A and C/D as lower-priority
Generous cells. Keep paired method contrasts at the same seeds and task
coverage. The primary contrast order is B−Control, A′−B, and A′−Control.
A′−A and B−A are secondary. C−B and D−C are exploratory.

Use the accepted one-H200 isolated worker and immutable checkout. Stage a
training cell with `scripts/stage_task25.py`, a verified historical endpoint
receipt for its arm, and the corresponding historical Slurm controller run.
Use at most 24 hours per allocation and reconcile all previous attempts before
resuming. Verify checkpoints and account for actual H200-seconds, including
failed and resumed allocations. Course storage holds private manifests,
checkpoints, and trajectories. Only aggregate results belong in Git.
