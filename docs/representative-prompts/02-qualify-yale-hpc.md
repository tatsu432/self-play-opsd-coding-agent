# Qualify the Yale HPC workflow

Make the four self-play experiments ready to launch on Yale Slurm. Inspect
existing jobs, allocation records, and verified artifacts before allocating
compute. Use bounded pilots to verify generated-code isolation and checkpoint
recovery on the actual training workload. Measure scoring discrepancies between
rollout and training. Reuse compatible evidence and reconcile the scheduler with
the run ledger before each retry.

Preserve the study's model, splits, objectives, and episode budget. Verify live
Weights & Biases reporting and record allocated GPU time, including failures.
Freeze the configurations and deliver four validated submission previews, exact
launch commands, and a go/no-go decision. Stop before submitting main training.
