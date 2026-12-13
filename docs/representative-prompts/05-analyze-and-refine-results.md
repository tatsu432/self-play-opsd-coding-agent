# Analyze repair accuracy, inference cost, and gating

Consolidate the completed runs into paired verifier results, development curves,
and a transfer analysis. Reuse the existing checkpoints and trajectories. Test
whether gated on-policy self-distillation improves verified accuracy, reduces
sampled tokens and latency, or interacts with the inference budget. Where
feasible, separate changes to the budget shown in the prompt from changes to the
enforced limit.

Calibrate an ungated distillation coefficient on training-only data to match the
effective strength of gating. Evaluate the matched comparison on the same tasks
and inference budgets. Report task-family uncertainty separately from variation
across training seeds, and carry the limits of transfer coverage and compute
into the final figures and report.
