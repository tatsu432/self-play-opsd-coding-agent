# Replicate results and test independent generalization

Prioritize new matched training seeds for Dr. GRPO, gated on-policy
self-distillation, and strength-matched ungated distillation. Reuse the
calibrated coefficient across seeds. Freeze fresh single-bug, cross-source, and
multi-bug evaluation cohorts before comparing checkpoints. Verify each task and
screen for overlap with training and previously inspected families. Report
paired effects across seeds separately from uncertainty across tasks and
document any shortfall in cohort size.

If resources permit, compare difficulty and gradient alignment as predictors of
learning utility. Restore identical model and optimizer states, apply the same
student update to each candidate group, and measure the change on an independent
probe. Deliver a reproducible report with compute accounting and evidence for
each conclusion.
