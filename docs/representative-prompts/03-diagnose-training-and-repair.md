# Diagnose weak training and repair failures

Start with saved proposer outputs and student trajectories. Measure where
proposed tasks fail admission, how often student rollout groups contain both
successes and failures, and which rejected edits block repairs. Use a bounded
paired comparison of repair interfaces at the same decoding budget. Judge
interfaces by verified repairs as well as edit acceptance.

Isolate rollout and trainer log-probability discrepancies while retaining the
original behavior-policy probabilities in the training ratio. If the checks
support training, compare GRPO, gated distillation, and ungated controls from
the same initialization on a frozen training-only curriculum at equal attempted
episodes. Report learning curves, numerical limitations, and which changes
justify further training.
