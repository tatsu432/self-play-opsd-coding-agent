# Implement coding-agent self-play

Build a reproducible Python repair benchmark for my Yale final project. Train a
proposer to introduce verifiable bugs in correct programs and a solver to
inspect code, edit it, and run public tests. Use an isolated verifier with
hidden tests for the repair reward. Keep training, development, and held-out
program families separate.

Compare ungated and token-gated on-policy self-distillation on top of GRPO. Give
the teacher the reference repair during training only. For the gated student,
compare difficulty-based proposals with proposals rewarded by alignment of the
RL-only or combined student gradient to the same reference gradient. Deliver a
tested end-to-end pilot, reproducible configurations, and checkpoint recovery.
