# Run matched debugging benchmark experiments

Adapt the Precise Debugging Benchmark for Qwen3.5-4B coding-agent self-play.
First run a solver-only pilot on a fixed curriculum and measure progress on a
separate development set. Check that the online proposer supplies valid, diverse
tasks with a mix of repair successes and failures. Once that is established,
compare Dr. GRPO alone with ungated and gated on-policy self-distillation at
matched episode counts.

Qualify gradient-aligned proposer rewards on identical candidates before
starting the proposer-reward comparison. Keep the gated student objective fixed
and compare alignment of the RL-only and combined RL-plus-distillation gradients
with the same reference repair gradient. Report held-out verifier passes,
development curves, and GPU cost by arm and seed.
