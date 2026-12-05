# Task 27 distillation mechanism and horizon

Replay the verified next batches from B at 128 and 384 attempted episodes
for each historical training seed. Preserve the exact behavior log probabilities,
sampled tokens, detached teacher gap and masks for each replay. Compare
nominal gating, nominal ungated OPSD, fixed A′ strength, detached norm-matched
ungated OPSD, and detached norm-controlled shuffled gating. Shuffle weights
within each sampled response turn using the frozen seed. Match to the gated
norm with a 100-fold upper scale bound and an explicit near-zero rule.
Compare weighted gradient geometry and realized clipped AdamW displacement
after restoring the same optimizer state. Report bound hits and actual matches.

After the higher-priority evidence is complete, the matched Control/B/A′
continuation uses both 2026 and 2027 endpoints. Restore the trusted full
checkpoint at 512 attempts, including optimizer, RNG, and curriculum state.
The same fixed-learning-rate run reaches monitoring milestones at 640, 768,
896 and 1,024. The 512-episode monitor remains the historical starting record.
Allow the run only with verified lineage, resource headroom and reproducible
original controls. Confirm the final endpoint with the prespecified evaluations.
