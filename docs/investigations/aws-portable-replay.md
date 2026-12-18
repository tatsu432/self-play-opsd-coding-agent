# Portable optimizer replay

The [AWS compatibility pilot](aws-device-pilot.md) supports a paired
exploratory replay on the L40S. Each intervention fixes the original
behavior probabilities, proposal groups, reward and optimizer state
within the same archived batch. The [protocol](mechanism-protocol.md)
defines the full update and the marginal displacement after subtraction of
the shared RL-plus-proposer baseline.

## B seed 2026 at 128 episodes

The run reconstructed all eight task groups, with 32 repair attempts.
The 32 frozen verified-edit probes passed preparation. The table uses
restored AdamW moments and includes the proposer. Probe gain is the
decrease in mean verified-edit cross-entropy from the original state,
in nats per edit token, with equal weight per task.

| Auxiliary intervention | Weighted gradient norm | Marginal displacement norm | Marginal cosine to gated | Full cosine to gated | Probe gain |
|---|---:|---:|---:|---:|---:|
| Gated | 0.002440 | 0.001465 | 1.00000 | 1.00000 | 0.00252183 |
| Norm-matched ungated | 0.002440 | 0.001487 | 0.95848 | 0.99985 | 0.00253621 |
| Fixed attenuation | 0.001864 | 0.001137 | 0.95847 | 0.99979 | 0.00241626 |
| Nominal ungated | 0.007147 | 0.004256 | 0.95172 | 0.99315 | 0.00347539 |
| Amplified gated | 0.007147 | 0.004188 | 0.99392 | 0.99390 | 0.00343275 |
| RL plus proposer baseline | 0 | 0 | | 0.99820 | 0.00202477 |

The norm-matched marginal step differed from the gated step by 29.1% of
the gated marginal norm. The corresponding change in the full update
was 1.75%. The matched ungated step decreased cross-entropy by about
0.0000144 nats per edit token more than the gated step. At the larger
auxiliary magnitude, both directions produced greater probe gain in
this batch. The direction contrast averaged over both magnitudes was
−0.0000285 nats per token for gating. This one batch gives evidence that
the gate changes the marginal update, with little difference in its
measured edit likelihood at matched magnitude.

The run used the frozen action contexts. It measured no new repair
outcomes, shuffled-gate effects or sustained training effects.
Gradient reconstruction took 2,482 seconds and evaluating the paired
updates and probes took 1,051 seconds. Peak Torch allocation was 36.07 GB.
The scope was the prespecified core-only replay on the L40S. The
course results remain on their original H200 lineage.

## Early snapshot replication

Both seed-2026 and seed-2027 snapshots used the same 32 prepared probes.
Each table row compares gated and dynamically norm-matched ungated
updates on one archived batch, with restored moments and the proposer.

| Seed | Attempted episodes at checkpoint | Repairs in successor | Marginal cosine | Marginal relative difference | Full cosine | Gated minus matched ungated probe gain |
|---|---:|---:|---:|---:|---:|---:|
| 2026 | 128 | 32 | 0.95848 | 29.08% | 0.99985 | −0.00001438 |
| 2027 | 128 | 20 | 0.95232 | 31.36% | 0.99934 | −0.00002137 |

Both batches show appreciable directional differences in the marginal
auxiliary displacement and small differences in edit likelihood after
norm matching. Amplifying gated or using nominal ungated increased the
gain in both early batches. For seed 2027, the respective gains were
0.00642485 and 0.00646892 versus 0.00498975 for gated and 0.00501113
for matched ungated. The second replay spent 1,234 seconds reconstructing
gradients and 1,054 seconds evaluating paired updates and probes. These
two batches reuse the same probe tasks and support a descriptive result.

Regenerate the aggregate table with
`PYTHONPATH=src python scripts/summarize_portable_replay.py`.
Pass `--snapshot RESULT_DIR MANIFEST` for each private replay. The script
checks the frozen result identity, snapshot, device evidence and prepared
probe digests, then emits comparable records for the restored optimizer.
