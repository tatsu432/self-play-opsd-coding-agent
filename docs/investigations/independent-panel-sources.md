# Source screening for the independent repair panel

The earlier PDB-derived extension qualified 24 single-bug tasks and two
cross-source tasks. These remain development evidence. A panel of at
least 200 additional repair tasks needs a larger pool of source programs.
The benchmark sources below require a match against historical tasks,
independent test qualification and review of the source terms before
releasing any derived fixtures.

| Source | Use in the follow-up |
|---|---|
| [TACO](https://huggingface.co/datasets/BAAI/TACO) | Screen the public test split for source programs with paired fixtures and candidate Python solutions. Its CodeChef, Codewars, HackerRank and HackerEarth rows offer possible sources outside the earlier LiveCodeBench platforms. |
| [CodeContests](https://github.com/google-deepmind/code_contests) | Use its correct and incorrect solutions and public/private fixtures to assess eligibility for repair. Audit upstream contest overlap with TACO and LiveCodeBench first. |
| [APPS](https://github.com/hendrycks/apps) | Consider for a further source pool. Align input/output conventions and audit shared contest problems before combining it with other releases. |
| [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) | Prefer distinct releases for a temporal sensitivity test. The publicly listed lite snapshot still matches the revision used by the course preprocessing, so the inspected snapshot offers no new temporal separation. |

## Static TACO inventory

The pinned Apache-2.0 dataset card and test shard are at revision
`d593ed0a2becbbc952230bb89be09189bf1056dc`. The scan verified the
245,784,461-byte shard with SHA-256
`5d99adc603500c05751aff9f61bed7bbd54a9ad5ea569d108b645346655aae44`.
It counted rows with at least five paired examples and a nonempty Python
AST among the first five published solutions.

| Platform | Interface | Rows passing the static screen |
|---|---|---:|
| Codeforces | Standard input and output | 576 |
| CodeChef | Standard input and output | 275 |
| Codewars | Function call | 53 |
| HackerRank | Standard input and output | 46 |
| HackerEarth | Standard input and output | 41 |
| Total | | 991 of 1,000 |

The 415 rows outside Codeforces are candidates for family audit. The 41
HackerEarth labels need URL provenance because their hostname is absent.
Python syntax and fixture counts establish neither correctness nor usable
test coverage. The public benchmark data may have appeared in base-model
training. Report project-level disjointness separately from pretraining
exposure.

Reproduce with `PYTHONPATH=src python scripts/scan_panel_sources.py`.
It discards the scratch download and retains only the aggregate inventory.
Use `--parquet` to scan a verified existing copy.

## Qualification before policy evaluation

Start with CodeChef and HackerRank because their standard input and output
can use the existing isolated verifier. Check upstream IDs and URLs,
canonicalized statements, normalized reference ASTs and fixture digests
against all historical, diagnostic and already selected families.
Review close matches before freezing the panel. Keep a separate provenance
record for each accepted parent.

Use source-authorized fixtures to test a trusted reference and a distinct
reference when available. Retain the same verifier, output normalization
and program size limits for both sources. Create a single controlled
semantic mutation with a public failure and a hidden failure and verify
that the correct source passes both sets. Use verifier-only screening
before any policy outcomes are inspected. Retain exclusion counts for
invalid fixtures, ambiguous answers, source overlap and failed witness
checks. Use one task per independent family for the primary panel, and
report source-specific results alongside the aggregate.
