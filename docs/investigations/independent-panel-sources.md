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

## Development feasibility result

A deterministic URL-hash sample used 16 CodeChef and 16 HackerRank parents.
The first pass covered four from each source. The extension used the next
12 from each source without retesting those eight. Both used the pinned
TACO shard and the local isolated Docker worker. The course PDB bundle
provided the initial statement and normalized-reference overlap checks.
This was a development check of verifier yield using executable witnesses.

| Outcome | CodeChef | HackerRank | Total |
|---|---:|---:|---:|
| Two passing references and a detected semantic mutation | 10 | 8 | 18 |
| Insufficient distinct references among the first five | 3 | 3 | 6 |
| Reference disagreement or runtime failure | 2 | 5 | 7 |
| Insufficient exact input/output pairs | 1 | 0 | 1 |

A witness required both passing references and a single structured mutation
with a semantic failure in each of the two fixture splits. A broader
source audit and a separate panel selection are still needed. The 32
inspected parents stay in development and are excluded from the future
primary panel.

Use `scripts/check_panel_feasibility.py --history BUNDLE --output REPORT`
with `PYTHONPATH=src` and a running local verifier. The default selects
the first four URL hashes per source. Use `--skip-per-source 4
--per-source 16` for the extension. Pass `--parquet` to reuse a verified
copy. The script saves aggregate reasons and parent digests, with no raw
solutions or fixtures in the report.

## First provisional panel batch

The next pass excluded all 32 development parents and compared candidate
identities against 820 archived and development records. The audit
deduplicated these to 221 rows and kept statement, reference AST and
hidden-fixture digests. The verifier processed 48 CodeChef and 30
HackerRank parents chosen by URL hash.

| Outcome | CodeChef | HackerRank | Total |
|---|---:|---:|---:|
| Saved executable mutation witness | 24 | 12 | 36 |
| Insufficient distinct references | 5 | 2 | 7 |
| Reference disagreement or runtime failure | 15 | 14 | 29 |
| Insufficient exact input/output pairs | 4 | 0 | 4 |
| No mutation detected in both splits | 0 | 2 | 2 |

The 36 records preserve public examples, hidden tests, reference provenance
and the precise edit in private storage. The exact checks found no
duplicate hidden-fixture digests among the saved records and the audit
inputs. A five-token statement comparison against 221 historical parents
and the other selected candidates found a maximum Jaccard similarity of
0.0713. This is lexical triage. Semantic overlap review, source coverage,
and the final panel freeze remain open. No policy ran on these tasks.

`scripts/qualify_panel_candidates.py` takes the pinned `--parquet`,
the private overlap `--audit`, a new `--output` and a per-source bound.
The previous 32 parent digests remain excluded from the candidate panel.

## Additional source qualification

The remaining TACO CodeChef pool contributed 69 provisional witnesses
from 214 distinct parents. Together with the first batch, the private
pool contains 105 witnesses. The expanded lexical screen compared them
against 221 historical parents and one another. It found no duplicate
hidden fixture digests or parent identities. The largest five-token
Jaccard similarity was 0.1117. Semantic and provenance review remains
necessary before freezing these tasks for evaluation.

APPS offered 1,236 Kattis URLs in the test split. A deterministic
250-parent sample produced zero witnesses. Of those parents, 241 lacked
sufficient distinct stdin and stdout fixtures, and nine had insufficient
distinct Python references. The test streamed a pinned Parquet revision
and retained only private qualification records. Reproduce with
`--apps-kattis` using the same qualifier and audit inputs.
[APPS dataset card](https://huggingface.co/datasets/metr-evals/apps/blob/fe70a641e71706479418ca896227adbb74fefa19/README.md)

## Frozen 200-task panel

The pinned CodeContests validation and test splits contained 282
Codeforces parents. Qualification retained 170 witnesses with two
passing Python references, disjoint published examples and held-out
fixtures, and a single mutation detected in both splits. The source
provides both private and generated fixtures. Run `--code-contests`
with the same qualifier to reproduce the screening.
[CodeContests dataset](https://huggingface.co/datasets/deepmind/code_contests/tree/802411c3010cb00d1b05bad57ca77365a3c699d6)

The combined pool had 275 witnesses. Comparison with 221 historical
parents found no exact reference-family or fixture matches. The statement
screen excluded 12 Codeforces problems in six close pairs, including
easier and harder versions of the same contest problem. The remaining
pool contained 263 tasks. We froze **200 distinct parents** for evaluation,
with **93 CodeChef, 12 HackerRank and 95 Codeforces** selected before running
any policy on them. Codeforces selection used a fixed hash order. The
overlap audit concerns this project's datasets and does not establish
exclusion from model pretraining.

`scripts/freeze_independent_panel.py` takes the private candidate root,
historical PDB repository, prior audited cohort and a new output
directory. A clean rebuild reproduced the audit, panel and receipt
byte for byte. Keep reference programs, exact fixtures and the panel
manifest private. Report results by source as well as in aggregate.

The portable evaluator first uses `scripts/evaluate_independent_panel.py
--qualify` to reproduce all 200 mutation witnesses on the execution
worker. GPU evaluation requires the frozen panel and that worker's pinned
qualification receipt. It uses the Original inference budget and common
task seeds, and can partition the fixed order into bounded evaluation
slices. Attempt counts retain timeouts and failed repairs. Logs record
invalid calls, termination, generated tokens and changes outside the
reference patch.

`scripts/summarize_independent_panel.py` checks full coverage and paired
task and seed identities before pooling slices. It reports paired wins,
seed-level intervals, conditional family intervals, crossed bootstrap
sensitivity and by-source differences. The local checks loaded the real
panel and exercised paired aggregation on constructed outcomes.

## Portable worker qualification

The CPU-only portable verifier reproduced **196 of 200** witnesses in the
first frozen panel. Two CodeChef and two Codeforces tasks failed that
qualification. Before any policy evaluation, we removed those four
parents and took the next four eligible reserves in the frozen hash order.
All four reserves came from Codeforces. The revised panel contains **91
CodeChef, 12 HackerRank and 97 Codeforces** tasks. The first panel and its
qualification receipt remain archived.

The evaluator reused the 196 successful qualifications after verifying
the prior panel hash, the prior receipt, equality of the task and oracle
records, and the portable worker identity. The four new cases passed on
the same worker. The revised panel's 200-case receipt and terminal status
were verified against versioned S3 checksums. The CPU instance and both
temporary disks were deleted. The revised panel is available for policy
evaluation, and no policy has run on it.
