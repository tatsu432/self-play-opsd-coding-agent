# Representative Codex prompts

These seven prompts are condensed adaptations of instructions used for the
Yale CPSC 5880 self-play coding-agent project. Each describes a different stage
of the work and can be read on its own.

| Prompt | Main sources in the supplied `docs/task/` folder |
| --- | --- |
| [Implement coding-agent self-play](01-implement-self-play.md) | `01-experiment-implementation-spec.md` |
| [Qualify the Yale HPC workflow](02-qualify-yale-hpc.md) | `02-yale-hpc-use-spec.md`, `03-experiment-readiness-spec.md`, `07-fix-ycrc-issue-spec.md`, `08-task-learnability-probe-spec.md`, `09-efficiency-learnability-spec.md`, `10-main-experiment-spec.md` |
| [Diagnose weak training and repair failures](03-diagnose-training-and-repair.md) | `13-diagnosis-spec.md`, `14-fix-spec.md`, `17-repair-interface-spec.md`, `17-objective-comparison-spec.md`, `18-interface-signla-bottleneck-fix-spec.md`, `20-diff-benchmark-spec.md` |
| [Run matched debugging benchmark experiments](04-run-matched-pdb-experiments.md) | `21-pdb-spec.md` (supplied draft), `22-pdb-c-d-spec.md` |
| [Analyze repair accuracy, inference cost, and gating](05-analyze-and-refine-results.md) | `23-finalize-spec.md` and `24-refine-spec.md` (supplied drafts) |
| [Create editable research figures](06-create-editable-research-figures.md) | `24-figures-gen-spec.md` (supplied draft) |
| [Replicate results and test independent generalization](07-replicate-and-test-generalization.md) | `25-refinement-spec.md` (supplied draft covering Tasks 25–28) |

Entries marked “supplied draft” identify filenames from the original working
folder. The adaptations draw on those drafts for their scope.
