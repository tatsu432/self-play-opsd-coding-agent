# Course submission freeze · 17 December 2026

The annotated [course tag](https://github.com/tatsu432/self-play-opsd-coding-agent/tree/v0.1.0-yale-cpsc5880)
points to `01bb1f88151af79b45a295ec70f7f3781db81d9b`. The release remains a
draft. Preserve all originals, including incomplete seed 2030. No replacement jobs.

## Private recovery test

The ignored research worktree directory `runs/preservation` holds the full
bundle, SHA256SUMS, mirror and submission.json. Keep these private. The
bundle captures reachable refs at freeze time, excluding uncommitted edits
and ignored files. It restores code independently of the GitHub remote.
In a private directory, verify against a separately retained checksum,
then run the following with an unused destination.

```sh
umask 077
shasum -a 256 -c SHA256SUMS
git clone --mirror submission.bundle clean.git
git -C clean.git fsck --full
git clone --branch v0.1.0-yale-cpsc5880 clean.git course
python3.12 "$RESEARCH/scripts/verify_submission.py" submission.bundle clean.git "$RUNS" audit.json
```

The last command also needs the private Tasks 25–28 records. The test
restored all 61 ordinary refs, checked worktree tip objects and verified all
four execution commits as submission ancestors. The 162 distinct scheduler
records sum to 1,554,706 H200-seconds. The inventory covers 778 JSON files
and records checkpoint, dataset, runtime and image identities where available.
Four December 12 PDF candidates were hashed privately. The latest contains
the expected four-seed report. Submission provenance is unconfirmed.

The recorded Qwen3.5-4B runtime used revision
`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` for model and tokenizer, Torch
2.10.0+cu128, Transformers 5.13.0 and PEFT 0.19.1. Consult each checkpoint
identity for image, worker, scientific code and data digests. The local
development lock alone cannot reproduce that runtime. A Git restore
does not verify availability of model states or private rollout traces.
