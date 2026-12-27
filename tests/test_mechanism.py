from copy import deepcopy

import pytest
import torch

from selfplay_opsd.mechanism import NOMINAL, PROPOSER, Batch, plus, replay, step
from selfplay_opsd.task19_policy import SharedPolicy
from selfplay_opsd.task19_train import joint_step


def vector(x, y):
    return [torch.tensor([x, y], dtype=torch.float32)]


def policy():
    obj = SharedPolicy.__new__(SharedPolicy)
    obj.parameters = [torch.nn.Parameter(torch.tensor([0.1, -0.5]))]
    obj.named_parameters = [("test", obj.parameters[0])]
    obj.optimizer = torch.optim.AdamW(obj.parameters, lr=0.01, weight_decay=0)
    joint_step(obj, vector(0.2, 1), vector(0, 0), 0, 1)
    return obj


def test_replay():
    obj = policy()
    saved = deepcopy(obj.state())
    batch = Batch(vector(1, 2), vector(3, -2), vector(-1, 0.5), vector(-2, 5), vector(1, -1))
    rows = replay(obj, batch, 0.5)
    assert len(rows) == 28
    assert torch.equal(obj.parameters[0], saved["shared"][0])
    assert obj.optimizer.state_dict()["state"][0]["step"] == 1
    actual = rows[0]
    metrics = joint_step(obj, plus(batch.rl, batch.gated, NOMINAL), batch.proposer, PROPOSER, 0.5)
    assert actual["step"] == metrics
    assert actual["vectors"]["clipped"]["norm"] == pytest.approx(0.5, abs=1e-6)
    assert metrics["joint_clip"]
    assert actual["vectors"]["marginal"]["norm"] > 0
    baseline = [r for r in rows if r["variant"] == "baseline"]
    assert all(r["vectors"]["marginal"]["norm"] == 0 for r in baseline)
    zeros = [r for r in rows if r["variant"] == "zero_adam"]
    assert zeros[0]["step"]["update_norm"] > 0 and zeros[-1]["step"]["update_norm"] == 0


def test_skips_and_restores():
    obj = policy()
    z = vector(0, 0)
    assert not step(obj, z, z, 1, 1)[0]["optimizer_step"]
    batch = Batch(z, z, z, vector(1, 1), vector(1, -1))
    assert all(
        row["status"] == "undefined_match"
        for row in replay(obj, batch, 1)
        if row["variant"] in ("UG", "GU")
    )
    before = obj.version()
    with pytest.raises(ZeroDivisionError):
        replay(obj, batch, 1, lambda: {"bad": 1 / 0})
    assert obj.version() == before and obj.optimizer.state_dict()["state"][0]["step"] == 1


def test_replay_verifies_selected_paired_branches():
    obj = policy()
    before = obj.version()
    batch = Batch(vector(1, 2), vector(3, -2), vector(-1, 0.5), vector(-2, 5), vector(1, -1))

    def verify(name, fresh, proposer):
        if fresh or not proposer or name not in {"GG", "UG"}:
            return []
        return [{"name": name, "policy": obj.version()}]

    rows = replay(obj, batch, 0.5, lambda: {"policy": obj.version()}, verify=verify)
    probes = [row["probe"] for row in rows if row["probe"]["verified_rollouts"]]
    assert [probe["verified_rollouts"][0]["name"] for probe in probes] == ["GG", "UG"]
    assert all(probe["policy"] == probe["verified_rollouts"][0]["policy"] for probe in probes)
    assert obj.version() == before


def test_fixed_data_segment_restores_optimizer_and_cursor(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from replay_fixed_batches import continue_batches

    from selfplay_opsd.core import read_json
    from selfplay_opsd.storage import atomic_json, file_hash

    paths = []
    for i in range(16):
        path = tmp_path / f"{i:06d}.json"
        atomic_json(path, {"policy": f"behavior-{i}"})
        paths.append(path)
    plan = {"arm": "UG", "batches": [{"batch_sha256": file_hash(path)} for path in paths]}
    frozen = {"fixed_data": {"arm": "UG", "batches": 16}}

    def run(obj, output, **segment):
        study = SimpleNamespace(
            policy=obj,
            cfg=SimpleNamespace(grad_clip=0.7),
            zeros=lambda: vector(0, 0),
            student_gradient=lambda group, gated, use_sd: (
                vector(0.1, 0.4),
                vector(1.0, 0.5) if gated else vector(2, 0.8),
                {"ratio": [0.0, 0.9, 1.3], "clipped": 1},
            ),
            proposer_gradient=lambda groups: (vector(0.4, 0.3), 0.0),
        )
        continue_batches(
            study,
            plan,
            paths,
            frozen,
            output,
            lambda: {"policy": obj.version()},
            lambda name, fresh, proposer: [],
            lambda batch: ([[0]], [[0, 1, 2, 3]]),
            **segment,
        )
        return read_json(output / "diagnostics.json")

    uninterrupted = run(policy(), tmp_path / "direct")
    partial = tmp_path / "partial"
    first = run(policy(), partial, stop_after=4)
    assert first["completed_batches"] == 4
    resume = partial / "checkpoints/000004"
    resumed = run(
        policy(),
        tmp_path / "resumed",
        resume=resume,
        resume_sha256=file_hash(resume / "complete.json"),
    )
    assert resumed == uninterrupted
    assert resumed["batches"][15]["policy_denominator"] == "behavior-15"
    assert resumed["batches"][15]["support_exits"] == 1
    atomic_json(paths[5], {"policy": "changed"})
    with pytest.raises(ValueError, match="Archived batch changed"):
        run(
            policy(),
            tmp_path / "changed",
            resume=resume,
            resume_sha256=file_hash(resume / "complete.json"),
        )


def test_portable_training_matches_the_complete_auxiliary_norm(monkeypatch):
    from types import SimpleNamespace

    from selfplay_opsd.portable_study import MatchedUngatedStudy
    from selfplay_opsd.task19_train import norm
    from selfplay_opsd.task21 import Task21Study

    study = MatchedUngatedStudy.__new__(MatchedUngatedStudy)
    study.arm, study.mode = "B", "shared"
    study.cfg = SimpleNamespace(sd_scale=NOMINAL, proposer_scale=PROPOSER)
    study.zeros = lambda: vector(0, 0)
    batches = {"left": [0], "right": [1]}
    gated_gradients = (vector(1, 0), vector(0, 3))
    ungated_gradients = (vector(0, 2), vector(4, 0))
    monkeypatch.setattr(Task21Study, "rollouts", lambda *_args, **_kw: (batches, 0.0))

    def gradient(_study, group, *, gated: bool, use_sd: bool):
        assert use_sd
        signals = {"ratio": [0.9 if gated else 2.0], "clipped": 0, "rl_loss": 0.2}
        rl = vector(1, 2) if gated else vector(9, 9)
        auxiliary = gated_gradients if gated else ungated_gradients
        return rl, auxiliary[group[0]], signals

    monkeypatch.setattr(Task21Study, "student_gradient", gradient)
    study.rollouts({}, distill=True)
    coefficient, proposer = study.loss_scales()
    rl, u, signals = study.student_gradient(batches["left"], gated=True, use_sd=True)
    assert torch.equal(rl[0], vector(1, 2)[0]) and signals["ratio"] == [0.9]
    assert torch.equal(u[0], ungated_gradients[0][0])
    assert coefficient * norm(plus(*ungated_gradients)) == pytest.approx(
        NOMINAL * norm(plus(*gated_gradients))
    )
    assert proposer == PROPOSER


def test_factorial():
    from selfplay_opsd.mechanism import decompose, factorial, shuffled_signal
    from selfplay_opsd.task19_train import norm

    batch = Batch(vector(1, 2), vector(0, 0), vector(1, 1), vector(2, 0), vector(0, 1))
    result = decompose(batch)
    assert result["coefficient"] == pytest.approx(0.5)
    assert result["residual"]["energy_fraction"] == pytest.approx(0.5)
    assert factorial(dict(UU=1, UG=4, GU=2, GG=9)) == dict(direction=3, magnitude=5, interaction=4)
    assert factorial({}) is None
    sizes = {name: k * norm(v) for name, v, k in batch.variants()}
    assert sizes["UG"] == pytest.approx(sizes["GG"])
    assert sizes["GU"] == pytest.approx(sizes["UU"])
    gaps = torch.tensor([-9.0, -1.0, 1.0, 10.0], requires_grad=True)
    for seed in range(5):
        signal = shuffled_signal(gaps, torch.Generator().manual_seed(seed))
        assert not signal.requires_grad
        torch.testing.assert_close(
            (signal / gaps.clamp(-5, 5)).sort().values, gaps.sigmoid().sort().values
        )


def test_rlsd():
    from selfplay_opsd.mechanism import rlsd_advantage

    gap = torch.tensor([-1e20, 0, 1e20], requires_grad=True)
    for sign in (-1.0, 1.0):
        values = rlsd_advantage(sign, gap, 0)
        assert not values.requires_grad
        torch.testing.assert_close(values, torch.tensor([sign - 0.1, sign, sign + 0.1]))
        torch.testing.assert_close(rlsd_advantage(sign, gap, 25), (values + sign) / 2)
        assert (rlsd_advantage(sign, gap, 50) == sign).all()
    assert torch.count_nonzero(rlsd_advantage(0.0, gap, 0)) == 0


def test_functional_kl():
    from types import SimpleNamespace

    from selfplay_opsd.functional import divergence

    obj = SimpleNamespace(base=SimpleNamespace(lm_head=torch.nn.Identity()), device="cpu")
    x, y = torch.tensor([[1.0, -1.0]]), torch.tensor([[-1.0, 1.0]])
    assert divergence(obj, [x], [x]) == 0
    value = divergence(obj, [x], [y])
    assert value > 0
    assert divergence(obj, [x.repeat(3, 1), x], [y.repeat(3, 1), x]) == pytest.approx(value / 2)


def test_full_factorial_with_saturation():
    from selfplay_opsd.mechanism import scale

    obj = policy()
    g = vector(0.8, -1)
    batch = Batch(
        vector(0.5, 0),
        vector(0, 0.5),
        g,
        vector(1, 0.5),
        vector(0, 1),
        shuffled=tuple(scale(g, i + 1.0) for i in range(5)),
        rlsd=vector(0.46, 0),
        gated_by_success={4: g},
    )
    rows = replay(obj, batch, 0.1, lambda: {"value": obj.version()})
    paired = {r["variant"]: r for r in rows if r["proposer"] and not r["fresh"]}
    assert paired["omit_4"]["probe"] == paired["baseline"]["probe"]
    assert paired["RLSD"]["vectors"]["raw"]["norm"] == pytest.approx(0.04)
    for i in range(5):
        assert paired[f"shuffle{i}"]["vectors"]["weighted"]["norm"] == pytest.approx(
            paired["GG"]["vectors"]["weighted"]["norm"]
        )


def test_device_pilot_isolated_resume(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from device_pilot import check_device, compare, roundtrip

    from selfplay_opsd.task25 import RUNTIME_KEYS

    original = dict.fromkeys(RUNTIME_KEYS, "frozen") | {"device": "NVIDIA H200"}
    observed = original | {"device": "NVIDIA H100 80GB HBM3"}
    check_device(original, observed)
    blackwell = original | {"device": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}
    check_device(original, blackwell, "rtx-pro-6000")
    check_device(original, original | {"device": "NVIDIA L40S"}, "l40s")
    with pytest.raises(ValueError, match="H100"):
        check_device(original, blackwell)
    with pytest.raises(ValueError, match="packages"):
        check_device(original, observed | {"packages": "changed"})
    with pytest.raises(ValueError, match="H100"):
        check_device(original, original)
    assert compare([1.0, 1.0, 1.0], 1.0)["within_repeat_range"]
    assert not compare([1.0, 1.0, 1.0], 1.000001)["within_repeat_range"]
    with pytest.raises(ValueError):
        compare([1.0, float("nan"), 1.0], 1.0)
    obj = policy()
    report = roundtrip(obj, tmp_path, "unit-test")
    assert report["next_snapshot"] == obj.version()
    assert report["next_zero_step"] > 0


def test_portable_replay_requires_completed_matching_diagnostic(tmp_path, monkeypatch):
    from argparse import Namespace
    from pathlib import Path

    from selfplay_opsd.core import digest
    from selfplay_opsd.storage import atomic_json, file_hash
    from selfplay_opsd.task25 import RUNTIME_KEYS

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from replay_batch import runtime_receipt

    historical = dict.fromkeys(RUNTIME_KEYS, "pinned") | {"device": "NVIDIA H200"}
    runtime = historical | {"device": "NVIDIA L40S"}
    opts = Namespace(device_evidence=None, device_evidence_sha256=None)
    assert runtime_receipt(opts, historical, historical)["mode"] == "historical"
    with pytest.raises(ValueError, match="Historical runtime mismatch"):
        runtime_receipt(opts, historical, runtime)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    inputs = {
        "purpose": "device-compatibility-only",
        "execution": runtime,
        "original_execution": historical,
        "target": "l40s",
        "cuda": torch.version.cuda,
        "compute_capability": [8, 9],
    }
    identity = digest(inputs)
    atomic_json(
        tmp_path / "frozen.json",
        {"identity": identity, "inputs": inputs, "isolation": {"ready": True}},
    )
    record = {
        "identity": identity,
        "snapshot": "same-as-other-repeats",
        "metrics": {"optimizer_step": True, "support_exits": 0, "joint_clip": False},
    }
    for index in range(3):
        atomic_json(tmp_path / f"repeat-{index}.json", record)
    atomic_json(
        tmp_path / "diagnostic.json",
        {
            "identity": identity,
            "roundtrip": {"marker_sha256": "checkpoint"},
            "comparisons": {
                "support_exits": {"archived": 0, "repeats": [0, 0, 0]},
                "joint_clip": {"archived": False, "repeats": [False, False, False]},
                "update_norm": {"absolute_error": 1e-6},
            },
        },
    )
    opts.device_evidence = tmp_path
    opts.device_evidence_sha256 = file_hash(tmp_path / "diagnostic.json")
    assert runtime_receipt(opts, historical, runtime)["mode"] == "portable_exploratory"
    different = record | {"snapshot": "different-device-state"}
    atomic_json(tmp_path / "repeat-1.json", different)
    with pytest.raises(ValueError, match="did not reproduce the adapter"):
        runtime_receipt(opts, historical, runtime)


def test_full_replay_gradients_share_scores_and_keep_saturated_rlsd_zero(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from selfplay_opsd.task19_train import Study

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from replay_batch import extra_gradients

    obj = policy()
    score_calls = []

    def score(prompt, ids, *_args, **_kwargs):
        score_calls.append(prompt)
        value = obj.parameters[0] + prompt / 10
        return value, value.square()

    obj.score = score
    study = Study.__new__(Study)
    study.policy = obj
    study.snapshot = "fixed"
    study.cfg = SimpleNamespace(
        clip=0.2, episode=SimpleNamespace(max_generated_tokens=2), cached_rollout=False
    )
    repairs = [
        SimpleNamespace(
            success=i == 0,
            turns=[
                SimpleNamespace(
                    prompt=i,
                    ids=[1, 2],
                    logps=[0.1 + i / 10, -0.5 + i / 10],
                    teacher_logps=[-0.1, -3.0],
                    frozen_student_logps=[-2.3, -0.2],
                )
            ],
        )
        for i in range(4)
    ]
    shuffles, rlsd = extra_gradients(study, [repairs])
    assert score_calls == [0, 1, 2, 3]
    assert len(shuffles) == 5 and torch.isfinite(rlsd[0]).all()
    assert torch.count_nonzero(rlsd[0]) > 0
    for repair in repairs:
        repair.success = True
    saturated_shuffles, saturated_rlsd = extra_gradients(study, [repairs])
    assert torch.count_nonzero(saturated_rlsd[0]) == 0
    for original, saturated in zip(shuffles, saturated_shuffles, strict=True):
        torch.testing.assert_close(original[0], saturated[0])


def test_fixed_replay_summary_requires_matching_behavior_sequence(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from summarize_fixed_replay import summarize

    from selfplay_opsd.core import digest
    from selfplay_opsd.storage import atomic_json, file_hash

    def cell(arm, denominator, gain):
        directory = tmp_path / arm
        directory.mkdir(exist_ok=True)
        plan = directory / "plan.json"
        atomic_json(
            plan,
            {"anchor": "anchor", "arm": arm, "batches": [{"iteration": i} for i in range(1, 5)]},
        )
        frozen = {
            "manifest": "anchor",
            "runtime": {"device": "L40S"},
            "fixed_data": {"arm": arm, "batches": 4, "plan_sha256": file_hash(plan)},
        }
        atomic_json(directory / "frozen.json", frozen)
        atomic_json(
            directory / "diagnostics.json",
            {
                "identity": digest(frozen),
                "arm": arm,
                "completed_batches": 4,
                "batches": [
                    {
                        "cursor": i,
                        "policy_denominator": denominator,
                        "archived_attempts": 4,
                        "active_student_ratio_count": 6,
                        "support_exits": 1,
                        "clipped_ratio_count": 2,
                        "step": {"optimizer_step": True},
                    }
                    for i in range(1, 5)
                ],
                "milestones": {
                    key: {
                        "utility": value,
                        "reference_utility": 0.0,
                        "edit_forward_kl": 0.0,
                        "verified_rollouts": [],
                    }
                    for key, value in {"0": 0.0, "4": gain}.items()
                },
            },
        )
        return directory, plan

    gated = cell("GG", "behavior", 0.002)
    ungated = cell("UG", "behavior", 0.003)
    report = summarize(*gated, *ungated)
    assert report["archived_attempts"] == 16
    assert report["arms"]["GG"]["support_exit_fraction"] == pytest.approx(1 / 6)
    assert report["milestones"]["4"]["gated_minus_ungated_ce_gain"] == pytest.approx(-0.001)
    ungated = cell("UG", "other-behavior", 0.003)
    with pytest.raises(ValueError, match="behavior sequence"):
        summarize(*gated, *ungated)


def test_verifier_progress_pins_snapshot_inputs_and_sampling_seed(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from replay_batch import load_verifier_progress

    from selfplay_opsd.core import digest
    from selfplay_opsd.storage import atomic_json, file_hash

    frozen = {
        "manifest": "snapshot",
        "verification_seeds": {"a": 31, "b": 32},
        "verifier_selection": {"variants": ["GG", "UG"]},
    }
    progress = {
        "identity": digest(frozen),
        "branches": {
            "GG": {
                "snapshot": "updated-adapter",
                "attempts": {"a": {"task": "a", "family": "fa", "seed": 31, "success": True}},
            },
        },
    }
    path = tmp_path / "progress.json"
    families = {"a": "fa", "b": "fb"}
    atomic_json(path, progress)
    recorded_hash = file_hash(path)
    assert load_verifier_progress(path, recorded_hash, frozen, families) == progress
    with pytest.raises(ValueError, match="different frozen inputs"):
        load_verifier_progress(path, recorded_hash, frozen | {"manifest": "another"}, families)
    progress["branches"]["GG"]["attempts"]["a"]["seed"] = 32
    atomic_json(path, progress)
    with pytest.raises(ValueError, match="checksum differs"):
        load_verifier_progress(path, recorded_hash, frozen, families)
    with pytest.raises(ValueError, match="different task, family, or seed"):
        load_verifier_progress(path, file_hash(path), frozen, families)


def test_online_segment_keeps_full_batch_and_stops_at_boundaries(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_portable_online import advance_segment

    committed = []
    study = SimpleNamespace(
        episodes=124,
        iteration=0,
        empty_batches=0,
        cfg=SimpleNamespace(milestones=lambda: [64, 128, 256, 384, 512]),
        student_group_size=4,
    )

    def update(maximum_tasks, references):
        assert not references
        study.episodes += min(maximum_tasks, 8) * study.student_group_size
        study.iteration += 1
        return maximum_tasks

    study.update = update
    advance_segment(study, 5, lambda: len(committed) == 2, committed.append)
    assert committed == [1, 32]
    assert study.episodes == 160
    study.episodes = 508
    advance_segment(study, 5, lambda: False, committed.append)
    assert committed == [1, 32, 1]
    assert study.episodes == 512


def test_online_panel_requires_exact_paired_endpoint(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from evaluate_independent_panel import portable_endpoint
    from run_portable_online import STUDY

    from selfplay_opsd.storage import CheckpointManager, atomic_json, file_hash
    from selfplay_opsd.task25 import RUNTIME_KEYS

    protocol = tmp_path / "study.json"
    atomic_json(
        protocol,
        {
            "study": STUDY,
            "endpoint": 512,
            "training_seeds": [2026],
            "objectives": ["B", "UG"],
            "inference_seed": 36001,
            "evaluation_tasks": 200,
            "evaluation_budget": "original",
        },
    )
    path = tmp_path / "checkpoint"
    path.mkdir()
    marker = path / "complete.json"
    atomic_json(marker, {})
    args = SimpleNamespace(
        root=tmp_path,
        online_checkpoint=path.name,
        online_checkpoint_sha256=file_hash(marker),
        online_protocol=protocol,
        online_protocol_sha256=file_hash(protocol),
        inference_seed=36001,
    )
    cfg = SimpleNamespace(
        seed=2026, model_copy=lambda update: SimpleNamespace(science=update["study"])
    )
    runtime = dict.fromkeys(RUNTIME_KEYS, "portable")
    record = {
        "episodes": 512,
        "identity": {
            "study": STUDY,
            "science": STUDY,
            "arm": "B",
            "initial": "starting-adapter",
            "execution": runtime
            | {
                "objective": "UG",
                "anchor": "anchor-manifest",
                "online_protocol_sha256": args.online_protocol_sha256,
            },
        },
    }
    monkeypatch.setattr(CheckpointManager, "load", lambda path: ({}, record))
    inputs = (
        args,
        {"identity_sha256": "anchor-manifest"},
        cfg,
        runtime,
        {"snapshot": "starting-adapter"},
    )
    assert portable_endpoint(*inputs)[3]["method"] == "UG"
    args.inference_seed = 36002
    with pytest.raises(ValueError, match="frozen evaluation protocol"):
        portable_endpoint(*inputs)
    args.inference_seed = 36001
    record["episodes"] = 508
    with pytest.raises(ValueError, match="frozen online study"):
        portable_endpoint(*inputs)


def test_online_trace_archive_contains_each_verified_committed_batch(tmp_path, monkeypatch):
    import tarfile
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from archive_online_traces import archive

    from selfplay_opsd.storage import atomic_json, file_hash

    source = tmp_path / "output"
    identity = {"study": "paired-online"}
    metrics = [{"batch_episodes": 20}, {"batch_episodes": 32}]
    atomic_json(source / "frozen.json", {"study_identity": identity})
    atomic_json(
        source / "diagnostics.json", {"start_iteration": 3, "iteration": 5, "updates": metrics}
    )
    for iteration, values in enumerate(metrics, start=4):
        name = f"{iteration:06d}.json"
        batch = source / "training" / "batches" / name
        atomic_json(batch, {"policy": str(iteration)})
        atomic_json(
            source / "training" / "iterations" / name,
            {
                "identity": identity,
                "iteration": iteration,
                "metrics": values,
                "batch": {"path": name, "sha256": file_hash(batch)},
            },
        )
    target = tmp_path / "traces.tar"
    archive(source, target)
    with tarfile.open(target) as bundle:
        assert bundle.getnames() == [
            "iterations/000004.json",
            "batches/000004.json",
            "iterations/000005.json",
            "batches/000005.json",
        ]
    atomic_json(batch, {"policy": "changed"})
    with pytest.raises(ValueError, match="behavior batch disagree"):
        archive(source, target)


def test_retained_checkpoints_outlive_trainer_pruning(tmp_path, monkeypatch):
    import tarfile
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from retain_portable_checkpoints import publish_commit, retain_commits, stage_archive

    from selfplay_opsd.storage import atomic_json, file_hash

    source = tmp_path / "diagnostics"
    identity = {"study": "paired-online"}
    atomic_json(source / "frozen.json", {"study_identity": identity, "endpoint": 512})
    updates = []
    for iteration, exposure in [(4, 96), (5, 128)]:
        name = f"{iteration:06d}"
        update = {"iteration": iteration, "attempted_episodes": exposure}
        updates.append(update)
        batch = source / "training" / "batches" / f"{name}.json"
        atomic_json(batch, {"policy": name})
        record = dict(
            identity=identity,
            episodes=exposure,
            snapshot=f"snapshot-{iteration}",
            metrics=update,
            batch={"path": batch.name, "sha256": file_hash(batch)},
        )
        checkpoint = source / "training" / "checkpoints" / name
        atomic_json(checkpoint / "metadata.json", record)
        atomic_json(source / "training" / "iterations" / batch.name, record)
        (checkpoint / "state.pt").write_text(name)
        marker = checkpoint / "complete.json"
        atomic_json(marker, {"files": {p.name: file_hash(p) for p in checkpoint.iterdir()}})
        atomic_json(
            source / "diagnostics.json",
            dict(
                start_iteration=3,
                iteration=iteration,
                marker_sha256=file_hash(marker),
                updates=updates,
            ),
        )
        retain_commits(tmp_path, write_progress=True)
        if iteration == 4:
            (checkpoint / "state.pt").unlink()
    target = tmp_path / "retained-checkpoints.tar"
    stage_archive(tmp_path, target)
    with tarfile.open(target) as bundle:
        assert bundle.extractfile("000004/state.pt").read() == b"000004"
        assert bundle.extractfile("000005/trace.json").read()
        assert "000005/state.pt" not in bundle.getnames()

    import base64
    import hashlib
    import json

    import archive_online_traces
    import retain_portable_checkpoints

    def archive_checkpoint(command, **kwargs):
        assert command[-3] == "research/diagnostics/segment-commit-000004"
        atomic_json(Path(command[-2]), {"checkpoint_marker_sha256": command[3]})

    objects = {}

    def s3(operation, *args, **kwargs):
        key = args[args.index("--key") + 1]
        if operation == "put-object":
            content = Path(args[args.index("--body") + 1]).read_bytes()
            objects[key] = (content, args[args.index("--checksum-sha256") + 1])
            return {"VersionId": "verified-version"}
        content, checksum = objects[key]
        assert base64.b64decode(checksum).hex() == hashlib.sha256(content).hexdigest()
        return {
            "VersionId": "verified-version",
            "ChecksumSHA256": checksum,
            "ContentLength": len(content),
            "ServerSideEncryption": "AES256",
        }

    monkeypatch.setattr(retain_portable_checkpoints.subprocess, "run", archive_checkpoint)
    monkeypatch.setattr(archive_online_traces, "s3", s3)
    publish_commit(tmp_path / "retained/000004", "archive", "research/diagnostics/segment")
    backup = json.loads(objects["research/diagnostics/segment-commit-000004/commit.json"][0])
    assert backup["diagnostics"]["episodes"] == 96
    assert len(backup["diagnostics"]["updates"]) == 1
    assert backup["trace"]["version"] == "verified-version"
    (tmp_path / "retained/000004/state.pt").write_text("changed")
    with pytest.raises(ValueError, match="earlier checkpoint payload differs"):
        stage_archive(tmp_path, tmp_path / "corrupt.tar")


def test_saved_activation_recovery_preserves_cpu_gradients(monkeypatch):
    from pathlib import Path

    import torch

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from portable_memory_recovery import SavedActivations

    x = torch.linspace(0.1, 4.0, 64, dtype=torch.float32).reshape(8, 8).requires_grad_()
    weights = torch.linspace(-1.0, 1.0, 64, dtype=torch.float32).reshape(8, 8)

    def objective():
        return (x @ weights).sigmoid().square().sum()

    (expected,) = torch.autograd.grad(objective(), x)
    recovery = SavedActivations()
    with recovery.hooks():
        (actual,) = torch.autograd.grad(objective(), x)
    assert recovery.bytes == 0
    assert torch.equal(actual, expected)
