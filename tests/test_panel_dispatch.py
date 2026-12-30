from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest

from selfplay_opsd.core import digest
from selfplay_opsd.task24 import evaluation_seed


@pytest.fixture
def dispatcher(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import dispatch_panel

    return dispatch_panel


def test_reservations_and_interruption(dispatcher):
    expected = dict(method="UG", training_seed=2026, runtime={"device": "L40S"})
    records = []
    first = dispatcher.reserve(records, expected, 50)
    assert (first["start"], first["stop"]) == (0, 20)
    assert dispatcher.reserve(records, expected, 50) is None
    with pytest.raises(ValueError, match="Incompatible"):
        dispatcher.reserve(records, expected | {"runtime": {}}, 50)
    first["result"] = dict(seconds=[520] * 13)
    second = dispatcher.reserve(
        records, expected, 50, instance_type="g6e.2xlarge", availability_zone="us-east-1c"
    )
    assert second["start"] == 13 and second["stop"] == 39
    assert second["availability_zone"] == "us-east-1c"
    third = dispatcher.reserve(records, expected, 50)
    assert third["start"] == 39
    second["result"] = dict(seconds=[500] * 5)
    gap = dispatcher.reserve(records, expected, 50)
    assert (gap["start"], gap["stop"]) == (18, 39)
    with pytest.raises(ValueError, match="overlap"):
        dispatcher.reserve([first, first], expected, 50)
    with pytest.raises(ValueError, match="budget"):
        dispatcher.reserve([], expected, 18)
    with pytest.raises(ValueError, match="budget"):
        dispatcher.reserve([first] * 80, expected, 2000)
    assert dispatcher.next_slice(set(range(200)), set(), [], 5000) is None


def test_workshop_timing_reuses_only_compatible_verified_receipts(dispatcher, monkeypatch):
    evaluation = dict(method="UG", panel_sha256="panel", runtime={"device": "L40S"})
    current = evaluation | dict(training_seed=2027, checkpoint_sha256="current", manifest="anchor")
    older = [
        dict(
            expected=evaluation
            | dict(training_seed=seed, checkpoint_sha256=str(seed), manifest="a"),
            instance_type="g6e.2xlarge",
            result=dict(path=f"{seed}", seconds=[seconds] * 20),
        )
        for seed, seconds in ((2026, 570), (2029, 500))
    ]
    monkeypatch.setattr(
        dispatcher,
        "proof",
        lambda path, stem: {"rows": [dict(wall_seconds=570 if path.name == "2026" else 500)] * 20},
    )
    assert dispatcher.workshop_timing_reference(older[:1], current) is None
    assert dispatcher.workshop_timing_reference(older, current | {"panel_sha256": "other"}) is None
    reference = dispatcher.workshop_timing_reference(older, current)
    assert reference == {"training_seeds": [2026, 2029], "p95_seconds": 570}
    records = []
    first = dispatcher.reserve(records, current, 50, timing_reference=reference)
    assert (first["start"], first["stop"]) == (0, 20)
    assert "timing_reference" not in first
    second = dispatcher.reserve(
        records, current, 50, instance_type="g6e.2xlarge", timing_reference=reference
    )
    third = dispatcher.reserve(
        records,
        current,
        50,
        instance_type="g6e.2xlarge",
        availability_zone="us-east-1d",
        timing_reference=reference,
        on_demand_rate=2.24208,
    )
    assert (second["start"], second["stop"], third["start"], third["stop"]) == (20, 44, 44, 68)
    assert second["timing_reference"] == reference
    assert third["market"] == "on-demand" and third["quoted_hourly_usd"] == 2.24208
    assert third["placement"] == "provider-selected"
    ohio_spot = dispatcher.reserve(
        records,
        current,
        50,
        instance_type="g6e.2xlarge",
        availability_zone="us-east-1a",
        timing_reference=reference,
        region="us-east-2",
    )
    assert (ohio_spot["start"], ohio_spot["stop"]) == (68, 92)
    assert ohio_spot["placement"] == "provider-selected" and ohio_spot["region"] == "us-east-2"
    with pytest.raises(ValueError, match="reserved smaller-host zone and rate"):
        dispatcher.reserve(records, current, 50, instance_type="g6e.2xlarge", on_demand_rate=3.01)
    older[1]["result"]["seconds"][0] = 499
    with pytest.raises(ValueError, match="verified receipt"):
        dispatcher.workshop_timing_reference(older, current)


def test_deadlines_and_evidence(dispatcher, tmp_path):
    dispatcher.validate_limits(275, 290, 300, 295, 323)
    for args in [
        (275, 360, 300, 295, 323),
        (275, 250, 300, 295, 323),
        (275, 290, 300, 275, 323),
        (275, 290, 300, 295, 310),
        (275, 290, 300, 295, 324),
    ]:
        with pytest.raises(ValueError):
            dispatcher.validate_limits(*args)
    path = tmp_path / "frozen.json"
    path.write_text("{}")
    proof = dict(
        ChecksumSHA256=base64.b64encode(hashlib.sha256(b"{}").digest()).decode(),
        VersionId="v1",
        ServerSideEncryption="AES256",
    )
    (tmp_path / "frozen-proof.json").write_text(json.dumps(proof))
    assert dispatcher.proof(tmp_path, "frozen") == {}
    path.write_text('{"changed":true}')
    with pytest.raises(ValueError):
        dispatcher.proof(tmp_path, "frozen")


def test_bootstrap_failure_counts_as_allocation_and_reopens_offsets(
    dispatcher, tmp_path, monkeypatch
):
    import archive_online_traces

    expected = {"training_seed": 2029, "method": "B"}
    records = []
    first = dispatcher.reserve(records, expected, 50)
    run = tmp_path / "retained-failure" / "run"
    results = run / "results"
    results.mkdir(parents=True)
    status = dict(phase="bootstrap", exit_code=100, artifact_upload_failed=0)
    status_path = results / "status.json"
    status_path.write_text(json.dumps(status))
    (results / "status-proof.json").write_text(
        json.dumps(
            dict(
                VersionId="version",
                ServerSideEncryption="AES256",
                ChecksumSHA256=base64.b64encode(
                    hashlib.sha256(status_path.read_bytes()).digest()
                ).decode(),
            )
        )
    )
    for name in ("cleaned-at", "cutoff-cleaned"):
        (run / name).touch()
    for name in ("stage-volume-count", "attached-volume-count"):
        (run / name).write_text("0\n")
    prefix = "research/diagnostics/selfplay-panel-b2029-b-i000-20261228000000"
    (run / "identity.json").write_text(json.dumps(dict(bucket="expected", prefix=prefix)))
    (run / "ec2-final-state.json").write_text(json.dumps(dict(State="terminated")))
    listing = dict(
        IsTruncated=False, Versions=[dict(Key=f"{prefix}/status.json", VersionId="version")]
    )
    monkeypatch.setattr(archive_online_traces, "s3", lambda *args, **kwargs: listing)

    listing["Versions"].append(dict(Key=f"{prefix}/progress/001.json", VersionId="unexpected"))
    with pytest.raises(ValueError, match="additional remote evidence"):
        dispatcher.record_bootstrap_failure(tmp_path, results, records, expected)
    listing["Versions"].pop()
    dispatcher.record_bootstrap_failure(tmp_path, results, records, expected)
    assert dispatcher.bootstrap_failure(tmp_path, first)
    retry = dispatcher.reserve(records, expected, 50)
    assert (retry["start"], retry["stop"]) == (0, 20)
    assert len(records) == 2


def test_verify_offset_and_identity(dispatcher):
    expected = {"training_seed": 2026, "runtime": {"device": "L40S"}}
    panel = [
        {
            "task": dict(task_id="one", parent_id="first", split="evaluation"),
            "oracle": {"provenance": {"source": "codechef"}},
        }
    ]
    frozen = dict(identity=expected, start=0, stop=1, tasks=["one"])
    row = dict(
        task="one",
        family="first",
        source="codechef",
        seed=evaluation_seed(2026, 36001, "evaluation", "one"),
        success=False,
        wall_seconds=25.0,
    )
    report = dict(identity=digest(frozen), rows=[row], completed=True)
    assert dispatcher.validate_rows(frozen, report, expected, panel, 0, 1) == [row]
    for key in ("task", "seed", "family", "source", "success", "wall_seconds"):
        with pytest.raises(ValueError):
            dispatcher.validate_rows(
                frozen, report | dict(rows=[row | {key: 0}]), expected, panel, 0, 1
            )


def test_empty_spot_interruption_counts_the_allocation_and_reopens_offsets(
    dispatcher, tmp_path, monkeypatch
):
    import archive_online_traces
    import panel_aws
    from panel_accounting import schedule_measurement

    expected = {"training_seed": 2029, "method": "B"}
    records = []
    first = dispatcher.reserve(records, expected, 50)
    run = tmp_path / "stop" / "run"
    path = run / "results"
    path.mkdir(parents=True)
    for name in ("cleaned-at", "cutoff-cleaned"):
        (run / name).touch()
    for name in ("stage-volume-count", "attached-volume-count"):
        (run / name).write_text("0\n")
    (run / "ec2-final-state.json").write_text('{"State":"terminated"}')
    prefix = "research/diagnostics/selfplay-panel-b2029-b-i000-20261228000000"
    (run / "identity.json").write_text(json.dumps(dict(bucket="study", prefix=prefix)))
    launch = dict(
        InstanceId="instance", SpotInstanceRequestId="spot", LaunchTime="2026-12-28T00:00:00+00:00"
    )
    (run / "launch.json").write_text(json.dumps(dict(Instances=[launch])))
    instance = launch | dict(
        State={"Name": "terminated"},
        StateReason={"Code": "Server.SpotInstanceTermination"},
        StateTransitionReason="Service initiated (2026-12-28 00:07:13 GMT)",
    )
    monkeypatch.setattr(panel_aws, "aws", lambda *args: json.dumps(instance))
    listing = {"IsTruncated": False, "Versions": [{"Key": f"{prefix}/progress/001.json"}]}
    monkeypatch.setattr(archive_online_traces, "s3", lambda *args, **kwargs: listing)
    with pytest.raises(ValueError, match="remote evidence"):
        dispatcher.record_empty_spot_interruption(tmp_path, path, records, expected)

    listing["Versions"].clear()
    dispatcher.record_empty_spot_interruption(tmp_path, path, records, expected)
    assert dispatcher.failure_without_attempts(tmp_path, first)
    accounting = schedule_measurement([first])
    assert accounting["summed_launch_to_receipt_seconds"] == 433
    assert accounting["attempts"] == 0
    assert accounting["allocations"] == 1
    retry = dispatcher.reserve(records, expected, 50)
    assert (retry["start"], retry["stop"]) == (0, 20)


def test_single_seed_pair_needs_every_offset(dispatcher, tmp_path):
    from summarize_independent_panel import compare, load_cells

    def make(method, start, stop, count, device="L40S"):
        folder = tmp_path / f"{method}-{start}-{device}"
        folder.mkdir()
        ident = dict(
            panel_sha256="p",
            qualification_sha256="q",
            budget={},
            runtime=device,
            source_sha256="c",
            method=method,
            training_seed=2026,
            inference_seed=36001,
        )
        frozen = dict(identity=ident, start=start, stop=stop, tasks=list(range(start, stop)))
        rows = [
            dict(
                task=i, family=i, source="source", seed=i, success=i < (60 if method == "B" else 57)
            )
            for i in range(start, start + count)
        ]
        (folder / "frozen.json").write_text(json.dumps(frozen))
        (folder / "diagnostics.json").write_text(
            json.dumps(dict(identity=digest(frozen), rows=rows, completed=start + count == stop))
        )
        return folder

    prefix = make("B", 0, 20, 17)
    suffix = make("B", 17, 200, 183)
    ug = make("UG", 0, 200, 200)
    for paths in (
        [prefix, ug],
        [prefix, prefix, suffix, ug],
        [prefix, suffix, make("UG", 0, 200, 200, "other")],
    ):
        with pytest.raises(ValueError):
            load_cells(paths)
    result = compare(load_cells([prefix, suffix, ug]), "B", "UG")
    assert result["seed_t_interval"] is None and result["crossed_bootstrap_sensitivity"] is None
    assert result["difference_pp"] == pytest.approx(1.5)
    assert result["by_seed"]["2026"]["left_only"] == 3
    assert result["by_source"]["source"]["verified"] == {"B": 60, "UG": 57}


def test_four_seed_analysis_preserves_the_crossed_panel(dispatcher, tmp_path):
    from summarize_independent_panel import compare, load_cells

    def write_cell(seed, arm, verified):
        path = tmp_path / f"{seed}-{arm}"
        path.mkdir()
        identity = dict(
            panel_sha256="p",
            qualification_sha256="q",
            budget={"turns": 8},
            runtime="L40S",
            source_sha256="c",
            method=arm,
            training_seed=seed,
            inference_seed=36001,
            online_protocol_sha256="study",
            checkpoint_episodes=512,
            checkpoint_sha256=f"checkpoint-{seed}-{arm}",
        )
        frozen = dict(identity=identity, start=0, stop=200, tasks=list(range(200)))
        rows = [
            dict(
                task=i,
                family=i,
                source="codechef" if i < 100 else "codeforces",
                seed=evaluation_seed(seed, 36001, "evaluation", str(i)),
                success=i < verified,
            )
            for i in frozen["tasks"]
        ]
        (path / "frozen.json").write_text(json.dumps(frozen))
        (path / "diagnostics.json").write_text(
            json.dumps(dict(identity=digest(frozen), rows=rows, completed=True))
        )
        return path

    seeds = (2026, 2027, 2028, 2029)
    paths = [
        write_cell(seed, arm, verified)
        for seed, gated in zip(seeds, (60, 70, 80, 90), strict=True)
        for arm, verified in (("B", gated), ("UG", 70))
    ]
    result = compare(load_cells(paths), "B", "UG")
    assert result["training_seeds"] == list(seeds)
    assert result["difference_pp"] == pytest.approx(2.5)
    assert result["seed_t_interval"] == pytest.approx([-0.077713, 0.127713], abs=1e-6)
    assert result["crossed_bootstrap_sensitivity"] == pytest.approx([-0.03375, 0.08625])
    assert result["practical_threshold_pp"] == 5
    assert result["by_seed"]["2026"]["right_only"] == 10
    assert result["by_seed"]["2029"]["left_only"] == 20
    assert result["by_seed"]["2029"]["conditional_family_interval"] == pytest.approx([0.06, 0.145])
    assert result["by_source"]["codechef"]["attempts_per_arm"] == 400
    assert result["by_source"]["codechef"]["verified"] == {"B": 300, "UG": 280}
    assert result["by_source"]["codeforces"]["verified"] == {"B": 0, "UG": 0}

    path = paths[-1] / "diagnostics.json"
    mismatched = json.loads(path.read_text())
    mismatched["rows"][199]["seed"] += 1
    path.write_text(json.dumps(mismatched))
    with pytest.raises(ValueError, match="inference seed differs"):
        load_cells(paths)


def test_follower_precredit_budget_and_live_guard(dispatcher, tmp_path, monkeypatch):
    import continue_panel

    (tmp_path / "archive-auth-account").write_text("expected")

    def query(command, *args):
        if command == "sts":
            return "expected"
        if command == "ec2":
            return "0"
        return json.dumps(
            {
                "ResultsByTime": [
                    {
                        "Groups": [
                            {"Metrics": {"UnblendedCost": {"Amount": cost}}}
                            for cost in ("250", "-250")
                        ]
                    }
                ]
            }
        )

    monkeypatch.setattr(continue_panel, "aws", query)
    assert continue_panel.headroom(tmp_path, [{"max_usd": 20}]) == 4230
    registry = tmp_path / "panel-concurrent-benchmarks.json"
    benchmark = tmp_path / "development-benchmark"
    benchmark.mkdir()
    (benchmark / "reservation.json").write_text('{"gpu_max_usd": 11.25}')
    registry.write_text(json.dumps([benchmark.name]))
    assert continue_panel.headroom(tmp_path, [{"max_usd": 20}]) == 4215.75
    with pytest.raises(ValueError, match="duplicate"):
        continue_panel.headroom(tmp_path, [], (benchmark,))
    registry.unlink()
    cell = tmp_path / "online-b2027-B-first"
    run = cell / "gpu"
    run.mkdir(parents=True)
    (cell / "gpu-prepared").write_text(run.name)
    (run / "instance").write_text("training-instance")
    (run / "deadline-verified.json").write_text(
        json.dumps(
            dict(State="ENABLED", Target=dict(Input='{"InstanceIds":["training-instance"]}'))
        )
    )
    training_registry = tmp_path / "panel-concurrent-training.json"
    training_registry.write_text(json.dumps([cell.name]))
    (tmp_path / "online-capped-allocation-plan.json").write_text(
        json.dumps(
            dict(
                training=dict(allocations_max=64, minutes_max=558), spot_bid_ceiling_per_hour_usd=3
            )
        )
    )

    def live_training(command, *args):
        return "training-instance" if command == "ec2" else query(command, *args)

    monkeypatch.setattr(continue_panel, "aws", live_training)
    assert continue_panel.headroom(tmp_path, []) == pytest.approx(4219.1)
    training_registry.unlink()
    panel = tmp_path / "panel-b2027-B-i000"
    panel.mkdir()
    (panel / "t29-reserved").touch()
    (panel / "gpu-prepared").write_text("gpu")
    (panel / "gpu").mkdir()
    (panel / "gpu" / "instance").write_text("training-instance")
    (panel / "gpu" / "deadline-verified.json").write_bytes(
        (run / "deadline-verified.json").read_bytes()
    )
    panel_job = dict(expected=dict(training_seed=2027, method="B"), start=0, stop=20, max_usd=20)
    assert continue_panel.headroom(tmp_path, [panel_job], permit_active_panel=True) == 4230
    with pytest.raises(ValueError, match="Outstanding"):
        continue_panel.headroom(tmp_path, [panel_job])
    monkeypatch.setattr(
        continue_panel, "aws", lambda command, *args: "expected" if command == "sts" else "1"
    )
    with pytest.raises(ValueError, match="Outstanding"):
        continue_panel.headroom(tmp_path, [])

    # Scoped secondary-region benchmarks count toward the same allocation guard.
    registry.write_text(json.dumps([benchmark.name]))
    (benchmark / "reservation.json").write_text('{"region":"us-east-2","gpu_max_usd":11.25}')
    allocation = benchmark / "gpu"
    allocation.mkdir()
    (benchmark / "gpu-prepared").write_text(allocation.name)
    (allocation / "instance").write_text("ohio-benchmark")
    (allocation / "deadline-verified.json").write_text(
        '{"State":"ENABLED","Target":{"Input":"{\\"InstanceIds\\":[\\"ohio-benchmark\\"]}"}}'
    )
    ohio_instances = "ohio-benchmark"

    def both_regions(command, *args):
        if command == "ec2" and "us-east-2" in args:
            return ohio_instances
        return query(command, *args)

    monkeypatch.setattr(continue_panel, "aws", both_regions)
    assert continue_panel.headroom(tmp_path, [{"max_usd": 20}]) == 4215.75
    ohio_instances += "\tunexpected-ohio-instance"
    with pytest.raises(ValueError, match="Outstanding EC2 allocations in us-east-2"):
        continue_panel.headroom(tmp_path, [])


def test_panel_keeps_a_slot_for_staging_training(dispatcher, tmp_path, monkeypatch):
    import continue_panel

    staging = "online-b2027-B-s002"
    running = "online-b2028-B-first"
    (tmp_path / "panel-concurrent-training.json").write_text(json.dumps([staging, running]))
    receipts = tmp_path / "t29/training-reservations"
    receipts.mkdir(parents=True)
    (receipts / f"{staging}.json").write_text('{"spot_vcpus": 8}')
    monkeypatch.setattr(
        continue_panel,
        "cutoff_instance",
        lambda cell: "verified-instance" if cell.name == running else None,
    )
    assert continue_panel.staged_training_vcpus(tmp_path) == 8


def test_yale_training_receipt_preserves_aws_reservation_cap(dispatcher, tmp_path):
    import continue_panel

    cell = "online-b2028-B-first"
    (tmp_path / "panel-concurrent-training.json").write_text(json.dumps([cell]))
    (tmp_path / "online-capped-allocation-plan.json").write_text(
        json.dumps(
            dict(
                training=dict(allocations_max=1, minutes_max=558),
                spot_bid_ceiling_per_hour_usd=3,
                approval_before_credits_usd=5000,
            )
        )
    )
    yale = tmp_path / "online-b2029-UG-s007"
    run = yale / "yale-38699999"
    run.mkdir(parents=True)
    (yale / "gpu-prepared").write_text(run.name)
    (run / "yale-job-id").write_text("38699999\n")

    ids, ceiling = continue_panel.concurrent_training(tmp_path)
    assert ids == set()
    assert ceiling == pytest.approx(30.9)

    receipts = tmp_path / "t29/training-reservations"
    receipts.mkdir(parents=True)
    (receipts / f"{cell}.json").write_text('{"max_usd": 45.12}')
    assert continue_panel.concurrent_training(tmp_path) == (set(), 45.12)

    (run / "launch.json").touch()
    with pytest.raises(ValueError, match="Invalid Yale"):
        continue_panel.concurrent_training(tmp_path)
    (run / "launch.json").unlink()
    (run / "yale-job-id").unlink()
    with pytest.raises(ValueError, match="Training reservation ceiling"):
        continue_panel.concurrent_training(tmp_path)


def test_progress_upload_checksum(dispatcher, monkeypatch, tmp_path):
    import panel_progress

    monkeypatch.chdir(tmp_path)
    (tmp_path / "work").mkdir()
    monkeypatch.setenv("REPLAY_RESULTS_BUCKET", "bucket")
    monkeypatch.setenv("REPLAY_RESULTS_PREFIX", "prefix")
    monkeypatch.setattr(panel_progress.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        panel_progress.subprocess,
        "check_output",
        lambda *args, **kwargs: b'{"VersionId":"1","ChecksumSHA256":"bad"}',
    )
    with pytest.raises(ValueError, match="checksum"):
        panel_progress.publish({"rows": []}, "001.json")


def test_checkpoint_optimizer_and_rng_digest(dispatcher):
    import torch
    from qualify_portable_training import state_digest

    state = {
        "seen": {"a", "b"},
        "optimizer": {0: {"step": torch.tensor(1.0)}},
        "rng": torch.get_rng_state(),
    }
    before = state_digest(state)
    assert state_digest(state | {"seen": {"b", "a"}}) == before
    assert state_digest(state | {"rng": torch.zeros_like(state["rng"])}) != before
    state["optimizer"][0]["step"] += 1
    assert state_digest(state) != before


def test_dual_terminal_and_incremental_verification(dispatcher, monkeypatch, tmp_path):
    import panel_aws

    path = tmp_path / "results"
    path.mkdir()

    def upload(folder, stem, data):
        body = json.dumps(data)
        (folder / f"{stem}.json").write_text(body)
        meta = dict(
            ChecksumSHA256=base64.b64encode(hashlib.sha256(body.encode()).digest()).decode(),
            VersionId="pin",
            ServerSideEncryption="AES256",
        )
        (folder / f"{stem}-proof.json").write_text(json.dumps(meta))

    (tmp_path / "identity.json").write_text(json.dumps(dict(bucket="bucket", prefix="private")))
    frozen = dict(start=0, stop=1, tasks=["a"])
    report = dict(rows=[{"task": "a"}])
    upload(path, "frozen", frozen)
    upload(path, "diagnostics", report)
    data = {"diagnostics": report, "frozen": frozen}

    def fetch(*args):
        body = json.dumps(data)
        Path(args[-1]).write_text(body)
        return json.dumps(
            dict(
                ChecksumSHA256=base64.b64encode(hashlib.sha256(body.encode()).digest()).decode(),
                VersionId="pin",
                ServerSideEncryption="AES256",
            )
        )

    monkeypatch.setattr(panel_aws, "aws", fetch)
    panel_aws.fetch_telemetry(tmp_path)
    data["diagnostics"] = {}
    with pytest.raises(ValueError, match="diverged"):
        panel_aws.fetch_telemetry(tmp_path)


def test_only_the_verified_benchmark_may_run_alongside_the_panel(dispatcher, tmp_path, monkeypatch):
    import continue_panel

    (tmp_path / "archive-auth-account").write_text("expected")
    bench = tmp_path / "bench"
    run = bench / "run"
    run.mkdir(parents=True)
    (bench / "reservation.json").write_text('{"gpu_max_usd":26.25}')
    (bench / "gpu-prepared").write_text("run")
    (run / "instance").write_text("i-one")
    (run / "deadline-verified.json").write_text(
        json.dumps({"State": "ENABLED", "Target": {"Input": '{"InstanceIds":["i-one"]}'}})
    )
    live = "i-one"

    def query(command, *args):
        if command == "sts":
            return "expected"
        if command == "ec2":
            assert "--filters" in args
            return live
        return json.dumps(
            {"ResultsByTime": [{"Groups": [{"Metrics": {"UnblendedCost": {"Amount": "300"}}}]}]}
        )

    monkeypatch.setattr(continue_panel, "aws", query)
    assert continue_panel.headroom(tmp_path, [{"max_usd": 20}], (bench,)) == 4150.75
    live = "i-one i-unexpected"
    with pytest.raises(ValueError, match="Outstanding"):
        continue_panel.headroom(tmp_path, [], (bench,))


def test_smaller_host_places_staged_disk_in_the_same_zone(dispatcher, tmp_path, monkeypatch):
    import panel_aws

    (tmp_path / "spot-g6e.4xlarge-subnet-061877a867d0e0b6e.json").write_text(
        json.dumps({"Instances": [{"VpcId": "vpc-test"}]})
    )
    cell = tmp_path / "cell"
    cell.mkdir()
    transport = """#!/bin/bash
subnet=$(jq -er '.Instances[0].SubnetId' "$old")
vpc=$(jq -er '.Instances[0].VpcId' "$old")
"""
    (cell / "stage-aws.sh").write_text(transport)
    (cell / "gpu-aws.sh").write_text(transport + """jq -e '.AvailabilityZone=="us-east-1b"'\n""")
    monkeypatch.setattr(
        panel_aws,
        "aws",
        lambda *args: json.dumps(
            [{"VpcId": "vpc-test", "SubnetId": "subnet-test", "Zone": "us-east-1d"}]
        ),
    )
    panel_aws.configure_smaller_host_zone(cell, "us-east-1d")
    rendered = {entry.name: entry.read_bytes() for entry in cell.glob("*.sh")}
    panel_aws.configure_smaller_host_zone(cell, "us-east-1d")
    assert {entry.name: entry.read_bytes() for entry in cell.glob("*.sh")} == rendered
    for entry in ("stage-aws.sh", "gpu-aws.sh"):
        assert 'jq -er .SubnetId "$p/target-subnet.json"' in (cell / entry).read_text()
    assert '.AvailabilityZone=="us-east-1d"' in (cell / "gpu-aws.sh").read_text()


def test_provider_selected_launch_verifies_a_portable_stage_before_gpu(
    dispatcher, tmp_path, monkeypatch
):
    import panel_aws

    cell = tmp_path / "panel"
    stage = cell / "stage"
    stage.mkdir(parents=True)
    (stage / "volume").write_text("vol-original\n")
    volume = dict(
        VolumeId="vol-original",
        State="available",
        Encrypted=True,
        Size=35,
        Attachments=[],
        Tags=[{"Key": "Name", "Value": stage.name}],
    )
    snapshot = dict(
        SnapshotId="snap-prepared",
        VolumeId="vol-original",
        State="completed",
        Encrypted=True,
        VolumeSize=35,
    )
    calls = []

    def aws(*args):
        calls.append(args[1])
        if args[1] == "describe-volumes":
            return json.dumps(volume)
        if args[1] == "create-snapshot":
            return snapshot["SnapshotId"]
        return json.dumps(snapshot)

    def shell(command, **kwargs):
        calls.append(command[1])

    monkeypatch.setattr(panel_aws, "aws", aws)
    monkeypatch.setattr(panel_aws.subprocess, "run", shell)
    assert panel_aws.prepare_provider_selected_launch(cell, stage).name == "gpu-aws-flex.sh"
    assert calls == [
        "describe-volumes",
        str(tmp_path / "t29/prepare-flex-workshop-launch.py"),
        "-n",
        "create-snapshot",
        "ec2",
        "describe-snapshots",
    ]
    assert json.loads((cell / "placement-snapshot-verified.json").read_text()) == snapshot
    snapshot["Encrypted"] = False
    with pytest.raises(ValueError, match="Unexpected portable staging snapshot"):
        panel_aws.prepare_provider_selected_launch(cell, stage)


def test_panel_headroom_reconciles_the_region_of_each_scoped_instance(
    dispatcher, tmp_path, monkeypatch
):
    import continue_panel

    (tmp_path / "archive-auth-account").write_text("expected")
    cell = tmp_path / "panel-b2027-B-i020"
    cell.mkdir()
    (cell / "t29-reserved").touch()
    job = dict(
        expected=dict(training_seed=2027, method="B"),
        start=20,
        stop=43,
        max_usd=19.15,
        region="us-east-2",
    )
    monkeypatch.setattr(continue_panel, "cutoff_instance", lambda _: "i-ohio")
    monkeypatch.setattr(continue_panel, "staging_instance", lambda _: "i-virginia-stage")
    active = {"us-east-1": "i-virginia-stage", "us-east-2": "i-ohio"}

    def aws(command, *args):
        if command == "sts":
            return "expected"
        if command == "ec2":
            return active[args[args.index("--region") + 1]]
        return json.dumps({"ResultsByTime": [{"Groups": []}]})

    monkeypatch.setattr(continue_panel, "aws", aws)
    assert continue_panel.headroom(tmp_path, [job], permit_active_panel=True) == 4480.85
    active["us-east-2"] = "i-ohio i-unreserved"
    with pytest.raises(ValueError, match="Outstanding EC2 allocations in us-east-2"):
        continue_panel.headroom(tmp_path, [job], permit_active_panel=True)


def test_scaling_uses_token_throughput_and_spot_vcpu_headroom(dispatcher, monkeypatch):
    import continue_panel

    baseline = [{"tokens": 1000, "timings": {"generation": 60}}] * 15
    trial = [{"tokens": 2000, "timings": {"generation": 123}}] * 10
    jobs = [
        {"result": {"path": "baseline"}},
        {"result": {"path": "trial"}, "instance_type": "g6e.2xlarge"},
    ]
    monkeypatch.setattr(
        continue_panel,
        "proof",
        lambda path, stem: {"rows": baseline if path.name == "baseline" else trial},
    )
    assert continue_panel.smaller_host_qualified(jobs)
    trial[0:10] = [{"tokens": 500, "timings": {"generation": 60}}] * 10
    assert not continue_panel.smaller_host_qualified(jobs)

    def query(command, *args):
        if command == "service-quotas":
            return "48.0"
        if args[0] == "describe-instances":
            return '["g6e.2xlarge", "g6e.2xlarge"]'
        return '{"InstanceTypes":[{"InstanceType":"g6e.2xlarge","VCpuInfo":{"DefaultVCpus":8}}]}'

    monkeypatch.setattr(continue_panel, "aws", query)
    assert continue_panel.remaining_spot_vcpus() == 32


def test_panel_headroom_allows_only_registered_benchmark_staging(dispatcher, tmp_path, monkeypatch):
    import continue_panel

    benchmark = tmp_path / "repair-benchmark"
    stage = benchmark / "stage"
    stage.mkdir(parents=True)
    (tmp_path / "archive-auth-account").write_text("authorized-account")
    (benchmark / "reservation.json").write_text('{"gpu_max_usd":7}')
    (benchmark / "stage-pending").write_text("stage")
    (stage / "launch.json").write_text(
        '{"Instances":[{"InstanceType":"t3.small","InstanceId":"registered-stage"}]}'
    )
    running = "registered-stage"

    def query(command, *args):
        if command == "sts":
            return "authorized-account"
        if command == "ec2":
            return running
        return '{"ResultsByTime":[{"Groups":[]}]}'

    monkeypatch.setattr(continue_panel, "aws", query)
    assert continue_panel.headroom(tmp_path, [], (benchmark,)) == 4490
    running = "unregistered-stage"
    with pytest.raises(ValueError, match="Outstanding EC2 allocations"):
        continue_panel.headroom(tmp_path, [], (benchmark,))


def test_model_stage_verifies_hub_bytes_and_weight_index(dispatcher, tmp_path):
    import stage_qwen35_cache

    model = tmp_path / "public-shard"
    model.write_bytes(b"test artifact")
    trusted = dict(lfs=True, size=13, digest=hashlib.sha256(b"test artifact").hexdigest())
    stage_qwen35_cache.verify(model, trusted)
    model.write_bytes(b"oops artifact")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        stage_qwen35_cache.verify(model, trusted)
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map":{"layer":"unexpected.safetensors"}}'
    )
    with pytest.raises(ValueError, match="index"):
        stage_qwen35_cache.check_shards(
            tmp_path, {"model.safetensors-00001-of-00002.safetensors": trusted}
        )


def test_probability_drift_ignores_diverged_prefixes(dispatcher):
    from types import SimpleNamespace

    from benchmark_portable import sample_drift

    old = SimpleNamespace(ids=[1, 2, 3], logps=[-0.5, -0.7, -0.3], stopped=True)
    new = SimpleNamespace(ids=[1, 8, 3, 4], logps=[-0.51, -0.7, -5, -4], stopped=False)
    drift = sample_drift([old], [new])
    assert drift["earliest_token_divergence"] == 1
    assert drift["matched_prefix_tokens"] == 1
    assert drift["matching_token_sequences"] == 0
    assert drift["matching_stop_flags"] == 0
    assert drift["max_abs_logp_delta"] == pytest.approx(0.01)


def test_repair_batch_one_needs_no_concurrency_memory_estimate(dispatcher):
    from benchmark_portable import repair_batch_ready

    assert repair_batch_ready(size=1, cases=3, bytes_per_token=0)
    assert not repair_batch_ready(size=2, cases=3, bytes_per_token=0)
    assert not repair_batch_ready(size=4, cases=3, bytes_per_token=2_000_000)
    assert repair_batch_ready(size=2, cases=3, bytes_per_token=2_000_000)


def test_cpu_prefetch_must_recover_its_staging_time(dispatcher, tmp_path, monkeypatch):
    import continue_panel

    timings = {}
    jobs = []
    for name, prefetched, load in (("download", False, 81), ("prefetch", True, 74)):
        run = tmp_path / name
        progress = run / "progress"
        progress.mkdir(parents=True)
        (progress / "001.json").touch()
        job = dict(
            expected=dict(method="UG"),
            instance_type="g6e.4xlarge",
            prefetch_model=prefetched,
            result=dict(path=str(run / "results"), seconds=[300]),
        )
        jobs.append(job)
        timings[progress] = dict(
            estimated_load_seconds=load, cpu_model_stage=dict(seconds=205) if prefetched else None
        )
    monkeypatch.setattr(continue_panel, "proof", lambda folder, name: timings[folder])
    assert continue_panel.model_prefetch_helps(jobs[:1])
    assert not continue_panel.model_prefetch_helps(jobs)
    timings[tmp_path / "prefetch/progress"]["cpu_model_stage"]["seconds"] = 4
    assert continue_panel.model_prefetch_helps(jobs)


def test_panel_refill_uses_free_vcpus_and_zones(dispatcher, tmp_path, monkeypatch):
    import datetime as dt

    import continue_panel
    from continue_panel import recent_capacity_rejections, refill_panel_slots

    pending = [dict(availability_zone="us-east-1d"), dict(availability_zone="us-east-1a")]
    assert refill_panel_slots(["B"], pending, 8) == [("B", "g6e.2xlarge", "us-east-1c")]
    assert refill_panel_slots(["B"], pending, 0) == []
    assert refill_panel_slots(["B"], [*pending, {}, {}], 24) == []
    now = dt.datetime(2026, 12, 26, 10, tzinfo=dt.UTC)
    failed = dict(prior_zone="us-east-1c", prior_gpu_allocations=0, recorded_at=now.isoformat())
    unavailable = recent_capacity_rejections([dict(capacity_retry=failed)], now)
    assert refill_panel_slots(["B"], pending, 8, unavailable) == [
        ("B", "g6e.2xlarge", "us-east-1b")
    ]
    assert not recent_capacity_rejections(
        [dict(capacity_retry=failed)], now + dt.timedelta(hours=5)
    )
    assert not recent_capacity_rejections(
        [dict(capacity_retry=failed)], now + dt.timedelta(hours=1)
    )
    repeated = failed | {"cooldown_minutes": 90}
    assert recent_capacity_rejections(
        [dict(capacity_retry=repeated)], now + dt.timedelta(hours=1)
    ) == {"us-east-1c"}
    assert not recent_capacity_rejections(
        [dict(capacity_retry=repeated)], now + dt.timedelta(hours=2)
    )
    (tmp_path / "ec2-final-state.json").write_text('{"State":"terminated"}')
    monkeypatch.setattr(
        continue_panel, "launch_and_receipt", lambda path: (now, now + dt.timedelta(minutes=45))
    )
    released = dict(
        availability_zone="us-east-1c",
        instance_type="g6e.2xlarge",
        result=dict(seconds=[13.0], path=str(tmp_path / "results")),
    )
    assert not recent_capacity_rejections(
        [dict(capacity_retry=repeated), released], now + dt.timedelta(hours=1)
    )
    repeated_later = repeated | {"recorded_at": (now + dt.timedelta(minutes=50)).isoformat()}
    assert recent_capacity_rejections(
        [dict(capacity_retry=repeated_later), released], now + dt.timedelta(hours=1)
    ) == {"us-east-1c"}
    first_zone = failed | {"prior_zone": "us-east-1b"}
    assert recent_capacity_rejections(
        [dict(capacity_retry=first_zone)], now + dt.timedelta(hours=1)
    ) == {"us-east-1b"}
    four_running = [
        dict(availability_zone=zone)
        for zone in ("us-east-1c", "us-east-1c", "us-east-1a", "us-east-1d")
    ]
    assert refill_panel_slots(
        ["B", "UG"], four_running, 16, frozenset({"us-east-1b"}), maximum=6
    ) == [("B", "g6e.2xlarge", "us-east-1d"), ("UG", "g6e.2xlarge", "us-east-1a")]
    assert refill_panel_slots(["B"], four_running, 8, maximum=5) == [
        ("B", "g6e.2xlarge", "us-east-1d")
    ]


@pytest.mark.parametrize(
    ("seed", "allocations_used", "expected"),
    [
        (2026, None, {("UG", "us-east-1c"), ("B", "us-east-1a")}),
        (2027, None, {("B", "us-east-1d"), ("UG", "us-east-1c")}),
        (2028, None, {("B", "us-east-1d"), ("UG", "us-east-1a")}),
        (2028, 79, {("B", "us-east-1d")}),
    ],
)
def test_panel_controller_refills_with_two_small_host_slots(
    dispatcher,
    tmp_path,
    monkeypatch,
    seed,
    allocations_used,
    expected,
):
    import datetime as dt
    from threading import Lock

    import continue_panel

    from selfplay_opsd.storage import file_hash

    pause = tmp_path / "aws-compute-paused"
    pause.touch()
    records = [
        dict(
            expected=dict(method=arm, training_seed=2026),
            start=0,
            stop=20,
            result={"seconds": [1] * 20},
        )
        for arm in ("B", "UG")
    ]
    if seed == 2026:
        records.append(
            dict(
                expected=dict(method="B", training_seed=2026),
                start=20,
                stop=40,
                availability_zone="us-east-1d",
            )
        )
    if seed == 2028:
        records.extend(
            dict(
                expected=dict(method=arm, training_seed=seed),
                start=0,
                stop=20,
                result={"seconds": [1] * 20},
            )
            for arm in ("B", "UG")
        )
        records.extend(
            dict(
                expected=dict(method=arm, training_seed=seed),
                start=start,
                stop=start + 20,
                availability_zone=zone,
            )
            for arm, start, zone in (
                ("B", 20, "us-east-1c"),
                ("UG", 20, "us-east-1c"),
                ("B", 40, "us-east-1a"),
                ("UG", 40, "us-east-1d"),
            )
        )
    if allocations_used is not None:
        records.extend([records[0]] * (allocations_used - len(records)))
    (tmp_path / "panel-dispatch.json").write_text(json.dumps(records))
    monkeypatch.setattr(
        continue_panel,
        "verify_history",
        lambda root, jobs, seed: {
            arm: set(range(20 if seed in (2026, 2028) else 0)) for arm in ("B", "UG")
        },
    )
    monkeypatch.setattr(continue_panel, "cutoff_instance", lambda cell: "existing-b")
    monkeypatch.setattr(continue_panel, "smaller_host_qualified", lambda jobs: True)
    monkeypatch.setattr(continue_panel, "remaining_spot_vcpus", lambda: 16)
    monkeypatch.setattr(continue_panel, "headroom", lambda *args, **kwargs: 1500)
    sleep = continue_panel.time.sleep
    monkeypatch.setattr(continue_panel.time, "sleep", lambda seconds: sleep(0.001))
    submitted = []
    lock = Lock()

    def launch(command, *, check):
        assert check
        with lock:
            submitted.append((command[4], command[command.index("--availability-zone") + 1]))
            if len(submitted) == len(expected):
                (tmp_path / "stop-panel").touch()

    monkeypatch.setattr(continue_panel.subprocess, "run", launch)
    continue_panel.run(
        tmp_path,
        dt.datetime.now(dt.UTC) + dt.timedelta(seconds=3),
        file_hash(pause),
        try_smaller_host=True,
        seed=seed,
    )
    assert set(submitted) == expected


def test_workshop_scheduler_refills_across_verified_pairs(dispatcher, tmp_path, monkeypatch):
    import datetime as dt
    from threading import Lock

    import continue_panel

    from selfplay_opsd.storage import file_hash

    pause = tmp_path / "aws-compute-paused"
    pause.touch()
    for seed, arms in [(2027, ("B", "UG")), (2028, ("B", "UG")), (2029, ("B",))]:
        for arm in arms:
            (tmp_path / f"online-b{seed}-{arm}-endpoint").touch()
    records = [
        dict(
            expected=dict(method=arm, training_seed=2027),
            start=0,
            stop=20,
            result={"seconds": [1] * 20},
        )
        for arm in ("B", "UG")
    ]
    records.append(
        dict(
            expected=dict(method="B", training_seed=2027),
            start=20,
            stop=40,
            availability_zone="us-east-1d",
        )
    )
    (tmp_path / "panel-dispatch.json").write_text(json.dumps(records))
    monkeypatch.setattr(
        continue_panel,
        "verify_history",
        lambda root, jobs, seed: {
            arm: set(range(20 if seed == 2027 else 0)) for arm in ("B", "UG")
        },
    )
    monkeypatch.setattr(continue_panel, "cutoff_instance", lambda cell: "existing-b")
    monkeypatch.setattr(continue_panel, "smaller_host_qualified", lambda jobs: True)
    monkeypatch.setattr(continue_panel, "remaining_spot_vcpus", lambda: 32)
    monkeypatch.setattr(continue_panel, "staged_training_vcpus", lambda root: 8)
    monkeypatch.setattr(continue_panel, "headroom", lambda *args, **kwargs: 1500)
    sleep = continue_panel.time.sleep
    monkeypatch.setattr(continue_panel.time, "sleep", lambda seconds: sleep(0.001))
    submitted = []
    lock = Lock()

    def launch(command, *, check):
        assert check
        with lock:
            zone = command[command.index("--availability-zone") + 1]
            submitted.append((command[3], command[4], zone))
            if len(submitted) == 3:
                (tmp_path / "stop-panel").touch()

    monkeypatch.setattr(continue_panel.subprocess, "run", launch)
    continue_panel.run(
        tmp_path,
        dt.datetime.now(dt.UTC) + dt.timedelta(seconds=3),
        file_hash(pause),
        try_smaller_host=True,
        workshop_pairs=True,
    )
    assert set(submitted) == {
        ("2028", "B", "us-east-1c"),
        ("2028", "UG", "us-east-1a"),
        ("2027", "UG", "us-east-1d"),
    }


@pytest.mark.parametrize("on_demand_slots", [0, 4])
def test_workshop_scheduler_refills_before_new_timing_slices_settle(
    dispatcher, tmp_path, monkeypatch, on_demand_slots
):
    import datetime as dt
    from collections import Counter
    from threading import Lock

    import continue_panel

    from selfplay_opsd.storage import file_hash

    pause = tmp_path / "aws-compute-paused"
    pause.touch()
    for seed in (2026, 2029):
        (tmp_path / f"panel-{seed}-summary.json").touch()
    records = [
        dict(
            expected=dict(method=arm, training_seed=2027),
            start=0,
            stop=20,
            availability_zone=zone,
        )
        for arm, zone in (("B", "us-east-1d"), ("UG", "us-east-1c"))
    ]
    (tmp_path / "panel-dispatch.json").write_text(json.dumps(records))
    monkeypatch.setattr(
        continue_panel, "verify_history", lambda root, jobs, seed: {"B": set(), "UG": set()}
    )
    ug_checks = iter([None, "existing-ug"])
    cutoff_checks = []

    def cutoff(cell):
        if "-UG-" in cell.name:
            current = next(ug_checks, "existing-ug")
            cutoff_checks.append(current)
            return current
        return "existing-b"

    monkeypatch.setattr(continue_panel, "cutoff_instance", cutoff)
    monkeypatch.setattr(continue_panel, "smaller_host_qualified", lambda jobs: True)
    monkeypatch.setattr(
        continue_panel, "remaining_spot_vcpus", lambda: 0 if on_demand_slots else 32
    )
    monkeypatch.setattr(continue_panel, "remaining_panel_vcpus", lambda market, *, region: 32)
    monkeypatch.setattr(continue_panel, "on_demand_panel_rate", lambda region: 2.24208)
    monkeypatch.setattr(continue_panel, "staged_training_vcpus", lambda root: 0)
    monkeypatch.setattr(continue_panel, "headroom", lambda *args, **kwargs: 1500)
    sleep = continue_panel.time.sleep
    monkeypatch.setattr(continue_panel.time, "sleep", lambda seconds: sleep(0.001))
    submitted = []
    lock = Lock()

    def launch(command, *, check):
        assert check and "--reuse-completed-workshop-timing" in command
        assert ("--on-demand-rate" in command) == bool(on_demand_slots)
        if on_demand_slots:
            assert command[command.index("--region") + 1] == "us-east-2"
        assert cutoff_checks == [None, "existing-ug"]
        with lock:
            submitted.append(command[4])
            if len(submitted) == 4:
                (tmp_path / "stop-panel").touch()

    monkeypatch.setattr(continue_panel.subprocess, "run", launch)
    continue_panel.run(
        tmp_path,
        dt.datetime.now(dt.UTC) + dt.timedelta(seconds=3),
        file_hash(pause),
        try_smaller_host=True,
        workshop_pairs=True,
        on_demand_slots=on_demand_slots,
        workshop_spot_slots=0 if on_demand_slots else 6,
        on_demand_region="us-east-2" if on_demand_slots else "us-east-1",
    )
    assert Counter(submitted) == {"B": 2, "UG": 2}
