"""Test cloud cleanup without touching AWS or the host shutdown command."""

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

SUPERVISOR = Path(__file__).resolve().parents[1] / "scripts" / "aws_run_and_terminate.sh"


@pytest.mark.parametrize(
    ("failure", "expected_phase", "expected_code"),
    [
        ("none", "completed", 0),
        ("termination-api", "completed", 0),
        ("stage", "staging", 17),
        ("timeout", "workload", 124),
        ("verifier-progress", "workload", 124),
        ("missing", "workload", 1),
        ("upload", "completed", 74),
    ],
)
def test_terminates_without_a_connected_client(tmp_path, failure, expected_phase, expected_code):
    tools = tmp_path / "bin"
    tools.mkdir()
    event_log = tmp_path / "events"
    receipt = tmp_path / "receipt"
    launch = tmp_path / "launch"
    launch.mkdir()

    def stub(name, program):
        path = tools / name
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + program)
        path.chmod(0o700)

    stub("shutdown", 'printf "%s\\n" "$*" >> "$EVENT_LOG"\n')
    stub("runuser", 'shift 3\nexec "$@"\n')
    stub("timeout", 'shift 3\nexec "$@"\n')
    stub(
        "aws",
        """
if [[ $1 == ec2 ]]; then
    printf '%s\n' "$*" >> "$EVENT_LOG"
    if [[ "$FAILURE" == termination-api ]]; then exit 43; fi
    exit 0
fi
while [[ $# != 0 ]]; do
    case "$1" in
        --body) body=$2; shift ;;
        --key) key=$2; shift ;;
    esac
    shift
done
printf "%s\\n" "$key" >> "$EVENT_LOG"
if [[ "$key" == */diagnostics.json && "$FAILURE" == upload ]]; then exit 42; fi
if [[ "$key" == */status.json ]]; then cp "$body" "$RECEIPT"; fi
""",
    )
    (launch / "stage.sh").write_text('if [[ "$FAILURE" == stage ]]; then exit 17; fi\n')
    (launch / "run.sh").write_text("""
if [[ "$FAILURE" == timeout ]]; then exit 124; fi
if [[ "$FAILURE" == missing ]]; then exit 0; fi
mkdir output
if [[ "$FAILURE" == verifier-progress ]]; then
    printf '{}\\n' > output/verifier-progress.json
    exit 124
fi
printf '{}\\n' > output/frozen.json
printf '{}\\n' > output/diagnostics.json
""")
    result = subprocess.run(
        [
            "bash",
            str(SUPERVISOR),
            str(launch),
            "workload",
            "20",
            "180",
            "bucket",
            "research/diagnostics/test",
        ],
        env=os.environ
        | {
            "PATH": str(tools) + os.pathsep + os.environ["PATH"],
            "EVENT_LOG": str(event_log),
            "RECEIPT": str(receipt),
            "FAILURE": failure,
            "AWS_REGION": "us-east-1",
            "SELFPLAY_TERMINATE_INSTANCE_ID": "i-00000000000000001",
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == expected_code, result.stderr
    events = event_log.read_text().splitlines()
    assert events[0] == "-P +205"
    assert events[-3] == "research/diagnostics/test/status.json"
    assert events[-2].startswith(
        "ec2 terminate-instances --region us-east-1 --instance-ids i-00000000000000001"
    )
    assert events[-1] == "-P now"
    assert ("research/diagnostics/test/diagnostics.json" in events) == (
        failure in ("none", "upload", "termination-api")
    )
    assert ("research/diagnostics/test/verifier-progress.json" in events) == (
        failure == "verifier-progress"
    )
    actual = json.loads(receipt.read_text())
    assert (actual["phase"], actual["exit_code"]) == (
        expected_phase,
        0 if failure == "upload" else expected_code,
    )
    assert bool(actual["artifact_upload_failed"]) == (failure == "upload")


@pytest.mark.skipif(shutil.which("jq") is None, reason="The AWS archive script uses jq")
def test_checkpoint_archive_carries_verified_committed_batch(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    batch = tmp_path / "000004.json"
    batch.write_text('{"repairs":{}}')
    state = checkpoint / "state.pt"
    state.write_bytes(b"synthetic state")

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    metadata = checkpoint / "metadata.json"
    metadata.write_text(json.dumps({"batch": {"path": batch.name, "sha256": sha(batch)}}))
    marker = checkpoint / "complete.json"
    marker.write_text(json.dumps({"files": {metadata.name: sha(metadata), state.name: sha(state)}}))
    archive_dir = tmp_path / "work"
    archive_dir.mkdir()
    receipt = archive_dir / "receipt.json"
    captured = tmp_path / "uploaded.tar"

    for name, source in {
        "timeout": 'shift 3\nexec "$@"',
        "aws": """
if [[ $2 == put-object ]]; then
    while [[ $# != 0 ]]; do
        case "$1" in
            --body) cp "$2" "$CAPTURED"; shift ;;
            --checksum-sha256) printf '%s' "$2" > "$CAPTURED.sha"; shift ;;
        esac
        shift
    done
    printf '{"VersionId":"exact-version"}'
else
    printf '{"VersionId":"exact-version","ContentLength":%s,"ChecksumSHA256":"%s","ServerSideEncryption":"AES256"}' \\
        "$(wc -c < "$CAPTURED")" "$(cat "$CAPTURED.sha")"
fi
""",
    }.items():
        stub = tmp_path / name
        stub.write_text("#!/usr/bin/env bash\nset -eu\n" + source)
        stub.chmod(0o700)

    args = [
        "bash",
        str(SUPERVISOR.with_name("archive_replay_checkpoint.sh")),
        str(checkpoint.relative_to(tmp_path)),
        sha(marker),
        "test-bucket",
        "research/diagnostics/qualification",
        str(receipt.relative_to(tmp_path)),
        str(batch.relative_to(tmp_path)),
    ]
    env = os.environ | {
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "CAPTURED": str(captured),
    }
    subprocess.run(args, cwd=tmp_path, env=env, timeout=10, check=True)
    assert json.loads(receipt.read_text())["batch"] == {"path": batch.name, "sha256": sha(batch)}
    with tarfile.open(captured) as archive:
        assert archive.getnames() == [marker.name, metadata.name, state.name, batch.name]
        with archive.extractfile(batch.name) as entry:
            assert entry.read() == batch.read_bytes()

    receipt.unlink()
    captured.unlink()
    batch.write_text('{"tampered":true}')
    failed = subprocess.run(args, cwd=tmp_path, env=env, timeout=10, capture_output=True, text=True)
    assert failed.returncode
    assert "Committed trajectory checksum differs" in failed.stderr
    assert not captured.exists()
