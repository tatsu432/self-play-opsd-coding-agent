"""Test cloud cleanup without touching AWS or the host shutdown command."""

import json
import os
import subprocess
from pathlib import Path

import pytest

SUPERVISOR = Path(__file__).resolve().parents[1] / "scripts" / "aws_run_and_terminate.sh"


@pytest.mark.parametrize(
    ("failure", "expected_phase", "expected_code"),
    [
        ("none", "completed", 0),
        ("stage", "staging", 17),
        ("timeout", "workload", 124),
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
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == expected_code, result.stderr
    events = event_log.read_text().splitlines()
    assert events[0] == "-P +205"
    assert events[-2:] == ["research/diagnostics/test/status.json", "-P now"]
    assert ("research/diagnostics/test/diagnostics.json" in events) == (
        failure in ("none", "upload")
    )
    actual = json.loads(receipt.read_text())
    assert (actual["phase"], actual["exit_code"]) == (
        expected_phase,
        0 if failure == "upload" else expected_code,
    )
    assert bool(actual["artifact_upload_failed"]) == (failure == "upload")
