import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from saturation import recount


def test_saturation_preserves_truncations_and_repeated_slots():
    row = {
        "task": "x",
        "alignment": {
            "paired": {
                "C": {"near_zero": True, "candidate_norm": 0},
                "D": {"near_zero": False},
                "rl_norm": 0,
                "successes": 0,
                "rollouts": 4,
            }
        },
    }
    batch = {
        "repairs": {"x": [{"success": False, "failure": "truncation"}] * 4},
        "proposals": [[row, row], [row]],
    }
    counts = recount(batch)
    assert counts[0]["groups"] == 2 and counts[0]["truncated"] == 8
    assert counts[0]["C_near_zero"] == 2 and counts[0]["D_near_zero"] == 0
    batch["repairs"]["x"].pop()
    with pytest.raises(ValueError, match="disagree"):
        recount(batch)
