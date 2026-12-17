import hashlib
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import recovery_archive as archive
from recovery_direct import composite
from recovery_inventory import reconcile
from recovery_sender import checksum


def test_review_restore_and_corruption(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    rows = []
    for key, data in (("one", b"same"), ("two", b"same"), ("three", b"different")):
        (root / key).write_bytes(data)
        rows.append({"path": key, "sha256": archive.sha(root / key), "approved": True})
    base = tmp_path / "shards"
    archive.pack(root, rows, base, 1029)
    index = json.loads((base / "index.json").read_text())
    assert len(index["shards"]) == 2
    archive.restore(base, tmp_path / "target", index)
    for row in rows:
        assert archive.sha(tmp_path / "target" / row["path"]) == row["sha256"]
    with pytest.raises(FileExistsError):
        archive.restore(base, tmp_path / "target", index)
    (base / next(iter(index["shards"]))).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        archive.restore(base, tmp_path / "new", index)
    (root / "link").symlink_to(root / "one")
    with pytest.raises(ValueError):
        archive.pack(root, [rows[0] | {"path": "link"}], tmp_path / "links")
    with pytest.raises(ValueError):
        archive.pack(root, [rows[0] | {"approved": False}], tmp_path / "denied")


@pytest.mark.parametrize(
    "path",
    [
        "../outside",
        "/tmp/file",
        ".aws/credentials",
        "private/tasks",
        "a/.env",
        "x/key.pem",
        "wandb/log",
    ],
)
def test_exclusions(path):
    with pytest.raises(ValueError):
        archive.checked(path)


class Store:
    def __init__(self):
        self.parts = {}
        self.requests = []
        self.interrupt = True

    def create_multipart_upload(self, **kwargs):
        return {"UploadId": "one"}

    def upload_part(self, PartNumber, Body, **kwargs):
        self.requests.append(PartNumber)
        if self.interrupt and PartNumber == 2:
            self.interrupt = False
            raise TimeoutError
        self.parts[PartNumber] = Body
        return {"ETag": str(PartNumber)}

    def complete_multipart_upload(self, IfNoneMatch, **kwargs):
        assert IfNoneMatch == "*"
        return {"VersionId": "pinned"}

    def get_object(self, VersionId, **kwargs):
        assert VersionId == "pinned"
        return {"Body": io.BytesIO(b"".join(self.parts.values()))}


def test_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "PART", 3)
    store = Store()
    path = tmp_path / "data"
    path.write_bytes(b"abcdefg")
    receipt = tmp_path / "receipt"
    with pytest.raises(TimeoutError):
        archive.upload(store, "bucket", path, receipt)
    assert archive.upload(store, "bucket", path, receipt) == "pinned"
    assert store.requests == [1, 2, 2, 3]
    store.parts[1] = b"xyz"
    with pytest.raises(ValueError, match="Corrupt"):
        archive.upload(store, "bucket", path, receipt)
    assert store.requests == [1, 2, 2, 3]
    assert composite([checksum(b"a")]) == checksum(hashlib.sha256(b"a").digest()) + "-1"


def test_absent_checkpoint_and_bad_trace():
    run = "runs/repair-selfplay-2026-task25-v1/B-seed2028"
    rows = [
        {
            "path": run + "/iterations/000000.json",
            "inode": [1, 2],
            "bytes": 4,
            "batch": {"path": "000001.json", "sha256": "hash"},
        },
        {"path": run + "/batches/000001.json", "inode": [1, 3], "bytes": 2, "sha256": "wrong"},
    ]
    state = reconcile(rows, {"jobs": {}})["runs"][run]
    assert state["checkpoints"]["000000"]["state"] == "unretained"
    assert state["batches"]["000000"] == "corrupt"


def test_portable_selective_restore(tmp_path):
    from recover_study import restore

    root = tmp_path / "src"
    root.mkdir()
    (root / "first").write_bytes(b"abc")
    (root / "second").write_bytes(b"xyz")
    review = [{"path": p.name, "sha256": archive.sha(p), "approved": True} for p in root.iterdir()]
    base = tmp_path / "archive"
    archive.pack(root, review, base)
    index = json.loads((base / "index.json").read_text())
    digest, members = next(iter(index["shards"].items()))
    source = Store()
    source.parts[1] = (base / digest).read_bytes()
    manifest = {
        "bucket": "bucket",
        "files": index["files"],
        "objects": {digest: {"members": members, "tar": True, "version": "pinned"}},
    }
    out = tmp_path / "out"
    restore(source, manifest, out, ["first"])
    assert (out / "first").read_bytes() == b"abc" and not (out / "second").exists()
    restore(source, manifest, out, ["first"])
    (out / "first").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="Conflicting"):
        restore(source, manifest, out, ["first"])


def test_direct_sender_resume_and_duplicate_protection(tmp_path):
    from recovery_direct import copy

    class Signed:
        def __init__(self):
            self.started = 0
            self.completed = 0

        def create_multipart_upload(self, **kwargs):
            self.started += 1
            return {"UploadId": "original"}

        def generate_presigned_url(self, action, Params, ExpiresIn):
            assert action == "upload_part" and ExpiresIn == 900
            assert Params["ChecksumSHA256"] == checksum(b"abc")
            return "short-lived"

        def complete_multipart_upload(self, **kwargs):
            self.completed += 1
            assert kwargs["IfNoneMatch"] == "*"
            return {"VersionId": "pinned"}

        def head_object(self, **kwargs):
            assert kwargs["VersionId"] == "pinned"
            return {
                "ContentLength": 3,
                "ChecksumSHA256": composite([checksum(b"abc")]),
                "ServerSideEncryption": "AES256",
            }

    store = Signed()
    source = {"sha256": hashlib.sha256(b"abc").hexdigest(), "bytes": 3, "path": "test"}
    info = {"sha256": source["sha256"], "parts": [checksum(b"abc")]}
    receipt = tmp_path / "state"
    plan = []
    with pytest.raises(StopIteration):
        copy(store, "test", source, receipt, plan.append, iter([info]).__next__)
    responses = iter([info, {"PartNumber": 1, "ChecksumSHA256": checksum(b"abc"), "ETag": "tag"}])
    copy(store, "test", source, receipt, plan.append, responses.__next__)
    copy(store, "test", source, receipt, plan.append, responses.__next__)
    assert store.started == store.completed == 1
    assert json.loads(receipt.read_text())["verified"]
    assert "short-lived" not in receipt.read_text()
