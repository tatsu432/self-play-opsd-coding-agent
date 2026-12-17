"""Pack reviewed local files, resume S3 upload, and restore from a pinned private index."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
from pathlib import Path

PART = 32 << 20
BLOCK = 1 << 20


def sha(path: Path) -> str:
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(BLOCK), b""):
            h.update(block)
        return h.hexdigest()


def save(path: Path, data: dict):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, sort_keys=True))
    os.replace(tmp, path)


def checked(name: str) -> Path:
    p = Path(name)
    if (
        not p.parts
        or p.is_absolute()
        or ".." in p.parts
        or str(p) != name
        or "\\" in name
        or re.search(
            r"(^|/)(\.|credentials|secret|private|restricted|huggingface|wandb|cache|id_rsa|id_ed25519)|\.(pem|key|env)$",
            name,
            re.I,
        )
    ):
        raise ValueError("Unsafe or excluded path")
    return p


def pack(root: Path, review: list[dict], out: Path, limit: int = 2_000_000_000):
    """Explicit allowlist only. Each unique payload occurs once in one independent tar."""
    root = root.resolve(strict=True)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    files = {}
    unique = {}
    for row in review:
        name = row["path"]
        path = root / checked(name)
        if (
            name in files
            or row.get("approved") is not True
            or not path.is_file()
            or path != path.resolve()
            or sha(path) != row["sha256"]
        ):
            raise ValueError(f"Unapproved, changed, linked or repeated source: {name}")
        st = path.stat()
        files[name] = {
            "sha256": row["sha256"],
            "bytes": st.st_size,
            "mtime": st.st_mtime_ns,
            "mode": st.st_mode & 0o777,
        }
        unique.setdefault(row["sha256"], path)
    shards = {}
    while unique:
        tmp = out / "shard.partial"
        members = []
        size = 0
        with tarfile.open(tmp, "x", format=tarfile.USTAR_FORMAT) as tar:
            while unique:
                digest = next(iter(unique))
                path = unique[digest]
                length = path.stat().st_size
                if size and size + length + 1024 > limit:
                    break
                if length > 5_000_000_000 - 10240:
                    raise ValueError("Individual source exceeds shard bound")
                info = tarfile.TarInfo(digest)
                info.size = length
                info.mode = 0o600
                with path.open("rb") as stream:
                    tar.addfile(info, stream)
                members.append(digest)
                unique.pop(digest)
                size += length + 1024
        with tarfile.open(tmp, "r:") as tar:
            for entry in tar:
                with tar.extractfile(entry) as stream:
                    verify_stream(stream, entry.name)
        key = sha(tmp)
        tmp.rename(out / key)
        shards[key] = members
    save(out / "index.json", {"files": files, "shards": shards})


def verify_stream(stream, digest: str, target=None):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(BLOCK), b""):
        h.update(block)
        if target is not None:
            target.write(block)
    if h.hexdigest() != digest:
        raise ValueError("Corrupt archive object")


def upload(client, bucket: str, path: Path, receipt: Path):
    digest = sha(path)
    dest = {"Bucket": bucket, "Key": "research/sha256/" + digest}
    state = json.loads(receipt.read_text()) if receipt.exists() else {}
    if state and state["dest"] != dest:
        raise ValueError("Upload identity changed")
    if not state:
        upload_id = client.create_multipart_upload(**dest, ServerSideEncryption="AES256")[
            "UploadId"
        ]
        state = {"dest": dest, "UploadId": upload_id, "parts": []}
        save(receipt, state)
    if "VersionId" not in state:
        with path.open("rb") as stream:
            stream.seek(PART * len(state["parts"]))
            while data := stream.read(PART):
                n = len(state["parts"]) + 1
                response = client.upload_part(
                    **dest, UploadId=state["UploadId"], PartNumber=n, Body=data
                )
                state["parts"].append({"ETag": response["ETag"], "PartNumber": n})
                save(receipt, state)
        result = client.complete_multipart_upload(
            **dest,
            UploadId=state["UploadId"],
            MultipartUpload={"Parts": state["parts"]},
            IfNoneMatch="*",
        )
        state["VersionId"] = result["VersionId"]
        save(receipt, state)
    if not state["VersionId"] or state["VersionId"] == "null":
        raise ValueError("Versioned destination required")
    fetch(client, bucket, digest, state["VersionId"])
    return state["VersionId"]


def fetch(client, bucket, digest, version, target=None):
    response = client.get_object(Bucket=bucket, Key="research/sha256/" + digest, VersionId=version)
    with response["Body"] as stream:
        verify_stream(stream, digest, target)


def restore(source: Path, out: Path, index: dict):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    files = index["files"]
    by_digest: dict[str, list[Path]] = {}
    for name, row in files.items():
        by_digest.setdefault(row["sha256"], []).append(out / checked(name))
    for digest, members in index["shards"].items():
        path = source / checked(digest)
        if sha(path) != digest:
            raise ValueError("Shard checksum mismatch")
        with tarfile.open(path, "r:") as tar:
            for expected, entry in zip(members, tar, strict=True):
                if not entry.isfile() or expected != entry.name or expected not in by_digest:
                    raise ValueError("Unexpected archive member")
                targets = by_digest.pop(expected)
                for target in targets:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as f:
                        if target == targets[0]:
                            with tar.extractfile(entry) as stream:
                                verify_stream(stream, expected, f)
                        else:
                            with targets[0].open("rb") as stream:
                                shutil.copyfileobj(stream, f)
                    row = files[str(target.relative_to(out))]
                    if sha(target) != expected or target.stat().st_size != row["bytes"]:
                        raise ValueError("Restored content mismatch")
                    os.utime(target, ns=(row["mtime"], row["mtime"]))
                    target.chmod(row["mode"] & 0o700)
    if by_digest:
        raise ValueError("Missing payload")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "upload", "verify", "download", "restore"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--bucket")
    parser.add_argument("--account")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--index-sha256")
    args = parser.parse_args()
    base = args.directory
    if args.action == "pack":
        pack(args.root, json.loads(args.review.read_text()), base)
        print(sha(base / "index.json"))
        return
    if sha(base / "index.json") != args.index_sha256:
        raise ValueError("Supply the original trusted index digest")
    index = json.loads((base / "index.json").read_text())
    if args.action == "restore":
        restore(base, args.root, index)
        return
    import boto3

    session = boto3.Session(region_name=args.region)
    if session.client("sts").get_caller_identity()["Account"] != args.account:
        raise ValueError("Account mismatch")
    s3 = session.client("s3")
    bucket = args.bucket
    versions = base / "versions.json"
    ids = json.loads(versions.read_text()) if versions.exists() else {}
    for digest in index["shards"]:
        path = base / checked(digest)
        if args.action == "upload":
            if sha(path) != digest:
                raise ValueError("Local corruption")
            ids[digest] = upload(s3, bucket, path, base / (digest + ".receipt"))
            save(versions, ids)
        elif args.action == "verify":
            fetch(s3, bucket, digest, ids[digest])
        elif not path.exists():
            with tempfile.NamedTemporaryFile(dir=base, delete=False) as tmp:
                fetch(s3, bucket, digest, ids[digest], tmp)
            os.rename(tmp.name, path)
        elif sha(path) != digest:
            raise ValueError("Existing destination corrupt")


if __name__ == "__main__":
    main()
