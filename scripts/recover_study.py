"""Restore version-pinned private files by prefix without any scheduler or Yale dependency."""

from __future__ import annotations

import argparse
import json
import os
import tarfile
import tempfile
from pathlib import Path

from recovery_archive import checked, fetch, sha, verify_stream


def resolve(client, bucket, digest, version, destination):
    if destination.exists():
        if destination.is_symlink() or sha(destination) != digest:
            raise ValueError("Refusing to replace different content")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            fetch(client, bucket, digest, version, stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(tmp, destination)
        finally:
            tmp.unlink(missing_ok=True)


def restore(client, manifest: dict, out: Path, prefixes: list[str]):
    """Materialize aliases independently. Recheck existing payloads on resume."""
    bucket = manifest["bucket"]
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    out = out.resolve()
    wanted: dict[str, list[tuple[Path, dict]]] = {}
    names = [checked(p) for p in prefixes]
    for name, row in manifest["files"].items():
        rel = checked(name)
        if not any(rel.is_relative_to(prefix) for prefix in names):
            continue
        path = out / rel
        if path.resolve() != path:
            raise ValueError("Linked destination")
        if path.exists():
            if sha(path) != row["sha256"]:
                raise ValueError("Conflicting file in restore root")
            continue
        wanted.setdefault(row["sha256"], []).append((path, row))
    for key, record in manifest["objects"].items():
        members = set(record["members"])
        active = members.intersection(wanted)
        if not active:
            continue
        with tempfile.TemporaryDirectory(dir=out) as work:
            tmp = Path(work) / "object"
            resolve(client, bucket, key, record["version"], tmp)
            if record["tar"]:
                with tarfile.open(tmp, "r:") as tar:
                    for entry in tar:
                        if entry.name not in active:
                            continue
                        if not entry.isfile():
                            raise ValueError("Expected regular payload")
                        with tar.extractfile(entry) as stream:
                            dest = Path(work) / checked(entry.name)
                            with dest.open("xb") as handle:
                                verify_stream(stream, entry.name, handle)
            for digest in active:
                payload = Path(work) / checked(digest) if record["tar"] else tmp
                if sha(payload) != digest:
                    raise ValueError("Object content mismatch")
                for path, row in wanted.pop(digest):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                        partial = Path(f.name)
                        try:
                            with payload.open("rb") as src:
                                verify_stream(src, digest, f)
                            f.flush()
                            os.fsync(f.fileno())
                            if sha(partial) != digest or partial.stat().st_size != row["bytes"]:
                                raise ValueError("Failed local restore")
                            os.utime(partial, ns=(row["mtime"], row["mtime"]))
                            partial.chmod(row["mode"] & 0o700)
                            os.link(partial, path)
                        finally:
                            partial.unlink(missing_ok=True)
    if wanted:
        raise ValueError("Incomplete archive index")
    for prefix in names:
        if not any(checked(k).is_relative_to(prefix) for k in manifest["files"]):
            raise ValueError(f"No indexed records at {prefix}")


if __name__ == "__main__":
    import gzip

    import boto3

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("prefixes", nargs="+")
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    s3 = boto3.client("s3", region_name="us-east-1")
    with tempfile.TemporaryDirectory() as tmp:
        index = Path(tmp) / "index.gz"
        resolve(s3, receipt["bucket"], receipt["sha256"], receipt["version"], index)
        manifest = json.loads(gzip.decompress(index.read_bytes()))
        if manifest["bucket"] != receipt["bucket"]:
            raise ValueError("Incorrect bucket")
        restore(s3, manifest, args.out, args.prefixes)
