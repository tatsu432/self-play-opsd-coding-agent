"""Stage the pinned public Qwen snapshot on CPU before a GPU allocation."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
BASE = "https://huggingface.co"
CONFIGS = {
    "chat_template.jinja",
    "config.json",
    "merges.txt",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
}
WEIGHT = re.compile(r"model\.safetensors-\d{5}-of-\d{5}\.safetensors")


def inventory() -> dict[str, dict]:
    with urlopen(
        f"{BASE}/api/models/{MODEL}/revision/{REVISION}?blobs=true", timeout=30
    ) as response:
        metadata = json.load(response)
    if metadata["sha"] != REVISION:
        raise ValueError("The public model revision differs from the experiment pin")
    files = {}
    for entry in metadata["siblings"]:
        name = entry["rfilename"]
        if name not in CONFIGS and not WEIGHT.fullmatch(name):
            continue
        lfs = entry.get("lfs")
        sha = lfs["sha256"] if lfs else entry["blobId"]
        size = entry["size"]
        if (
            name in files
            or size <= 0
            or (lfs and (lfs["size"] != size or not re.fullmatch("[a-f0-9]{64}", sha)))
            or (not lfs and not re.fullmatch("[a-f0-9]{40}", sha))
        ):
            raise ValueError(f"Incompatible manifest entry for {name}")
        files[name] = {"size": size, "digest": sha, "lfs": bool(lfs)}
    if not CONFIGS <= files.keys() or sum(bool(WEIGHT.fullmatch(name)) for name in files) != 2:
        raise ValueError("The cached tokenizer or weight-shard inventory changed")
    return files


def verify(path: Path, expected: dict) -> None:
    size = path.stat().st_size
    if size != expected["size"]:
        raise ValueError(f"Wrong byte count for {path.name}")
    digest = hashlib.sha256() if expected["lfs"] else hashlib.sha1(usedforsecurity=False)
    if not expected["lfs"]:
        digest.update(f"blob {size}\0".encode())
    with path.open("rb") as data:
        for block in iter(lambda: data.read(4 * 2**20), b""):
            digest.update(block)
    if digest.hexdigest() != expected["digest"]:
        raise ValueError(f"Checksum mismatch for {path.name}")


def check_shards(snapshot: Path, files: dict) -> None:
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if shards != {name for name in files if WEIGHT.fullmatch(name)}:
        raise ValueError("Weight index and snapshot inventory differ")


def stage(hf_home: Path, files: dict[str, dict]) -> dict:
    began = time.monotonic()
    snapshots = hf_home / "hub" / f"models--{MODEL.replace('/', '--')}" / "snapshots"
    snapshot = snapshots / REVISION
    snapshots.mkdir(parents=True, exist_ok=True)
    total = sum(item["size"] for item in files.values())
    if not 0 < total <= 12 * 2**30:
        raise ValueError("Unexpected pinned model size")
    if snapshot.exists():
        destination = snapshot
        for name, item in files.items():
            verify(destination / name, item)
        check_shards(destination, files)
        transfer = False
    else:
        if shutil.disk_usage(snapshots).free < total + 2 * 2**30:
            raise OSError("Insufficient scratch space for the pinned model snapshot")
        with TemporaryDirectory(prefix=".staging-", dir=snapshots) as temp:
            destination = Path(temp) / "snapshot"
            destination.mkdir()

            def download(entry):
                name, item = entry
                url = f"{BASE}/{MODEL}/resolve/{REVISION}/{name}"
                with (
                    urlopen(url, timeout=45) as response,
                    (destination / name).open("xb") as output,
                ):
                    remaining = item["size"]
                    while block := response.read(min(4 * 2**20, remaining + 1)):
                        if len(block) > remaining:
                            raise ValueError(f"Oversize response for {name}")
                        output.write(block)
                        remaining -= len(block)
                verify(destination / name, item)

            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(download, sorted(files.items())))
            check_shards(destination, files)
            destination.rename(snapshot)
        transfer = True
    return {
        "model": MODEL,
        "revision": REVISION,
        "bytes": total,
        "files": files,
        "seconds": time.monotonic() - began,
        "downloaded": transfer,
    }


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--hf-home", type=Path)
    cli.add_argument("--manifest-only", action="store_true")
    args = cli.parse_args()
    files = inventory()
    if args.manifest_only:
        print(json.dumps({"model": MODEL, "revision": REVISION, "files": files}, indent=2))
    elif args.hf_home is not None:
        print(json.dumps(stage(args.hf_home, files), indent=2))
    else:
        cli.error("Supply the CPU staging disk's Hugging Face cache directory")
