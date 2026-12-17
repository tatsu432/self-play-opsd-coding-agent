"""Count TACO test rows suitable for a first verifier qualification pass."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow.parquet as pq

from selfplay_opsd.storage import file_hash

REVISION = "d593ed0a2becbbc952230bb89be09189bf1056dc"
SHA256 = "5d99adc603500c05751aff9f61bed7bbd54a9ad5ea569d108b645346655aae44"
SIZE = 245_784_461
URL = (
    f"https://huggingface.co/datasets/BAAI/TACO/resolve/{REVISION}/ALL/test-00000-of-00001.parquet"
)


def download(path: Path) -> None:
    checksum = hashlib.sha256()
    remaining = SIZE
    with urllib.request.urlopen(URL, timeout=45) as source, path.open("xb") as target:
        while chunk := source.read(1 << 20):
            remaining -= len(chunk)
            if remaining < 0:
                raise ValueError("Source download exceeds the pinned size")
            checksum.update(chunk)
            target.write(chunk)
    if remaining or checksum.hexdigest() != SHA256:
        raise ValueError("Downloaded source differs from the pinned shard")


def has_python(solutions: list) -> bool:
    for code in solutions[:5]:
        if isinstance(code, str) and len(code) <= 32_768:
            try:
                if ast.parse(code).body:
                    return True
            except (SyntaxError, ValueError):
                continue
    return False


def scan(path: Path) -> dict:
    if path.stat().st_size != SIZE or file_hash(path) != SHA256:
        raise ValueError("Unexpected TACO shard size or checksum")
    sources: Counter = Counter()
    candidates: Counter = Counter()
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(
        batch_size=16, columns=["source", "url", "input_output", "solutions"]
    ):
        for row in batch.to_pylist():
            hostname = (urlsplit(row["url"] or "").hostname or "").removeprefix("www.")
            source = row["source"] or "unknown"
            sources[source, hostname] += 1
            try:
                fixture = json.loads(row["input_output"])
                solutions = json.loads(row["solutions"])
            except (TypeError, ValueError):
                continue
            if not isinstance(fixture, dict) or not isinstance(solutions, list):
                continue
            inputs, outputs = fixture.get("inputs"), fixture.get("outputs")
            if (
                isinstance(inputs, list)
                and isinstance(outputs, list)
                and len(inputs) == len(outputs)
                and len(inputs) >= 5
                and has_python(solutions)
            ):
                interface = "call" if fixture.get("fn_name") else "stdio"
                candidates[source, hostname, interface] += 1
    return {
        "revision": REVISION,
        "sha256": SHA256,
        "rows": sum(sources.values()),
        "sources": [(*key, count) for key, count in sources.most_common()],
        "static_candidates": [(*key, count) for key, count in candidates.most_common()],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, help="Read the pinned shard from existing storage")
    args = parser.parse_args()
    if args.parquet is None:
        with tempfile.TemporaryDirectory(prefix="selfplay-panel-scan-") as temp:
            shard = Path(temp) / "taco-test.parquet"
            download(shard)
            report = scan(shard)
    else:
        report = scan(args.parquet)
    print(json.dumps(report, indent=2))
