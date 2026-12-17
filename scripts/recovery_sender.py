"""Transfer-node half. Only short-lived, per-part signed URLs cross the SSH channel."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def checksum(data: bytes):
    return base64.b64encode(hashlib.sha256(data).digest()).decode()


def send(path: Path, part: int, job: dict):
    with path.open("rb") as stream:
        stream.seek(part * job["size"])
        data = stream.read(job["size"])
    digest = checksum(data)
    if digest != job["checksum"]:
        raise ValueError("Source changed during transfer")
    request = urllib.request.Request(
        job["url"], data=data, method="PUT", headers={"x-amz-checksum-sha256": digest}
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=100) as response:
                if response.headers["x-amz-checksum-sha256"] != digest:
                    raise ValueError("S3 part checksum mismatch")
                return {
                    "PartNumber": part + 1,
                    "ETag": response.headers["ETag"],
                    "ChecksumSHA256": digest,
                }
        except OSError:
            time.sleep(2**attempt)
    raise RuntimeError("Part upload failed")


def sender(root: Path):
    for line in sys.stdin:
        job = json.loads(line)
        path = (root / job["path"]).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Source outside selected root")
        h = hashlib.sha256()
        parts = []
        with path.open("rb") as stream:
            while chunk := stream.read(job["size"]):
                parts.append(checksum(chunk))
                h.update(chunk)
        print(json.dumps({"sha256": h.hexdigest(), "parts": parts}), flush=True)
        plans = json.loads(input())
        with ThreadPoolExecutor(max_workers=4) as pool:
            work = [pool.submit(send, path, i, p) for i, p in enumerate(plans) if p]
            for result in work:
                print(json.dumps(result.result()), flush=True)


if __name__ == "__main__":
    sender(Path.cwd())
