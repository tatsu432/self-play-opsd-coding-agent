"""Stream an approved SHA-256 inventory to a dedicated versioned bucket via an SSH sender."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
from pathlib import Path

from recovery_archive import checked, save

PART = 64 << 20


def composite(parts: list[str]) -> str:
    raw = b"".join(base64.b64decode(p, validate=True) for p in parts)
    return base64.b64encode(hashlib.sha256(raw).digest()).decode() + "-" + str(len(parts))


def copy(s3, bucket, source, receipt, write, read):
    digest = source["sha256"]
    target = {"Bucket": bucket, "Key": "research/sha256/" + digest}
    state = json.loads(receipt.read_text()) if receipt.exists() else {"target": target, "parts": []}
    if state["target"] != target:
        raise ValueError("Transfer identity changed")
    if "version" not in state:
        write({"path": str(checked(source["path"])), "size": PART})
        info = read()
        hashes = info["parts"]
        if (
            info["sha256"] != digest
            or not hashes
            or len(hashes) != (source["bytes"] + PART - 1) // PART
        ):
            raise ValueError("Transfer node source verification failed")
        if "id" not in state:
            state.update(
                id=s3.create_multipart_upload(
                    **target,
                    ChecksumAlgorithm="SHA256",
                    ServerSideEncryption="AES256",
                    Metadata={"sha256": digest},
                )["UploadId"],
                checksum=composite(hashes),
            )
            save(receipt, state)
        if state["checksum"] != composite(hashes):
            raise ValueError("Part checksums changed")
        params = target | {"UploadId": state["id"]}
        plans = []
        for i, h in enumerate(hashes):
            if i < len(state["parts"]):
                plans.append(None)
                continue
            url = s3.generate_presigned_url(
                "upload_part",
                Params=params | {"PartNumber": i + 1, "ChecksumSHA256": h},
                ExpiresIn=900,
            )
            plans.append({"url": url, "checksum": h, "size": PART})
        write(plans)
        for i in range(len(state["parts"]), len(hashes)):
            result = read()
            if result["PartNumber"] != i + 1 or result["ChecksumSHA256"] != hashes[i]:
                raise ValueError("Wrong part")
            state["parts"].append(result)
            save(receipt, state)
        response = s3.complete_multipart_upload(
            **params, MultipartUpload={"Parts": state["parts"]}, IfNoneMatch="*"
        )
        state["version"] = response["VersionId"]
        save(receipt, state)
    if state["version"] in ("null", None):
        raise ValueError("Bucket needs versioning")
    head = s3.head_object(**target, ChecksumMode="ENABLED", VersionId=state["version"])
    if (
        head["ChecksumSHA256"] != state["checksum"]
        or head["ContentLength"] != source["bytes"]
        or head["ServerSideEncryption"] != "AES256"
    ):
        raise ValueError("Object validation failed")
    state["verified"] = True
    save(receipt, state)


def main():
    import boto3
    from botocore.config import Config

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bucket_receipt", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("sender", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    bucket = json.loads(args.bucket_receipt.read_text())
    if boto3.client("sts").get_caller_identity()["Account"] != bucket["account"]:
        raise ValueError("Wrong account")
    s3 = boto3.client(
        "s3",
        region_name="us-east-1",
        config=Config(signature_version="s3v4", retries={"max_attempts": 4}),
    )
    args.receipts.mkdir(exist_ok=True, parents=True)
    rows = json.loads(args.review.read_text())
    if sum(x["bytes"] for x in rows) > 160_000_000_000 or any(
        x.get("approved") is not True for x in rows
    ):
        raise ValueError("Unreviewed or oversized transfer")
    with subprocess.Popen(
        args.sender, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        try:
            for i, row in enumerate(rows):
                copy(
                    s3,
                    bucket["bucket"],
                    row,
                    args.receipts / checked(row["sha256"]),
                    lambda x: print(json.dumps(x), file=proc.stdin, flush=True),
                    lambda: json.loads(proc.stdout.readline()),
                )
                print(i + 1, len(rows), row["sha256"], flush=True)
        finally:
            proc.stdin.close()


if __name__ == "__main__":
    main()
