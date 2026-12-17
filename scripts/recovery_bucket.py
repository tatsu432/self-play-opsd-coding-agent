"""Provision a dedicated empty S3 Standard archive with no public or cross-account grants."""

import argparse
import json
from pathlib import Path


def policy(bucket: str) -> dict:
    arn = "arn:aws:s3:::" + bucket
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "RequireTLS",
                "Effect": "Deny",
                "Principal": "*",
                "Action": "s3:*",
                "Resource": [arn, arn + "/*"],
                "Condition": {"Bool": {"aws:SecureTransport": "false"}},
            },
            {
                "Sid": "PreserveResearch",
                "Effect": "Deny",
                "Principal": "*",
                "Action": ["s3:DeleteObject", "s3:DeleteObjectVersion"],
                "Resource": arn + "/research/*",
            },
            {
                "Sid": "CreateOnce",
                "Effect": "Deny",
                "Principal": "*",
                "Action": "s3:PutObject",
                "Resource": arn + "/research/*",
                "Condition": {
                    "Null": {"s3:if-none-match": "true"},
                    "Bool": {"s3:ObjectCreationOperation": "true"},
                },
            },
        ],
    }


def secure(s3, bucket, account):
    target = {"Bucket": bucket, "ExpectedBucketOwner": account}
    flags = dict.fromkeys(
        ("BlockPublicAcls", "BlockPublicPolicy", "IgnorePublicAcls", "RestrictPublicBuckets"), True
    )
    encryption = {"Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]}
    lifecycle = {
        "Rules": [
            {
                "ID": "AbortInterrupted",
                "Filter": {"Prefix": ""},
                "Status": "Enabled",
                "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": 7},
            },
            {
                "ID": "ExpireWorkingOnly",
                "Filter": {"Prefix": "working/"},
                "Status": "Enabled",
                "Expiration": {"Days": 30},
                "NoncurrentVersionExpiration": {"NoncurrentDays": 90},
            },
        ]
    }
    s3.put_public_access_block(**target, PublicAccessBlockConfiguration=flags)
    s3.put_bucket_encryption(**target, ServerSideEncryptionConfiguration=encryption)
    s3.put_bucket_versioning(**target, VersioningConfiguration={"Status": "Enabled"})
    s3.put_bucket_policy(**target, Policy=json.dumps(policy(bucket)))
    s3.put_bucket_lifecycle_configuration(**target, LifecycleConfiguration=lifecycle)
    if (
        s3.get_public_access_block(**target)["PublicAccessBlockConfiguration"] != flags
        or s3.get_bucket_encryption(**target)["ServerSideEncryptionConfiguration"]["Rules"][0][
            "ApplyServerSideEncryptionByDefault"
        ]["SSEAlgorithm"]
        != "AES256"
        or s3.get_bucket_versioning(**target)["Status"] != "Enabled"
        or s3.get_bucket_policy_status(**target)["PolicyStatus"]["IsPublic"]
        or s3.get_bucket_ownership_controls(**target)["OwnershipControls"]["Rules"][0][
            "ObjectOwnership"
        ]
        != "BucketOwnerEnforced"
        or len(s3.get_bucket_lifecycle_configuration(**target)["Rules"]) != 2
    ):
        raise ValueError("Bucket controls incomplete")


if __name__ == "__main__":
    import boto3

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("account")
    parser.add_argument("bucket")
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    s3 = boto3.client("s3", region_name="us-east-1")
    if boto3.client("sts").get_caller_identity()["Account"] != args.account:
        raise ValueError("Account mismatch")
    if not args.receipt.exists():
        s3.create_bucket(Bucket=args.bucket, ObjectOwnership="BucketOwnerEnforced")
        with args.receipt.open("x") as f:
            json.dump({"account": args.account, "bucket": args.bucket}, f)
    receipt = json.loads(args.receipt.read_text())
    if receipt != {"account": args.account, "bucket": args.bucket}:
        raise ValueError("Not the original provisioning request")
    secure(s3, args.bucket, args.account)
    print("Verified private bucket controls")
