"""Register source ancestry before Batch, EC2 or initial-seed publication."""

import argparse
import os

from src.artifacts.source import register_source


def main():
    import boto3

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", required=True)
    parser.add_argument(
        "--bucket",
        type=str.strip,
        default=os.environ.get("S3_BUCKET", ""),
        help="S3 bucket (defaults to $S3_BUCKET)",
    )
    parser.add_argument("--prefix", default=os.environ.get("FF_MODEL_S3_PREFIX", "models"))
    parser.add_argument("--repo", default=".")
    args = parser.parse_args()
    if not args.bucket:
        parser.error("specify --bucket or set S3_BUCKET")
    record = register_source(boto3.client("s3"), args.bucket, args.prefix, args.sha, args.repo)
    print(f"Registered {record['source_sha']} at source order {record['source_order']}")


if __name__ == "__main__":
    main()
