"""Wire encoding, identity and conditional S3 operations shared by artifact owners."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import tempfile
from pathlib import Path

WRITE_CONFLICTS = {"PreconditionFailed", "ConditionalRequestConflict", "412", "409"}
MISSING_KEYS = {"NoSuchKey", "404", "NotFound"}


def canonical_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def content_id(value) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def put_json(s3, bucket: str, key: str, value, **conditions):
    return s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=canonical_bytes(value),
        ContentType="application/json",
        **conditions,
    )


def optional_object(s3, bucket, key):
    """Allow a missing manifest, never an authorization or transport failure."""
    from botocore.exceptions import ClientError

    try:
        return s3.get_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {"NoSuchKey", "404"}:
            raise
        return None


def list_keys(s3, bucket, prefix):
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            yield obj["Key"]


class AwsS3:
    """Read-only S3 client for deployment gates running without boto3."""

    def get_object(self, *, Bucket, Key):
        with tempfile.TemporaryDirectory(prefix="release-read-") as directory:
            output = Path(directory) / "object"
            result = subprocess.run(
                [
                    "aws",
                    "s3api",
                    "get-object",
                    "--no-cli-pager",
                    "--bucket",
                    Bucket,
                    "--key",
                    Key,
                    str(output),
                ],
                capture_output=True,
                text=True,
            )
            if result.returncode:
                detail = result.stderr.strip()
                if detail in MISSING_KEYS or any(f"({code})" in detail for code in MISSING_KEYS):
                    raise FileNotFoundError(Key)
                raise RuntimeError(f"Unable to read s3://{Bucket}/{Key}: {detail}")
            return {"Body": io.BytesIO(output.read_bytes())}
