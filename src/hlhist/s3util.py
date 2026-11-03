"""Requester-pays S3 access with retries and classified permission errors."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Iterator

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, EndpointConnectionError, ReadTimeoutError

from . import config

log = logging.getLogger(__name__)

PERMANENT_CODES = {"AccessDenied", "AllAccessDisabled", "InvalidAccessKeyId", "SignatureDoesNotMatch",
                   "ExpiredToken", "ExpiredTokenException", "NoSuchBucket", "NoSuchKey"}


class S3PermissionError(RuntimeError):
    pass


@dataclass(frozen=True)
class S3Object:
    bucket: str
    key: str
    size: int
    etag: str
    last_modified: str


_client = None


def client():
    global _client
    if _client is None:
        sess = boto3.Session(profile_name=config.AWS_PROFILE)
        _client = sess.client("s3", region_name="us-east-1", config=Config(
            retries={"max_attempts": 8, "mode": "adaptive"},
            connect_timeout=20, read_timeout=120, max_pool_connections=16))
    return _client


def _classify(e: ClientError, op: str, bucket: str, key: str) -> S3PermissionError:
    code = e.response.get("Error", {}).get("Code", "?")
    hint = {
        "AccessDenied": "missing s3:ListBucket/s3:GetObject, bucket policy, or RequestPayer not set",
        "ExpiredToken": "credentials expired for profile " + config.AWS_PROFILE,
        "InvalidAccessKeyId": "access key not recognised",
    }.get(code, "")
    return S3PermissionError(f"{op} s3://{bucket}/{key} -> {code} {hint}")


def list_objects(bucket: str, prefix: str, start_after: str | None = None) -> Iterator[S3Object]:
    kw = dict(Bucket=bucket, Prefix=prefix, RequestPayer="requester")
    if start_after:
        kw["StartAfter"] = start_after
    try:
        for page in client().get_paginator("list_objects_v2").paginate(**kw):
            for o in page.get("Contents", []):
                yield S3Object(bucket, o["Key"], o["Size"], o["ETag"].strip('"'),
                               o["LastModified"].isoformat())
    except ClientError as e:
        raise _classify(e, "ListObjectsV2", bucket, prefix) from e


def get_bytes(bucket: str, key: str, attempts: int = 5) -> tuple[bytes, dict]:
    """Whole-object read (hourly files are 1-30 MB compressed). Returns (body, meta)."""
    delay = 2.0
    for i in range(attempts):
        try:
            r = client().get_object(Bucket=bucket, Key=key, RequestPayer="requester")
            body = r["Body"].read()
            if len(body) != r["ContentLength"]:
                raise IOError(f"short read {len(body)}/{r['ContentLength']}")
            return body, {"etag": r["ETag"].strip('"'), "version_id": r.get("VersionId"),
                          "size": r["ContentLength"], "last_modified": r["LastModified"].isoformat()}
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "?")
            if code in PERMANENT_CODES:
                raise _classify(e, "GetObject", bucket, key) from e
            err = e
        except (EndpointConnectionError, ReadTimeoutError, IOError, ConnectionError) as e:
            err = e
        log.warning("get %s attempt %d failed: %s; retry in %.0fs", key, i + 1, err, delay)
        time.sleep(delay)
        delay = min(delay * 2, 60)
    raise RuntimeError(f"GetObject s3://{bucket}/{key} failed after {attempts} attempts: {err}")
