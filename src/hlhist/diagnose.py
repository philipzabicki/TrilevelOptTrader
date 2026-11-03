"""Access diagnostics: STS identity, ListObjectsV2 + small GetObject (Range) per source, public API.
Never prints credentials. Distinguishes list vs get permission failures."""
from __future__ import annotations

import json
import logging

import boto3
from botocore.exceptions import ClientError, NoCredentialsError, ProfileNotFound

from . import config, hlapi, s3util
from .inventory import PROBE_ONLY, SOURCES

log = logging.getLogger(__name__)


def _err(e: Exception) -> str:
    if isinstance(e, ClientError):
        return e.response.get("Error", {}).get("Code", "?")
    return type(e).__name__


def run() -> int:
    out: dict = {"profile": config.AWS_PROFILE}
    ok = True
    try:
        arn = boto3.Session(profile_name=config.AWS_PROFILE).client("sts").get_caller_identity()["Arn"]
        out["sts"] = "OK " + arn.split(":")[-1]  # e.g. user/hyperliquid-dev (account id omitted)
    except (ClientError, NoCredentialsError, ProfileNotFound) as e:
        out["sts"] = f"FAIL {_err(e)} (expired/missing credentials for profile {config.AWS_PROFILE})"
        ok = False
    for name, (bucket, prefix) in {**SOURCES, **PROBE_ONLY}.items():
        res = {}
        try:
            r = s3util.client().list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=2, RequestPayer="requester")
            keys = [o["Key"] for o in r.get("Contents", [])]
            res["list"] = f"OK first={keys[:1]}"
        except ClientError as e:
            res["list"] = f"FAIL {_err(e)} (s3:ListBucket / bucket policy / RequestPayer)"
            keys = []
            ok = False
        if keys:
            try:
                s3util.client().get_object(Bucket=bucket, Key=keys[0], Range="bytes=0-63", RequestPayer="requester")
                res["get"] = "OK (64-byte range)"
            except ClientError as e:
                res["get"] = f"FAIL {_err(e)} (s3:GetObject / RequestPayer)"
                ok = False
        out[f"s3://{bucket}/{prefix}"] = res
    try:
        meta = hlapi.info({"type": "meta"})
        btc = [a for a in meta["universe"] if a["name"] == config.COIN]
        out["public_api"] = f"OK BTC meta={btc[0] if btc else 'missing'}"
    except Exception as e:
        out["public_api"] = f"FAIL {e!r}"
        ok = False
    print(json.dumps(out, indent=1))
    return 0 if ok else 1
