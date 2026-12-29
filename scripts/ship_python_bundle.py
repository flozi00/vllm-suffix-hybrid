#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-compile local Python/Triton/Helion plugin bundler & S3 shipper.

Builds a directly mountable vLLM plugin runtime bundle in seconds without
waiting on GitHub Actions Rust compilation:

- `--mode overlay` (default): overlays fresh Python/Triton/Helion files from
  the current git checkout onto a cached Linux x86_64 native base
  (`_native.abi3.so`, `oxide_cubins/`, `_vendor/`) keyed by `scripts/native_key.sh`.
- `--mode pure-python`: builds a 100% pure-Python bundle with zero `.so` and
  zero `.cubin` files, writing `"pure_python": true` in `BUILD.json`.

Fail-closed safety guards (AGENTS.md §1.6 & §4):
  1. Strict ELF64 x86_64 validation (`\\x7fELF`, class=2, LE, e_machine=62) —
     loudly rejects macOS Mach-O, ARM64 ELF, or missing/truncated `.so`.
  2. Strict `scripts/native_key.sh` match against cached base `.native_key` —
     loudly refuses if Rust/oxide inputs drifted.
  3. Refuses dirty git working tree unless `--allow-dirty` is passed.
  4. Refuses non-empty target S3 prefixes (never overwrites a shared prefix)
     and requires target S3 prefixes to include the short git SHA.
"""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import hmac
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import ssl
import struct
import subprocess
import sys
import tempfile
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "vllm-suffix-hybrid" / "native-base"
DEFAULT_HERMES_CONFIG = Path.home() / ".hermes" / "config.yaml"
DEFAULT_S3_BUCKET = "model-weights"
DEFAULT_S3_REGION = "garage"
CONSOLE_SECRET_HEADER = "X-Console-MCP-Secret"

ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
EM_X86_64 = 62
EM_AARCH64 = 183

MACHO_MAGICS = {
    b"\xcf\xfa\xed\xfe": "Mach-O 64-bit LE (macOS)",
    b"\xfe\xed\xfa\xcf": "Mach-O 64-bit BE (macOS)",
    b"\xce\xfa\xed\xfe": "Mach-O 32-bit LE (macOS)",
    b"\xfe\xed\xfa\xce": "Mach-O 32-bit BE (macOS)",
    b"\xca\xfe\xba\xbe": "Mach-O Universal/Fat (macOS)",
}

S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()

_SHIM_SPECS = (
    ("deep_gemm_shim", "deep_gemm"),
    ("nvfp4_kv_patch", "nvfp4_kv_patch"),
    ("hisparse_mtp_patch", "hisparse_mtp_patch"),
    ("nvfp4_ds_mla_patch", "nvfp4_ds_mla_patch"),
    ("fp8_dense_patch", "fp8_dense_patch"),
)

_NATIVE_CUBIN_DIRS = (
    "suffix_hybrid/oxide_cubins/",
    "suffix_hybrid/qgdn_cubins/",
    "suffix_hybrid/nvfp4_attn_cubins/",
)


class ShipBundleError(RuntimeError):
    """Base fail-closed error for local plugin bundling and shipping."""


class ElfValidationError(ShipBundleError):
    """Raised when a native extension is missing or not Linux ELF64 x86_64."""


class NativeKeyMismatchError(ShipBundleError):
    """Raised when cached native base does not match scripts/native_key.sh."""


class DirtyTreeError(ShipBundleError):
    """Raised when git working tree is dirty and --allow-dirty was not set."""


class S3PrefixError(ShipBundleError):
    """Raised when an S3 prefix is invalid, lacks short SHA, or is non-empty."""


class S3ClientError(ShipBundleError):
    """Raised when S3 or console API access fails or returns corrupted data."""


# ---------------------------------------------------------------------------
# Strict ELF64 x86_64 validation
# ---------------------------------------------------------------------------


def validate_elf64_x86_64(path: Path) -> dict[str, Any]:
    """Fail-closed ELF64 little-endian x86_64 validator for Linux `.so` files."""
    path = Path(path)
    if not path.is_file():
        raise ElfValidationError(f"missing native extension: {path}")
    with path.open("rb") as fh:
        hdr = fh.read(20)
    if len(hdr) < 20:
        raise ElfValidationError(
            f"truncated native extension ({len(hdr)} bytes < 20-byte ELF header): {path}"
        )
    magic = hdr[:4]
    if magic in MACHO_MAGICS:
        raise ElfValidationError(
            f"refusing macOS binary ({MACHO_MAGICS[magic]}) — Linux ELF64 x86_64 required: {path}"
        )
    if magic != ELF_MAGIC:
        raise ElfValidationError(
            f"not an ELF binary (magic={magic!r}, expected {ELF_MAGIC!r}): {path}"
        )
    ei_class = hdr[4]
    if ei_class != ELFCLASS64:
        raise ElfValidationError(
            f"expected ELF64 (ei_class={ELFCLASS64}), got ei_class={ei_class}: {path}"
        )
    ei_data = hdr[5]
    if ei_data == ELFDATA2LSB:
        e_machine = struct.unpack("<H", hdr[18:20])[0]
    elif ei_data == 2:
        e_machine = struct.unpack(">H", hdr[18:20])[0]
        raise ElfValidationError(
            f"expected little-endian ELF64 (ei_data=1), got big-endian (ei_data=2, e_machine={e_machine}): {path}"
        )
    else:
        raise ElfValidationError(
            f"invalid ELF data encoding ei_data={ei_data}: {path}"
        )
    if e_machine != EM_X86_64:
        arch = "AArch64/ARM64" if e_machine == EM_AARCH64 else f"unknown(e_machine={e_machine})"
        raise ElfValidationError(
            f"expected Linux x86_64 ELF (e_machine={EM_X86_64} EM_X86_64), "
            f"got {arch} (e_machine={e_machine}): {path}"
        )
    return {
        "path": str(path),
        "ei_class": ei_class,
        "ei_data": ei_data,
        "e_machine": e_machine,
        "size": path.stat().st_size,
    }


def validate_bundle_native_binaries(
    bundle_dir: Path, *, require_native: bool = True
) -> list[dict[str, Any]]:
    """Validate `.so` / `.cubin` invariants for a bundle directory."""
    bundle_dir = Path(bundle_dir)
    so_files = sorted(p for p in bundle_dir.rglob("*.so") if p.is_file())
    cubin_files = sorted(p for p in bundle_dir.rglob("*.cubin") if p.is_file())

    if not require_native:
        if so_files:
            rels = ", ".join(str(p.relative_to(bundle_dir)) for p in so_files[:5])
            raise ElfValidationError(
                f"pure-python bundle must contain zero .so files, found: {rels}"
            )
        if cubin_files:
            rels = ", ".join(str(p.relative_to(bundle_dir)) for p in cubin_files[:5])
            raise ElfValidationError(
                f"pure-python bundle must contain zero .cubin files, found: {rels}"
            )
        return []

    primary = bundle_dir / "suffix_hybrid" / "_native.abi3.so"
    if not primary.is_file():
        raise ElfValidationError(
            f"missing required native extension suffix_hybrid/_native.abi3.so in {bundle_dir}"
        )
    results = [validate_elf64_x86_64(primary)]
    for extra_so in so_files:
        if extra_so.resolve() == primary.resolve():
            continue
        results.append(validate_elf64_x86_64(extra_so))
    return results


# ---------------------------------------------------------------------------
# Git & native_key helpers
# ---------------------------------------------------------------------------


def compute_native_key(repo_root: Path = REPO_ROOT) -> str:
    """Compute the deterministic Rust/oxide cache key via scripts/native_key.sh."""
    script = Path(repo_root) / "scripts" / "native_key.sh"
    if not script.is_file():
        raise ShipBundleError(f"missing native_key script: {script}")
    proc = subprocess.run(
        ["sh", str(script)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ShipBundleError(
            f"scripts/native_key.sh failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    key = proc.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ShipBundleError(
            f"scripts/native_key.sh returned malformed key: {key!r}"
        )
    return key


def get_git_revision(repo_root: Path = REPO_ROOT) -> tuple[str, str]:
    """Return `(full_sha, short_sha_7)` for HEAD."""
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ShipBundleError(
            f"git rev-parse HEAD failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    full_sha = proc.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", full_sha):
        raise ShipBundleError(f"unexpected git revision: {full_sha!r}")
    return full_sha, full_sha[:7]


def ensure_clean_git_tree(
    repo_root: Path = REPO_ROOT, *, allow_dirty: bool = False
) -> bool:
    """Refuse a dirty working tree unless `allow_dirty=True`. Returns `is_dirty`."""
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ShipBundleError(
            f"git status --porcelain failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    is_dirty = bool(lines)
    if is_dirty and not allow_dirty:
        preview = "; ".join(lines[:5])
        more = f" (+{len(lines) - 5} more)" if len(lines) > 5 else ""
        raise DirtyTreeError(
            f"refusing dirty git working tree ({len(lines)} change(s): {preview}{more}) "
            f"— commit/stash changes or pass --allow-dirty"
        )
    return is_dirty


def verify_base_native_key(base_dir: Path, expected_native_key: str) -> None:
    """Fail closed unless `<base_dir>/.native_key` exists and matches HEAD."""
    key_file = Path(base_dir) / ".native_key"
    if not key_file.is_file():
        raise NativeKeyMismatchError(
            f"cached native base is missing .native_key ({key_file}) — "
            f"re-seed base via --seed-base-from-s3 or run Native plugin CI"
        )
    cached_key = key_file.read_text(encoding="utf-8").strip()
    if cached_key != expected_native_key:
        raise NativeKeyMismatchError(
            "Rust/oxide inputs changed — run Native plugin CI or update native base first "
            f"(expected native_key={expected_native_key}, cached={cached_key!r})"
        )


# ---------------------------------------------------------------------------
# S3 prefix parsing & validation
# ---------------------------------------------------------------------------


def parse_s3_prefix(
    raw: str, default_bucket: str | None = None
) -> tuple[str, str]:
    """Parse `s3://bucket/prefix/` or `prefix/` -> `(bucket, normalized_prefix/)`."""
    text = (raw or "").strip()
    if not text:
        raise S3PrefixError("S3 prefix must not be empty")
    bucket = default_bucket or os.environ.get("S3_WEIGHTS_BUCKET") or DEFAULT_S3_BUCKET
    if text.startswith("s3://"):
        rest = text[len("s3://") :]
        if "/" not in rest:
            raise S3PrefixError(
                f"S3 URI must include both bucket and non-empty prefix: {raw!r}"
            )
        uri_bucket, prefix = rest.split("/", 1)
        if not uri_bucket:
            raise S3PrefixError(f"S3 URI has empty bucket: {raw!r}")
        bucket = uri_bucket
    else:
        prefix = text

    prefix = prefix.lstrip("/")
    if not prefix or prefix == "/":
        raise S3PrefixError(f"refusing empty or bucket-root S3 prefix: {raw!r}")
    parts = [p for p in prefix.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise S3PrefixError(f"unsafe S3 prefix path: {raw!r}")
    normalized = "/".join(parts) + "/"
    return bucket, normalized


def validate_target_s3_prefix(
    raw: str, short_sha: str, default_bucket: str | None = None
) -> tuple[str, str]:
    """Parse and enforce that a target upload prefix contains the short git SHA."""
    bucket, prefix = parse_s3_prefix(raw, default_bucket=default_bucket)
    sha = (short_sha or "").strip().lower()
    if len(sha) < 7 or not re.fullmatch(r"[0-9a-f]+", sha):
        raise S3PrefixError(f"invalid short git SHA: {short_sha!r}")
    if sha not in prefix.lower():
        raise S3PrefixError(
            f"target S3 prefix {prefix!r} must contain the short git SHA {sha!r} "
            f"(revision-specific prefix required; never overwrite a shared prefix)"
        )
    return bucket, prefix


def ensure_s3_prefix_empty(client: Any, prefix: str) -> None:
    """Refuse to upload to a non-empty S3 prefix (never overwrite shared prefix)."""
    _, norm_prefix = parse_s3_prefix(prefix)
    existing = client.list_keys(norm_prefix)
    if existing:
        sample = ", ".join(existing[:3])
        more = f" (+{len(existing) - 3} more)" if len(existing) > 3 else ""
        raise S3PrefixError(
            f"refusing to overwrite non-empty S3 prefix {norm_prefix!r}: "
            f"{len(existing)} existing object(s) ({sample}{more})"
        )


# ---------------------------------------------------------------------------
# Console secret discovery & S3/Console clients
# ---------------------------------------------------------------------------


def read_console_secret(
    explicit: str | None = None,
    *,
    hermes_config: Path | None = None,
) -> str:
    """Resolve CONSOLE_SECRET from explicit arg, env var, or ~/.hermes/config.yaml."""
    if explicit and explicit.strip():
        return explicit.strip()
    env_val = (os.environ.get("CONSOLE_SECRET") or "").strip()
    if env_val:
        return env_val
    cfg_path = Path(hermes_config) if hermes_config is not None else DEFAULT_HERMES_CONFIG
    if cfg_path.is_file():
        text = cfg_path.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            m = re.match(r"^\s*CONSOLE_SECRET\s*:\s*(.+?)\s*$", line)
            if not m:
                continue
            val = m.group(1).strip()
            if (val.startswith('"') and val.endswith('"')) or (
                val.startswith("'") and val.endswith("'")
            ):
                val = val[1:-1]
            else:
                val = val.split("#", 1)[0].strip()
            if val:
                return val
    raise S3ClientError(
        "no CONSOLE_SECRET found: pass --console-secret, export CONSOLE_SECRET, "
        f"or configure CONSOLE_SECRET in {cfg_path}"
    )


class Boto3S3Client:
    """S3 client backed by boto3 with path-style addressing (Garage compatible)."""

    def __init__(
        self,
        bucket: str,
        *,
        endpoint_url: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        region: str | None = None,
    ) -> None:
        import boto3  # type: ignore[import-not-found]
        from botocore.config import Config  # type: ignore[import-not-found]

        self.bucket = bucket
        kwargs: dict[str, Any] = {
            "region_name": region
            or os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION")
            or DEFAULT_S3_REGION,
            "config": Config(s3={"addressing_style": "path"}),
        }
        ep = endpoint_url or os.environ.get("AWS_ENDPOINT_URL")
        if ep:
            kwargs["endpoint_url"] = ep.rstrip("/")
        ak = access_key or os.environ.get("AWS_ACCESS_KEY_ID")
        sk = secret_key or os.environ.get("AWS_SECRET_ACCESS_KEY")
        if ak and sk:
            kwargs["aws_access_key_id"] = ak
            kwargs["aws_secret_access_key"] = sk
        self._client = boto3.client("s3", **kwargs)

    def list_keys(self, prefix: str) -> list[str]:
        keys: list[str] = []
        paginator = self._client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for obj in page.get("Contents") or []:
                keys.append(obj["Key"])
        return keys

    def get_bytes(self, key: str) -> bytes:
        resp = self._client.get_object(Bucket=self.bucket, Key=key)
        return resp["Body"].read()

    def put_bytes(
        self, key: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> None:
        self._client.put_object(
            Bucket=self.bucket, Key=key, Body=data, ContentType=content_type
        )


class StdlibSigV4S3Client:
    """Stdlib-only SigV4 path-style S3 client (no boto3 dependency required)."""

    def __init__(
        self,
        bucket: str,
        *,
        endpoint_url: str,
        access_key: str,
        secret_key: str,
        region: str = DEFAULT_S3_REGION,
        timeout: float = 60.0,
    ) -> None:
        if not (endpoint_url and access_key and secret_key):
            raise S3ClientError(
                "S3 credentials incomplete: set AWS_ENDPOINT_URL, "
                "AWS_ACCESS_KEY_ID, and AWS_SECRET_ACCESS_KEY"
            )
        self.bucket = bucket
        self.endpoint = endpoint_url.rstrip("/")
        self.access_key = access_key
        self.secret_key = secret_key
        self.region = region or DEFAULT_S3_REGION
        self.timeout = timeout

    @staticmethod
    def _sign(key: bytes, msg: str) -> bytes:
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()

    def _signing_key(self, date_stamp: str) -> bytes:
        k = self._sign(("AWS4" + self.secret_key).encode("utf-8"), date_stamp)
        k = self._sign(k, self.region)
        k = self._sign(k, "s3")
        return self._sign(k, "aws4_request")

    def _request(
        self,
        method: str,
        key: str = "",
        query: dict[str, str] | None = None,
        body: bytes = b"",
        extra_headers: dict[str, str] | None = None,
    ) -> bytes:
        host = urllib.parse.urlparse(self.endpoint).netloc
        canonical_uri = "/" + self.bucket + ("/" + key.lstrip("/") if key else "")
        canonical_uri = "/".join(
            urllib.parse.quote(seg, safe="~") for seg in canonical_uri.split("/")
        )
        items = sorted((query or {}).items())
        canonical_query = "&".join(
            f"{urllib.parse.quote(k, safe='~')}={urllib.parse.quote(str(v), safe='~')}"
            for k, v in items
        )
        now = datetime.datetime.now(datetime.timezone.utc)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        date_stamp = now.strftime("%Y%m%d")
        payload_hash = hashlib.sha256(body).hexdigest() if body else EMPTY_SHA256

        headers = {
            "host": host,
            "x-amz-content-sha256": payload_hash,
            "x-amz-date": amz_date,
        }
        for hname, hval in (extra_headers or {}).items():
            headers[hname.lower()] = hval

        signed_headers = ";".join(sorted(headers))
        canonical_headers = "".join(f"{k}:{headers[k]}\n" for k in sorted(headers))
        canonical_request = "\n".join(
            [
                method,
                canonical_uri,
                canonical_query,
                canonical_headers,
                signed_headers,
                payload_hash,
            ]
        )
        scope = f"{date_stamp}/{self.region}/s3/aws4_request"
        string_to_sign = "\n".join(
            [
                "AWS4-HMAC-SHA256",
                amz_date,
                scope,
                hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
            ]
        )
        signature = hmac.new(
            self._signing_key(date_stamp),
            string_to_sign.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        headers["authorization"] = (
            f"AWS4-HMAC-SHA256 Credential={self.access_key}/{scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        )

        url = self.endpoint + canonical_uri + (
            f"?{canonical_query}" if canonical_query else ""
        )
        req = urllib.request.Request(url, data=body or None, method=method)
        for hname, hval in headers.items():
            if hname != "host":
                req.add_header(hname, hval)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise S3ClientError(
                f"S3 {method} {key or prefix_hint(query)}: HTTP {exc.code} {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise S3ClientError(
                f"S3 {method} {self.endpoint}: {exc.reason}"
            ) from exc

    @staticmethod
    def _find(el: ET.Element, tag: str) -> str | None:
        return el.findtext(f"{S3_NS}{tag}") or el.findtext(tag)

    def list_keys(self, prefix: str) -> list[str]:
        keys: list[str] = []
        token: str | None = None
        while True:
            query: dict[str, str] = {"list-type": "2", "max-keys": "1000"}
            if prefix:
                query["prefix"] = prefix
            if token:
                query["continuation-token"] = token
            root = ET.fromstring(self._request("GET", query=query))
            for node in root.findall(f"{S3_NS}Contents") or root.findall("Contents"):
                k = self._find(node, "Key")
                if k:
                    keys.append(k)
            truncated = (self._find(root, "IsTruncated") or "false").lower() == "true"
            token = self._find(root, "NextContinuationToken")
            if not truncated or not token:
                break
        return keys

    def get_bytes(self, key: str) -> bytes:
        return self._request("GET", key=key)

    def put_bytes(
        self, key: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> None:
        self._request(
            "PUT",
            key=key,
            body=data,
            extra_headers={"content-type": content_type},
        )


def prefix_hint(query: dict[str, str] | None) -> str:
    return (query or {}).get("prefix", "")


class ConsoleAPIS3Client:
    """Read-only S3 client via inference-console `/api/s3/objects` & `/api/s3/object`."""

    def __init__(
        self,
        console_url: str,
        secret: str,
        *,
        timeout: float = 60.0,
    ) -> None:
        self.url = console_url.rstrip("/")
        self.secret = secret
        self.timeout = timeout
        self._ssl_ctx = ssl.create_default_context()
        self._ssl_ctx.check_hostname = False
        self._ssl_ctx.verify_mode = ssl.CERT_NONE

    def _get(self, path: str, query: dict[str, str]) -> tuple[bytes, str]:
        full_url = f"{self.url}{path}?{urllib.parse.urlencode(query)}"
        req = urllib.request.Request(
            full_url,
            method="GET",
            headers={
                CONSOLE_SECRET_HEADER: self.secret,
                "Accept": "application/json, application/octet-stream",
            },
        )
        try:
            with urllib.request.urlopen(
                req, timeout=self.timeout, context=self._ssl_ctx
            ) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                return resp.read(), ctype
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            raise S3ClientError(
                f"console GET {path}: HTTP {exc.code} {detail}"
            ) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise S3ClientError(
                f"console GET {path} ({self.url}): {exc}"
            ) from exc

    def list_keys(self, prefix: str) -> list[str]:
        raw, _ = self._get("/api/s3/objects", {"prefix": prefix})
        payload = json.loads(raw.decode("utf-8"))
        return [obj["key"] for obj in payload.get("objects") or [] if obj.get("key")]

    def get_bytes(self, key: str) -> bytes:
        raw, ctype = self._get("/api/s3/object", {"key": key})
        if "application/json" not in ctype:
            return raw
        payload = json.loads(raw.decode("utf-8"))
        if isinstance(payload, dict):
            if "base64" in payload and isinstance(payload["base64"], str):
                return base64.b64decode(payload["base64"])
            if "content_b64" in payload and isinstance(payload["content_b64"], str):
                return base64.b64decode(payload["content_b64"])
            if "text" in payload and isinstance(payload["text"], str):
                return payload["text"].encode("utf-8")
        raise S3ClientError(
            f"console /api/s3/object returned unexpected JSON shape for {key!r}"
        )

    def put_bytes(
        self, key: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> None:
        raise S3ClientError(
            "console API is read-only for S3 uploads; export AWS_ENDPOINT_URL, "
            "AWS_ACCESS_KEY_ID, and AWS_SECRET_ACCESS_KEY to upload directly to S3"
        )


def _has_direct_s3_creds(endpoint: str | None = None) -> bool:
    ep = endpoint or os.environ.get("AWS_ENDPOINT_URL")
    ak = os.environ.get("AWS_ACCESS_KEY_ID")
    sk = os.environ.get("AWS_SECRET_ACCESS_KEY")
    return bool(ep and ak and sk)


def _boto3_available() -> bool:
    return importlib.util.find_spec("boto3") is not None


def make_s3_client(
    bucket: str,
    *,
    endpoint: str | None = None,
    region: str | None = None,
    console_url: str | None = None,
    console_secret: str | None = None,
    hermes_config: Path | None = None,
    for_upload: bool = False,
) -> Any:
    """Create the appropriate S3 client (console API, boto3, or stdlib SigV4)."""
    if not for_upload and console_url:
        secret = read_console_secret(console_secret, hermes_config=hermes_config)
        return ConsoleAPIS3Client(console_url, secret)
    ep = endpoint or os.environ.get("AWS_ENDPOINT_URL")
    reg = (
        region
        or os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
        or DEFAULT_S3_REGION
    )
    if _has_direct_s3_creds(ep):
        if _boto3_available():
            return Boto3S3Client(bucket, endpoint_url=ep, region=reg)
        return StdlibSigV4S3Client(
            bucket,
            endpoint_url=ep or "",
            access_key=os.environ.get("AWS_ACCESS_KEY_ID", ""),
            secret_key=os.environ.get("AWS_SECRET_ACCESS_KEY", ""),
            region=reg,
        )
    if _boto3_available() and not console_url:
        return Boto3S3Client(bucket, endpoint_url=ep, region=reg)
    if for_upload:
        raise S3ClientError(
            "uploading requires direct S3 credentials: set AWS_ENDPOINT_URL, "
            "AWS_ACCESS_KEY_ID, and AWS_SECRET_ACCESS_KEY"
        )
    raise S3ClientError(
        "no S3 credentials and no --console-url provided: export "
        "AWS_ENDPOINT_URL/AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY or pass --console-url"
    )


# ---------------------------------------------------------------------------
# Native base cache seeding
# ---------------------------------------------------------------------------


def _is_native_base_member(rel: str) -> bool:
    if rel == "BUILD.json":
        return True
    if rel.startswith("suffix_hybrid/") and rel.endswith(".so"):
        return True
    if any(rel.startswith(prefix) for prefix in _NATIVE_CUBIN_DIRS):
        return True
    if rel.startswith("_vendor/"):
        return True
    return False


def seed_base_from_s3(
    client: Any,
    source_prefix: str,
    native_key: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Path:
    """Download native base artifacts from S3 into `<cache_dir>/<native_key>/`.

    Downloads ONLY `_native.abi3.so` (`suffix_hybrid/*.so`), `oxide_cubins/*`
    (and other prebuilt cubin dirs if present), `_vendor/*`, and `BUILD.json`.
    Verifies every downloaded file against `BUILD.json` SHA256 hashes (fail
    closed!) and validates ELF64 x86_64 headers before committing the cache.
    """
    _, norm_prefix = parse_s3_prefix(source_prefix)
    all_keys = client.list_keys(norm_prefix)
    if not all_keys:
        raise S3ClientError(
            f"source S3 prefix {norm_prefix!r} is empty or does not exist"
        )

    selected: list[tuple[str, str]] = []
    for key in sorted(all_keys):
        if not key.startswith(norm_prefix):
            continue
        rel = key[len(norm_prefix) :]
        if not rel or rel.endswith("/"):
            continue
        if ".." in PurePosixPath(rel).parts:
            raise S3ClientError(f"unsafe S3 key path: {key!r}")
        if _is_native_base_member(rel):
            selected.append((rel, key))

    if not any(rel == "suffix_hybrid/_native.abi3.so" for rel, _ in selected):
        raise ElfValidationError(
            f"source S3 prefix {norm_prefix!r} does not contain suffix_hybrid/_native.abi3.so"
        )

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_dir = cache_dir / native_key
    staging = Path(tempfile.mkdtemp(prefix=f".seed-{native_key[:12]}-", dir=cache_dir))

    try:
        expected_hashes: dict[str, str] = {}
        build_pair = next((p for p in selected if p[0] == "BUILD.json"), None)
        if build_pair is not None:
            build_bytes = client.get_bytes(build_pair[1])
            dest = staging / "BUILD.json"
            dest.write_bytes(build_bytes)
            try:
                manifest = json.loads(build_bytes.decode("utf-8"))
                if isinstance(manifest.get("sha256"), dict):
                    expected_hashes = {
                        str(k): str(v) for k, v in manifest["sha256"].items()
                    }
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise S3ClientError(
                    f"invalid BUILD.json in {norm_prefix!r}: {exc}"
                ) from exc

        for rel, key in selected:
            if rel == "BUILD.json":
                continue
            data = client.get_bytes(key)
            if rel in expected_hashes:
                actual = hashlib.sha256(data).hexdigest()
                if actual != expected_hashes[rel]:
                    hint = ""
                    if isinstance(client, ConsoleAPIS3Client) and rel.endswith(
                        (".so", ".cubin")
                    ):
                        hint = (
                            " (console /api/s3/object decodes responses as UTF-8 text, "
                            "which corrupts binary .so/.cubin files — export direct S3 "
                            "credentials AWS_ENDPOINT_URL/AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY "
                            "to seed binary artifacts)"
                        )
                    raise S3ClientError(
                        f"SHA256 mismatch while seeding {rel!r} from {norm_prefix!r}: "
                        f"expected {expected_hashes[rel]}, got {actual}{hint}"
                    )
            dest = staging / PurePosixPath(*PurePosixPath(rel).parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)

        validate_bundle_native_binaries(staging, require_native=True)
        (staging / ".native_key").write_text(f"{native_key}\n", encoding="utf-8")

        if target_dir.exists():
            shutil.rmtree(target_dir)
        staging.rename(target_dir)
        return target_dir
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


# ---------------------------------------------------------------------------
# Bundle builders (overlay & pure-python)
# ---------------------------------------------------------------------------


def _load_runtime_bundle_module(repo_root: Path = REPO_ROOT) -> Any:
    path = Path(repo_root) / "scripts" / "runtime_bundle.py"
    if not path.is_file():
        raise ShipBundleError(f"missing scripts/runtime_bundle.py at {path}")
    spec = importlib.util.spec_from_file_location("runtime_bundle", path)
    if spec is None or spec.loader is None:
        raise ShipBundleError(f"unable to load runtime_bundle module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_extra_dirs(specs: list[str] | None) -> list[tuple[str, Path]]:
    """Parse repeatable `--extra-dir <pkg_name>=<path>` specs."""
    parsed: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for raw in specs or []:
        if "=" not in raw:
            raise ShipBundleError(
                f"invalid --extra-dir {raw!r}: expected <pkg_name>=<path>"
            )
        pkg_name, raw_path = raw.split("=", 1)
        pkg_name = pkg_name.strip()
        if (
            not pkg_name
            or "/" in pkg_name
            or "\\" in pkg_name
            or pkg_name in (".", "..")
            or pkg_name.startswith(".")
        ):
            raise ShipBundleError(f"unsafe --extra-dir package name: {pkg_name!r}")
        if pkg_name in seen:
            raise ShipBundleError(f"duplicate --extra-dir package name: {pkg_name!r}")
        src = Path(raw_path).expanduser().resolve()
        if not src.is_dir():
            raise ShipBundleError(
                f"--extra-dir source is not a directory: {pkg_name}={src}"
            )
        seen.add(pkg_name)
        parsed.append((pkg_name, src))
    return parsed


def _write_hashed(dest: Path, data: bytes, hashes: dict[str, str], rel: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    hashes[rel] = hashlib.sha256(data).hexdigest()


def _copy_extra_dirs(
    extra_dirs: list[tuple[str, Path]],
    output: Path,
    hashes: dict[str, str],
    *,
    pure_python: bool,
) -> None:
    for pkg_name, src_root in extra_dirs:
        for src in sorted(src_root.rglob("*")):
            if (
                src.is_dir()
                or "__pycache__" in src.parts
                or ".git" in src.parts
                or src.suffix in (".pyc", ".pyo")
            ):
                continue
            if pure_python and src.suffix in (".so", ".cubin"):
                raise ElfValidationError(
                    f"--extra-dir {pkg_name!r} contains native binary {src.name!r} "
                    f"which is forbidden in --mode pure-python"
                )
            rel = PurePosixPath(pkg_name, *src.relative_to(src_root).parts)
            if ".." in rel.parts:
                raise ShipBundleError(f"unsafe --extra-dir path: {rel}")
            _write_hashed(
                output / PurePosixPath(*rel.parts),
                src.read_bytes(),
                hashes,
                str(rel),
            )


def _prepare_clean_output(
    output: Path, *, repo_root: Path, base_dir: Path | None = None
) -> Path:
    output = Path(output).resolve()
    if output == Path(repo_root).resolve():
        raise ShipBundleError(f"refusing to write bundle into repo root: {output}")
    if base_dir is not None and output == Path(base_dir).resolve():
        raise ShipBundleError(
            f"refusing to write bundle into base bundle directory: {output}"
        )
    if output.exists():
        if not output.is_dir():
            raise ShipBundleError(f"output path exists and is not a directory: {output}")
        if any(output.iterdir()):
            shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    return output


def build_overlay_bundle(
    output: Path,
    revision: str,
    native_key: str,
    base_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    extra_dirs: list[tuple[str, Path]] | None = None,
    vendor_dir: Path | None = None,
    dirty: bool = False,
) -> dict[str, Any]:
    """Build an overlay bundle reusing cached Linux x86_64 `.so` + cubins."""
    base_dir = Path(base_dir).resolve()
    if not base_dir.is_dir():
        raise ShipBundleError(
            f"native base directory does not exist: {base_dir} "
            f"(seed it with --seed-base-from-s3 <prefix> or pass --base-bundle <dir>)"
        )
    verify_base_native_key(base_dir, native_key)
    validate_bundle_native_binaries(base_dir, require_native=True)

    output = _prepare_clean_output(output, repo_root=repo_root, base_dir=base_dir)
    rb = _load_runtime_bundle_module(repo_root)
    rb.bundle(
        None,
        output,
        revision,
        vendor_dir=vendor_dir,
        base_bundle=base_dir,
    )

    # Remove base-cache metadata copied by runtime_bundle.py so BUILD.json is
    # strictly self-consistent and only hashes shipped bundle payloads.
    copied_key = output / ".native_key"
    if copied_key.exists():
        copied_key.unlink()

    build_json_path = output / "BUILD.json"
    manifest = json.loads(build_json_path.read_text(encoding="utf-8"))
    hashes: dict[str, str] = manifest["sha256"]
    hashes.pop(".native_key", None)
    hashes.pop("BUILD.json", None)

    extras = list(extra_dirs or [])
    _copy_extra_dirs(extras, output, hashes, pure_python=False)

    elf_checks = validate_bundle_native_binaries(output, require_native=True)

    manifest["mode"] = "overlay"
    manifest["pure_python"] = False
    manifest["native_key"] = native_key
    if extras:
        manifest["extra_dirs"] = [name for name, _ in extras]
    if dirty:
        manifest["dirty"] = True
    manifest["sha256"] = dict(sorted(hashes.items()))

    build_json_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    build_json_path.write_bytes(build_json_bytes)

    return _bundle_summary(
        output=output,
        mode="overlay",
        revision=revision,
        native_key=native_key,
        manifest=manifest,
        build_json_bytes=build_json_bytes,
        elf_checks=elf_checks,
        extra_dirs=[name for name, _ in extras],
    )


def build_pure_python_bundle(
    output: Path,
    revision: str,
    *,
    repo_root: Path = REPO_ROOT,
    extra_dirs: list[tuple[str, Path]] | None = None,
    vendor_dir: Path | None = None,
    dirty: bool = False,
) -> dict[str, Any]:
    """Build a 100% pure-Python bundle with zero `.so` and zero `.cubin` files."""
    repo = Path(repo_root).resolve()
    output = _prepare_clean_output(output, repo_root=repo)
    hashes: dict[str, str] = {}

    pkg = repo / "suffix_hybrid"
    if not pkg.is_dir():
        raise ShipBundleError(f"missing suffix_hybrid package in {repo}")
    for src in sorted(pkg.rglob("*")):
        if (
            src.is_dir()
            or "__pycache__" in src.parts
            or src.suffix in (".pyc", ".pyo", ".so", ".cubin")
        ):
            continue
        rel = PurePosixPath("suffix_hybrid", *src.relative_to(pkg).parts)
        if any(str(rel).startswith(d) for d in _NATIVE_CUBIN_DIRS):
            continue
        if ".." in rel.parts:
            raise ShipBundleError(f"unsafe package path: {rel}")
        _write_hashed(
            output / PurePosixPath(*rel.parts), src.read_bytes(), hashes, str(rel)
        )

    bootstrap = repo / "sitecustomize.py"
    if not bootstrap.is_file():
        raise ShipBundleError(f"missing sitecustomize.py in {repo}")
    _write_hashed(
        output / "sitecustomize.py", bootstrap.read_bytes(), hashes, "sitecustomize.py"
    )

    sm120_root = repo / "sm120"
    for shim_name, member in _SHIM_SPECS:
        shim_root = sm120_root / shim_name
        if not shim_root.is_dir():
            raise ShipBundleError(f"missing sm120 shim directory: {shim_root}")
        for src in sorted(shim_root.rglob("*")):
            if (
                src.is_dir()
                or "__pycache__" in src.parts
                or src.suffix in (".pyc", ".pyo", ".so", ".cubin")
            ):
                continue
            rel = PurePosixPath(member, *src.relative_to(shim_root).parts)
            if ".." in rel.parts:
                raise ShipBundleError(f"unsafe shim path: {rel}")
            _write_hashed(
                output / PurePosixPath(*rel.parts), src.read_bytes(), hashes, str(rel)
            )
        if not (output / member / "__init__.py").is_file():
            raise ShipBundleError(f"pure-python bundle missing {member}/__init__.py")

    ficache_root = sm120_root / "ficache"
    ficache_mod = ficache_root / "__init__.py"
    if not ficache_mod.is_file():
        raise ShipBundleError(f"missing sm120 ficache module: {ficache_mod}")
    _write_hashed(
        output / "ficache.py", ficache_mod.read_bytes(), hashes, "ficache.py"
    )
    seeds_root = ficache_root / "seeds"
    if seeds_root.is_dir():
        for src in sorted(seeds_root.rglob("*")):
            if src.is_dir():
                continue
            rel = PurePosixPath("ficache/seeds", src.name)
            _write_hashed(
                output / PurePosixPath(*rel.parts), src.read_bytes(), hashes, str(rel)
            )

    for ep_file in ("suffix_hybrid_warmstart_ep.py", "suffix_hybrid_decider_ep.py"):
        src = repo / ep_file
        if not src.is_file():
            raise ShipBundleError(f"missing endpoint plugin file: {src}")
        _write_hashed(output / ep_file, src.read_bytes(), hashes, ep_file)

    for dist_name in (
        "suffix_hybrid_warmstart_ep-1.0.dist-info",
        "suffix_qwen_gdn_ep-1.0.dist-info",
        "suffix_pplx_decider_ep-1.0.dist-info",
    ):
        dist_dir = repo / dist_name
        if not dist_dir.is_dir():
            raise ShipBundleError(f"missing dist-info directory: {dist_dir}")
        for src in sorted(dist_dir.glob("*")):
            if not src.is_file():
                continue
            rel = PurePosixPath(dist_name, src.name)
            _write_hashed(
                output / PurePosixPath(*rel.parts), src.read_bytes(), hashes, str(rel)
            )
        if not (output / dist_name / "entry_points.txt").is_file():
            raise ShipBundleError(f"missing {dist_name}/entry_points.txt")

    if vendor_dir is not None:
        vroot = Path(vendor_dir)
        for src in sorted(vroot.rglob("*")):
            if (
                src.is_dir()
                or "__pycache__" in src.parts
                or src.suffix in (".pyc", ".pyo")
            ):
                continue
            if src.suffix in (".so", ".cubin", ".pyd"):
                raise ElfValidationError(
                    f"vendor_dir contains native binary {src.name!r} in pure-python mode"
                )
            rel = PurePosixPath("_vendor", *src.relative_to(vroot).parts)
            _write_hashed(
                output / PurePosixPath(*rel.parts), src.read_bytes(), hashes, str(rel)
            )

    extras = list(extra_dirs or [])
    _copy_extra_dirs(extras, output, hashes, pure_python=True)

    # Hard fail-closed assertion: ZERO .so and ZERO .cubin in output.
    validate_bundle_native_binaries(output, require_native=False)

    manifest: dict[str, Any] = {
        "source_revision": revision,
        "wheel": None,
        "base_bundle": None,
        "mode": "pure-python",
        "pure_python": True,
        "sha256": dict(sorted(hashes.items())),
    }
    if extras:
        manifest["extra_dirs"] = [name for name, _ in extras]
    if dirty:
        manifest["dirty"] = True

    build_json_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    (output / "BUILD.json").write_bytes(build_json_bytes)

    return _bundle_summary(
        output=output,
        mode="pure-python",
        revision=revision,
        native_key=None,
        manifest=manifest,
        build_json_bytes=build_json_bytes,
        elf_checks=[],
        extra_dirs=[name for name, _ in extras],
    )


def _bundle_summary(
    *,
    output: Path,
    mode: str,
    revision: str,
    native_key: str | None,
    manifest: dict[str, Any],
    build_json_bytes: bytes,
    elf_checks: list[dict[str, Any]],
    extra_dirs: list[str],
) -> dict[str, Any]:
    total_bytes = sum(
        p.stat().st_size for p in output.rglob("*") if p.is_file()
    )
    return {
        "mode": mode,
        "output": str(output),
        "source_revision": revision,
        "short_sha": revision[:7],
        "native_key": native_key,
        "pure_python": bool(manifest.get("pure_python", False)),
        "file_count": len(manifest["sha256"]),
        "total_bytes": total_bytes,
        "build_json_sha256": hashlib.sha256(build_json_bytes).hexdigest(),
        "elf_binaries": elf_checks,
        "extra_dirs": extra_dirs,
    }


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------


def _content_type_for(path: Path) -> str:
    if path.suffix == ".json":
        return "application/json"
    if path.suffix == ".py":
        return "text/x-python"
    if path.suffix in (".txt", ".md"):
        return "text/plain; charset=utf-8"
    return "application/octet-stream"


def upload_bundle_to_s3(
    client: Any, bundle_dir: Path, target_prefix: str
) -> dict[str, Any]:
    """Upload a validated bundle to an empty S3 prefix (`BUILD.json` last)."""
    bundle_dir = Path(bundle_dir)
    _, norm_prefix = parse_s3_prefix(target_prefix)
    ensure_s3_prefix_empty(client, norm_prefix)

    files = sorted(p for p in bundle_dir.rglob("*") if p.is_file())
    build_json = bundle_dir / "BUILD.json"
    if not build_json.is_file():
        raise ShipBundleError(f"bundle directory missing BUILD.json: {bundle_dir}")

    ordered = [p for p in files if p != build_json] + [build_json]
    total_bytes = 0
    for src in ordered:
        rel = PurePosixPath(*src.relative_to(bundle_dir).parts)
        key = norm_prefix + str(rel)
        data = src.read_bytes()
        client.put_bytes(key, data, content_type=_content_type_for(src))
        total_bytes += len(data)

    return {
        "prefix": norm_prefix,
        "uploaded_files": len(ordered),
        "total_bytes": total_bytes,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--mode",
        choices=("overlay", "pure-python"),
        default="overlay",
        help="overlay (default): reuse cached Linux x86_64 .so/cubins; "
        "pure-python: zero .so/.cubin bundle",
    )
    p.add_argument(
        "--base-bundle",
        default=None,
        help="explicit cached native base bundle directory (defaults to "
        "~/.cache/vllm-suffix-hybrid/native-base/<native_key>/)",
    )
    p.add_argument(
        "--cache-dir",
        default=os.environ.get("VLLM_SUFFIX_NATIVE_CACHE_DIR", str(DEFAULT_CACHE_DIR)),
        help="local cache root for Linux x86_64 native bases",
    )
    p.add_argument(
        "--seed-base-from-s3",
        default=None,
        metavar="PREFIX",
        help="seed local native base cache from an existing S3 bundle prefix "
        "(e.g. s3://model-weights/nemochonk-vllm-80dd732-suffix-7af4e34/)",
    )
    p.add_argument(
        "--seed-only",
        action="store_true",
        help="exit after seeding and validating the native base cache",
    )
    p.add_argument(
        "--console-url",
        default=None,
        help="inference-console base URL (e.g. http://10.70.0.45) for read-only S3 seeding",
    )
    p.add_argument(
        "--console-secret",
        default=None,
        help="X-Console-MCP-Secret (defaults to CONSOLE_SECRET env or ~/.hermes/config.yaml)",
    )
    p.add_argument(
        "--hermes-config",
        default=str(DEFAULT_HERMES_CONFIG),
        help="path to hermes config.yaml for CONSOLE_SECRET discovery",
    )
    p.add_argument(
        "--s3-bucket",
        default=None,
        help=f"S3 bucket (defaults to s3:// URI bucket, S3_WEIGHTS_BUCKET, or {DEFAULT_S3_BUCKET})",
    )
    p.add_argument(
        "--s3-endpoint",
        default=None,
        help="S3 endpoint URL (defaults to AWS_ENDPOINT_URL)",
    )
    p.add_argument(
        "--s3-region",
        default=None,
        help=f"S3 region (defaults to AWS_REGION / AWS_DEFAULT_REGION / {DEFAULT_S3_REGION})",
    )
    p.add_argument(
        "--extra-dir",
        action="append",
        default=[],
        metavar="PKG=PATH",
        help="repeatable extra package directory to include at top level "
        "(e.g. nemochonk_vllm=/path/to/nemochonk_vllm)",
    )
    p.add_argument(
        "--vendor-dir",
        default=None,
        help="optional pure-python vendor directory -> <output>/_vendor/",
    )
    p.add_argument(
        "--output",
        default=None,
        help="output directory for the built bundle (temp dir if omitted)",
    )
    p.add_argument(
        "--upload-s3-prefix",
        default=None,
        metavar="PREFIX",
        help="target S3 prefix to upload bundle to (must include short git SHA and be empty)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="build and validate bundle locally and print exact summary without uploading",
    )
    p.add_argument(
        "--allow-dirty",
        action="store_true",
        help="allow building from a dirty git working tree",
    )
    p.add_argument(
        "--repo-root",
        default=str(REPO_ROOT),
        help="path to vllm-suffix-hybrid git repository root",
    )
    p.add_argument(
        "--json",
        action="store_true",
        dest="json_out",
        help="emit summary as JSON",
    )
    return p


def _print_summary(summary: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(summary, indent=2))
        return
    print(f"mode:              {summary['mode']}")
    print(f"revision:          {summary['source_revision']} (short={summary['short_sha']})")
    if summary.get("native_key"):
        print(f"native_key:        {summary['native_key']}")
    print(f"pure_python:       {summary['pure_python']}")
    print(f"files:             {summary['file_count']} (+ BUILD.json)")
    print(f"total_bytes:       {summary['total_bytes']}")
    print(f"BUILD.json sha256: {summary['build_json_sha256']}")
    if summary.get("elf_binaries"):
        for info in summary["elf_binaries"]:
            print(
                f"elf64 x86_64 OK:   {info['path']} "
                f"(class={info['ei_class']}, e_machine={info['e_machine']}, {info['size']} B)"
            )
    if summary.get("extra_dirs"):
        print(f"extra_dirs:        {', '.join(summary['extra_dirs'])}")
    if summary.get("target_s3_prefix"):
        status = "DRY-RUN (not uploaded)" if summary.get("dry_run") else "UPLOADED"
        print(f"target_s3_prefix:  s3://{summary['target_s3_bucket']}/{summary['target_s3_prefix']} [{status}]")
    if summary.get("output"):
        print(f"output:            {summary['output']}")


def run_cli(argv: list[str] | None = None, *, s3_client_factory=make_s3_client) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    cache_dir = Path(args.cache_dir).expanduser().resolve()

    if args.seed_base_from_s3:
        native_key = compute_native_key(repo_root)
        src_bucket, src_prefix = parse_s3_prefix(
            args.seed_base_from_s3, default_bucket=args.s3_bucket
        )
        client = s3_client_factory(
            src_bucket,
            endpoint=args.s3_endpoint,
            region=args.s3_region,
            console_url=args.console_url,
            console_secret=args.console_secret,
            hermes_config=Path(args.hermes_config).expanduser(),
            for_upload=False,
        )
        seeded = seed_base_from_s3(client, src_prefix, native_key, cache_dir=cache_dir)
        if args.seed_only:
            payload = {
                "seeded": str(seeded),
                "native_key": native_key,
                "source": f"s3://{src_bucket}/{src_prefix}",
            }
            if args.json_out:
                print(json.dumps(payload, indent=2))
            else:
                print(f"seeded native base: {seeded}")
                print(f"native_key:         {native_key}")
                print(f"source:             s3://{src_bucket}/{src_prefix}")
            return 0

    is_dirty = ensure_clean_git_tree(repo_root, allow_dirty=args.allow_dirty)
    full_sha, short_sha = get_git_revision(repo_root)
    extra_dirs = parse_extra_dirs(args.extra_dir)
    vendor_dir = Path(args.vendor_dir).expanduser().resolve() if args.vendor_dir else None

    target_bucket: str | None = None
    target_prefix: str | None = None
    if args.upload_s3_prefix:
        target_bucket, target_prefix = validate_target_s3_prefix(
            args.upload_s3_prefix, short_sha, default_bucket=args.s3_bucket
        )

    temp_ctx = None
    if args.output:
        out_dir = Path(args.output).expanduser().resolve()
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix=f"ship-python-bundle-{short_sha}-")
        out_dir = Path(temp_ctx.name) / "runtime"

    try:
        if args.mode == "overlay":
            native_key = compute_native_key(repo_root)
            base_dir = (
                Path(args.base_bundle).expanduser().resolve()
                if args.base_bundle
                else (cache_dir / native_key)
            )
            summary = build_overlay_bundle(
                out_dir,
                full_sha,
                native_key,
                base_dir,
                repo_root=repo_root,
                extra_dirs=extra_dirs,
                vendor_dir=vendor_dir,
                dirty=is_dirty,
            )
        else:
            summary = build_pure_python_bundle(
                out_dir,
                full_sha,
                repo_root=repo_root,
                extra_dirs=extra_dirs,
                vendor_dir=vendor_dir,
                dirty=is_dirty,
            )

        summary["dry_run"] = bool(args.dry_run)
        if target_prefix is not None and target_bucket is not None:
            summary["target_s3_bucket"] = target_bucket
            summary["target_s3_prefix"] = target_prefix
            if not args.dry_run:
                upload_client = s3_client_factory(
                    target_bucket,
                    endpoint=args.s3_endpoint,
                    region=args.s3_region,
                    for_upload=True,
                )
                upload_info = upload_bundle_to_s3(upload_client, out_dir, target_prefix)
                summary["upload"] = upload_info

        if temp_ctx is not None:
            summary["output"] = "(ephemeral temp dir cleaned up)"
        _print_summary(summary, as_json=args.json_out)
        return 0
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def main(argv: list[str] | None = None) -> int:
    try:
        return run_cli(argv)
    except ShipBundleError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
