#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Ship a zero-compile Python/Triton/Helion delta overlay bundle in-cluster.

How it works (~5–15 seconds total wall clock, $0 GitHub CI):
  1. Reads `<base-s3-prefix>/BUILD.json` via the console API to get the exact
     `sha256` map of every file already in the base S3 bundle.
  2. Builds the full local Python/Triton/Helion/shim/extra-dir overlay and
     computes the exact content-addressed delta (changed/added files + any
     removed non-native files) against the base `BUILD.json`.
  3. Submits a tiny 0-GPU CPU-only Job (`s3_weights_secret: true`) carrying
     ONLY the lzma-compressed delta (typically <25 KiB!).
  4. Inside the cluster on the 10 Gbps Garage LAN, the Job:
     - Fail-closed checks that `target_prefix` is EMPTY.
     - Downloads & validates `suffix_hybrid/*.so` (strict ELF64 x86_64 header +
       SHA256 match against base `BUILD.json`).
     - Server-side `copy_object`s all unchanged files from `base_prefix` to
       `target_prefix` in parallel (skipping deleted non-native files and
       files replaced by the delta).
     - Uploads the fresh delta files and writes a fresh `BUILD.json` with
       complete `sha256` map for every file in `target_prefix`.
     - Re-lists `target_prefix` to verify exact object count & byte count.
  5. Deletes the temporary upload Job on exit (unless `--keep-job`).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import lzma
from pathlib import Path
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import ship_python_bundle as spb  # noqa: E402

DEFAULT_CONSOLE_URL = "http://10.70.0.45"
DEFAULT_NODE = "maas-inference-worker-04"
DEFAULT_IMAGE = "vllm/vllm-openai:v0.36.0"
DEFAULT_NAMESPACE = "maas-inference"
CHUNK_SIZE = 7500
MAX_CHUNKS = 48
MAX_HTTP_BODY_BYTES = 240 * 1024

_REMOTE_RUNNER = r'''
import base64, concurrent.futures, hashlib, io, json, lzma, os, struct, tarfile, time
from pathlib import Path
import boto3
from botocore.config import Config

BUCKET = os.environ.get("S3_WEIGHTS_BUCKET", "model-weights")
BASE_PREFIX = os.environ["BASE_PREFIX"].rstrip("/") + "/"
TARGET_PREFIX = os.environ["TARGET_PREFIX"].rstrip("/") + "/"
SOURCE_REV = os.environ["SOURCE_REV"]
NATIVE_KEY = os.environ["NATIVE_KEY"]
EXPECTED_DELTA_SHA256 = os.environ["DELTA_SHA256"]
DELETED_FILES = set(json.loads(os.environ["DELETED_JSON"]))
DIRTY = os.environ.get("DIRTY", "0") == "1"

s3 = boto3.client(
    "s3",
    endpoint_url=os.environ["AWS_ENDPOINT_URL"],
    aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
    region_name=os.environ.get("AWS_REGION", "garage"),
    config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 5}),
)

# 1. Fail-closed: target prefix MUST be empty
existing = s3.list_objects_v2(Bucket=BUCKET, Prefix=TARGET_PREFIX, MaxKeys=1)
if existing.get("Contents"):
    raise SystemExit(f"ERROR: target prefix s3://{BUCKET}/{TARGET_PREFIX} is NOT empty!")

# 2. Reassemble and verify delta .tar.xz
n_chunks = int(os.environ["N_CHUNKS"])
b64_data = "".join(os.environ[f"P_{i:02d}"] for i in range(n_chunks))
txz_bytes = base64.b64decode(b64_data) if n_chunks > 0 else b""
got_sha = hashlib.sha256(txz_bytes).hexdigest()
if got_sha != EXPECTED_DELTA_SHA256:
    raise SystemExit(f"ERROR: delta sha256 mismatch: expected {EXPECTED_DELTA_SHA256}, got {got_sha}")

work = Path("/tmp/delta")
work.mkdir(parents=True, exist_ok=True)
delta_files = {}
if txz_bytes:
    with tarfile.open(fileobj=io.BytesIO(lzma.decompress(txz_bytes)), mode="r:") as tf:
        for m in tf.getmembers():
            if m.name.startswith("/") or ".." in Path(m.name).parts:
                raise SystemExit(f"ERROR: unsafe tar member {m.name}")
        tf.extractall(work)
    for p in sorted(work.rglob("*")):
        if p.is_file():
            rel = p.relative_to(work).as_posix()
            delta_files[rel] = (p, p.read_bytes())

# 3. Read base BUILD.json and list all base objects
t0 = time.time()
base_build_raw = s3.get_object(Bucket=BUCKET, Key=BASE_PREFIX + "BUILD.json")["Body"].read()
base_build = json.loads(base_build_raw.decode("utf-8"))
base_sha_map = base_build.get("sha256") or base_build.get("files") or {}

base_objs = {}
for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=BASE_PREFIX):
    for obj in page.get("Contents", []):
        rel = obj["Key"][len(BASE_PREFIX):]
        if rel and not rel.endswith("/") and rel != "BUILD.json":
            base_objs[rel] = obj["Size"]

if not base_objs:
    raise SystemExit(f"ERROR: base prefix s3://{BUCKET}/{BASE_PREFIX} has no objects")

# 4. Validate every native .so (ELF64 LE x86_64 + SHA256 against base BUILD.json)
so_rels = sorted(r for r in base_objs if r.startswith("suffix_hybrid/") and r.endswith(".so"))
if not so_rels:
    raise SystemExit("ERROR: no suffix_hybrid/*.so found in base prefix!")
for rel in so_rels:
    raw = s3.get_object(Bucket=BUCKET, Key=BASE_PREFIX + rel)["Body"].read()
    exp = base_sha_map.get(rel)
    if exp:
        got = hashlib.sha256(raw).hexdigest()
        if got != exp:
            raise SystemExit(f"ERROR: base {rel} SHA256 mismatch: {got} != {exp}")
    if len(raw) < 20 or raw[:4] != b"\x7fELF" or raw[4] != 2 or raw[5] != 1:
        raise SystemExit(f"ERROR: invalid ELF64 LE header on {rel}")
    e_machine = struct.unpack("<H", raw[18:20])[0]
    if e_machine != 62:
        raise SystemExit(f"ERROR: expected x86_64 (62), got e_machine={e_machine} on {rel}")
print(f"elf64_x86_64_ok: {so_rels} verified in {time.time()-t0:.2f}s", flush=True)

# 5. Determine exact unchanged copy set and upload delta set
copy_rels = sorted(
    r for r in base_objs
    if r not in delta_files and r not in DELETED_FILES
)

t1 = time.time()
def copy_one(rel):
    s3.copy_object(
        Bucket=BUCKET,
        Key=TARGET_PREFIX + rel,
        CopySource={"Bucket": BUCKET, "Key": BASE_PREFIX + rel},
    )
    return base_objs[rel]

def put_one(item):
    rel, (path, raw) = item
    ct = "application/json" if rel.endswith(".json") else (
        "text/x-python" if rel.endswith(".py") else "application/octet-stream"
    )
    s3.put_object(Bucket=BUCKET, Key=TARGET_PREFIX + rel, Body=raw, ContentType=ct)
    return len(raw)

with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
    copied_sizes = list(ex.map(copy_one, copy_rels))
    put_sizes = list(ex.map(put_one, sorted(delta_files.items())))

# 6. Build and upload fresh BUILD.json preserving the exact `sha256` schema
new_sha_map = {}
for rel in copy_rels:
    if rel in base_sha_map:
        new_sha_map[rel] = base_sha_map[rel]
for rel, (_, raw) in sorted(delta_files.items()):
    new_sha_map[rel] = hashlib.sha256(raw).hexdigest()

build_meta = dict(base_build)
build_meta.update({
    "source_revision": SOURCE_REV,
    "native_key": NATIVE_KEY,
    "pure_python": False,
    "dirty": DIRTY,
    "overlay_base_prefix": BASE_PREFIX.rstrip("/"),
    "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "sha256": dict(sorted(new_sha_map.items())),
})
build_bytes = (json.dumps(build_meta, indent=2, sort_keys=True) + "\n").encode("utf-8")
s3.put_object(
    Bucket=BUCKET,
    Key=TARGET_PREFIX + "BUILD.json",
    Body=build_bytes,
    ContentType="application/json",
)

expected_count = len(copy_rels) + len(delta_files) + 1
expected_bytes = sum(copied_sizes) + sum(put_sizes) + len(build_bytes)

# 7. Verify exact object count & byte count in TARGET_PREFIX
up_count = 0
up_bytes = 0
for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=TARGET_PREFIX):
    for obj in page.get("Contents", []):
        up_count += 1
        up_bytes += obj["Size"]

if up_count != expected_count or up_bytes != expected_bytes:
    raise SystemExit(
        f"ERROR: upload verification mismatch: s3=({up_count}, {up_bytes}) != expected=({expected_count}, {expected_bytes})"
    )

print(
    f"SHIP_OVERLAY_OK prefix={TARGET_PREFIX.rstrip('/')} files={up_count} "
    f"copied={len(copy_rels)} updated={len(delta_files)} deleted={len(DELETED_FILES)} "
    f"bytes={up_bytes} elapsed_s={time.time()-t1:.2f}",
    flush=True,
)
'''


def _console_request(
    console_url: str,
    secret: str,
    method: str,
    path: str,
    body: dict | None = None,
) -> dict:
    url = console_url.rstrip("/") + path
    data = None
    headers = {spb.CONSOLE_SECRET_HEADER: secret}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {exc.code} {method} {path}: {detail[:500]}") from exc


def fetch_base_build_json(console_url: str, secret: str, base_prefix: str) -> dict:
    key = base_prefix.rstrip("/") + "/BUILD.json"
    q = urllib.parse.urlencode({"key": key})
    data = _console_request(console_url, secret, "GET", f"/api/s3/object?{q}")
    txt = max((v for v in data.values() if isinstance(v, str)), key=len, default="")
    if not txt:
        raise RuntimeError(f"empty BUILD.json response for {key}")
    return json.loads(txt)


def build_delta_txz(
    repo_root: Path,
    full_sha: str,
    extra_dirs: list[tuple[str, Path]],
    base_sha_map: dict[str, str],
    *,
    dirty: bool,
) -> tuple[bytes, list[str], list[str]]:
    with tempfile.TemporaryDirectory(prefix="overlay-delta-") as td:
        out_dir = Path(td) / "overlay"
        spb.build_pure_python_bundle(
            out_dir,
            full_sha,
            repo_root=repo_root,
            extra_dirs=extra_dirs,
            dirty=dirty,
        )
        build_json = out_dir / "BUILD.json"
        if build_json.exists():
            build_json.unlink()

        local_files: dict[str, tuple[Path, bytes, str]] = {}
        for p in sorted(out_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(out_dir).as_posix()
            raw = p.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            local_files[rel] = (p, raw, sha)

        changed_rels: list[str] = []
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:") as tf:
            for rel, (_, raw, sha) in sorted(local_files.items()):
                if base_sha_map.get(rel) == sha:
                    continue
                changed_rels.append(rel)
                ti = tarfile.TarInfo(name=rel)
                ti.size = len(raw)
                ti.mode = 0o644
                ti.mtime = 0
                tf.addfile(ti, io.BytesIO(raw))

        deleted_rels = sorted(
            rel
            for rel in base_sha_map
            if rel != "BUILD.json"
            and not spb._is_native_base_member(rel)
            and rel not in local_files
        )
        txz = lzma.compress(buf.getvalue(), preset=9) if changed_rels else b""
        return txz, changed_rels, deleted_rels


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-s3-prefix", required=True, help="Existing S3 prefix with Linux x86_64 native base")
    ap.add_argument("--target-s3-prefix", required=True, help="New empty S3 prefix (must include short git SHA)")
    ap.add_argument("--extra-dir", action="append", default=[], metavar="PKG=PATH")
    ap.add_argument("--console-url", default=DEFAULT_CONSOLE_URL)
    ap.add_argument("--node", default=DEFAULT_NODE)
    ap.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    ap.add_argument("--image", default=DEFAULT_IMAGE)
    ap.add_argument("--repo-root", default=str(spb.REPO_ROOT))
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-job", action="store_true")
    ap.add_argument("--timeout-s", type=int, default=180)
    args = ap.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    is_dirty = spb.ensure_clean_git_tree(repo_root, allow_dirty=args.allow_dirty)
    full_sha, short_sha = spb.get_git_revision(repo_root)
    native_key = spb.compute_native_key(repo_root)
    extra_dirs = spb.parse_extra_dirs(args.extra_dir)
    _, target_prefix = spb.validate_target_s3_prefix(args.target_s3_prefix, short_sha)
    _, base_prefix = spb.parse_s3_prefix(args.base_s3_prefix)

    secret = spb.read_console_secret()
    if not secret:
        raise SystemExit("ERROR: could not read X-Console-MCP-Secret from ~/.hermes/config.yaml")

    base_build = fetch_base_build_json(args.console_url, secret, base_prefix)
    base_sha_map = base_build.get("sha256") or base_build.get("files") or {}
    if not base_sha_map:
        raise SystemExit(f"ERROR: base BUILD.json at {base_prefix} has no sha256 map")

    txz, changed_rels, deleted_rels = build_delta_txz(
        repo_root, full_sha, extra_dirs, base_sha_map, dirty=is_dirty
    )
    txz_sha = hashlib.sha256(txz).hexdigest()
    b64 = base64.b64encode(txz).decode("ascii") if txz else ""
    chunks = [b64[i : i + CHUNK_SIZE] for i in range(0, len(b64), CHUNK_SIZE)] if b64 else []
    if len(chunks) > MAX_CHUNKS:
        raise SystemExit(f"ERROR: delta .tar.xz needs {len(chunks)} chunks > MAX_CHUNKS={MAX_CHUNKS}")

    runner_z = base64.b64encode(zlib.compress(_REMOTE_RUNNER.encode("utf-8"), 9)).decode("ascii")
    job_name = f"ship-ovl-{short_sha}-{int(time.time()) % 10000:04d}"
    env = [
        {"name": "RUNNER_Z", "value": runner_z},
        {"name": "BASE_PREFIX", "value": base_prefix.rstrip("/")},
        {"name": "TARGET_PREFIX", "value": target_prefix.rstrip("/")},
        {"name": "SOURCE_REV", "value": full_sha},
        {"name": "NATIVE_KEY", "value": native_key},
        {"name": "DELTA_SHA256", "value": txz_sha},
        {"name": "DELETED_JSON", "value": json.dumps(deleted_rels)},
        {"name": "DIRTY", "value": "1" if is_dirty else "0"},
        {"name": "N_CHUNKS", "value": str(len(chunks))},
    ] + [{"name": f"P_{i:02d}", "value": c} for i, c in enumerate(chunks)]

    payload = {
        "namespace": args.namespace,
        "name": job_name,
        "node": args.node,
        "gpus": 0,
        "cpu_millis": 2000,
        "memory_mib": 2048,
        "scratch_gib": 5,
        "shared_mib": 1024,
        "shm_mib": 128,
        "deadline_seconds": 300,
        "ttl_seconds": 120,
        "restarts": 0,
        "s3_weights_secret": True,
        "image": args.image,
        "command": [
            "python3",
            "-c",
            "import os,base64,zlib;exec(zlib.decompress(base64.b64decode(os.environ['RUNNER_Z'])).decode())",
        ],
        "env": env,
    }
    body_bytes = len(json.dumps(payload).encode("utf-8"))
    print(
        f"delta_ready: rev={short_sha} native_key={native_key[:12]}.. "
        f"base_files={len(base_sha_map)} changed={len(changed_rels)} deleted={len(deleted_rels)} "
        f"txz={len(txz)}B chunks={len(chunks)} http_body={body_bytes}B"
    )
    for rel in changed_rels[:25]:
        print(f"  + {rel}")
    if len(changed_rels) > 25:
        print(f"  ... (+{len(changed_rels) - 25} more)")
    for rel in deleted_rels[:10]:
        print(f"  - {rel}")
    if len(deleted_rels) > 10:
        print(f"  ... (-{len(deleted_rels) - 10} more)")

    if body_bytes > MAX_HTTP_BODY_BYTES:
        raise SystemExit(f"ERROR: HTTP body {body_bytes}B exceeds {MAX_HTTP_BODY_BYTES}B console cap")

    if args.dry_run:
        print(f"DRY-RUN OK: base={base_prefix} -> target={target_prefix} job={job_name}")
        return 0

    print(f"submitting in-cluster overlay job {args.namespace}/{job_name} on {args.node}...", flush=True)
    _console_request(args.console_url, secret, "POST", "/api/training/jobs", payload)

    deadline = time.time() + args.timeout_s
    final_status = None
    try:
        while time.time() < deadline:
            jobs = _console_request(args.console_url, secret, "GET", "/api/training/jobs")
            job_list = (
                jobs.get("training_jobs") or jobs.get("jobs") or []
                if isinstance(jobs, dict)
                else jobs
            )
            rec = next((j for j in job_list if j.get("name") == job_name), None)
            if rec:
                st = str(rec.get("state") or rec.get("status") or rec.get("phase") or rec.get("pod_phase") or "").lower()
                succeeded = int(rec.get("succeeded") or 0)
                failed = int(rec.get("failed") or 0)
                if succeeded >= 1 or st in ("succeeded", "complete", "completed"):
                    final_status = "succeeded"
                    break
                if failed >= 1 or st in ("failed", "error"):
                    final_status = "failed"
                    break
            time.sleep(2.0)

        logs_obj = _console_request(
            args.console_url, secret, "GET", f"/api/training/jobs/{args.namespace}/{job_name}/logs?tail=200"
        )
        log_text = max((v for v in logs_obj.values() if isinstance(v, str)), key=len, default=str(logs_obj))
        print("--- JOB LOGS ---")
        print(log_text.strip())
        print("--- END LOGS ---")

        if final_status != "succeeded" or "SHIP_OVERLAY_OK" not in log_text:
            raise SystemExit(f"ERROR: in-cluster overlay job did not succeed (status={final_status})")
        return 0
    finally:
        if not args.keep_job:
            try:
                _console_request(args.console_url, secret, "DELETE", f"/api/training/jobs/{args.namespace}/{job_name}")
                print(f"cleaned up job {args.namespace}/{job_name}")
            except Exception as exc:
                print(f"WARNING: failed to delete job {job_name}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
