# SPDX-License-Identifier: Apache-2.0
"""Hermetic unit tests for scripts/ship_python_bundle.py."""
from __future__ import annotations

import base64
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import threading
from typing import Any
import urllib.parse

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO / "scripts" / "ship_python_bundle.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("ship_python_bundle", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_elf(
    *,
    ei_class: int = 2,
    ei_data: int = 1,
    e_machine: int = 62,
    e_type: int = 3,
    payload: bytes = b"\x00" * 64,
) -> bytes:
    """Build a synthetic ELF header with the given class, endianness, and machine."""
    e_ident = bytearray(16)
    e_ident[0:4] = b"\x7fELF"
    e_ident[4] = ei_class
    e_ident[5] = ei_data
    e_ident[6] = 1  # EV_CURRENT
    endian = "<" if ei_data == 1 else ">"
    return bytes(e_ident) + struct.pack(endian + "HH", e_type, e_machine) + payload


class InMemoryS3Client:
    """Hermetic in-memory S3 client matching the ship_python_bundle interface."""

    def __init__(self, initial: dict[str, bytes] | None = None) -> None:
        self.objects: dict[str, bytes] = dict(initial or {})
        self.put_order: list[str] = []

    def list_keys(self, prefix: str) -> list[str]:
        return sorted(k for k in self.objects if k.startswith(prefix))

    def get_bytes(self, key: str) -> bytes:
        if key not in self.objects:
            raise KeyError(key)
        return self.objects[key]

    def put_bytes(
        self, key: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> None:
        self.objects[key] = data
        self.put_order.append(key)


def _make_cached_base(
    base_dir: Path,
    native_key: str,
    *,
    so_bytes: bytes | None = None,
    include_key_file: bool = True,
) -> Path:
    so_data = so_bytes if so_bytes is not None else _make_elf()
    cubin_data = b"fake-sm120-cubin-payload"
    vendor_data = b"HELION_VERSION = '1.5.0'\n"
    (base_dir / "suffix_hybrid" / "oxide_cubins").mkdir(parents=True, exist_ok=True)
    (base_dir / "_vendor" / "helion").mkdir(parents=True, exist_ok=True)
    (base_dir / "suffix_hybrid" / "_native.abi3.so").write_bytes(so_data)
    (base_dir / "suffix_hybrid" / "oxide_cubins" / "nvfp4_gemm.cubin").write_bytes(
        cubin_data
    )
    (base_dir / "suffix_hybrid" / "oxide_cubins" / "manifest.json").write_text(
        json.dumps({"kernels": [{"file": "nvfp4_gemm.cubin", "sha256": hashlib.sha256(cubin_data).hexdigest()}]})
    )
    (base_dir / "_vendor" / "helion" / "__init__.py").write_bytes(vendor_data)
    (base_dir / "BUILD.json").write_text(
        json.dumps(
            {
                "source_revision": "0" * 40,
                "sha256": {
                    "suffix_hybrid/_native.abi3.so": hashlib.sha256(so_data).hexdigest(),
                    "suffix_hybrid/oxide_cubins/nvfp4_gemm.cubin": hashlib.sha256(cubin_data).hexdigest(),
                    "_vendor/helion/__init__.py": hashlib.sha256(vendor_data).hexdigest(),
                },
            }
        )
    )
    if include_key_file:
        (base_dir / ".native_key").write_text(f"{native_key}\n", encoding="utf-8")
    return base_dir


def _init_temp_git_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


# ---------------------------------------------------------------------------
# 1. Strict ELF64 x86_64 validator tests
# ---------------------------------------------------------------------------


def test_elf_validator_accepts_linux_elf64_x86_64(tmp_path):
    mod = _load_mod()
    so = tmp_path / "_native.abi3.so"
    so.write_bytes(_make_elf(ei_class=2, ei_data=1, e_machine=62))
    info = mod.validate_elf64_x86_64(so)
    assert info["ei_class"] == 2
    assert info["ei_data"] == 1
    assert info["e_machine"] == 62


@pytest.mark.parametrize(
    "label,raw,match",
    [
        ("macho_64_le", b"\xcf\xfa\xed\xfe" + b"\x00" * 60, "Mach-O"),
        ("macho_fat", b"\xca\xfe\xba\xbe" + b"\x00" * 60, "Mach-O"),
        ("elf_aarch64", _make_elf(ei_class=2, ei_data=1, e_machine=183), "ARM64"),
        ("elf_32bit", _make_elf(ei_class=1, ei_data=1, e_machine=62), "ELF64"),
        ("elf_big_endian", _make_elf(ei_class=2, ei_data=2, e_machine=62), "little-endian"),
        ("non_elf", b"not-an-elf-binary-at-all-1234567890", "not an ELF"),
        ("truncated", b"\x7fELF\x02\x01", "truncated"),
    ],
)
def test_elf_validator_rejects_bad_binaries(tmp_path, label, raw, match):
    mod = _load_mod()
    so = tmp_path / f"{label}.so"
    so.write_bytes(raw)
    with pytest.raises(mod.ElfValidationError, match=match):
        mod.validate_elf64_x86_64(so)


def test_elf_validator_rejects_missing_file(tmp_path):
    mod = _load_mod()
    with pytest.raises(mod.ElfValidationError, match="missing native extension"):
        mod.validate_elf64_x86_64(tmp_path / "does_not_exist.so")


# ---------------------------------------------------------------------------
# 2. native_key drift fail-closed tests
# ---------------------------------------------------------------------------


def test_native_key_drift_fails_closed(tmp_path):
    mod = _load_mod()
    current_key = mod.compute_native_key(REPO)
    assert len(current_key) == 64

    stale_base = _make_cached_base(tmp_path / "stale_base", "0" * 64)
    with pytest.raises(mod.NativeKeyMismatchError, match="Rust/oxide inputs changed"):
        mod.build_overlay_bundle(
            tmp_path / "out_stale",
            "a" * 40,
            current_key,
            stale_base,
            repo_root=REPO,
        )

    missing_key_base = _make_cached_base(
        tmp_path / "missing_key_base", current_key, include_key_file=False
    )
    with pytest.raises(mod.NativeKeyMismatchError, match="missing .native_key"):
        mod.build_overlay_bundle(
            tmp_path / "out_missing",
            "a" * 40,
            current_key,
            missing_key_base,
            repo_root=REPO,
        )


# ---------------------------------------------------------------------------
# 3. Dirty git tree guard tests
# ---------------------------------------------------------------------------


def test_dirty_git_tree_refused_unless_allow_dirty(tmp_path):
    mod = _load_mod()
    repo = tmp_path / "repo"
    head = _init_temp_git_repo(repo)
    assert mod.get_git_revision(repo) == (head, head[:7])
    assert mod.ensure_clean_git_tree(repo, allow_dirty=False) is False

    # Dirty via untracked file
    (repo / "untracked.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(mod.DirtyTreeError, match="dirty git working tree"):
        mod.ensure_clean_git_tree(repo, allow_dirty=False)
    assert mod.ensure_clean_git_tree(repo, allow_dirty=True) is True

    # Dirty via modified tracked file
    (repo / "untracked.py").unlink()
    (repo / "README.md").write_text("modified\n", encoding="utf-8")
    with pytest.raises(mod.DirtyTreeError, match="README.md"):
        mod.ensure_clean_git_tree(repo, allow_dirty=False)
    assert mod.ensure_clean_git_tree(repo, allow_dirty=True) is True


# ---------------------------------------------------------------------------
# 4. Overlay build + --extra-dir tests
# ---------------------------------------------------------------------------


def test_overlay_build_with_extra_dir_and_manifest_integrity(tmp_path):
    mod = _load_mod()
    native_key = mod.compute_native_key(REPO)
    elf_bytes = _make_elf(payload=b"linux-x86_64-native-sentinel")
    base = _make_cached_base(tmp_path / "base", native_key, so_bytes=elf_bytes)

    extra = tmp_path / "nemochonk_vllm"
    (extra / "sub" / "__pycache__").mkdir(parents=True)
    (extra / "__init__.py").write_text("NEMOCHONK = True\n", encoding="utf-8")
    (extra / "sub" / "kernel.py").write_text("def k(): return 42\n", encoding="utf-8")
    (extra / "sub" / "__pycache__" / "kernel.cpython-311.pyc").write_bytes(b"pyc")

    out = tmp_path / "out"
    rev = "deadbeef" + "0" * 32
    summary = mod.build_overlay_bundle(
        out,
        rev,
        native_key,
        base,
        repo_root=REPO,
        extra_dirs=[("nemochonk_vllm", extra)],
    )

    assert summary["mode"] == "overlay"
    assert summary["pure_python"] is False
    assert summary["native_key"] == native_key
    assert summary["extra_dirs"] == ["nemochonk_vllm"]
    assert len(summary["elf_binaries"]) == 1

    # Preserved Linux ELF64 x86_64 .so, cubin, and _vendor
    assert (out / "suffix_hybrid" / "_native.abi3.so").read_bytes() == elf_bytes
    assert (out / "suffix_hybrid" / "oxide_cubins" / "nvfp4_gemm.cubin").is_file()
    assert (out / "_vendor" / "helion" / "__init__.py").is_file()
    # Fresh Python files overlaid from checkout
    assert (out / "suffix_hybrid" / "helion_kernels" / "nvfp4_gemm.py").is_file()
    assert (out / "sitecustomize.py").is_file()
    assert (out / "deep_gemm" / "__init__.py").is_file()
    assert (out / "ficache.py").is_file()
    # Extra dir included, pycache excluded
    assert (out / "nemochonk_vllm" / "__init__.py").read_text() == "NEMOCHONK = True\n"
    assert (out / "nemochonk_vllm" / "sub" / "kernel.py").is_file()
    assert not (out / "nemochonk_vllm" / "sub" / "__pycache__").exists()
    # Cache metadata not leaked into bundle
    assert not (out / ".native_key").exists()

    manifest = json.loads((out / "BUILD.json").read_text(encoding="utf-8"))
    assert manifest["source_revision"] == rev
    assert manifest["wheel"] is None
    assert manifest["base_bundle"] == str(base.resolve())
    assert manifest["mode"] == "overlay"
    assert manifest["pure_python"] is False
    assert manifest["native_key"] == native_key
    assert manifest["extra_dirs"] == ["nemochonk_vllm"]
    assert ".native_key" not in manifest["sha256"]
    assert "BUILD.json" not in manifest["sha256"]
    assert "nemochonk_vllm/__init__.py" in manifest["sha256"]
    assert "nemochonk_vllm/sub/kernel.py" in manifest["sha256"]

    # Every single BUILD.json sha256 entry matches disk byte-for-byte
    for rel, expected_digest in manifest["sha256"].items():
        actual_digest = hashlib.sha256((out / rel).read_bytes()).hexdigest()
        assert actual_digest == expected_digest, f"hash mismatch for {rel}"


def test_overlay_rejects_macho_in_base_and_in_extra_dir(tmp_path):
    mod = _load_mod()
    native_key = mod.compute_native_key(REPO)

    macho_base = _make_cached_base(
        tmp_path / "macho_base", native_key, so_bytes=b"\xcf\xfa\xed\xfe" + b"\x00" * 60
    )
    with pytest.raises(mod.ElfValidationError, match="Mach-O"):
        mod.build_overlay_bundle(
            tmp_path / "out_macho", "a" * 40, native_key, macho_base, repo_root=REPO
        )

    good_base = _make_cached_base(tmp_path / "good_base", native_key)
    bad_extra = tmp_path / "bad_extra"
    bad_extra.mkdir()
    (bad_extra / "evil.so").write_bytes(b"\xcf\xfa\xed\xfe" + b"\x00" * 60)
    with pytest.raises(mod.ElfValidationError, match="Mach-O"):
        mod.build_overlay_bundle(
            tmp_path / "out_bad_extra",
            "a" * 40,
            native_key,
            good_base,
            repo_root=REPO,
            extra_dirs=[("bad_extra", bad_extra)],
        )


def test_parse_extra_dirs_validation(tmp_path):
    mod = _load_mod()
    d = tmp_path / "pkg"
    d.mkdir()
    assert mod.parse_extra_dirs([f"my_pkg={d}"]) == [("my_pkg", d.resolve())]

    with pytest.raises(mod.ShipBundleError, match="expected <pkg_name>=<path>"):
        mod.parse_extra_dirs(["missing_equals"])
    with pytest.raises(mod.ShipBundleError, match="unsafe --extra-dir package name"):
        mod.parse_extra_dirs([f"../escape={d}"])
    with pytest.raises(mod.ShipBundleError, match="duplicate"):
        mod.parse_extra_dirs([f"dup={d}", f"dup={d}"])
    with pytest.raises(mod.ShipBundleError, match="not a directory"):
        mod.parse_extra_dirs([f"missing={tmp_path / 'nope'}"])


# ---------------------------------------------------------------------------
# 5. --mode pure-python tests
# ---------------------------------------------------------------------------


def test_pure_python_mode_has_zero_so_and_cubin(tmp_path):
    mod = _load_mod()
    extra = tmp_path / "nemochonk_vllm"
    extra.mkdir()
    (extra / "__init__.py").write_text("PURE = 1\n", encoding="utf-8")

    out = tmp_path / "pure_out"
    rev = "cafebabe" + "1" * 32
    summary = mod.build_pure_python_bundle(
        out,
        rev,
        repo_root=REPO,
        extra_dirs=[("nemochonk_vllm", extra)],
    )

    assert summary["mode"] == "pure-python"
    assert summary["pure_python"] is True
    assert summary["elf_binaries"] == []
    assert list(out.rglob("*.so")) == []
    assert list(out.rglob("*.cubin")) == []
    assert not (out / "suffix_hybrid" / "_native.abi3.so").exists()
    assert (out / "suffix_hybrid" / "__init__.py").is_file()
    assert (out / "sitecustomize.py").is_file()
    assert (out / "deep_gemm" / "__init__.py").is_file()
    assert (out / "ficache.py").is_file()
    assert (out / "nemochonk_vllm" / "__init__.py").is_file()

    manifest = json.loads((out / "BUILD.json").read_text(encoding="utf-8"))
    assert manifest["pure_python"] is True
    assert manifest["mode"] == "pure-python"
    assert manifest["wheel"] is None
    assert manifest["base_bundle"] is None
    assert not any(k.endswith((".so", ".cubin")) for k in manifest["sha256"])


def test_pure_python_mode_rejects_native_binary_in_extra_dir(tmp_path):
    mod = _load_mod()
    extra = tmp_path / "extra_with_so"
    extra.mkdir()
    (extra / "native.so").write_bytes(_make_elf())
    with pytest.raises(mod.ElfValidationError, match="forbidden in --mode pure-python"):
        mod.build_pure_python_bundle(
            tmp_path / "out",
            "b" * 40,
            repo_root=REPO,
            extra_dirs=[("extra_with_so", extra)],
        )


# ---------------------------------------------------------------------------
# 6. S3 prefix guards & upload tests
# ---------------------------------------------------------------------------


def test_target_s3_prefix_requires_short_sha_and_valid_path():
    mod = _load_mod()
    bucket, prefix = mod.validate_target_s3_prefix(
        "s3://model-weights/nemochonk-vllm-80dd732-suffix-7af4e34", "7af4e34"
    )
    assert bucket == "model-weights"
    assert prefix == "nemochonk-vllm-80dd732-suffix-7af4e34/"

    bucket2, prefix2 = mod.validate_target_s3_prefix(
        "suffix-hybrid-7af4e34/", "7af4e34", default_bucket="custom-bucket"
    )
    assert bucket2 == "custom-bucket"
    assert prefix2 == "suffix-hybrid-7af4e34/"

    with pytest.raises(mod.S3PrefixError, match="must contain the short git SHA"):
        mod.validate_target_s3_prefix("s3://model-weights/shared-latest/", "7af4e34")

    with pytest.raises(mod.S3PrefixError, match="unsafe S3 prefix"):
        mod.validate_target_s3_prefix("s3://model-weights/../7af4e34/", "7af4e34")

    with pytest.raises(mod.S3PrefixError, match="empty"):
        mod.validate_target_s3_prefix("s3://model-weights/", "7af4e34")


def test_upload_refuses_non_empty_s3_prefix_and_uploads_build_json_last(tmp_path):
    mod = _load_mod()
    out = tmp_path / "bundle"
    mod.build_pure_python_bundle(out, "1234567" + "a" * 33, repo_root=REPO)

    # Non-empty prefix MUST be refused loudly with zero writes
    non_empty = InMemoryS3Client({"plugin-1234567/BUILD.json": b"{}"})
    with pytest.raises(mod.S3PrefixError, match="refusing to overwrite non-empty S3 prefix"):
        mod.upload_bundle_to_s3(non_empty, out, "plugin-1234567/")
    assert non_empty.put_order == []

    # Empty prefix succeeds and uploads BUILD.json last
    empty = InMemoryS3Client()
    res = mod.upload_bundle_to_s3(empty, out, "plugin-1234567/")
    assert res["prefix"] == "plugin-1234567/"
    assert res["uploaded_files"] == len(empty.put_order)
    assert empty.put_order[-1] == "plugin-1234567/BUILD.json"
    assert "plugin-1234567/sitecustomize.py" in empty.objects


# ---------------------------------------------------------------------------
# 7. Native base seeding (S3 & Console API) + SigV4 / Hermes secret tests
# ---------------------------------------------------------------------------


def test_seed_base_from_s3_filters_members_verifies_sha_and_elf(tmp_path):
    mod = _load_mod()
    elf = _make_elf(payload=b"real-linux-x86_64-payload")
    cubin = b"oxide-cubin-bytes"
    vendor = b"V = 1\n"
    build_json = json.dumps(
        {
            "source_revision": "7af4e34" + "0" * 33,
            "sha256": {
                "suffix_hybrid/_native.abi3.so": hashlib.sha256(elf).hexdigest(),
                "suffix_hybrid/oxide_cubins/k.cubin": hashlib.sha256(cubin).hexdigest(),
                "_vendor/helion/__init__.py": hashlib.sha256(vendor).hexdigest(),
                "suffix_hybrid/stale_python.py": hashlib.sha256(b"OLD=1").hexdigest(),
            },
        }
    ).encode("utf-8")

    src_prefix = "nemochonk-vllm-80dd732-suffix-7af4e34/"
    s3 = InMemoryS3Client(
        {
            src_prefix + "BUILD.json": build_json,
            src_prefix + "suffix_hybrid/_native.abi3.so": elf,
            src_prefix + "suffix_hybrid/oxide_cubins/k.cubin": cubin,
            src_prefix + "_vendor/helion/__init__.py": vendor,
            src_prefix + "suffix_hybrid/stale_python.py": b"OLD=1",
            src_prefix + "sitecustomize.py": b"# old sitecustomize",
        }
    )

    native_key = "a" * 64
    cache_dir = tmp_path / "cache"
    seeded = mod.seed_base_from_s3(s3, src_prefix, native_key, cache_dir=cache_dir)
    assert seeded == cache_dir / native_key
    assert (seeded / ".native_key").read_text().strip() == native_key
    assert (seeded / "suffix_hybrid" / "_native.abi3.so").read_bytes() == elf
    assert (seeded / "suffix_hybrid" / "oxide_cubins" / "k.cubin").read_bytes() == cubin
    assert (seeded / "_vendor" / "helion" / "__init__.py").read_bytes() == vendor
    assert (seeded / "BUILD.json").is_file()
    # Non-native Python files are NOT cached in native base
    assert not (seeded / "suffix_hybrid" / "stale_python.py").exists()
    assert not (seeded / "sitecustomize.py").exists()


def test_seed_base_rejects_macho_and_sha_mismatch_without_leaving_corrupt_cache(tmp_path):
    mod = _load_mod()
    src_prefix = "bundle-bad/"
    cache_dir = tmp_path / "cache"

    # Case 1: Mach-O binary in S3 -> ElfValidationError, cache stays clean
    macho = b"\xcf\xfa\xed\xfe" + b"\x00" * 60
    s3_macho = InMemoryS3Client(
        {
            src_prefix + "suffix_hybrid/_native.abi3.so": macho,
        }
    )
    with pytest.raises(mod.ElfValidationError, match="Mach-O"):
        mod.seed_base_from_s3(s3_macho, src_prefix, "b" * 64, cache_dir=cache_dir)
    assert not (cache_dir / ("b" * 64)).exists()

    # Case 2: SHA256 mismatch (e.g. corrupted binary) -> S3ClientError, cache stays clean
    elf = _make_elf()
    s3_corrupt = InMemoryS3Client(
        {
            src_prefix + "BUILD.json": json.dumps(
                {"sha256": {"suffix_hybrid/_native.abi3.so": "f" * 64}}
            ).encode("utf-8"),
            src_prefix + "suffix_hybrid/_native.abi3.so": elf,
        }
    )
    with pytest.raises(mod.S3ClientError, match="SHA256 mismatch"):
        mod.seed_base_from_s3(s3_corrupt, src_prefix, "c" * 64, cache_dir=cache_dir)
    assert not (cache_dir / ("c" * 64)).exists()


def test_read_console_secret_precedence_and_hermes_yaml(tmp_path, monkeypatch):
    mod = _load_mod()
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "mcp_servers:\n"
        "  inference_console:\n"
        "    env:\n"
        "      CONSOLE_URL: http://10.70.0.45\n"
        "      CONSOLE_SECRET: \"yaml-secret-123\"\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("CONSOLE_SECRET", raising=False)
    assert mod.read_console_secret(None, hermes_config=cfg) == "yaml-secret-123"

    monkeypatch.setenv("CONSOLE_SECRET", "env-secret-456")
    assert mod.read_console_secret(None, hermes_config=cfg) == "env-secret-456"
    assert mod.read_console_secret("cli-secret-789", hermes_config=cfg) == "cli-secret-789"

    monkeypatch.delenv("CONSOLE_SECRET", raising=False)
    with pytest.raises(mod.S3ClientError, match="no CONSOLE_SECRET"):
        mod.read_console_secret(None, hermes_config=tmp_path / "missing.yaml")


def test_console_api_client_against_mock_http_server(tmp_path):
    mod = _load_mod()
    elf = _make_elf(payload=b"\xff\xfe\x80\x90linux-binary")
    build_json = json.dumps(
        {"sha256": {"suffix_hybrid/_native.abi3.so": hashlib.sha256(elf).hexdigest()}}
    ).encode("utf-8")
    seen_secrets: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            seen_secrets.append(self.headers.get("X-Console-MCP-Secret", ""))
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/api/s3/objects":
                pref = qs["prefix"][0]
                body = json.dumps(
                    {
                        "objects": [
                            {"key": pref + "BUILD.json"},
                            {"key": pref + "suffix_hybrid/_native.abi3.so"},
                        ]
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/s3/object":
                key = qs["key"][0]
                if key.endswith("BUILD.json"):
                    body = json.dumps({"key": key, "text": build_json.decode("utf-8")}).encode()
                else:
                    body = json.dumps(
                        {"key": key, "base64": base64.b64encode(elf).decode("ascii")}
                    ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        client = mod.ConsoleAPIS3Client(f"http://127.0.0.1:{port}", "secret-xyz")
        seeded = mod.seed_base_from_s3(
            client, "pref-1/", "d" * 64, cache_dir=tmp_path / "cache"
        )
        assert (seeded / "suffix_hybrid" / "_native.abi3.so").read_bytes() == elf
        assert all(s == "secret-xyz" for s in seen_secrets)
    finally:
        server.shutdown()
        server.server_close()


def test_stdlib_sigv4_client_path_style_roundtrip():
    mod = _load_mod()
    store: dict[str, bytes] = {}
    auth_headers: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_PUT(self) -> None:
            auth_headers.append(self.headers.get("Authorization", ""))
            length = int(self.headers.get("Content-Length", "0"))
            key = urllib.parse.unquote(self.path.lstrip("/").split("/", 1)[1])
            store[key] = self.rfile.read(length)
            self.send_response(200)
            self.end_headers()

        def do_GET(self) -> None:
            auth_headers.append(self.headers.get("Authorization", ""))
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if qs.get("list-type") == ["2"]:
                pref = qs.get("prefix", [""])[0]
                items = "".join(
                    f"<Contents><Key>{k}</Key></Contents>"
                    for k in sorted(store)
                    if k.startswith(pref)
                )
                xml = (
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                    "<IsTruncated>false</IsTruncated>"
                    f"{items}</ListBucketResult>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/xml")
                self.end_headers()
                self.wfile.write(xml)
                return
            key = urllib.parse.unquote(parsed.path.lstrip("/").split("/", 1)[1])
            if key not in store:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(store[key])

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        client = mod.StdlibSigV4S3Client(
            "model-weights",
            endpoint_url=f"http://127.0.0.1:{port}",
            access_key="AKIA_TEST",
            secret_key="SECRET_TEST",
            region="garage",
        )
        client.put_bytes("p-abc1234/hello.txt", b"world")
        assert client.list_keys("p-abc1234/") == ["p-abc1234/hello.txt"]
        assert client.get_bytes("p-abc1234/hello.txt") == b"world"
        assert all(h.startswith("AWS4-HMAC-SHA256 ") for h in auth_headers)
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 8. CLI end-to-end tests (--dry-run, --upload-s3-prefix, refusal paths)
# ---------------------------------------------------------------------------


def test_cli_dry_run_and_upload_flow(tmp_path, capsys):
    mod = _load_mod()
    full_sha, short_sha = mod.get_git_revision(REPO)
    native_key = mod.compute_native_key(REPO)
    cache_dir = tmp_path / "cache"
    _make_cached_base(cache_dir / native_key, native_key)

    s3 = InMemoryS3Client()

    def fake_factory(*args, **kwargs):
        return s3

    # 1. --dry-run builds and validates locally, prints JSON summary, uploads NOTHING
    out_dry = tmp_path / "out_dry"
    rc = mod.run_cli(
        [
            "--mode",
            "overlay",
            "--cache-dir",
            str(cache_dir),
            "--output",
            str(out_dry),
            "--upload-s3-prefix",
            f"s3://model-weights/suffix-{short_sha}/",
            "--dry-run",
            "--allow-dirty",
            "--json",
        ],
        s3_client_factory=fake_factory,
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "overlay"
    assert payload["source_revision"] == full_sha
    assert payload["dry_run"] is True
    assert payload["target_s3_prefix"] == f"suffix-{short_sha}/"
    assert s3.objects == {}

    # 2. Missing short SHA in --upload-s3-prefix fails closed even in --dry-run
    with pytest.raises(mod.S3PrefixError, match="must contain the short git SHA"):
        mod.run_cli(
            [
                "--mode",
                "pure-python",
                "--upload-s3-prefix",
                "s3://model-weights/no-sha-here/",
                "--dry-run",
                "--allow-dirty",
            ],
            s3_client_factory=fake_factory,
        )

    # 3. Live upload to empty prefix succeeds; second upload to same prefix is refused!
    rc = mod.run_cli(
        [
            "--mode",
            "pure-python",
            "--upload-s3-prefix",
            f"s3://model-weights/pure-{short_sha}/",
            "--allow-dirty",
            "--json",
        ],
        s3_client_factory=fake_factory,
    )
    assert rc == 0
    upload_payload = json.loads(capsys.readouterr().out)
    assert upload_payload["pure_python"] is True
    assert upload_payload["upload"]["prefix"] == f"pure-{short_sha}/"
    assert s3.put_order[-1] == f"pure-{short_sha}/BUILD.json"

    with pytest.raises(mod.S3PrefixError, match="refusing to overwrite non-empty S3 prefix"):
        mod.run_cli(
            [
                "--mode",
                "pure-python",
                "--upload-s3-prefix",
                f"s3://model-weights/pure-{short_sha}/",
                "--allow-dirty",
            ],
            s3_client_factory=fake_factory,
        )
