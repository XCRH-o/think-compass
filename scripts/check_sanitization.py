#!/usr/bin/env python3
"""Generic pre-publish hygiene & privacy gate for ThinkCompass OSS.

Scans tracked repository files for accidental personal paths, private IPv4 addresses,
cloud bucket URIs, API keys/secrets, stray macOS/cache/bytecode artifacts, pickled NPZ
object arrays, and raw trajectory text excerpts.
"""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_PATTERNS = [
    ("intranet_domain", re.compile(r"[a-z0-9-]+-int\.(?:com|net|org)\b", re.I)),
    ("cloud_bucket_uri", re.compile(r"\b(?:s3|gs|az|hdfs)://[a-z0-9._-]+", re.I)),
    ("personal_abs_path", re.compile(r"(?:/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/|/ssd\d+/)")),
    (
        "private_ipv4",
        re.compile(
            r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
    (
        "secret_token",
        re.compile(
            r"\b(?:sk-[a-zA-Z0-9]{16,}|ghp_[a-zA-Z0-9]{20,}|gho_[a-zA-Z0-9]{20,}|AIza[0-9A-Za-z\-_]{30,}|AKIA[0-9A-Z]{16}|hf_[a-zA-Z0-9]{20,}|xox[baprs]-[a-zA-Z0-9-]+)"
        ),
    ),
]

TEXT_EXTS = {".py", ".md", ".json", ".toml", ".txt", ".yaml", ".yml", ".js", ".mjs", ".html", ".css", ".sh"}


def main() -> int:
    violations = []
    self_path = Path(__file__).resolve()

    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if any(part == ".git" for part in rel.parts):
            continue
        if p.is_dir() and p.name in {"__pycache__", ".pytest_cache", "__MACOSX"}:
            violations.append((rel, 0, "stray_cache_dir", "Remove local cache/macOS directory before publishing"))
            continue
        if p.name == ".DS_Store" or p.name.startswith("._"):
            violations.append((rel, 0, "stray_macos_file", "Remove macOS metadata file before publishing"))
            continue
        if not p.is_file() or p.resolve() == self_path:
            continue
        if p.suffix == ".pyc":
            violations.append((rel, 0, "stray_bytecode", "Remove .pyc bytecode containing local absolute paths"))
            continue
        if any(part in {"__pycache__", ".pytest_cache", "demo_out", "output", "dist", "build", ".venv"} for part in rel.parts):
            continue
        if p.suffix == ".npz":
            try:
                with zipfile.ZipFile(p) as zf:
                    for name in zf.namelist():
                        if not name.endswith(".npy"):
                            continue
                        raw = zf.read(name)
                        hdr = raw[: raw.index(b"\n") + 1].decode("latin1", errors="ignore")
                        if "'|O'" in hdr or '"|O"' in hdr or "'O'" in hdr:
                            violations.append((rel, 0, "pickled_npz", f"Array '{name}' uses pickled object dtype"))
            except Exception as exc:
                violations.append((rel, 0, "pickled_npz", f"Invalid NPZ archive: {exc}"))
            continue
        if p.name == "plotly.min.js":
            continue
        if p.suffix.lower() not in TEXT_EXTS and p.name not in {"LICENSE", ".gitignore"}:
            continue

        content = p.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(content.splitlines(), 1):
            for label, pat in FORBIDDEN_PATTERNS:
                m = pat.search(line)
                if m:
                    violations.append((rel, idx, label, m.group(0)))

        if rel.as_posix() in {"docs/index.html", "src/think_compass/anchors/reference_pack.json"}:
            if (
                re.search(r'"excerpts":\["', content)
                or re.search(r'"cot_scenes":\{"', content)
                or re.search(r'"scenes":\{"', content)
                or re.search(r'"same_task_excerpts":\[\{', content)
                or re.search(r'"lomo_unseen_checks":', content)
                or re.search(r'"confusion_pct":', content)
            ):
                violations.append((rel, 0, "residual_payload_data", f"Unexpected raw excerpt or residual matrix found in {rel}"))

    if violations:
        print(f"HYGIENE CHECK FAILED: {len(violations)} issue(s) found!", file=sys.stderr)
        for rel, ln, label, hit in violations:
            print(f"  {rel}:{ln} [{label}] -> {hit}", file=sys.stderr)
        return 1

    print("HYGIENE CHECK PASSED: no personal paths, secrets, private IPs, stray caches, pickled NPZs, or residual data detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
