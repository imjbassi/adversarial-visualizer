#!/usr/bin/env python3
"""Fail when a tracked file is an .env or contains an obvious credential.

    python scripts/check_no_secrets.py

This scans the CURRENT working tree (git ls-files). It cannot see secrets that exist only
in git history; SECURITY.md records one known historical key (the Pexels key in eac6584)
that has to be rotated by its owner. The scanner is a safety net, not a full secret
scanner: it catches the common key shapes, not every possible secret.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "Pexels API key": re.compile(r"PEXELS_API_KEY\s*=\s*[\"']?[A-Za-z0-9_-]{20,}"),
    "AWS access key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "GitHub token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    "OpenAI-style key": re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    "Slack token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    "private key block": re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----"),
}


def tracked_files() -> list[str]:
    result = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
    return [p for p in result.stdout.decode("utf-8", "replace").split("\0") if p]


def main() -> int:
    files = tracked_files()
    problems: list[str] = []
    for name in files:
        if Path(name).name == ".env":
            problems.append(f"{name}: .env is tracked; secrets must not be committed")
    for name in files:
        if name == "scripts/check_no_secrets.py":
            continue
        try:
            data = (ROOT / name).read_bytes()
        except OSError:
            continue
        if b"\x00" in data[:8192]:
            continue  # binary asset
        text = data.decode("utf-8", "replace")
        for label, pattern in PATTERNS.items():
            match = pattern.search(text)
            if match:
                line = text.count("\n", 0, match.start()) + 1
                problems.append(f"{name}:{line}: possible {label}")
    if problems:
        print("Potential committed secrets or .env files:")
        for item in problems:
            print(f"  - {item}")
        print("Rotate any real key and remove it from the tree. See SECURITY.md.")
        return 1
    print(f"Secret scan: {len(files)} tracked files, no .env or obvious credentials.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
