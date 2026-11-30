#!/usr/bin/env python3
"""
scripts/check_english_only.py — enforce the English-only rule for the repository.

Fails (exit code 1) if Thai script characters appear in:
  - any tracked text file (code, comments, docs, config, labels), or
  - commit messages in a given revision range (--commits BASE..HEAD).

Runtime support for Thai text (e.g. rendering Thai camera names on snapshots)
is still allowed: write such literals as escape sequences ("\\u0e01"), which
keeps the source ASCII.

Usage:
    python3 scripts/check_english_only.py
    python3 scripts/check_english_only.py --commits origin/main..HEAD
"""
import argparse
import re
import subprocess
import sys

THAI = re.compile(r"[\u0e00-\u0e7f]")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def check_files() -> list[str]:
    problems = []
    for path in _git("ls-files", "-z").split("\0"):
        if not path:
            continue
        try:
            with open(path, "rb") as fh:
                raw = fh.read()
        except OSError:
            continue
        if b"\0" in raw[:8192]:  # binary file (model weights, images)
            continue
        text = raw.decode("utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            if THAI.search(line):
                problems.append(f"{path}:{lineno}: {line.strip()[:100]}")
    return problems


def check_commits(rev_range: str) -> list[str]:
    problems = []
    log = _git("log", "--format=%h%x00%B%x01", rev_range)
    for entry in log.split("\x01"):
        entry = entry.strip()
        if not entry:
            continue
        sha, _, body = entry.partition("\0")
        if THAI.search(body):
            problems.append(f"commit {sha}: {body.splitlines()[0][:100]}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commits", metavar="RANGE", help="also check commit messages in this revision range")
    args = ap.parse_args()

    problems = check_files()
    if args.commits:
        problems += check_commits(args.commits)

    if problems:
        print("Non-English (Thai) text found. This repository is English-only (see CONTRIBUTING.md):")
        for p in problems:
            print(f"  {p}")
        return 1
    print("OK: no non-English text found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
