"""Regenerate or verify SOURCE_MANIFEST.json (SHA-256 of every published file).

    python scripts/source_manifest.py           # rewrite after changing files
    python scripts/source_manifest.py --check   # CI: fail if any hash is stale

Covers every git-tracked or new, non-ignored file except the manifest itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "SOURCE_MANIFEST.json"


def published_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("\n")
    names = {name for name in out if name and name != MANIFEST.name}
    return sorted(name for name in names if (ROOT / name).is_file())


def file_hashes() -> dict[str, str]:
    return {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in published_files()
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check", action="store_true", help="Exit non-zero if the manifest is stale"
    )
    args = parser.parse_args()
    current = json.loads(MANIFEST.read_text())
    hashes = file_hashes()
    if args.check:
        recorded = current.get("file_hashes", {})
        stale = sorted(
            n for n in hashes.keys() | recorded.keys() if hashes.get(n) != recorded.get(n)
        )
        if stale:
            print("SOURCE_MANIFEST.json is stale for:", *stale, sep="\n  ")
            print("Run: python scripts/source_manifest.py")
            return 1
        print(f"Source manifest verified: {len(hashes)} files.")
        return 0
    current["file_hashes"] = hashes
    MANIFEST.write_text(json.dumps(current, indent=2) + "\n")
    print(f"Wrote {MANIFEST.name}: {len(hashes)} files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
