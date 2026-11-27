"""Check common restricted asset patterns in source-only GitHub releases.

This is a scoped scan, not a comprehensive security or licensing audit.
"""

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORE = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "build"}
FORBIDDEN = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".pt",
    ".pth",
    ".safetensors",
    ".npz",
    ".gguf",
    ".pem",
    ".key",
    ".xlsx",
    ".xls",
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}
GENERATED_ASSETS = {
    "docs/images/workbench.png": "b653ff358b668946a4a64a1e5f2ba0edd6292c842e19b431dfd81246448e4983"
}
PROHIBITED_NAMES = {
    "compiled_data.csv",
    "merged_data.csv",
    "data.xlsx",
    "robot video.mp4",
    "adapter_model.safetensors",
}


def main():
    problems = []
    files = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or any(part in IGNORE for part in p.relative_to(ROOT).parts):
            continue
        if p.suffix.lower() in FORBIDDEN or p.name.casefold() in PROHIBITED_NAMES:
            rel = p.relative_to(ROOT).as_posix()
            expected = GENERATED_ASSETS.get(rel)
            if not expected or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
                problems.append(f"Restricted asset: {rel}")
        if p.suffix.lower() in (
            ".py",
            ".md",
            ".txt",
            ".yml",
            ".yaml",
            ".json",
            ".toml",
            ".gitignore",
        ):
            try:
                s = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if re.search(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", s):
                problems.append(f"Private key signature: {p.relative_to(ROOT)}")
        files.append(p)
    if problems:
        raise SystemExit("\n".join(problems))
    print(
        f"Source-only audit passed: {len(files)} files scanned; no prohibited asset types included."
    )


if __name__ == "__main__":
    main()
