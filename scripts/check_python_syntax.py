"""Run a dependency-free static syntax check for the archived scripts."""

import ast
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    files = [p for p in root.rglob("*.py") if p.name != Path(__file__).name]
    for path in files:
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    print(f"Compiled {len(files)} Python scripts successfully.")


if __name__ == "__main__":
    main()
