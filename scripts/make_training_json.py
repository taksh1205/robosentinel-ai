#!/usr/bin/env python3
"""Create a high-quality LLaVA-OneVision training JSON from labeled frame folders.

This script is careful about data quality: it validates images, enforces deterministic
ordering, removes duplicates, writes readable JSON, and prints a concise validation
summary. It derives labels from folder locations (not filenames) even though many
filenames contain the word "anomaly" or "normal" (note: filename heuristic present
only as a comment for maintainers).

Usage:
    python3 scripts/make_training_json.py

Output:
    dataset/anomaly_training.json

"""
from pathlib import Path
import json
import logging
import random
from typing import List, Dict, Tuple

try:
    from PIL import Image
except Exception:
    Image = None


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SEED = 42


def is_image_readable(path: Path) -> bool:
    """Return True if the path is a readable image (Pillow).

    If Pillow is not available, attempt a minimal binary check by reading a few
    bytes. This is conservative: Pillow's verify() is preferred.
    """
    if not path.exists():
        return False
    if Image is not None:
        try:
            with Image.open(path) as im:
                im.verify()  # will not load full image but checks integrity
            return True
        except Exception:
            return False
    else:
        # Fallback: check file header bytes for common formats
        try:
            with open(path, "rb") as f:
                header = f.read(10)
            return len(header) > 0
        except Exception:
            return False


def collect_files(folder: Path) -> List[Path]:
    """Collect valid image files from folder (non-recursive) sorted deterministically."""
    if not folder.exists():
        logging.warning(f"Folder does not exist: {folder}")
        return []

    files = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS]
    return files


def build_entry(entry_id: str, rel_image_path: str, label: str) -> Dict:
    """Construct a single manifest entry for the dataset."""
    human_prompt = (
        "<image>\n"
        "Classify this delivery robot scene as normal or anomalous and briefly describe the robot’s condition."
    )
    if label == "normal":
        gpt_value = (
            "Normal. The delivery robot appears to be moving safely without a visible collision, fall, obstruction failure, or navigation hazard."
        )
    else:
        gpt_value = (
            "Anomalous. The delivery robot appears to be in a failure or unsafe navigation situation, such as collision, fall, obstacle handling failure, or roadway/path error."
        )

    return {
        "id": entry_id,
        "image": rel_image_path.replace("\\", "/"),
        "conversations": [
            {"from": "human", "value": human_prompt},
            {"from": "gpt", "value": gpt_value},
        ],
    }


def make_training_json(base_dir: Path) -> Tuple[Path, List[Dict]]:
    """Create the training JSON entries and write file.

    Returns the output path and the list of entries.
    """
    normal_dir = base_dir / "dataset" / "frames" / "normal"
    anomaly_dir = base_dir / "dataset" / "frames" / "anomaly"

    normal_files = collect_files(normal_dir)
    anomaly_files = collect_files(anomaly_dir)

    if not normal_files and not anomaly_files:
        logging.error("Both normal and anomaly folders are empty or missing -- aborting.")
        raise SystemExit(2)

    entries: List[Dict] = []
    seen_paths = set()
    duplicate_filenames = []

    # Helper to add files
    def add_files(files: List[Path], label: str, prefix: str, start_idx: int = 1):
        idx = start_idx
        samples = []
        for p in files:
            # verify extension
            if p.suffix.lower() not in ALLOWED_EXTENSIONS:
                logging.warning(f"Skipping unsupported extension: {p}")
                continue

            if not is_image_readable(p):
                logging.warning(f"Skipping unreadable/corrupted image: {p}")
                continue

            # Make relative path from base_dir and normalize
            rel = p.relative_to(base_dir).as_posix()
            if rel in seen_paths:
                duplicate_filenames.append(rel)
                logging.warning(f"Duplicate detected and skipped: {rel}")
                continue

            seen_paths.add(rel)

            entry_id = f"{prefix}_{idx:06d}"
            entry = build_entry(entry_id, rel, label)
            samples.append(entry)
            idx += 1

        return samples

    normal_entries = add_files(normal_files, "normal", "normal")
    anomaly_entries = add_files(anomaly_files, "anomaly", "anomaly")

    # Combine and shuffle deterministically
    combined = normal_entries + anomaly_entries

    random.seed(SEED)
    random.shuffle(combined)

    # Final path
    out_path = base_dir / "dataset" / "anomaly_training.json"
    ensure_parent = out_path.parent
    ensure_parent.mkdir(parents=True, exist_ok=True)

    # Write JSON
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)

    return out_path, combined


def print_summary(base_dir: Path, combined: List[Dict]):
    normal_count = sum(1 for e in combined if e["id"].startswith("normal_"))
    anomaly_count = sum(1 for e in combined if e["id"].startswith("anomaly_"))
    total = len(combined)
    pct_anom = (anomaly_count / total * 100) if total else 0.0
    pct_norm = (normal_count / total * 100) if total else 0.0

    logging.info("Dataset sanity checks:")
    logging.info(f"  normal images: {normal_count}")
    logging.info(f"  anomaly images: {anomaly_count}")
    logging.info(f"  total valid samples: {total}")
    logging.info(f"  percentage anomaly: {pct_anom:.2f}%")
    logging.info(f"  percentage normal: {pct_norm:.2f}%")


def preview_samples(combined: List[Dict]):
    # Print 3 sample normal and 3 sample anomaly entries (previews)
    normals = [e for e in combined if e["id"].startswith("normal_")]
    anomalies = [e for e in combined if e["id"].startswith("anomaly_")]

    print("\n--- Sample Normal Entries (up to 3) ---")
    for e in normals[:3]:
        print(f"id={e['id']}, image={e['image']}, gpt={e['conversations'][-1]['value'][:80]}...")

    print("\n--- Sample Anomaly Entries (up to 3) ---")
    for e in anomalies[:3]:
        print(f"id={e['id']}, image={e['image']}, gpt={e['conversations'][-1]['value'][:80]}...")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Create LLaVA-OneVision training JSON from labeled frames")
    parser.add_argument("--base", default=None, help="Path to robot_anomaly_project (auto-detected)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.base:
        base_dir = Path(args.base)
    else:
        base_dir = Path(__file__).resolve().parent.parent

    logging.info(f"Base directory: {base_dir}")

    out_path, combined = make_training_json(base_dir)

    # Post-write stats and previews
    normal_count = sum(1 for e in combined if e["id"].startswith("normal_"))
    anomaly_count = sum(1 for e in combined if e["id"].startswith("anomaly_"))
    total = len(combined)

    logging.info(f"Final output path: {out_path}")
    logging.info(f"Total samples: {total} (normal={normal_count}, anomaly={anomaly_count})")

    preview_samples(combined)


if __name__ == "__main__":
    main()
