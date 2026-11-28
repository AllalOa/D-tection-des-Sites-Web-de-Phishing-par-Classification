"""Build URL features and record checksums for user-provided PhiUSIIL data."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.build_features import build_features
from src.config import RAW_CSV, URL_FEATURES_CSV
from src.research.advanced_models.provenance import package_version, sha256_file

DEFAULT_MANIFEST = ROOT / "reports" / "dataset_manifest.json"


def create_dataset_manifest(
    raw_csv: Path,
    features_csv: Path,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> dict:
    """Write observed file hashes, schema, and row/class counts; no source is inferred."""
    raw_csv = Path(raw_csv)
    features_csv = Path(features_csv)
    manifest_path = Path(manifest_path)
    missing = [str(path) for path in (raw_csv, features_csv) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Dataset inputs not found: {', '.join(missing)}")

    raw_urls = pd.read_csv(raw_csv, usecols=["URL"])
    features = pd.read_csv(features_csv)
    class_counts = {}
    if "phishing" in features.columns:
        class_counts = {
            str(label): int(count)
            for label, count in features["phishing"].value_counts(dropna=False).sort_index().items()
        }

    manifest = {
        "manifest_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "PhiUSIIL Phishing URL Dataset",
            "uci_record_id": 967,
            "origin_verified": False,
            "note": "The script records the supplied file; it does not verify its source.",
        },
        "raw": {
            "filename": raw_csv.name,
            "sha256": sha256_file(raw_csv),
            "rows": int(len(raw_urls)),
        },
        "features": {
            "filename": features_csv.name,
            "sha256": sha256_file(features_csv),
            "rows": int(len(features)),
            "columns": list(features.columns),
            "class_counts": class_counts,
        },
        "preparation": {
            "raw_feature_row_count_difference": int(len(raw_urls) - len(features)),
            "python": sys.version.split()[0],
            "pandas": package_version("pandas"),
            "numpy": package_version("numpy"),
            "scikit_learn": package_version("scikit-learn"),
        },
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=manifest_path.parent,
            prefix=f".{manifest_path.name}.", suffix=".tmp", delete=False,
        ) as file:
            temp_path = Path(file.name)
            json.dump(manifest, file, indent=2, ensure_ascii=False)
            file.write("\n")
        os.replace(temp_path, manifest_path)
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build URL-only features and record the supplied dataset's checksums."
    )
    parser.add_argument("--raw-csv", type=Path, default=RAW_CSV)
    parser.add_argument("--features-csv", type=Path, default=URL_FEATURES_CSV)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    if not args.raw_csv.is_file():
        parser.error(
            f"Raw CSV not found: {args.raw_csv}. Obtain the dataset from its official source "
            "and place it here or pass --raw-csv; this command does not download data."
        )
    raw_sha256_before = sha256_file(args.raw_csv)
    build_features(raw_path=args.raw_csv, output_path=args.features_csv, verbose=True)
    if sha256_file(args.raw_csv) != raw_sha256_before:
        raise RuntimeError("The raw CSV changed while features were being generated.")
    manifest = create_dataset_manifest(args.raw_csv, args.features_csv, args.manifest)
    print(f"Dataset manifest written to {args.manifest}")
    print(f"Raw SHA-256: {manifest['raw']['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
