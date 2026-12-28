#!/usr/bin/env python3
"""Download the official LoCoMo-10 dataset (`snap-research/locomo`) into data/locomo10.json."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

DATASET_URL = (
    "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    out_path = root / "data" / "locomo10.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 1_000_000:
        digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
        print(f"Already present: {out_path} ({out_path.stat().st_size:,} bytes, sha256={digest[:16]}...)")
        return 0

    print(f"Downloading {DATASET_URL} -> {out_path} ...")
    tmp = out_path.with_suffix(".json.tmp")
    urllib.request.urlretrieve(DATASET_URL, tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.replace(out_path)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes, sha256={digest[:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
