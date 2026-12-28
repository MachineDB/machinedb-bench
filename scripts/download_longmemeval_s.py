#!/usr/bin/env python3
"""Download the official LongMemEval-S dataset (`xiaowu0162/longmemeval-cleaned`) into data/."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

DATASET_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/"
    "longmemeval_s_cleaned.json"
)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    out_path = root / "data" / "longmemeval_s_cleaned.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 200_000_000:
        digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
        print(f"Already present: {out_path} ({out_path.stat().st_size:,} bytes, sha256={digest[:16]}...)")
        return 0

    print(f"Downloading {DATASET_URL} -> {out_path} (~265 MB)...")
    tmp = out_path.with_suffix(".json.tmp")
    urllib.request.urlretrieve(DATASET_URL, tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.replace(out_path)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes, sha256={digest[:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
