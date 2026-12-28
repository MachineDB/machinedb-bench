#!/usr/bin/env python3
"""Download the official MemoryAgentBench (`ai-hyz/MemoryAgentBench`, ICLR 2026) Parquet splits into data/."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

SPLITS = (
    "Accurate_Retrieval",
    "Test_Time_Learning",
    "Long_Range_Understanding",
    "Conflict_Resolution",
)
BASE_URL = "https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/resolve/main/data"


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "data" / "memoryagentbench"
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        out_path = out_dir / f"{split}.parquet"
        if out_path.exists() and out_path.stat().st_size > 100_000:
            digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
            print(f"Already present: {out_path} ({out_path.stat().st_size:,} bytes, sha256={digest[:16]}...)")
            continue
        url = f"{BASE_URL}/{split}-00000-of-00001.parquet"
        print(f"Downloading {url} -> {out_path} ...")
        tmp = out_path.with_suffix(".parquet.tmp")
        urllib.request.urlretrieve(url, tmp)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        tmp.replace(out_path)
        print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes, sha256={digest[:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
