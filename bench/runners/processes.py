"""Process, storage, RSS, port, and plaintext-canary utilities."""

from __future__ import annotations

import os
import socket
from pathlib import Path

import psutil


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def dir_size_bytes(path: str | Path) -> int:
    """Return actual allocated disk bytes (st_blocks * 512) so sparse preallocated journals aren't overcounted."""
    root = Path(path)
    if not root.exists():
        return 0
    total = 0
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            try:
                if not os.path.islink(fpath):
                    st = os.stat(fpath)
                    total += st.st_blocks * 512 if hasattr(st, "st_blocks") else st.st_size
            except OSError:
                pass
    return total


def dir_apparent_bytes(path: str | Path) -> int:
    """Return logical file length sum (st_size), including sparse preallocated regions."""
    root = Path(path)
    if not root.exists():
        return 0
    total = 0
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            try:
                if not os.path.islink(fpath):
                    total += os.path.getsize(fpath)
            except OSError:
                pass
    return total


def process_tree_rss_bytes(pid: int | None) -> int:
    """Return sum of RSS across a process and all its live children."""
    if pid is None:
        return 0
    try:
        proc = psutil.Process(pid)
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        return int(total)
    except psutil.Error:
        return 0


def scan_directory_for_canaries(path: str | Path, canaries: list[str]) -> dict[str, list[str]]:
    """Scan every file in a data directory for raw UTF-8 plaintext occurrences of canary strings."""
    root = Path(path)
    hits: dict[str, list[str]] = {c: [] for c in canaries}
    if not root.exists():
        return hits
    encoded = [(c, c.encode("utf-8")) for c in canaries]
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            try:
                if os.path.islink(fpath) or not os.path.isfile(fpath):
                    continue
                with open(fpath, "rb") as fh:
                    blob = fh.read()
                for c, needle in encoded:
                    if needle in blob:
                        rel = os.path.relpath(fpath, root)
                        hits[c].append(rel)
            except OSError:
                continue
    return hits
