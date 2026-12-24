#!/usr/bin/env python3
"""Expanded MachineDB Scale Sweep (1K -> 10K -> 100K episodes + 1K -> 100K x 768d HNSW).

Designed to run reproducibly on Apple Silicon (e.g. Mac Studio M2 Ultra) with
equal F_FULLFSYNC durability, equal batch-100 commits, 8w/16w concurrent recall,
at-scale C-015 purge & 0-leak disk verification, and tuned PG18 pgvector HNSW.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import multiprocessing
import os
import platform
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import psycopg
import sqlite_vec

from bench.adapters import (
    MachineDbHttpAdapter,
    PostgresGovernedAdapter,
    PostgresNaiveAdapter,
    SqliteFtsVecAdapter,
)
from bench.adapters.postgres_common import EphemeralPostgres
from bench.contracts import EpisodeInput, LatencyStats
from bench.suites.scaling import _mdb_conc_worker
from bench.workloads import DEFAULT_SEED, make_corpus, sample_queries


def _git_head(repo: str) -> str:
    try:
        return subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _cpu_brand() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor() or "unknown"


def _scan_dir_for_needle(root: str, needle_bytes: bytes) -> tuple[int, int]:
    """Return (files_with_hits, total_files_scanned) across root."""
    hit_files = 0
    total_files = 0
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if fname.endswith(".log"):
                continue
            fpath = os.path.join(dirpath, fname)
            if not os.path.isfile(fpath):
                continue
            total_files += 1
            try:
                with open(fpath, "rb") as fh:
                    found = False
                    overlap = b""
                    while True:
                        chunk = fh.read(1024 * 1024)
                        if not chunk:
                            break
                        if needle_bytes in (overlap + chunk):
                            found = True
                            break
                        overlap = chunk[-len(needle_bytes):]
                    if found:
                        hit_files += 1
            except OSError:
                continue
    return hit_files, total_files


def _run_concurrent_reads(
    backend: Any,
    queries: list[Any],
    workers: int,
) -> LatencyStats:
    if backend.name == "machinedb":
        base_url: str = backend._base_url
        auth_token: str = backend._auth_token
        per_worker = max(25, (len(queries) * 4) // workers)
        worker_batches = [
            [queries[(w * per_worker + j) % len(queries)].query for j in range(per_worker)]
            for w in range(workers)
        ]
        with multiprocessing.Pool(processes=workers) as pool:
            pool.map(_mdb_conc_worker, [(base_url, auth_token, [queries[0].query])] * workers)
            t0 = time.perf_counter()
            nested = pool.map(
                _mdb_conc_worker,
                [(base_url, auth_token, batch) for batch in worker_batches],
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
        samples = [lat for sub in nested for lat in sub]
        return LatencyStats.from_samples(samples, wall_ms=wall_ms)

    if backend.name.startswith("postgres"):
        pg_dsn = backend._pg.dsn
        is_gov = backend.name == "postgres_governed"
        conns = [psycopg.connect(pg_dsn) for _ in range(workers)]
        try:
            def _pg_pooled(worker_id: int, batch_indices: list[int]) -> list[float]:
                conn = conns[worker_id]
                out: list[float] = []
                for idx in batch_indices:
                    q = queries[idx % len(queries)]
                    t0 = time.perf_counter()
                    with conn.cursor() as cur:
                        if is_gov:
                            cur.execute(
                                """
                                SELECT episode_id, version_id, scope_key, content_type, nonce, ciphertext, classification
                                FROM episodes
                                WHERE scope_key = 'default' AND branch_id = 'main'
                                  AND purged = FALSE AND lifecycle_state = 'active'
                                  AND tsv @@ plainto_tsquery('english', %s)
                                ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', %s)) DESC
                                LIMIT 5
                                """,
                                (q.query, q.query),
                            )
                            rows = cur.fetchall()
                            for ep_id, _, sk, _, nonce, ct, _ in rows:
                                backend._open(ep_id, sk, bytes(nonce), bytes(ct))
                        else:
                            cur.execute(
                                """
                                SELECT episode_id, content
                                FROM episodes
                                WHERE scope_key = 'default'
                                  AND tsv @@ plainto_tsquery('english', %s)
                                ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', %s)) DESC
                                LIMIT 5
                                """,
                                (q.query, q.query),
                            )
                            cur.fetchall()
                    out.append((time.perf_counter() - t0) * 1000.0)
                return out

            total_q = max(workers * 25, len(queries) * 4)
            chunks = [list(range(w, total_q, workers)) for w in range(workers)]
            samples: list[float] = []
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                for f in [pool.submit(_pg_pooled, w, chunks[w]) for w in range(workers)]:
                    samples.extend(f.result())
            wall_ms = (time.perf_counter() - t0) * 1000.0
            return LatencyStats.from_samples(samples, wall_ms=wall_ms)
        finally:
            for c in conns:
                c.close()

    # SQLite WAL concurrent readers
    db_path = backend._db_path
    sq_conns = [sqlite3.connect(db_path, check_same_thread=False) for _ in range(workers)]
    try:
        def _sq_pooled(worker_id: int, batch_indices: list[int]) -> list[float]:
            conn = sq_conns[worker_id]
            out: list[float] = []
            for idx in batch_indices:
                q = queries[idx % len(queries)]
                tokens = [tok.strip('"*():^') for tok in q.query.split() if tok.strip('"*():^')]
                fts_q = " OR ".join(f'"{t}"' for t in tokens)
                t0 = time.perf_counter()
                conn.execute(
                    """
                    SELECT e.episode_id, e.content
                    FROM episodes_fts f JOIN episodes e ON e.rowid = f.rowid
                    WHERE episodes_fts MATCH ? AND e.scope_key = 'default'
                    ORDER BY bm25(episodes_fts) LIMIT 5
                    """,
                    (fts_q,),
                ).fetchall()
                out.append((time.perf_counter() - t0) * 1000.0)
            return out

        total_q = max(workers * 25, len(queries) * 4)
        chunks = [list(range(w, total_q, workers)) for w in range(workers)]
        samples = []
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for f in [pool.submit(_sq_pooled, w, chunks[w]) for w in range(workers)]:
                samples.extend(f.result())
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return LatencyStats.from_samples(samples, wall_ms=wall_ms)
    finally:
        for c in sq_conns:
            c.close()


def run_one_scale_point(
    backend: Any,
    *,
    num_records: int,
    batch_size: int,
    num_queries: int,
    worker_counts: list[int],
    single_write_samples: int,
    payload_bytes: int,
    seed: int,
) -> dict[str, Any]:
    corpus = make_corpus(num_records, seed=seed, payload_bytes=payload_bytes, include_embeddings=False)
    queries = sample_queries(corpus, num_queries, seed=seed)

    # 1. Batch-100 durable F_FULLFSYNC ingest
    batch_latencies_ms: list[float] = []
    last_token: str | None = None
    t_ing_start = time.perf_counter()
    for start in range(0, num_records, batch_size):
        chunk = corpus[start : start + batch_size]
        batch_items = [(item.episode, f"scale-{num_records}-ing-{item.index}") for item in chunk]
        tb = time.perf_counter()
        receipts = backend.ingest_episodes_batch(batch_items)
        batch_latencies_ms.append((time.perf_counter() - tb) * 1000.0)
        if receipts:
            last_token = receipts[-1].consistency_token
    ingest_wall_ms = (time.perf_counter() - t_ing_start) * 1000.0
    batch_stats = LatencyStats.from_samples(batch_latencies_ms, wall_ms=ingest_wall_ms)
    episodes_per_sec = round((num_records / ingest_wall_ms) * 1000.0, 2) if ingest_wall_ms > 0 else 0.0
    ms_per_episode = round(ingest_wall_ms / max(1, num_records), 4)

    # 2. Single-episode durable F_FULLFSYNC write spot check at full N-record scale
    single_corpus = make_corpus(
        single_write_samples,
        seed=seed ^ 0x1357_2468 ^ num_records,
        payload_bytes=payload_bytes,
        include_embeddings=False,
    )
    single_lats: list[float] = []
    t_sw_start = time.perf_counter()
    for idx, item in enumerate(single_corpus):
        res = backend.ingest_episode(item.episode, idempotency_key=f"scale-{num_records}-sw-{idx}")
        single_lats.append(res.latency_ms)
        last_token = res.consistency_token
    sw_wall_ms = (time.perf_counter() - t_sw_start) * 1000.0
    single_write_stats = LatencyStats.from_samples(single_lats, wall_ms=sw_wall_ms)

    if backend.name.startswith("postgres") and getattr(backend, "_conn", None) is not None:
        backend._conn.execute("ANALYZE")
        backend._conn.commit()

    # 3. First Read-After-Write recall (triggers index catch-up)
    last_item = single_corpus[-1]
    raw_res = backend.recall(
        last_item.query,
        scope_keys=["default"],
        max_segments=5,
        consistency="read_after_write",
        read_after=last_token,
    )
    raw_ms = round(raw_res.latency_ms, 4)
    raw_hit = any(last_item.needle_token in json.dumps(s.content) for s in raw_res.segments)

    # 4. Warm filtered lexical needle recall (100 deterministic queries)
    warm_lats: list[float] = []
    top1_hits = 0
    topk_hits = 0
    t_q = time.perf_counter()
    for q in queries:
        r = backend.recall(q.query, scope_keys=["default"], max_segments=5, consistency="eventual")
        warm_lats.append(r.latency_ms)
        if r.segments:
            if q.needle_token in json.dumps(r.segments[0].content):
                top1_hits += 1
            if any(q.needle_token in json.dumps(s.content) for s in r.segments):
                topk_hits += 1
    warm_wall_ms = (time.perf_counter() - t_q) * 1000.0
    warm_stats = LatencyStats.from_samples(warm_lats, wall_ms=warm_wall_ms)

    # 5. Concurrent reads at configured worker counts (e.g. 8w and 16w)
    conc_by_workers: dict[str, Any] = {}
    for w in worker_counts:
        c_stats = _run_concurrent_reads(backend, queries, w)
        conc_by_workers[f"{w}w"] = {"workers": w, **c_stats.to_dict()}

    # 6. Resource footprint + cold reopen + post-reopen warm recall
    rss_mib = round(backend.rss_bytes() / (1024 * 1024), 2)
    disk_mib = round(backend.disk_bytes() / (1024 * 1024), 2)
    raw_payload_mib = round(((num_records + single_write_samples) * payload_bytes) / (1024 * 1024), 4)
    reopen_ms = round(backend.restart(), 2)

    reopen_lats: list[float] = []
    for q in queries[:50]:
        r = backend.recall(q.query, scope_keys=["default"], max_segments=5, consistency="eventual")
        reopen_lats.append(r.latency_ms)
    reopen_recall_stats = LatencyStats.from_samples(reopen_lats)

    # 7. At-scale C-015 cryptographic purge + 0-leak disk audit
    canary_token = f"CANARY_SCALE_{num_records}_Z9Q7X4M2"
    canary_ep = EpisodeInput(
        key=f"canary-{num_records}",
        scope_key="default",
        content=f"Confidential purge canary {canary_token} embedded inside {num_records}-episode store.",
        content_type="text",
        actor="user",
        event_time="2026-12-23T12:00:00Z",
        classification="restricted",
        source_kind="audit",
        source_reference=f"audit://canary-{num_records}",
        metadata={"audit": "scale-purge"},
    )
    ing_canary = backend.ingest_episode(canary_ep, idempotency_key=f"scale-canary-{num_records}")
    pre_recall = backend.recall(
        canary_token,
        scope_keys=["default"],
        max_segments=5,
        consistency="read_after_write",
        read_after=ing_canary.consistency_token,
    )
    canary_found_before = any(canary_token in json.dumps(s.content) for s in pre_recall.segments)
    purge_res = backend.purge(
        ing_canary.episode_id,
        "scale_gdpr_erasure",
        idempotency_key=f"scale-purge-{num_records}",
    )
    post_recall = backend.recall(
        canary_token,
        scope_keys=["default"],
        max_segments=5,
        consistency="eventual",
    )
    canary_visible_after = any(canary_token in json.dumps(s.content) for s in post_recall.segments)

    # Flush cleanly before scanning disk for plaintext residue
    data_dir = backend.data_dir
    if backend.name == "machinedb":
        backend._stop_process()
    elif backend.name.startswith("postgres"):
        backend._pg.stop_server()
        data_dir = backend._pg.pgdata
    else:
        if backend._conn is not None:
            backend._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            backend._conn.close()
            backend._conn = None

    leak_files, scanned_files = _scan_dir_for_needle(data_dir, canary_token.encode("utf-8"))

    return {
        "backend": backend.name,
        "records": num_records,
        "batch_size": batch_size,
        "payload_bytes": payload_bytes,
        "batch_ingest": {
            "wall_ms": round(ingest_wall_ms, 2),
            "episodes_per_sec": episodes_per_sec,
            "ms_per_episode": ms_per_episode,
            "batch_p50_ms": batch_stats.p50_ms,
            "batch_p95_ms": batch_stats.p95_ms,
        },
        "single_write_at_scale": single_write_stats.to_dict(),
        "read_after_write_ms": raw_ms,
        "read_after_write_hit": raw_hit,
        "warm_lexical_recall": warm_stats.to_dict(),
        "lexical_top1_accuracy": f"{top1_hits}/{num_queries}",
        "lexical_top1_pct": round((top1_hits / max(1, num_queries)) * 100.0, 2),
        "concurrent_reads": conc_by_workers,
        "rss_mib": rss_mib,
        "disk_mib": disk_mib,
        "raw_payload_mib": raw_payload_mib,
        "disk_amplification": round(disk_mib / raw_payload_mib, 2) if raw_payload_mib > 0 else 0.0,
        "reopen_ms": reopen_ms,
        "post_reopen_recall": reopen_recall_stats.to_dict(),
        "scale_purge_audit": {
            "canary_found_before": canary_found_before,
            "purged": purge_res.purged,
            "has_deletion_certificate": purge_res.has_deletion_certificate,
            "purge_latency_ms": round(purge_res.latency_ms, 2),
            "canary_visible_after": canary_visible_after,
            "disk_leak_files": leak_files,
            "disk_scanned_files": scanned_files,
        },
    }


def run_expanded_vector_ladder(
    *,
    machinedb_repo: str,
    configs: list[tuple[int, int, int]],
    seed: int,
) -> list[dict[str, Any]]:
    env = {**os.environ, "PATH": f"{os.path.expanduser('~/.cargo/bin')}:{os.environ.get('PATH', '')}"}
    subprocess.run(
        [
            "cargo",
            "build",
            "--quiet",
            "--release",
            "-p",
            "projection-vector",
            "--example",
            "exact_fallback_bench",
            "--example",
            "hnsw_bench",
        ],
        cwd=machinedb_repo,
        env=env,
        check=True,
    )
    mdb_vec_bin = os.path.join(machinedb_repo, "target", "release", "examples", "exact_fallback_bench")
    mdb_hnsw_bin = os.path.join(machinedb_repo, "target", "release", "examples", "hnsw_bench")

    rows: list[dict[str, Any]] = []
    # Give Postgres generous RAM (1GB shared_buffers, 2GB maintenance_work_mem) so
    # 50K-100K x 768d HNSW builds stay fully in memory (zero unfair throttling).
    pg = EphemeralPostgres(
        prefix="mdb-scale-vec-pg-",
        shared_buffers="1GB",
        maintenance_work_mem="2GB",
    )
    pg.start()
    tmp_root = os.environ.get("MACHINEDB_BENCH_TMPDIR") or None
    try:
        for n_vecs, dim, n_queries in configs:
            print(f"    -> Vector ladder: {n_vecs:,} x {dim}d ({n_queries}q) ...", flush=True)
            rng = np.random.default_rng((seed ^ n_vecs ^ dim) & 0xFFFF_FFFF)
            n_clusters = 40
            centroids = rng.standard_normal((n_clusters, dim)).astype(np.float32)
            centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
            assign = rng.integers(0, n_clusters, size=n_vecs)
            noise = rng.standard_normal((n_vecs, dim)).astype(np.float32)
            noise /= np.linalg.norm(noise, axis=1, keepdims=True)
            mat = centroids[assign] + 0.55 * noise
            mat /= np.linalg.norm(mat, axis=1, keepdims=True)

            q_assign = rng.integers(0, n_clusters, size=n_queries)
            q_noise = rng.standard_normal((n_queries, dim)).astype(np.float32)
            q_noise /= np.linalg.norm(q_noise, axis=1, keepdims=True)
            q_mat = centroids[q_assign] + 0.55 * q_noise
            q_mat /= np.linalg.norm(q_mat, axis=1, keepdims=True)

            sims = q_mat @ mat.T
            gt_top10 = [set(np.argsort(-sims[i])[:10].tolist()) for i in range(n_queries)]

            # 1a. MachineDB exact k-NN
            proc = subprocess.run(
                [mdb_vec_bin, str(n_vecs), str(dim), str(n_queries)],
                capture_output=True,
                text=True,
                check=True,
            )
            mdb_exact_ms = float(proc.stdout.strip().splitlines()[-1].split(",")[-1])

            # 1b. MachineDB Pure-Rust HNSW on exact same clustered vectors
            vec_tmp_dir = tempfile.mkdtemp(prefix="mdb-scale-hnsw-in-", dir=tmp_root)
            try:
                mat_bin = os.path.join(vec_tmp_dir, "mat.f32")
                q_bin = os.path.join(vec_tmp_dir, "q.f32")
                mat.astype("<f4").tofile(mat_bin)
                q_mat.astype("<f4").tofile(q_bin)
                hnsw_proc = subprocess.run(
                    [mdb_hnsw_bin, str(n_vecs), str(dim), str(n_queries), mat_bin, q_bin],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                h_parts = hnsw_proc.stdout.strip().splitlines()[-1].split(",")
                mdb_hnsw_build_ms = float(h_parts[3])
                mdb_hnsw_mean_ms = float(h_parts[4])
                mdb_hnsw_p95_ms = float(h_parts[5])
                mdb_hnsw_recall10 = float(h_parts[6])
            finally:
                shutil.rmtree(vec_tmp_dir, ignore_errors=True)

            # 2. PostgreSQL 18 + pgvector HNSW (m=16, ef_construction=64, ef_search=64)
            with psycopg.connect(pg.dsn, autocommit=False) as conn:
                with conn.cursor() as cur:
                    cur.execute("DROP TABLE IF EXISTS vec_bench")
                    cur.execute(f"CREATE TABLE vec_bench (id INT PRIMARY KEY, emb vector({dim}))")
                    t_load = time.perf_counter()
                    with cur.copy("COPY vec_bench (id, emb) FROM STDIN") as copy:
                        for i in range(n_vecs):
                            vec_s = "[" + ",".join(f"{x:.5f}" for x in mat[i].tolist()) + "]"
                            copy.write_row((i, vec_s))
                    cur.execute(
                        "CREATE INDEX idx_vec_bench_hnsw ON vec_bench USING hnsw (emb vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
                    )
                    conn.commit()
                    pg_index_ms = (time.perf_counter() - t_load) * 1000.0

                    cur.execute("SET hnsw.ef_search = 64")
                    # Warm 3 queries before timing
                    for qi in range(min(3, n_queries)):
                        q_s = "[" + ",".join(f"{x:.5f}" for x in q_mat[qi].tolist()) + "]"
                        cur.execute("SELECT id FROM vec_bench ORDER BY emb <=> %s::vector LIMIT 10", (q_s,))
                        cur.fetchall()

                    pg_lat: list[float] = []
                    pg_recall_hits = 0
                    for qi in range(n_queries):
                        q_s = "[" + ",".join(f"{x:.5f}" for x in q_mat[qi].tolist()) + "]"
                        t0 = time.perf_counter()
                        cur.execute("SELECT id FROM vec_bench ORDER BY emb <=> %s::vector LIMIT 10", (q_s,))
                        found = {int(r[0]) for r in cur.fetchall()}
                        pg_lat.append((time.perf_counter() - t0) * 1000.0)
                        pg_recall_hits += len(found & gt_top10[qi])
                    pg_stats = LatencyStats.from_samples(pg_lat)
                    pg_recall_at_10 = round((pg_recall_hits / (n_queries * 10)) * 100.0, 2)

            # 3. SQLite sqlite-vec (exact SIMD scan)
            sq_dir = tempfile.mkdtemp(prefix="mdb-scale-vec-sq-", dir=tmp_root)
            try:
                sq_conn = sqlite3.connect(os.path.join(sq_dir, "vec.db"))
                sq_conn.enable_load_extension(True)
                sqlite_vec.load(sq_conn)
                sq_conn.enable_load_extension(False)
                sq_conn.execute(
                    f"CREATE VIRTUAL TABLE vecs USING vec0(id INTEGER PRIMARY KEY, emb float[{dim}] distance_metric=cosine)"
                )
                t_sq_load = time.perf_counter()
                sq_conn.executemany(
                    "INSERT INTO vecs(id, emb) VALUES (?, ?)",
                    [(i, mat[i].tobytes()) for i in range(n_vecs)],
                )
                sq_conn.commit()
                sq_index_ms = (time.perf_counter() - t_sq_load) * 1000.0

                sq_lat: list[float] = []
                for qi in range(n_queries):
                    q_bytes = q_mat[qi].tobytes()
                    t0 = time.perf_counter()
                    sq_conn.execute("SELECT id FROM vecs WHERE emb MATCH ? AND k = 10", (q_bytes,)).fetchall()
                    sq_lat.append((time.perf_counter() - t0) * 1000.0)
                sq_stats = LatencyStats.from_samples(sq_lat)
                sq_conn.close()
            finally:
                shutil.rmtree(sq_dir, ignore_errors=True)

            row = {
                "vectors": n_vecs,
                "dim": dim,
                "queries": n_queries,
                "machinedb_exact_mean_ms": round(mdb_exact_ms, 4),
                "machinedb_hnsw_mean_ms": round(mdb_hnsw_mean_ms, 4),
                "machinedb_hnsw_p95_ms": round(mdb_hnsw_p95_ms, 4),
                "machinedb_hnsw_recall10_pct": round(mdb_hnsw_recall10, 2),
                "machinedb_hnsw_build_ms": round(mdb_hnsw_build_ms, 1),
                "pgvector_hnsw_mean_ms": pg_stats.mean_ms,
                "pgvector_hnsw_p95_ms": pg_stats.p95_ms,
                "pgvector_hnsw_recall10_pct": pg_recall_at_10,
                "pgvector_hnsw_build_ms": round(pg_index_ms, 1),
                "sqlite_vec_mean_ms": sq_stats.mean_ms,
                "sqlite_vec_p95_ms": sq_stats.p95_ms,
                "sqlite_vec_build_ms": round(sq_index_ms, 1),
                "mdb_hnsw_vs_pgvector": round(pg_stats.mean_ms / mdb_hnsw_mean_ms, 2)
                if mdb_hnsw_mean_ms > 0
                else 0.0,
                "mdb_hnsw_vs_sqlite_vec": round(sq_stats.mean_ms / mdb_hnsw_mean_ms, 2)
                if mdb_hnsw_mean_ms > 0
                else 0.0,
            }
            rows.append(row)
            print(
                f"       MDB HNSW={row['machinedb_hnsw_mean_ms']}ms (P95={row['machinedb_hnsw_p95_ms']}ms, R@10={row['machinedb_hnsw_recall10_pct']}%, build={row['machinedb_hnsw_build_ms']}ms) | "
                f"pgvector={row['pgvector_hnsw_mean_ms']}ms (R@10={row['pgvector_hnsw_recall10_pct']}%, build={row['pgvector_hnsw_build_ms']}ms) | "
                f"sqlite-vec={row['sqlite_vec_mean_ms']}ms | speedup={row['mdb_hnsw_vs_pgvector']}x vs PG",
                flush=True,
            )
    finally:
        pg.cleanup()
    return rows


def write_markdown_report(report: dict[str, Any], out_path: Path) -> None:
    meta = report["meta"]
    lines = [
        "# MachineDB Expanded Scale Sweep Report (1K → 10K → 100K)",
        "",
        f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`",
        f"- **Host:** `{meta['hostname']}` · `{meta['cpu']}` ({meta['cpu_cores']} cores, {meta['ram_gib']} GiB RAM)",
        f"- **Commits:** `machinedb@{meta['machinedb_commit'][:8]}` · `machinedb-agent@{meta['machinedb_agent_commit'][:8]}`",
        f"- **Durability:** Equal `F_FULLFSYNC` · Batch-{meta['batch_size']} ingest · `{meta['payload_bytes']}B` episodes",
        "",
        "## 1. Episode Scale Ladder (1K → 10K → 100K)",
        "",
        "| Scale | Backend | Batch Ingest (ep/s) | Single-Write P50 (ms) | Warm Recall P50 / P95 (ms) | Top-1 | 8w QPS | 16w QPS | Reopen (ms) | Disk (MiB) | RSS (MiB) | Scale Purge Leaks |",
        "|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scale_str, backends in report["episode_ladder"].items():
        for name, r in backends.items():
            c8 = r["concurrent_reads"].get("8w", {}).get("ops_per_sec", 0)
            c16 = r["concurrent_reads"].get("16w", {}).get("ops_per_sec", 0)
            pa = r["scale_purge_audit"]
            leak_s = f"{pa['disk_leak_files']} files (vis={pa['canary_visible_after']})"
            lines.append(
                f"| {int(scale_str):,} | `{name}` | {r['batch_ingest']['episodes_per_sec']:,.1f} | "
                f"{r['single_write_at_scale']['p50_ms']:.2f} | "
                f"{r['warm_lexical_recall']['p50_ms']:.2f} / {r['warm_lexical_recall']['p95_ms']:.2f} | "
                f"{r['lexical_top1_accuracy']} | {c8:,.0f} | {c16:,.0f} | "
                f"{r['reopen_ms']:,.1f} | {r['disk_mib']:.1f} | {r['rss_mib']:.1f} | {leak_s} |"
            )

    lines += [
        "",
        "## 2. Vector HNSW Crossover Ladder (1K → 100K × 768d)",
        "",
        "| Scale × Dim | MDB HNSW Mean / P95 (ms) | MDB R@10 | MDB Build (s) | pgvector HNSW Mean / P95 (ms) | PG R@10 | PG Build (s) | sqlite-vec Mean (ms) | MDB vs PG | MDB vs SQLite |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for v in report["vector_ladder"]:
        lines.append(
            f"| `{v['vectors']:,} × {v['dim']}d` | {v['machinedb_hnsw_mean_ms']:.3f} / {v['machinedb_hnsw_p95_ms']:.3f} | "
            f"{v['machinedb_hnsw_recall10_pct']:.1f}% | {v['machinedb_hnsw_build_ms']/1000.0:.2f}s | "
            f"{v['pgvector_hnsw_mean_ms']:.3f} / {v['pgvector_hnsw_p95_ms']:.3f} | "
            f"{v['pgvector_hnsw_recall10_pct']:.1f}% | {v['pgvector_hnsw_build_ms']/1000.0:.2f}s | "
            f"{v['sqlite_vec_mean_ms']:.3f} | **{v['mdb_hnsw_vs_pgvector']:.2f}×** | **{v['mdb_hnsw_vs_sqlite_vec']:.1f}×** |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run expanded MachineDB 1K/10K/100K scale & HNSW sweep.")
    parser.add_argument("--scales", type=str, default="1000,10000,100000")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--workers", type=str, default="8,16")
    parser.add_argument("--single-write-samples", type=int, default=50)
    parser.add_argument("--payload-bytes", type=int, default=512)
    parser.add_argument("--vec-configs", type=str, default="1000x128x50,10000x128x50,10000x768x30,50000x768x30,100000x768x30")
    parser.add_argument("--skip-episodes", action="store_true")
    parser.add_argument("--skip-vectors", action="store_true")
    _sibling_root = Path(__file__).resolve().parent.parent
    parser.add_argument("--machinedb-repo", type=str, default=os.environ.get("MACHINEDB_REPO", str(_sibling_root / "machinedb")))
    parser.add_argument("--machinedb-agent-repo", type=str, default=os.environ.get("MACHINEDB_AGENT_REPO", str(_sibling_root / "machinedb-agent")))
    parser.add_argument("--out-dir", type=str, default="results-scale-mstudio")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    scales = [int(x.strip()) for x in args.scales.split(",") if x.strip()]
    worker_counts = [int(x.strip()) for x in args.workers.split(",") if x.strip()]
    vec_configs: list[tuple[int, int, int]] = []
    for item in args.vec_configs.split(","):
        item = item.strip()
        if not item:
            continue
        parts = [int(p) for p in item.lower().split("x")]
        vec_configs.append((parts[0], parts[1], parts[2]))

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "scale-sweep-results.json"
    md_path = out_dir / "scale-sweep-report.md"

    report: dict[str, Any] = {
        "meta": {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "hostname": platform.node(),
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "cpu": _cpu_brand(),
            "cpu_cores": os.cpu_count() or 0,
            "ram_gib": round(psutil.virtual_memory().total / (1024**3), 1),
            "machinedb_commit": _git_head(args.machinedb_repo),
            "machinedb_agent_commit": _git_head(args.machinedb_agent_repo),
            "seed": args.seed,
            "scales": scales,
            "batch_size": args.batch_size,
            "queries": args.queries,
            "workers": worker_counts,
            "payload_bytes": args.payload_bytes,
        },
        "episode_ladder": {},
        "vector_ladder": [],
    }

    if not args.skip_episodes:
        factories = [
            ("machinedb", lambda: MachineDbHttpAdapter()),
            ("postgres_governed", lambda: PostgresGovernedAdapter()),
            ("postgres_naive", lambda: PostgresNaiveAdapter()),
            ("sqlite_fts_vec", lambda: SqliteFtsVecAdapter()),
        ]
        for n_rec in scales:
            print(f"\n==> [Track S1] Episode Scale Point: {n_rec:,} x {args.payload_bytes}B (batch-{args.batch_size}, equal F_FULLFSYNC)", flush=True)
            report["episode_ladder"][str(n_rec)] = {}
            for name, factory in factories:
                print(f"    -> {name} @ {n_rec:,} ...", flush=True)
                backend = factory()
                backend.start()
                try:
                    res = run_one_scale_point(
                        backend,
                        num_records=n_rec,
                        batch_size=args.batch_size,
                        num_queries=args.queries,
                        worker_counts=worker_counts,
                        single_write_samples=args.single_write_samples,
                        payload_bytes=args.payload_bytes,
                        seed=args.seed,
                    )
                    report["episode_ladder"][str(n_rec)][name] = res
                    c8 = res["concurrent_reads"].get("8w", {}).get("ops_per_sec", 0)
                    c16 = res["concurrent_reads"].get("16w", {}).get("ops_per_sec", 0)
                    pa = res["scale_purge_audit"]
                    print(
                        f"       {name}: batch={res['batch_ingest']['episodes_per_sec']:,.1f} ep/s ({res['batch_ingest']['wall_ms']/1000:.1f}s) | "
                        f"sw P50={res['single_write_at_scale']['p50_ms']:.2f}ms | "
                        f"warm P50/P95={res['warm_lexical_recall']['p50_ms']:.2f}/{res['warm_lexical_recall']['p95_ms']:.2f}ms top1={res['lexical_top1_accuracy']} | "
                        f"8w={c8:,.0f} / 16w={c16:,.0f} QPS | reopen={res['reopen_ms']:.1f}ms | "
                        f"disk={res['disk_mib']:.1f}MiB rss={res['rss_mib']:.1f}MiB | purge_leaks={pa['disk_leak_files']}",
                        flush=True,
                    )
                finally:
                    backend.stop()
                # Save incremental checkpoint after every backend completes
                json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                write_markdown_report(report, md_path)

    if not args.skip_vectors:
        print("\n==> [Track S2] Expanded Vector HNSW Crossover Ladder (up to 100K x 768d)...", flush=True)
        report["vector_ladder"] = run_expanded_vector_ladder(
            machinedb_repo=args.machinedb_repo,
            configs=vec_configs,
            seed=args.seed,
        )
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        write_markdown_report(report, md_path)

    print(f"\n==> Scale sweep complete!\n    JSON: {json_path}\n    MD:   {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
