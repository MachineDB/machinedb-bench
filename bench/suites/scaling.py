"""Pillar 2: Systems Performance, Concurrency, Resource Footprint & Vector Crossover Ladder."""

from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
import os
import re
import sqlite3
import struct
import subprocess
import tempfile
import time
from typing import Any

import httpx
import numpy as np
import psycopg
import sqlite_vec

from ..adapters.postgres_common import EphemeralPostgres
from ..contracts import LatencyStats, MemoryBackend
from ..workloads import DEFAULT_SEED, make_corpus, sample_queries


def _mdb_conc_worker(args: tuple[str, str, list[str]]) -> list[float]:
    """Run an independent HTTP keep-alive client in its own process (avoids Python GIL cap)."""
    base_url, token, query_batch = args
    client = httpx.Client(
        base_url=base_url,
        headers={"Authorization": f"Bearer {token}"},
        timeout=30.0,
    )
    lats: list[float] = []
    try:
        for q in query_batch:
            t0 = time.perf_counter()
            r = client.post(
                "/v1/recall",
                json={
                    "query": q,
                    "scope_keys": ["default"],
                    "max_candidates": 50,
                    "max_segments": 5,
                    "max_context_tokens": 2048,
                    "consistency": "eventual",
                    "include_provenance": True,
                },
            )
            r.raise_for_status()
            lats.append((time.perf_counter() - t0) * 1000.0)
    finally:
        client.close()
    return lats


def run_scaling_suite(
    backend: MemoryBackend,
    *,
    num_records: int = 1000,
    num_queries: int = 100,
    concurrent_workers: int = 8,
    payload_bytes: int = 512,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run identical ingest, recall, concurrency, reopen, and governance-op timings on one backend."""
    corpus = make_corpus(num_records, seed=seed, payload_bytes=payload_bytes, include_embeddings=False)
    queries = sample_queries(corpus, num_queries, seed=seed)

    # 1. Sequential Durable Ingest
    ingest_latencies: list[float] = []
    last_token: str | None = None
    t_ing_start = time.perf_counter()
    for item in corpus:
        res = backend.ingest_episode(item.episode, idempotency_key=f"scale-ing-{item.index}")
        ingest_latencies.append(res.latency_ms)
        last_token = res.consistency_token
    ingest_wall_ms = (time.perf_counter() - t_ing_start) * 1000.0
    ingest_stats = LatencyStats.from_samples(ingest_latencies, wall_ms=ingest_wall_ms)

    # Refresh planner statistics on PostgreSQL so query plans are properly tuned
    if backend.name.startswith("postgres") and getattr(backend, "_conn", None) is not None:
        backend._conn.execute("ANALYZE")  # type: ignore[attr-defined]
        backend._conn.commit()  # type: ignore[attr-defined]

    # 2. First Read-After-Write Recall (triggers index catch-up / cold cache)
    first_item = corpus[-1]
    raw_res = backend.recall(
        first_item.query,
        scope_keys=["default"],
        max_segments=5,
        consistency="read_after_write",
        read_after=last_token,
    )
    read_after_write_ms = round(raw_res.latency_ms, 4)
    raw_hit = any(first_item.needle_token in json.dumps(s.content) for s in raw_res.segments)

    # 3. Warm Filtered Lexical Recall (100 deterministic needle queries)
    warm_latencies: list[float] = []
    top1_hits = 0
    topk_hits = 0
    t_q_start = time.perf_counter()
    for q in queries:
        r = backend.recall(q.query, scope_keys=["default"], max_segments=5, consistency="eventual")
        warm_latencies.append(r.latency_ms)
        if r.segments:
            if q.needle_token in json.dumps(r.segments[0].content):
                top1_hits += 1
            if any(q.needle_token in json.dumps(s.content) for s in r.segments):
                topk_hits += 1
    warm_wall_ms = (time.perf_counter() - t_q_start) * 1000.0
    warm_stats = LatencyStats.from_samples(warm_latencies, wall_ms=warm_wall_ms)

    # 4. Concurrent Read Throughput (for HTTP/TCP backends; SQLite single-conn runs sequentially with note)
    conc_read_stats: LatencyStats
    if backend.name == "machinedb":
        # Use independent multi-process HTTP keep-alive clients so Python's GIL
        # and shared httpx pool locks do not cap true server concurrency (parity
        # with Postgres's independent C libpq worker connections).
        base_url: str = backend._base_url  # type: ignore[attr-defined]
        auth_token: str = backend._auth_token  # type: ignore[attr-defined]
        per_worker = max(25, (num_queries * 4) // concurrent_workers)
        worker_batches = [
            [queries[(w * per_worker + j) % len(queries)].query for j in range(per_worker)]
            for w in range(concurrent_workers)
        ]
        with multiprocessing.Pool(processes=concurrent_workers) as pool:
            # Warm worker processes before timing the concurrent burst
            pool.map(_mdb_conc_worker, [(base_url, auth_token, [queries[0].query])] * concurrent_workers)
            t_c_start = time.perf_counter()
            nested = pool.map(
                _mdb_conc_worker,
                [(base_url, auth_token, batch) for batch in worker_batches],
            )
            conc_wall_ms = (time.perf_counter() - t_c_start) * 1000.0
        conc_samples = [lat for sub in nested for lat in sub]
        conc_read_stats = LatencyStats.from_samples(conc_samples, wall_ms=conc_wall_ms)
    elif backend.name.startswith("postgres"):
        # Use independent Postgres connections per worker thread for true server concurrency
        pg_dsn = backend._pg.dsn  # type: ignore[attr-defined]
        is_gov = backend.name == "postgres_governed"
        conc_samples = []

        def _pg_worker(q_idx: int) -> float:
            q = queries[q_idx % len(queries)]
            with psycopg.connect(pg_dsn) as conn:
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
                            backend._open(ep_id, sk, bytes(nonce), bytes(ct))  # type: ignore[attr-defined]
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
                return (time.perf_counter() - t0) * 1000.0

        # Pre-open worker connections in pool to avoid counting connect handshake per query
        conns = [psycopg.connect(pg_dsn) for _ in range(concurrent_workers)]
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
                                backend._open(ep_id, sk, bytes(nonce), bytes(ct))  # type: ignore[attr-defined]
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

            total_q = num_queries * 2
            chunks = [list(range(w, total_q, concurrent_workers)) for w in range(concurrent_workers)]
            t_c_start = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent_workers) as pool:
                futs = [pool.submit(_pg_pooled, w, chunks[w]) for w in range(concurrent_workers)]
                for f in futs:
                    conc_samples.extend(f.result())
            conc_wall_ms = (time.perf_counter() - t_c_start) * 1000.0
            conc_read_stats = LatencyStats.from_samples(conc_samples, wall_ms=conc_wall_ms)
        finally:
            for c in conns:
                c.close()
    else:
        # SQLite multi-connection WAL concurrent readers
        db_path = backend._db_path  # type: ignore[attr-defined]
        sq_conns = [sqlite3.connect(db_path, check_same_thread=False) for _ in range(concurrent_workers)]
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

            total_q = num_queries * 2
            chunks = [list(range(w, total_q, concurrent_workers)) for w in range(concurrent_workers)]
            t_c_start = time.perf_counter()
            conc_samples = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent_workers) as pool:
                futs = [pool.submit(_sq_pooled, w, chunks[w]) for w in range(concurrent_workers)]
                for f in futs:
                    conc_samples.extend(f.result())
            conc_wall_ms = (time.perf_counter() - t_c_start) * 1000.0
            conc_read_stats = LatencyStats.from_samples(conc_samples, wall_ms=conc_wall_ms)
        finally:
            for c in sq_conns:
                c.close()

    # 5. Governance Micro-Ops (if supported: assert, supersede, fork+diff+merge)
    gov_ops: dict[str, Any] = {}
    if backend.name in ("machinedb", "postgres_governed"):
        # Ingest 1 anchor evidence episode for claims
        anchor = backend.ingest_episode(
            corpus[0].episode,
            idempotency_key="scale-gov-anchor",
        )
        assert_lat: list[float] = []
        sup_lat: list[float] = []
        for i in range(10):
            r_a = backend.submit_proposal(
                kind="assert",
                claim_key=f"bench.metric.{i}",
                target_ref=f"claim-bench-{i}-v1",
                evidence_refs=[anchor.episode_id],
                idempotency_key=f"scale-assert-{i}",
            )
            assert_lat.append(r_a.latency_ms)
            v1_ref = ((r_a.raw.get("lifecycle_record") or {}).get("version_ref")) or f"claim-bench-{i}-v1"
            r_s = backend.submit_proposal(
                kind="supersede",
                claim_key=f"bench.metric.{i}",
                target_ref=f"claim-bench-{i}-v2",
                predecessor_ref=v1_ref,
                evidence_refs=[anchor.episode_id],
                idempotency_key=f"scale-sup-{i}",
            )
            sup_lat.append(r_s.latency_ms)

        branch_lat: list[float] = []
        for i in range(5):
            t_b = time.perf_counter()
            b = backend.fork_branch(name=f"bench-br-{i}", idempotency_key=f"scale-fork-{i}")
            backend.submit_proposal(
                kind="assert",
                claim_key=f"bench.branch.{i}",
                target_ref=f"claim-br-{i}-v1",
                evidence_refs=[anchor.episode_id],
                branch_id=b.branch_id,
                idempotency_key=f"scale-br-claim-{i}",
            )
            backend.diff_branch(b.branch_id)
            backend.merge_branch(b.branch_id, idempotency_key=f"scale-br-merge-{i}")
            branch_lat.append((time.perf_counter() - t_b) * 1000.0)

        gov_ops = {
            "claim_assert": LatencyStats.from_samples(assert_lat).to_dict(),
            "claim_supersede": LatencyStats.from_samples(sup_lat).to_dict(),
            "branch_fork_claim_diff_merge": LatencyStats.from_samples(branch_lat).to_dict(),
        }

    # 6. Resource Footprint + Cold Reopen + Post-Reopen Recall
    rss_before_reopen_mib = round(backend.rss_bytes() / (1024 * 1024), 2)
    disk_mib = round(backend.disk_bytes() / (1024 * 1024), 2)
    raw_payload_mib = round((num_records * payload_bytes) / (1024 * 1024), 4)
    reopen_ms = round(backend.restart(), 2)

    reopen_q_lat: list[float] = []
    for q in queries[:50]:
        r = backend.recall(q.query, scope_keys=["default"], max_segments=5, consistency="eventual")
        reopen_q_lat.append(r.latency_ms)
    reopen_recall_stats = LatencyStats.from_samples(reopen_q_lat)

    return {
        "backend": backend.name,
        "records": num_records,
        "payload_bytes": payload_bytes,
        "durable_ingest": ingest_stats.to_dict(),
        "read_after_write_first_recall_ms": read_after_write_ms,
        "read_after_write_hit": raw_hit,
        "warm_lexical_recall": warm_stats.to_dict(),
        "lexical_top1_accuracy": f"{top1_hits}/{num_queries}",
        "lexical_topk_accuracy": f"{topk_hits}/{num_queries}",
        "lexical_top1_pct": round((top1_hits / max(1, num_queries)) * 100.0, 2),
        "concurrent_lexical_recall": {
            "workers": concurrent_workers,
            **conc_read_stats.to_dict(),
        },
        "governance_ops": gov_ops,
        "reopen_ms": reopen_ms,
        "post_reopen_recall": reopen_recall_stats.to_dict(),
        "rss_mib": rss_before_reopen_mib,
        "disk_mib": disk_mib,
        "raw_payload_mib": raw_payload_mib,
        "disk_amplification": round(disk_mib / raw_payload_mib, 2) if raw_payload_mib > 0 else 0.0,
    }


def run_vector_crossover_benchmark(
    *,
    machinedb_repo: str | None = None,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Compare MachineDB exact k-NN (projection-vector) vs PostgreSQL 18 pgvector HNSW vs SQLite sqlite-vec."""
    if machinedb_repo is None:
        machinedb_repo = os.environ.get(
            "MACHINEDB_REPO",
            str(Path(__file__).resolve().parents[3] / "machinedb"),
        )
    configs = [
        (1_000, 128, 50),
        (10_000, 128, 50),
        (20_000, 128, 30),
        (10_000, 768, 25),
    ]

    # Pre-compile MachineDB's projection-vector exact & HNSW examples in release mode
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
    pg = EphemeralPostgres(prefix="mdb-bench-vec-pg-")
    pg.start()
    try:
        for n_vecs, dim, n_queries in configs:
            # Generate realistic clustered embeddings (40 semantic clusters + normalized noise, ~0.77 intra-cluster cosine)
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

            # Ground truth top-10 via exact numpy cosine similarity
            sims = q_mat @ mat.T
            gt_top10 = [set(np.argsort(-sims[i])[:10].tolist()) for i in range(n_queries)]

            # 1a. MachineDB projection-vector exact k-NN (compiled Rust binary)
            proc = subprocess.run(
                [mdb_vec_bin, str(n_vecs), str(dim), str(n_queries)],
                capture_output=True,
                text=True,
                check=True,
            )
            # Parse CSV output: vectors,dimension,queries,coordinate_ops,total_ms,mean_ms
            mdb_mean_ms = float(proc.stdout.strip().splitlines()[-1].split(",")[-1])

            # 1b. MachineDB projection-vector pure-Rust HNSW on the EXACT SAME clustered vectors
            vec_tmp_dir = tempfile.mkdtemp(prefix="mdb-bench-hnsw-in-")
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
                import shutil
                shutil.rmtree(vec_tmp_dir, ignore_errors=True)

            # 2. PostgreSQL 18 + pgvector HNSW (m=16, ef_construction=64, ef_search=40)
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

            # 3. SQLite sqlite-vec (exact SIMD cosine scan)
            sq_dir = tempfile.mkdtemp(prefix="mdb-bench-vec-sq-")
            try:
                sq_conn = sqlite3.connect(os.path.join(sq_dir, "vec.db"))
                sq_conn.enable_load_extension(True)
                sqlite_vec.load(sq_conn)
                sq_conn.enable_load_extension(False)
                sq_conn.execute(f"CREATE VIRTUAL TABLE vecs USING vec0(id INTEGER PRIMARY KEY, emb float[{dim}] distance_metric=cosine)")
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
                import shutil
                shutil.rmtree(sq_dir, ignore_errors=True)

            rows.append(
                {
                    "vectors": n_vecs,
                    "dim": dim,
                    "queries": n_queries,
                    "machinedb_exact_mean_ms": round(mdb_mean_ms, 4),
                    "machinedb_exact_recall10_pct": 100.0,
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
                    "sqlite_vec_recall10_pct": 100.0,
                    "sqlite_vec_build_ms": round(sq_index_ms, 1),
                    "hnsw_speedup_vs_mdb_exact": round(mdb_mean_ms / pg_stats.mean_ms, 2) if pg_stats.mean_ms > 0 else 0.0,
                    "mdb_hnsw_vs_pgvector": round(pg_stats.mean_ms / mdb_hnsw_mean_ms, 2) if mdb_hnsw_mean_ms > 0 else 0.0,
                }
            )
    finally:
        pg.cleanup()
    return rows
