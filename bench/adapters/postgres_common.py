"""Shared ephemeral PostgreSQL 18 + pgvector 1.0 lifecycle helper."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import psycopg

from ..runners.processes import dir_size_bytes, pick_free_port, process_tree_rss_bytes

PG18_BIN = "/opt/homebrew/opt/postgresql@18/bin"
PGVECTOR_LIB = "/opt/homebrew/opt/pgvector/lib/postgresql@18"
PGVECTOR_SHARE = "/opt/homebrew/opt/pgvector/share/postgresql@18/extension"


class EphemeralPostgres:
    """Spins up an isolated local PostgreSQL 18.7 server with pgvector enabled."""

    def __init__(
        self,
        *,
        prefix: str = "mdb-bench-pg-",
        strict_fullfsync: bool = True,
        shared_buffers: str = "256MB",
        maintenance_work_mem: str = "128MB",
    ) -> None:
        tmp_root = os.environ.get("MACHINEDB_BENCH_TMPDIR") or None
        self.data_dir = tempfile.mkdtemp(prefix=prefix, dir=tmp_root)
        self.pgdata = os.path.join(self.data_dir, "pgdata")
        self.log_path = os.path.join(self.data_dir, "postgres.log")
        self.port = pick_free_port()
        self.strict_fullfsync = strict_fullfsync
        self.shared_buffers = shared_buffers
        self.maintenance_work_mem = maintenance_work_mem
        self.dsn = f"host=127.0.0.1 port={self.port} dbname=bench user={os.environ.get('USER', 'postgres')}"
        self._initialized = False
        self._running = False

    def _run(self, cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "LC_ALL": "en_US.UTF-8"}
        return subprocess.run(cmd, env=env, capture_output=True, text=True, check=check)

    def _ensure_pgvector_linked(self) -> None:
        """Verify pgvector files are visible to PG18 (Homebrew installs them into pgvector's keg)."""
        pg_ext = Path("/opt/homebrew/opt/postgresql@18/share/postgresql@18/extension")
        pg_lib = Path("/opt/homebrew/opt/postgresql@18/lib/postgresql@18")
        src_ext = Path(PGVECTOR_SHARE)
        src_lib = Path(PGVECTOR_LIB) / "vector.dylib"
        # Homebrew pgvector is usually symlinked into /opt/homebrew/share/postgresql@18/extension
        # Check whether vector.control is already resolvable by PG18's sharedir
        if not (pg_ext / "vector.control").exists() and src_ext.exists():
            # Pass dynamic_library_path & extension_control_path in postgresql.conf instead of mutating Homebrew
            return

    def start(self) -> float:
        t0 = time.perf_counter()
        if not self._initialized:
            self._run(
                [
                    os.path.join(PG18_BIN, "initdb"),
                    "-D",
                    self.pgdata,
                    "--encoding=UTF8",
                    "--locale=en_US.UTF-8",
                    "--auth=trust",
                    "--no-instructions",
                ]
            )
            conf_path = Path(self.pgdata) / "postgresql.conf"
            sync_line = "wal_sync_method = fsync_writethrough\n" if self.strict_fullfsync else ""
            with open(conf_path, "a", encoding="utf-8") as fh:
                fh.write(
                    "\n"
                    f"listen_addresses = '127.0.0.1'\n"
                    f"port = {self.port}\n"
                    "unix_socket_directories = '/tmp'\n"
                    "synchronous_commit = on\n"
                    "fsync = on\n"
                    f"{sync_line}"
                    f"shared_buffers = '{self.shared_buffers}'\n"
                    "work_mem = '32MB'\n"
                    f"maintenance_work_mem = '{self.maintenance_work_mem}'\n"
                    "max_connections = 100\n"
                    f"dynamic_library_path = '{PGVECTOR_LIB}:$libdir'\n"
                    "extension_control_path = '/opt/homebrew/opt/pgvector/share/postgresql@18:$system'\n"
                )
            self._initialized = True

        self._run(
            [
                os.path.join(PG18_BIN, "pg_ctl"),
                "-D",
                self.pgdata,
                "-l",
                self.log_path,
                "-w",
                "start",
            ]
        )
        self._running = True

        # Ensure bench database & vector extension exist
        with psycopg.connect(
            f"host=127.0.0.1 port={self.port} dbname=postgres user={os.environ.get('USER', 'postgres')}",
            autocommit=True,
        ) as conn:
            row = conn.execute("SELECT 1 FROM pg_database WHERE datname = 'bench'").fetchone()
            if row is None:
                conn.execute("CREATE DATABASE bench")

        with psycopg.connect(self.dsn, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")

        return (time.perf_counter() - t0) * 1000.0

    def stop_server(self) -> None:
        if self._running:
            self._run(
                [
                    os.path.join(PG18_BIN, "pg_ctl"),
                    "-D",
                    self.pgdata,
                    "-m",
                    "fast",
                    "-w",
                    "stop",
                ],
                check=False,
            )
            self._running = False

    def cleanup(self) -> None:
        self.stop_server()
        if os.path.exists(self.data_dir):
            shutil.rmtree(self.data_dir, ignore_errors=True)

    def restart(self) -> float:
        self.stop_server()
        return self.start()

    def pid(self) -> int | None:
        pid_file = Path(self.pgdata) / "postmaster.pid"
        if not pid_file.exists():
            return None
        try:
            return int(pid_file.read_text().splitlines()[0].strip())
        except (OSError, ValueError, IndexError):
            return None

    def rss_bytes(self) -> int:
        return process_tree_rss_bytes(self.pid())

    def disk_bytes(self) -> int:
        return dir_size_bytes(self.pgdata)

    def snapshot_backup(self, backup_path: str) -> float:
        t0 = time.perf_counter()
        self.stop_server()
        if os.path.exists(backup_path):
            shutil.rmtree(backup_path)
        shutil.copytree(self.pgdata, backup_path)
        self.start()
        return (time.perf_counter() - t0) * 1000.0

    def restore_backup(self, backup_path: str) -> float:
        t0 = time.perf_counter()
        self.stop_server()
        shutil.rmtree(self.pgdata)
        shutil.copytree(backup_path, self.pgdata)
        self.start()
        return (time.perf_counter() - t0) * 1000.0
