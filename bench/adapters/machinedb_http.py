"""MachineDB benchmark adapter using the compiled `machinedb-agent` release binary over HTTP."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

from ..contracts import (
    BranchInfo,
    BranchMergeResult,
    EpisodeInput,
    IngestResult,
    ProposalResult,
    PurgeResult,
    RecallResult,
    RecallSegment,
)
from ..runners.processes import dir_size_bytes, pick_free_port, process_tree_rss_bytes

_SIBLING_AGENT_BIN = (
    Path(__file__).resolve().parents[3] / "machinedb-agent" / "target" / "release" / "machinedb-agent"
)
DEFAULT_AGENT_BIN = os.environ.get("MACHINEDB_AGENT_BIN", str(_SIBLING_AGENT_BIN))


class MachineDbHttpAdapter:
    """Runs an isolated local `machinedb-agent serve --secrets-stdin` process backed by encrypted Fjall + Tantivy."""

    name = "machinedb"
    description = "MachineDB (machinedb-agent release HTTP, encrypted Fjall + Tantivy BM25 + RoaringBitmap + M3)"
    supports_native_governance = True

    def __init__(
        self,
        *,
        binary_path: str = DEFAULT_AGENT_BIN,
        scopes: list[str] | None = None,
        data_dir: str | None = None,
    ) -> None:
        self._binary_path = binary_path
        self._scopes = scopes or ["default", "ops"]
        self._owns_dir = data_dir is None
        tmp_root = os.environ.get("MACHINEDB_BENCH_TMPDIR") or None
        self.data_dir = data_dir or tempfile.mkdtemp(prefix="mdb-bench-machinedb-", dir=tmp_root)
        # Out-of-band external deletion ledger directory (outside data_dir) so
        # raw volume backup restores cannot silently resurrect GDPR-purged episodes.
        self._deletion_ledger_dir = tempfile.mkdtemp(prefix="mdb-bench-ledger-", dir=tmp_root)
        self._port = pick_free_port()
        self._base_url = f"http://127.0.0.1:{self._port}"

        # Distinct 32-byte secrets per run, injected via --secrets-stdin (zero env leakage)
        self._root_secret = secrets.token_hex(32)
        self._receipt_secret = secrets.token_hex(32)
        self._projection_secret = secrets.token_hex(32)
        self._auth_token = f"mdb_bench_{secrets.token_hex(24)}"

        self._proc: subprocess.Popen[bytes] | None = None
        self._client: httpx.Client | None = None
        self._log_file = Path(self.data_dir) / "agent.log"

    def _spawn(self) -> float:
        t0 = time.perf_counter()
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "MACHINEDB_AGENT_BACKEND": "machinedb",
            "MACHINEDB_AGENT_BIND": f"127.0.0.1:{self._port}",
            "MACHINEDB_AGENT_DATA_DIR": self.data_dir,
            "MACHINEDB_AGENT_DELETION_LEDGER_DIR": self._deletion_ledger_dir,
            "MACHINEDB_AGENT_TENANT_KEY": "bench-tenant",
            "MACHINEDB_AGENT_PRINCIPAL_ID": "bench-principal",
            "MACHINEDB_AGENT_SCOPE_KEYS": ",".join(self._scopes),
            "MACHINEDB_AGENT_DEPLOYMENT_ID": "bench-phase1",
            "MACHINEDB_AGENT_V2_EXPLAIN": "1",
            "MACHINEDB_AGENT_MAX_BODY_BYTES": "16777216",
            "MACHINEDB_AGENT_MAX_CONCURRENT_REQUESTS": "256",
            "MACHINEDB_AGENT_REQUEST_TIMEOUT_MS": "180000",
        }
        cmd = [
            self._binary_path,
            "serve",
            "--secrets-stdin",
        ]
        log_fh = open(self._log_file, "ab")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=log_fh,
            stderr=log_fh,
            env=env,
        )
        secrets_payload = json.dumps(
            {
                "root_secret_hex": self._root_secret,
                "receipt_secret_hex": self._receipt_secret,
                "projection_root_secret_hex": self._projection_secret,
                "auth_token": self._auth_token,
            }
        ).encode("utf-8")
        assert proc.stdin is not None
        proc.stdin.write(secrets_payload)
        proc.stdin.close()
        self._proc = proc

        self._client = httpx.Client(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {self._auth_token}",
                "Accept": "application/json",
            },
            timeout=185.0,
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
        )

        # Poll /readyz until ready (allow generous headroom for 100K-scale cold reopen)
        deadline = time.perf_counter() + 180.0
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                log_fh.close()
                tail = self._log_file.read_text(errors="replace")[-2000:]
                raise RuntimeError(f"machinedb-agent exited early ({proc.returncode}):\n{tail}")
            try:
                resp = self._client.get("/readyz")
                if resp.status_code == 200:
                    return (time.perf_counter() - t0) * 1000.0
            except httpx.HTTPError:
                pass
            time.sleep(0.01)
        raise RuntimeError("Timed out waiting for machinedb-agent /readyz")

    def start(self) -> None:
        os.makedirs(self.data_dir, exist_ok=True)
        self._spawn()

    def _stop_process(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.send_signal(signal.SIGTERM)
                try:
                    self._proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
            self._proc = None

    def stop(self) -> None:
        self._stop_process()
        if self._owns_dir and os.path.exists(self.data_dir):
            shutil.rmtree(self.data_dir, ignore_errors=True)
        if os.path.exists(self._deletion_ledger_dir):
            shutil.rmtree(self._deletion_ledger_dir, ignore_errors=True)

    def restart(self) -> float:
        self._stop_process()
        self._port = pick_free_port()
        self._base_url = f"http://127.0.0.1:{self._port}"
        return self._spawn()

    def rss_bytes(self) -> int:
        return process_tree_rss_bytes(self._proc.pid if self._proc else None)

    def disk_bytes(self) -> int:
        total = dir_size_bytes(self.data_dir)
        if self._log_file.exists():
            total -= self._log_file.stat().st_size
        return max(0, total)

    def _req(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        allow_error: bool = False,
    ) -> tuple[int, dict[str, Any], float]:
        assert self._client is not None
        t0 = time.perf_counter()
        resp = self._client.request(method, path, json=json_body, headers=headers, params=params)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json() if resp.content else {}
        if not allow_error and resp.status_code >= 400:
            raise RuntimeError(f"MachineDB HTTP {resp.status_code} {method} {path}: {data}")
        return resp.status_code, data, elapsed_ms

    def ingest_episode(self, ep: EpisodeInput, *, idempotency_key: str) -> IngestResult:
        source: dict[str, Any] = {"kind": ep.source_kind}
        if ep.source_reference:
            source["reference"] = ep.source_reference
        body: dict[str, Any] = {
            "scope_key": ep.scope_key,
            "actor": ep.actor,
            "content_type": ep.content_type,
            "content": ep.content,
            "event_time": ep.event_time,
            "source": source,
            "metadata": dict(ep.metadata),
        }
        if ep.embedding is not None:
            body["embedding"] = ep.embedding
        _, data, ms = self._req(
            "POST",
            "/v1/episodes",
            json_body=body,
            headers={"Idempotency-Key": idempotency_key},
        )
        return IngestResult(
            episode_id=data["episode_id"],
            operation_id=data["operation_id"],
            consistency_token=data.get("consistency_token"),
            latency_ms=ms,
            raw=data,
        )

    def ingest_episodes_batch(
        self,
        items: list[tuple[EpisodeInput, str]],
    ) -> list[IngestResult]:
        if not items:
            return []
        if len(items) == 1:
            ep, key = items[0]
            return [self.ingest_episode(ep, idempotency_key=key)]
        payload_items: list[dict[str, Any]] = []
        for ep, idempotency_key in items:
            source: dict[str, Any] = {"kind": ep.source_kind}
            if ep.source_reference:
                source["reference"] = ep.source_reference
            ep_body: dict[str, Any] = {
                "scope_key": ep.scope_key,
                "actor": ep.actor,
                "content_type": ep.content_type,
                "content": ep.content,
                "event_time": ep.event_time,
                "source": source,
                "metadata": dict(ep.metadata),
            }
            if ep.embedding is not None:
                ep_body["embedding"] = ep.embedding
            payload_items.append(
                {"idempotency_key": idempotency_key, "episode": ep_body}
            )
        _, data, ms = self._req(
            "POST",
            "/v1/episodes/batch",
            json_body={"episodes": payload_items},
        )
        per_item_ms = ms / max(1, len(items))
        return [
            IngestResult(
                episode_id=r["episode_id"],
                operation_id=r["operation_id"],
                consistency_token=r.get("consistency_token"),
                latency_ms=per_item_ms,
                raw=r,
            )
            for r in data["receipts"]
        ]

    def recall(
        self,
        query: str,
        *,
        scope_keys: list[str],
        max_segments: int = 8,
        max_context_tokens: int = 2048,
        consistency: str = "eventual",
        read_after: str | None = None,
        read_purpose: str | None = None,
        max_classification: str | None = None,
        release_mode: str | None = None,
        max_release_bytes: int | None = None,
        redact_fields: list[str] | None = None,
        branch_id: str | None = None,
        query_embedding: list[float] | None = None,
        exclude_untrusted: bool = False,
        ranking: dict[str, Any] | None = None,
    ) -> RecallResult:
        body: dict[str, Any] = {
            "query": query,
            "scope_keys": scope_keys,
            "max_candidates": 50,
            "max_segments": max_segments,
            "max_context_tokens": max_context_tokens,
            "consistency": consistency,
            "include_provenance": True,
        }
        if read_after is not None:
            body["read_after"] = read_after
        if query_embedding is not None:
            body["query_embedding"] = query_embedding
        if exclude_untrusted:
            body["exclude_untrusted"] = True
        if ranking is not None:
            body["ranking"] = ranking

        headers: dict[str, str] = {}
        if read_purpose:
            headers["X-MachineDB-Read-Purpose"] = read_purpose
        if max_classification:
            headers["X-MachineDB-Max-Classification"] = max_classification
        if release_mode:
            headers["X-MachineDB-Release-Mode"] = release_mode
        if max_release_bytes is not None:
            headers["X-MachineDB-Max-Release-Bytes"] = str(max_release_bytes)
        if redact_fields:
            headers["X-MachineDB-Redact-Fields"] = ",".join(redact_fields)
        if exclude_untrusted:
            headers["X-MachineDB-Exclude-Untrusted"] = "true"

        _, data, ms = self._req("POST", "/v1/recall", json_body=body, headers=headers or None)
        segs = [
            RecallSegment(
                segment_id=s.get("segment_id", ""),
                content=s.get("content"),
                boundary=s.get("boundary", "data"),
                classification=s.get("classification", "internal"),
                source_refs=s.get("source_refs", []),
                event_time=s.get("event_time"),
            )
            for s in data.get("segments", [])
        ]
        return RecallResult(segments=segs, latency_ms=ms, raw=data)

    def submit_proposal(
        self,
        *,
        kind: str,
        target_ref: str,
        claim_key: str | None = None,
        predecessor_ref: str | None = None,
        evidence_refs: list[str] | None = None,
        cognitive_kind: str = "fact",
        conflict_policy: str = "require_explicit_resolution",
        instruction_authority: str = "untrusted_evidence",
        approval_ref: str | None = None,
        reason_code: str | None = None,
        derived_impact_refs: list[str] | None = None,
        scope_key: str = "default",
        branch_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> ProposalResult:
        body: dict[str, Any] = {
            "scope_key": scope_key,
            "kind": kind,
            "target_ref": target_ref,
            "cognitive_kind": cognitive_kind,
            "conflict_policy": conflict_policy,
            "instruction_authority": instruction_authority,
        }
        if branch_id:
            body["branch_id"] = branch_id
        if claim_key:
            body["claim_key"] = claim_key
        if predecessor_ref:
            body["predecessor_ref"] = predecessor_ref
        if evidence_refs:
            body["evidence_refs"] = evidence_refs
        if approval_ref:
            body["approval_ref"] = approval_ref
        if reason_code:
            body["reason_code"] = reason_code
        if derived_impact_refs:
            body["derived_impact_refs"] = derived_impact_refs
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        status_code, data, ms = self._req(
            "POST",
            "/v2/proposals",
            json_body=body,
            headers=headers,
            allow_error=True,
        )
        if status_code >= 400:
            return ProposalResult(
                proposal_id="",
                status="rejected",
                latency_ms=ms,
                conflict_kind=(data.get("error") or {}).get("code"),
                raw=data,
            )
        conflict = data.get("conflict") or {}
        return ProposalResult(
            proposal_id=data.get("proposal_id", ""),
            status=data.get("status", "unknown"),
            latency_ms=ms,
            conflict_kind=conflict.get("kind"),
            raw=data,
        )

    def inspect_claims(
        self,
        *,
        scope_key: str = "default",
        branch_id: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"scope_key": scope_key}
        if branch_id:
            params["branch_id"] = branch_id
        _, data, _ = self._req("GET", "/v2/claims", params=params)
        return data

    def explain_target(self, target_id: str, *, version_ref: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "contract_version": "2.0.0",
            "target": {"kind": "episode", "id": target_id},
            "max_related": 16,
            "max_output_bytes": 65536,
        }
        if version_ref:
            body["version_ref"] = version_ref
        _, data, _ = self._req("POST", "/v2/explain", json_body=body, allow_error=True)
        return data

    def suppress(self, target_ref: str, reason_code: str, *, idempotency_key: str) -> dict[str, Any]:
        _, data, _ = self._req(
            "POST",
            "/v1/mutations/suppress",
            json_body={"target_ref": target_ref, "reason_code": reason_code},
            headers={"Idempotency-Key": idempotency_key},
        )
        return data

    def invalidate(self, target_ref: str, reason_code: str, *, idempotency_key: str) -> dict[str, Any]:
        _, data, _ = self._req(
            "POST",
            "/v1/mutations/invalidate",
            json_body={"target_ref": target_ref, "reason_code": reason_code},
            headers={"Idempotency-Key": idempotency_key},
        )
        return data

    def purge(self, target_ref: str, reason_code: str, *, idempotency_key: str) -> PurgeResult:
        _, data, ms = self._req(
            "POST",
            "/v1/mutations/purge",
            json_body={"target_ref": target_ref, "reason_code": reason_code},
            headers={"Idempotency-Key": idempotency_key},
        )
        cert = data.get("deletion_certificate")
        return PurgeResult(
            operation_id=data.get("operation_id", ""),
            purged=data.get("state") == "purged",
            has_deletion_certificate=cert is not None,
            certificate_digest=(cert or {}).get("canonical_payload_sha384"),
            latency_ms=ms,
            raw=data,
        )

    def fork_branch(
        self,
        *,
        name: str,
        scope_key: str = "default",
        parent_branch_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> BranchInfo:
        body: dict[str, Any] = {"scope_key": scope_key, "name": name}
        if parent_branch_id:
            body["parent_branch_id"] = parent_branch_id
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        _, data, ms = self._req("POST", "/v2/branches", json_body=body, headers=headers)
        return BranchInfo(
            branch_id=data["branch_id"],
            name=data.get("name", name),
            parent_branch_id=data.get("parent_branch_id"),
            status=data.get("status", "active"),
            latency_ms=ms,
        )

    def diff_branch(self, branch_id: str, *, scope_key: str = "default") -> dict[str, Any]:
        _, data, _ = self._req("GET", f"/v2/branches/{branch_id}/diff", params={"scope_key": scope_key})
        return data

    def merge_branch(
        self,
        branch_id: str,
        *,
        scope_key: str = "default",
        conflict_policy: str = "require_explicit_resolution",
        reason_code: str | None = None,
        idempotency_key: str | None = None,
    ) -> BranchMergeResult:
        body: dict[str, Any] = {"scope_key": scope_key, "conflict_policy": conflict_policy}
        if reason_code:
            body["reason_code"] = reason_code
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        _, data, ms = self._req(
            "POST",
            f"/v2/branches/{branch_id}/merge",
            json_body=body,
            headers=headers,
            allow_error=True,
        )
        conflicts = data.get("conflicts") or []
        return BranchMergeResult(
            branch_id=branch_id,
            status=data.get("status", "conflicted" if conflicts else "rejected"),
            merged_proposals=int(data.get("merged_proposals", 0)),
            conflict_count=len(conflicts),
            latency_ms=ms,
            raw=data,
        )

    def drop_branch(self, branch_id: str, *, scope_key: str = "default") -> dict[str, Any]:
        _, data, _ = self._req("DELETE", f"/v2/branches/{branch_id}", params={"scope_key": scope_key})
        return data

    def snapshot_backup(self, backup_path: str) -> float:
        """Quiesce agent cleanly, copy data directory to backup_path, and restart."""
        t0 = time.perf_counter()
        self._stop_process()
        if os.path.exists(backup_path):
            shutil.rmtree(backup_path)
        shutil.copytree(self.data_dir, backup_path, ignore=shutil.ignore_patterns("agent.log"))
        self._port = pick_free_port()
        self._base_url = f"http://127.0.0.1:{self._port}"
        self._spawn()
        return (time.perf_counter() - t0) * 1000.0

    def restore_backup(self, backup_path: str) -> float:
        """Stop agent, replace data directory from backup_path, and restart."""
        t0 = time.perf_counter()
        self._stop_process()
        for entry in os.listdir(self.data_dir):
            if entry == "agent.log":
                continue
            full = os.path.join(self.data_dir, entry)
            if os.path.isdir(full):
                shutil.rmtree(full)
            else:
                os.remove(full)
        for entry in os.listdir(backup_path):
            src = os.path.join(backup_path, entry)
            dst = os.path.join(self.data_dir, entry)
            if os.path.isdir(src):
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
        self._port = pick_free_port()
        self._base_url = f"http://127.0.0.1:{self._port}"
        self._spawn()
        return (time.perf_counter() - t0) * 1000.0
