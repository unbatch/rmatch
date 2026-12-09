# Security & Operations

This guide covers `rmatch`'s threat model, untrusted `RMATCH01` verification, `rmatchd` authentication and resource bounds, zero-downtime hot-reload runbooks, and single-host sizing for 100M–1B+ row workloads.

---

## 1. Untrusted `RMATCH01` Snapshot Hardening

Always pass `VerifyMode::Full` (`--verify` in CLI/`rmatchd`/`rmatch-mcp`, `verify_mode="full"` in Python, `RMATCH_VERIFY_FULL` in C-ABI, `VerifyFull` in Go, `verify_full = true` in WASM) whenever loading an `RMATCH01` file from external, user-uploaded, or untrusted storage.

`VerifyMode::Full` checks:
- Exact 8-byte magic (`RMATCH01`) and `format_version == 1`.
- Unconditional CRC32C checksum over the fixed header, dataset name, and entire section directory.
- Bounded section count (`<= 128`) and rejection of unknown required sections (sections without `SECTION_OPTIONAL`).
- Checked byte lengths (`elem_size * elem_len` overflow checks), `64`-byte section alignment, typed element alignment (`align_of::<T>()`), and bounds within file length.
- Full CRC32C checksum verification of **every** section payload.
- Structural CSR monotonicity and index bounds checks (`BlockPostingOff`, `ClusterOff`, `RecordToCluster`, `NormColOff`, `TfColMeta`).

Use `VerifyMode::HeaderOnly` (`--trusted-open`) **only** for snapshots generated and integrity-checked inside your own trusted build pipeline (e.g., after `rmatch inspect prod.rmatch --verify`).

---

## 2. `rmatchd` & `rmatch-mcp` Security Controls

- **Separated read & admin Bearer auth & non-loopback bind guard**: set `--api-key` / `RMATCH_API_KEY` for read/query endpoints (`/v1/*`, `/mcp`, `/metrics`) and `--admin-api-key` / `RMATCH_ADMIN_API_KEY` for `/admin/*`. Tokens are verified in constant time with `std::hint::black_box`. Read tokens are rejected with `403 Forbidden` on `/admin/*`; `/metrics` stays authenticated unless `--public-metrics` / `public_metrics = true` is explicitly set. `rmatchd` refuses to bind non-loopback addresses (`0.0.0.0`, `[::]`, etc., including the Docker image default `RMATCH_BIND=0.0.0.0:8090`) without `api_key` unless `--allow-unauthenticated` / `allow_unauthenticated = true` is explicitly passed; `rmatchd.toml` rejects unknown keys (`deny_unknown_fields`) and redacts secret fields in `Debug` output.
- **Snapshot directory containment & serialized reloads**: `POST /admin/reload` rejects `..` components and null bytes, maps outside absolute/rooted paths (existing or non-existent) to `403 Forbidden` without leaking file existence, canonicalizes both `snapshot_dir` (defaulting to the index's parent directory or `.` for bare filenames) and the target path inside `spawn_blocking`, verifies `starts_with(&canonical_snapshot_dir)` before `open`/`mmap`, and serializes concurrent reloads (`409 Conflict` if a reload is already in flight, with cancellation-safe guard ownership).
- **Minimal probes & Explorer UI headers**: `/healthz` and `/readyz` return only `{"status":"ok"}` and `{"ready":true}` without leaking internal paths or counts. `/` returns hardened `Content-Security-Policy` (`frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'none'`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`.
- **Strict `Origin` validation**: parses `Origin` strictly into `(scheme, host, port)` (case-insensitive `http`/`https`, canonical IPv6), rejects duplicate `Origin` headers with `403 Forbidden`, eagerly validates `--allowed-origin` / `allowed_origins` at startup, and requires either an allowlisted entry or an exact match with the `Host` header.
- **Bounded concurrency, worker pool & body limits**:
  - `OwnedSemaphorePermit` is moved **inside** `spawn_blocking` so concurrency slots stay held even on client disconnect (`--max-concurrency`, clamped `1..=256`).
  - `/v1/match/batch` runs on a dedicated fixed-size worker pool (no per-request OS thread spawning) capped by `--max-batch-size` (default `1,000`).
  - Explicit per-route `DefaultBodyLimit`: `16 KiB` (`/admin/reload`), `256 KiB` (`/v1/match`, `/v1/explain`), `1 MiB` (`/mcp`), `16 MiB` (`/v1/match/batch`).
  - `rmatch-mcp` enforces a strict `1 MiB` (`MAX_STDIN_LINE_BYTES`) line cap on stdio JSON-RPC frames.
- **Supply chain & fuzzing**: [`deny.toml`](https://github.com/unbatch/rmatch/blob/main/deny.toml) enforces license/advisory/source policies via `cargo deny check`, and [`fuzz/`](https://github.com/unbatch/rmatch/blob/main/fuzz/README.md) provides `cargo-fuzz` targets for `RMATCH01` decoding, normalizers/similarity, and `rmatch-ffi`.
- **Container memory hygiene**: the official [`Dockerfile`](https://github.com/unbatch/rmatch/blob/main/Dockerfile) runs on `debian:trixie-slim` with `libjemalloc2` (`MALLOC_CONF=dirty_decay_ms:5000,muzzy_decay_ms:10000`) to return dirty pages cleanly after index hot-reloads.

---

## 3. Zero-Downtime Index Refresh Runbook

1. **Build & verify the next snapshot offline** (separate temporary file inside `RMATCH_SNAPSHOT_DIR=/var/lib/rmatch/data`):
   ```bash
   rmatch dedupe --external \
     --input "/data/2026-12-09/*.parquet" \
     --model /etc/rmatch/trained_model.toml \
     --memory-budget-mb 2048 \
     --spill-dir /mnt/nvme/spill \
     --out-index /var/lib/rmatch/data/prod.next.rmatch

   rmatch inspect /var/lib/rmatch/data/prod.next.rmatch --verify
   ```
2. **Atomically move into place** on the same filesystem:
   ```bash
   mv -f /var/lib/rmatch/data/prod.next.rmatch /var/lib/rmatch/data/prod.rmatch
   ```
3. **Trigger atomic hot-reload in `rmatchd`** (using the dedicated admin Bearer key):
   ```bash
   curl -fsS -X POST http://127.0.0.1:8090/admin/reload \
     -H "Authorization: Bearer ${RMATCH_ADMIN_API_KEY}" \
     -H "Content-Type: application/json" \
     -d '{}'
   ```
4. **Verify via `/readyz` and `/metrics`** (pass `Authorization: Bearer ${RMATCH_API_KEY}` to `/metrics` unless `--public-metrics` / `public_metrics = true` is enabled): confirm `rmatch_index_reloads_total` incremented and `rmatch_index_records` / `rmatch_index_clusters` reflect the new snapshot.

---

## 4. Single-Host Sizing Guide (1M to 1B+ Rows)

| Target Scale | Recommended Host RAM | Local NVMe (`--spill-dir` + index) | `--memory-budget-mb` | `rmatchd` Flags |
|---:|---:|---:|---:|---|
| **1M – 10M** | 4 – 8 GiB | 5 – 20 GiB | `256 – 512` | `--warm --trusted-open` |
| **10M – 100M** | 16 – 32 GiB | 50 – 150 GiB | `1024 – 2048` | `--warm-hybrid --trusted-open` |
| **100M – 1B** | 32 – 64 GiB | 600 GiB – 1.5 TiB NVMe | `2048 – 4096` | `--warm-hybrid --trusted-open` |

### Operational Checklist for Billion-Row Runs
- **Clean up spill directories**: `rmatch` removes its per-run temporary spill files automatically on normal exit; on `SIGKILL`/power-loss, clean stale `rmatch_ext_*` folders inside `--spill-dir`.
- **Disable `atime` on NVMe spill mount** (`noatime`) and ensure `ulimit -n` is at least `4096` (the 2-level 1024-partition spill bounds open FDs per pass, keeping file-descriptor consumption well under default OS limits).
- **Watch skew diagnostics**: run `ModelSpec::diagnostics()` (Python `model.diagnostics()`) and inspect blocking skew warnings (`> 5%` records in oversized buckets) before launching multi-hour batch jobs.
- **Keep `RMATCH01` on local NVMe**: `warm_hybrid()` pins the 4 KiB page-fence index and POD TF metadata in RAM while demand-paging cold attribute blobs with `MADV_RANDOM`, sustaining sub-millisecond p50 lookups even when the index file is 5–10× larger than host RAM.
