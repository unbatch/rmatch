# Security Policy

## Supported Versions

Security fixes apply to the latest release on `main`.

## Reporting a Vulnerability

If you discover a security issue in `rmatch`, `rmatchd`, `rmatch-mcp`, or any language binding (such as out-of-bounds access on untrusted `RMATCH01` files, Bearer authentication bypass, unbounded batch/stdin memory allocation, or corrupted CRC32C verification), do not open a public issue.

Report it privately via GitHub Private Vulnerability Reporting with:

1. A description of the issue and the affected component (`rmatch-core`, `rmatch-io`, `rmatch-cli`, `rmatch-service`, `rmatch-ffi`, `rmatch-py`, `rmatch-wasm`, or `bindings/go`).
2. Minimal reproduction steps or a proof-of-concept `RMATCH01` file or HTTP/MCP request.
3. Impact assessment and any suggested fix.

Reports are acknowledged within 72 hours, and fixes are coordinated prior to public disclosure.

## Hardening Controls

- **Untrusted `RMATCH01` indexes (`rmatch-core`, FFI, Go, Python, WASM)**:
  - Open external or untrusted files with `VerifyMode::Full` (`--verify`, `verify_mode="full"`, `RMATCH_VERIFY_FULL`, `VerifyFull`, `verify_full = true`).
  - Full verification validates header magic/version, unconditional header+directory CRC32C checksum, section count ceiling (`<= 128`), unknown required section rejection, checked `elem_size * elem_len` byte lengths, 64-byte section and typed element alignment, CRC32C checksums on every section, and CSR structural bounds.
  - C-ABI (`rmatch-ffi`) guards against null pointers and buffer lengths exceeding `isize::MAX` before forming Rust slices (`std::slice::from_raw_parts`), and wraps all exported FFI entry points in `catch_unwind`.
- **HTTP Service (`rmatchd`)**:
  - Separated constant-time Bearer token authentication (`std::hint::black_box`): `--api-key` / `RMATCH_API_KEY` protects `/v1/*`, `/mcp`, and `/metrics` (unless `--public-metrics` / `public_metrics = true` is explicitly set); dedicated `--admin-api-key` / `RMATCH_ADMIN_API_KEY` protects `/admin/*` (read keys receive `403 Forbidden`, and `/admin/*` is disabled when `api_key` is set without `admin_api_key`).
  - Strict `snapshot_dir` containment (`--snapshot-dir` / `RMATCH_SNAPSHOT_DIR`, defaulting to the index parent directory or `.`) rejects `..` / null bytes / outside paths with `403 Forbidden`, and serializes reloads with `409 Conflict` while holding the cancellation-safe guard inside `spawn_blocking`.
  - Minimal public `/healthz` (`{"status":"ok"}`) and `/readyz` (`{"ready":true}`) probes leak zero internal metadata; Explorer UI (`/`) sets `Content-Security-Policy` (`frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'none'`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`.
  - Strict `(scheme, host, port)` `Origin` validation rejects disallowed and duplicate `Origin` headers with `403 Forbidden`; explicit allowlist entries (`--allowed-origin` / `allowed_origins`) are validated eagerly at startup.
  - Binds `127.0.0.1:8090` by default; enforces bounded concurrent workers (`--max-concurrency`, clamped `1..=256`, permit held inside `spawn_blocking`), panic-resilient fixed-size batch worker pool (`--max-batch-size`, default `1,000`), and per-route `DefaultBodyLimit` (`16 KiB` `/admin/reload`, `256 KiB` `/v1/match` & `/v1/explain`, `1 MiB` `/mcp`, `16 MiB` `/v1/match/batch`).
- **Stdio MCP Server (`rmatch-mcp`)**:
  - Enforces a strict `1 MiB` line cap (`MAX_STDIN_LINE_BYTES`) per JSON-RPC 2.0 frame and rejects oversized or invalid UTF-8 inputs safely without unbounded allocation.
- **Zero-Trust Browser & Air-Gapped Reporting**:
  - `rmatch-wasm` executes 100% locally inside the browser with zero network calls; `rmatch report` and `rmatchd`'s Explorer UI ship zero external CDN dependencies.

See [`docs/security-and-operations.md`](docs/security-and-operations.md) for deployment checklists and production runbooks.
