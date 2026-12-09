# rmatch-service

Production read-only real-time entity matching service (`rmatchd`), embedded air-gapped Waterfall & Cluster Explorer Web UI, and native Model Context Protocol (MCP `2025-03-26`) server (`POST /mcp` + standalone stdio `rmatch-mcp`) over zero-copy `RMATCH01` memory-mapped indexes.

## Binaries

- **`rmatchd`**: Axum HTTP/1.1 daemon with `rmatchd.toml` config, separated constant-time Bearer token auth (`--api-key` / `RMATCH_API_KEY` + dedicated `--admin-api-key` / `RMATCH_ADMIN_API_KEY`, optional `--public-metrics`), `spawn_blocking` + concurrency semaphore isolation, panic-resilient fixed-size batch worker pool, strict `(scheme, host, port)` `Origin` validation (blocking duplicate `Origin` headers and supporting `--allowed-origin`), per-route `DefaultBodyLimit`, `--warm-hybrid` / `--warm` page-cache warming, serialized `snapshot_dir`-contained atomic hot-reload (`POST /admin/reload`, `409 Conflict` when busy), Prometheus `/metrics`, OpenAPI 3.1 `/openapi.json`, hardened Explorer UI CSP headers, and graceful `SIGINT`/`SIGTERM` shutdown.
- **`rmatch-mcp`**: Standalone stdio JSON-RPC 2.0 MCP `2025-03-26` server with `1 MiB` per-line framing cap.

## HTTP & MCP Endpoints

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/` | `GET` | Public | Embedded zero-CDN Waterfall & Cluster Explorer Web UI (`Content-Security-Policy`, `X-Frame-Options: DENY`, `nosniff`, `no-referrer`) |
| `/healthz` | `GET` | Public | Minimal liveness probe (`{"status":"ok"}`) |
| `/readyz` | `GET` | Public | Minimal readiness probe (`{"ready":true}`) |
| `/metrics` | `GET` | Bearer† | Prometheus exposition metrics (authenticated when `api_key` is set unless `--public-metrics` / `public_metrics = true`) |
| `/openapi.json` | `GET` | Public | OpenAPI 3.1 JSON specification |
| `/v1/stats` | `GET` | Bearer* | Index provenance, `ModelSpec`, columns, sources, and metadata |
| `/v1/match` | `POST` | Bearer* | Real-time matching (`record`, `top_k`, `min_probability`, `group_by_cluster`) with Waterfall JSON (`256 KiB` body limit) |
| `/v1/match/batch` | `POST` | Bearer* | Parallel bounded-pool batch matching (`records[]`, `top_k`, `min_probability`, `group_by_cluster`; `16 MiB` body limit) |
| `/v1/explain` | `POST` | Bearer* | Pairwise Waterfall explanation by `(left_id, right_id)` or inline `(record_a, record_b)` (`256 KiB` body limit) |
| `/v1/entity/{id}` | `GET` | Bearer* | Fetch indexed record attributes and cluster membership |
| `/v1/cluster/{id}` | `GET` | Bearer* | Fetch cluster confidence and all member records |
| `/v1/clusters` | `GET` | Bearer* | List largest clusters (`?limit=25&min_size=2`, `O(C log k)`) |
| `/admin/reload` | `POST` | Admin Bearer | Serialized (`409 Conflict` if busy), `snapshot_dir`-contained atomic hot-reload (`16 KiB` body limit) |
| `/mcp` | `POST` | Bearer* | Streamable HTTP JSON-RPC 2.0 MCP `2025-03-26` (`1 MiB` body limit; 7 tools including `rmatch_match_batch` and `rmatch_list_clusters`) |

*\*Read Bearer auth (`Authorization: Bearer <api_key>`) is enforced when `--api-key` / `RMATCH_API_KEY` / `api_key` is set. Admin Bearer auth requires `--admin-api-key` / `RMATCH_ADMIN_API_KEY` / `admin_api_key` (`403 Forbidden` if only a read key is configured or presented). †`/metrics` requires read Bearer auth unless `--public-metrics` / `public_metrics = true` is set.*

## Quickstart

```bash
rmatchd --index data/entities.rmatch --snapshot-dir data --bind 127.0.0.1:8090 \
  --api-key read-secret --admin-api-key admin-secret --warm-hybrid --verify
# Or from config file:
rmatchd --config rmatchd.toml
# Or stdio MCP for IDE / agent clients:
rmatch-mcp --index data/entities.rmatch
```

## License

Apache-2.0 ([LICENSE](LICENSE))
