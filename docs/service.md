# HTTP Service (`rmatchd`) & MCP (`rmatch-mcp`)

`rmatch-service` ships two production binaries built directly on `rmatch-core`:

1. **`rmatchd`**: read-only HTTP/1.1 real-time matching daemon with constant-time Bearer auth, batch scoring, cluster-grouped hits, atomic zero-downtime hot-reload, Prometheus `/metrics`, OpenAPI 3.1 `/openapi.json`, embedded Waterfall/Cluster Explorer UI (`/`), and Streamable HTTP MCP (`POST /mcp`).
2. **`rmatch-mcp`**: stdio JSON-RPC 2.0 MCP server (`protocolVersion: "2025-03-26"`) for local IDE and desktop LLM agents.

---

## 1. Configuration & Precedence

`rmatchd` supports declarative `rmatchd.toml` files, environment variables, and CLI flags.

**Precedence (lowest → highest)**:
1. Built-in defaults (`bind = "127.0.0.1:8090"`, `verify_mode = "structural"`, `warm_mode = "hybrid"`, `allow_unauthenticated = false`, `public_metrics = false`, `max_batch_size = 1000`)
2. Environment variables (`RMATCH_BIND`, `RMATCH_API_KEY`, `RMATCH_ADMIN_API_KEY`, `RMATCH_SNAPSHOT_DIR`)
3. `--config <rmatchd.toml>` (strictly rejects unknown keys; omitting keys preserves env vars — never silently disables auth)
4. Explicit CLI flags (`--index`, `--snapshot-dir`, `--bind`, `--api-key`, `--admin-api-key`, `--allow-unauthenticated`, `--public-metrics`, `--allowed-origin`, `--verify`, `--trusted-open`, `--warm`, `--warm-hybrid`, `--no-warm`, `--max-concurrency`, `--max-batch-size`)

### Example `rmatchd.toml`

```toml
index = "/var/lib/rmatch/data/prod.rmatch"
snapshot_dir = "/var/lib/rmatch/data"      # strict root containment for POST /admin/reload
bind = "0.0.0.0:8090"
verify_mode = "header_only"                # "structural" | "full" | "header_only"
warm_mode = "hybrid"                       # "hybrid" | "full" | "none"
api_key = "replace-with-read-token"
admin_api_key = "replace-with-admin-token" # required for /admin/*
allow_unauthenticated = false              # refuse non-loopback bind without api_key unless true
public_metrics = false                     # keep /metrics behind Bearer auth by default
allowed_origins = ["https://console.example.com"]
max_concurrency = 16
max_batch_size = 1000
```

### Launching `rmatchd`

```bash
# With rmatchd.toml (override secrets via env/CLI)
RMATCH_API_KEY="prod-read-token" \
RMATCH_ADMIN_API_KEY="prod-admin-token" \
  ./target/release/rmatchd --config rmatchd.toml

# Or directly via flags
./target/release/rmatchd \
  --index out/entities.rmatch \
  --snapshot-dir out \
  --bind 127.0.0.1:8090 \
  --api-key "prod-read-token" \
  --admin-api-key "prod-admin-token" \
  --warm-hybrid \
  --trusted-open \
  --max-concurrency 16 \
  --max-batch-size 1000
```

`rmatchd` handles `SIGINT` and `SIGTERM` cleanly for graceful shutdown.

---

## 2. Authentication & Origin Enforcement

- **Read/query Bearer auth (`--api-key` / `RMATCH_API_KEY`)**: protects `/v1/*`, `/mcp`, and `/metrics` (unless `--public-metrics` / `public_metrics = true` is explicitly set), accepting RFC 9110 case-insensitive `Bearer` schemes and verified in constant time (`std::hint::black_box`). The Explorer UI (`/`) includes an optional Bearer token input and `group_by_cluster` toggle.
- **Non-loopback bind guard**: `rmatchd` refuses to bind non-loopback addresses (such as `0.0.0.0:8090` or `[::]:8090`, including the container default `RMATCH_BIND=0.0.0.0:8090`) unless `--api-key` / `RMATCH_API_KEY` is configured or `--allow-unauthenticated` / `allow_unauthenticated = true` is explicitly set for trusted private networks.
- **Dedicated admin Bearer auth (`--admin-api-key` / `RMATCH_ADMIN_API_KEY`)**: protects `/admin/*`. Read-only tokens are rejected with `403 Forbidden`; if `api_key` is enabled without `admin_api_key`, `/admin/*` is disabled (`403 Forbidden`).
- **Minimal public probes**: `/healthz` (`{"status":"ok"}`) and `/readyz` (`{"ready":true}`) remain public without leaking internal dataset names, paths, or counts; Explorer UI (`/`) returns `Content-Security-Policy` (`default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'none'`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`.
- **Strict `Origin` validation**: `Origin` headers are parsed strictly as `(scheme, host, port)` (case-insensitive `http`/`https`, canonicalized IPv6) and must match either an explicit `--allowed-origin` entry or the request's exact `Host` header (blocking `localhost.evil.com`, cross-port tricks, and duplicate `Origin` headers).
- **Per-route body limits**: `16 KiB` (`/admin/reload`), `256 KiB` (`/v1/match`, `/v1/explain`), `1 MiB` (`/mcp`), `16 MiB` (`/v1/match/batch`).

---

## 3. HTTP Endpoint Reference

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/` | No | Embedded Waterfall & Cluster Explorer Web UI (CSP + `DENY` + `nosniff`, zero external CDNs) |
| `GET` | `/healthz` | No | Minimal liveness probe (`{"status":"ok"}`) |
| `GET` | `/readyz` | No | Minimal readiness probe (`{"ready":true}`) |
| `GET` | `/metrics` | Bearer† | Prometheus text exposition format (protected unless `public_metrics = true`) |
| `GET` | `/openapi.json` | No | OpenAPI 3.1.0 machine-readable schema |
| `GET` | `/v1/stats` | Bearer* | Index provenance, blocking stats, cluster summary, score histogram, model spec |
| `POST` | `/v1/match` | Bearer* | Real-time single-record matching with Waterfall explainability (`256 KiB` body cap) |
| `POST` | `/v1/match/batch` | Bearer* | Bounded worker-pool parallel matching up to `max_batch_size` (`16 MiB` body cap) |
| `POST` | `/v1/explain` | Bearer* | Pairwise Waterfall breakdown by indexed IDs or inline JSON (`256 KiB` body cap) |
| `GET` | `/v1/entity/{id}` | Bearer* | Fetch an indexed record and its cluster metadata by `record_key` or numeric `record_id` |
| `GET` | `/v1/cluster/{id}` | Bearer* | Fetch all member records and confidence score for `cluster_id` |
| `GET` | `/v1/clusters` | Bearer* | List largest resolved clusters (`?limit=25&min_size=2`) |
| `POST` | `/admin/reload` | Admin Bearer | Serialized (`409 Conflict` if busy), `snapshot_dir`-contained atomic hot-reload (`16 KiB` body cap) |
| `POST` | `/mcp` | Bearer* | Streamable HTTP JSON-RPC 2.0 MCP endpoint (`2025-03-26`, `1 MiB` body cap) |

*\*Read Bearer auth enforced when `api_key` is set. †Protected when `api_key` is set and `public_metrics = false` (default).*

---

## 4. API Examples

### Real-Time Match (`POST /v1/match`)

```bash
curl -s http://127.0.0.1:8090/v1/match \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer prod-read-token' \
  -d '{
    "record": {
      "name": "Nurlan Akhmetov",
      "dob": "1990-05-14",
      "phone": "8 (701) 555-12-34"
    },
    "top_k": 5,
    "min_probability": 0.50,
    "group_by_cluster": true
  }'
```

Response:

```json
{
  "latency_ms": 0.14,
  "candidates_evaluated": 4,
  "hits": [
    {
      "record_id": 0,
      "record_key": "crm_01",
      "source": "crm",
      "cluster_id": 0,
      "cluster_size": 3,
      "cluster_confidence": 0.994,
      "match_weight": 18.42,
      "match_probability": 0.9999,
      "decision": "match",
      "attributes": { "name": "Нұрлан Ахметов", "dob": "1990-05-14", "phone": "+77015551234" },
      "explanation": {
        "prior_lambda": 0.002,
        "prior_log2_odds": -8.96,
        "steps": [
          { "comparison": "name", "level_label": "exact", "bayes_factor_log2": 9.41, "tf_adjustment_log2": 0.12 },
          { "comparison": "phone", "level_label": "exact_phone", "bayes_factor_log2": 10.64, "tf_adjustment_log2": 0.0 }
        ],
        "match_weight": 18.42,
        "match_probability": 0.9999,
        "decision": "match",
        "veto_reason": null
      }
    }
  ]
}
```

### Parallel Batch Match (`POST /v1/match/batch`)

```bash
curl -s http://127.0.0.1:8090/v1/match/batch \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer prod-read-token' \
  -d '{
    "records": [
      {"name": "Nurlan Akhmetov", "dob": "1990-05-14"},
      {"name": "TOO KazTransOil", "city": "Astana"}
    ],
    "top_k": 3,
    "min_probability": 0.60,
    "group_by_cluster": true
  }'
```

### Pairwise Waterfall Explain (`POST /v1/explain`)

```bash
# By indexed record keys
curl -s http://127.0.0.1:8090/v1/explain \
  -H 'Content-Type: application/json' \
  -d '{"left_id": "crm_01", "right_id": "crm_02"}'

# Or inline JSON records
curl -s http://127.0.0.1:8090/v1/explain \
  -H 'Content-Type: application/json' \
  -d '{
    "record_a": {"name": "Нұрлан Ахметов", "iin_bin": "900514350123"},
    "record_b": {"name": "Nurlan Akhmetov", "iin_bin": "900514350123"}
  }'
```

### Zero-Downtime Atomic Hot-Reload (`POST /admin/reload`)

```bash
# Reload the same path (after atomically renaming next.rmatch -> prod.rmatch)
curl -s -X POST http://127.0.0.1:8090/admin/reload \
  -H 'Authorization: Bearer prod-admin-token' \
  -H 'Content-Type: application/json' \
  -d '{}'

# Or point to a new versioned snapshot file inside snapshot_dir
curl -s -X POST http://127.0.0.1:8090/admin/reload \
  -H 'Authorization: Bearer prod-admin-token' \
  -H 'Content-Type: application/json' \
  -d '{"path": "/var/lib/rmatch/data/prod_2026_12_09.rmatch"}'
```

`rmatchd` opens, verifies (`verify_mode`), and warms (`warm_mode`) the new index on a background blocking thread **before** swapping the `Arc<RmatchIndex>` under an `RwLock`. In-flight queries continue reading the previous mapping safely until they finish.

---

## 5. Prometheus Metrics (`GET /metrics`)

| Metric | Type | Description |
|---|---|---|
| `rmatch_index_records` | gauge | Total records in active `RMATCH01` index |
| `rmatch_index_clusters` | gauge | Total resolved clusters in active index |
| `rmatch_index_mapped_bytes` | gauge | Mapped byte size of active `RMATCH01` file |
| `rmatch_requests_total` | counter | Total HTTP requests handled |
| `rmatch_match_requests_total` | counter | Total `/v1/match` requests |
| `rmatch_match_batch_requests_total` | counter | Total `/v1/match/batch` requests |
| `rmatch_match_batch_records_total` | counter | Total individual records scored via `/v1/match/batch` |
| `rmatch_explain_requests_total` | counter | Total `/v1/explain` requests |
| `rmatch_mcp_requests_total` | counter | Total `/mcp` JSON-RPC calls |
| `rmatch_auth_rejected_total` | counter | Requests rejected with `401 Unauthorized` or `403 Forbidden` |
| `rmatch_index_reloads_total` | counter | Successful atomic `/admin/reload` swaps |
| `rmatch_match_duration_seconds` | histogram | `/v1/match` latency buckets (`100us`, `500us`, `1ms`, `5ms`, `25ms`, `100ms`, `500ms`, `+Inf`) |

---

## 6. Native MCP Server (`2025-03-26`)

Both `rmatchd` (`POST /mcp`) and standalone stdio `rmatch-mcp` expose the exact same 7 MCP tools over JSON-RPC 2.0 (`protocolVersion: "2025-03-26"`):

| Tool | Arguments | Purpose |
|---|---|---|
| `rmatch_match` | `record`, `top_k=10`, `min_probability=0.5`, `group_by_cluster=false` | Match an incoming entity record with Waterfall explainability (`top_k=0` returns zero hits) |
| `rmatch_match_batch` | `records`, `top_k=10`, `min_probability=0.5`, `group_by_cluster=false` | Match a batch of records in parallel (bounded by `max_batch_size`) |
| `rmatch_explain` | `left_id`/`right_id` or `record_a`/`record_b` | Explain the pairwise Fellegi-Sunter Waterfall score |
| `rmatch_get_entity` | `id` | Fetch an indexed record and cluster metadata by key or ID |
| `rmatch_get_cluster` | `cluster_id` | Fetch all member records and confidence score for a cluster |
| `rmatch_list_clusters` | `limit=25`, `min_size=2` | List the largest resolved entity clusters |
| `rmatch_stats` | *(none)* | Return index `provenance`, `model_name`, `columns`, `sources`, and `cluster_summary` |

### Stdio MCP Client Configuration (`rmatch-mcp`)

Add `rmatch-mcp` to Claude Desktop, Cursor, or any MCP-compatible IDE/agent config:

```json
{
  "mcpServers": {
    "rmatch": {
      "command": "/path/to/target/release/rmatch-mcp",
      "args": ["--index", "/path/to/entities.rmatch", "--trusted-open"]
    }
  }
}
```

### HTTP MCP Call Example (`POST /mcp`)

```bash
curl -s http://127.0.0.1:8090/mcp \
  -H 'Content-Type: application/json' \
  -d '{
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/call",
    "params": {
      "name": "rmatch_match",
      "arguments": {
        "record": {"name": "Nurlan Akhmetov", "dob": "1990-05-14"},
        "top_k": 5,
        "group_by_cluster": true
      }
    }
  }'
```
