//! `rmatch-service`: Production HTTP/1.1 read-only real-time matching service (`rmatchd`),
//! embedded Waterfall/Cluster Explorer UI, Prometheus metrics, `OpenAPI` 3.1, atomic hot-reload,
//! constant-time Bearer token auth, and native MCP endpoint (`POST /mcp`).

pub mod enterprise_auth;
pub mod mcp;

use std::fmt::{self, Write as _};
use std::io;
use std::net::SocketAddr;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, mpsc};
use std::time::Instant;

use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, State};
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rmatch_core::index::{MatchHit, RmatchIndex, VerifyMode};
use rmatch_core::scoring::{explain_record_maps_tf, json_value_to_record_map};
use rmatch_core::storage::ClusterId;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Semaphore;

/// Embedded single-file Waterfall & Cluster Explorer Web UI (zero CDN dependencies).
pub const EXPLORER_HTML: &str = include_str!("explorer.html");

/// Index page warmup policy applied on startup and hot-reload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarmMode {
    /// Advise `MADV_RANDOM` on cold blobs and prefault tiny fence/TF headers (recommended for 100M–1B+ rows).
    #[default]
    Hybrid,
    /// Prefault all hot index arrays into RAM.
    Full,
    /// Leave OS page cache completely lazy.
    None,
}

impl WarmMode {
    pub fn apply(self, idx: &RmatchIndex) {
        match self {
            Self::Hybrid => idx.warm_hybrid(),
            Self::Full => idx.warm(),
            Self::None => {}
        }
    }

    /// Parse a warm mode name (`"hybrid"`, `"full"`, `"none"`, or `"off"`).
    ///
    /// # Errors
    ///
    /// Returns an error string if `s` is not one of the supported warm mode names.
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hybrid" => Ok(Self::Hybrid),
            "full" => Ok(Self::Full),
            "none" | "off" => Ok(Self::None),
            other => Err(format!("invalid warm_mode '{other}': expected 'hybrid', 'full', or 'none'")),
        }
    }
}

const fn redacted_opt<T>(v: Option<&T>) -> Option<&'static str> {
    if v.is_some() { Some("[redacted]") } else { None }
}

/// Declarative TOML service configuration (`rmatchd.toml`).
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServiceConfig {
    pub index: Option<PathBuf>,
    /// Allowed root directory for `POST /admin/reload` target files (defaults to `index.parent()` when omitted).
    #[serde(default)]
    pub snapshot_dir: Option<PathBuf>,
    #[serde(default = "default_bind_addr")]
    pub bind: String,
    #[serde(default)]
    pub verify_mode: VerifyMode,
    #[serde(default)]
    pub warm_mode: WarmMode,
    /// Read/query Bearer API key for `/v1/*`, `/mcp`, and (unless `public_metrics = true`) `/metrics`.
    #[serde(default)]
    pub api_key: Option<String>,
    /// Dedicated admin Bearer API key required for `/admin/*` endpoints.
    #[serde(default)]
    pub admin_api_key: Option<String>,
    /// Explicitly allow binding to a non-loopback interface without `api_key` (default `false`).
    #[serde(default)]
    pub allow_unauthenticated: bool,
    /// Expose `/metrics` without Bearer auth when `api_key` is set (default `false`).
    #[serde(default)]
    pub public_metrics: bool,
    /// Explicit allowlist of browser `Origin` headers (`scheme://host[:port]`).
    #[serde(default)]
    pub allowed_origins: Vec<String>,
    #[serde(default)]
    pub max_concurrency: Option<usize>,
    #[serde(default = "default_max_batch_size")]
    pub max_batch_size: usize,
    /// Optional enterprise authentication & SIEM audit configuration (`[auth]`, requires `--features enterprise-auth`).
    #[serde(default)]
    pub auth: enterprise_auth::EnterpriseAuthConfig,
}

impl fmt::Debug for ServiceConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServiceConfig")
            .field("index", &self.index)
            .field("snapshot_dir", &self.snapshot_dir)
            .field("bind", &self.bind)
            .field("verify_mode", &self.verify_mode)
            .field("warm_mode", &self.warm_mode)
            .field("api_key", &redacted_opt(self.api_key.as_ref()))
            .field("admin_api_key", &redacted_opt(self.admin_api_key.as_ref()))
            .field("allow_unauthenticated", &self.allow_unauthenticated)
            .field("public_metrics", &self.public_metrics)
            .field("allowed_origins", &self.allowed_origins)
            .field("max_concurrency", &self.max_concurrency)
            .field("max_batch_size", &self.max_batch_size)
            .field("auth", &self.auth)
            .finish()
    }
}

fn default_bind_addr() -> String {
    "127.0.0.1:8090".to_string()
}

const fn default_max_batch_size() -> usize {
    1_000
}

impl Default for ServiceConfig {
    fn default() -> Self {
        Self {
            index: None,
            snapshot_dir: None,
            bind: default_bind_addr(),
            verify_mode: VerifyMode::Structural,
            warm_mode: WarmMode::Hybrid,
            api_key: None,
            admin_api_key: None,
            allow_unauthenticated: false,
            public_metrics: false,
            allowed_origins: Vec::new(),
            max_concurrency: None,
            max_batch_size: default_max_batch_size(),
            auth: enterprise_auth::EnterpriseAuthConfig::default(),
        }
    }
}

impl ServiceConfig {
    /// Parse a `rmatchd.toml` configuration string (rejecting unknown fields).
    ///
    /// # Errors
    ///
    /// Returns [`io::ErrorKind::InvalidData`] if `raw` is not valid TOML or contains unknown fields.
    pub fn from_toml_str(raw: &str) -> io::Result<Self> {
        toml::from_str(raw)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("invalid rmatchd.toml: {e}")))
    }

    /// Parse a `rmatchd.toml` configuration file.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if `path` cannot be read, or [`io::ErrorKind::InvalidData`] if the file
    /// is not valid `rmatchd.toml`.
    pub fn from_toml_path(path: &Path) -> io::Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_toml_str(&raw)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("invalid {}: {e}", path.display())))
    }

    /// Return the configured index verification mode.
    ///
    /// # Errors
    ///
    /// This method currently never returns an error; `io::Result` is preserved for API compatibility.
    pub const fn parsed_verify_mode(&self) -> io::Result<VerifyMode> {
        Ok(self.verify_mode)
    }
}

/// Validate that binding `addr` without an `api_key` is only permitted on loopback interfaces
/// unless `allow_unauthenticated` is explicitly enabled.
///
/// # Errors
///
/// Returns an error message when `addr` is non-loopback and both `has_api_key` and
/// `allow_unauthenticated` are `false`.
pub fn check_bind_auth_policy(addr: SocketAddr, has_api_key: bool, allow_unauthenticated: bool) -> Result<(), String> {
    if !has_api_key && !allow_unauthenticated && !addr.ip().is_loopback() {
        return Err(format!(
            "refusing to bind non-loopback address {addr} without --api-key / RMATCH_API_KEY \
             (bind to 127.0.0.1, set an API key, or pass --allow-unauthenticated / allow_unauthenticated = true)"
        ));
    }
    Ok(())
}

/// Runtime options passed to [`build_router_with_options`] and [`try_build_router_with_options`].
#[derive(Clone)]
pub struct ServiceOptions {
    pub index_path: Option<PathBuf>,
    pub snapshot_dir: Option<PathBuf>,
    pub verify_mode: VerifyMode,
    pub warm_mode: WarmMode,
    pub api_key: Option<String>,
    pub admin_api_key: Option<String>,
    pub public_metrics: bool,
    pub allowed_origins: Vec<String>,
    pub max_concurrency: Option<usize>,
    pub max_batch_size: usize,
    #[cfg(feature = "enterprise-auth")]
    pub enterprise_auth: Option<Arc<enterprise_auth::RmatchAuthRuntime>>,
}

impl fmt::Debug for ServiceOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("ServiceOptions");
        s.field("index_path", &self.index_path)
            .field("snapshot_dir", &self.snapshot_dir)
            .field("verify_mode", &self.verify_mode)
            .field("warm_mode", &self.warm_mode)
            .field("api_key", &redacted_opt(self.api_key.as_ref()))
            .field("admin_api_key", &redacted_opt(self.admin_api_key.as_ref()))
            .field("public_metrics", &self.public_metrics)
            .field("allowed_origins", &self.allowed_origins)
            .field("max_concurrency", &self.max_concurrency)
            .field("max_batch_size", &self.max_batch_size);
        #[cfg(feature = "enterprise-auth")]
        s.field("enterprise_auth", &self.enterprise_auth);
        s.finish()
    }
}

impl Default for ServiceOptions {
    fn default() -> Self {
        Self {
            index_path: None,
            snapshot_dir: None,
            verify_mode: VerifyMode::Structural,
            warm_mode: WarmMode::Hybrid,
            api_key: None,
            admin_api_key: None,
            public_metrics: false,
            allowed_origins: Vec::new(),
            max_concurrency: None,
            max_batch_size: default_max_batch_size(),
            #[cfg(feature = "enterprise-auth")]
            enterprise_auth: None,
        }
    }
}

/// Lock-free Prometheus telemetry counters and latency histogram buckets.
#[derive(Debug, Default)]
pub struct ServiceMetrics {
    pub requests_total: AtomicU64,
    pub match_requests_total: AtomicU64,
    pub match_batch_requests_total: AtomicU64,
    pub match_batch_records_total: AtomicU64,
    pub match_batch_latency_us_sum: AtomicU64,
    pub match_batch_latency_count: AtomicU64,
    pub explain_requests_total: AtomicU64,
    pub mcp_requests_total: AtomicU64,
    pub auth_rejected_total: AtomicU64,
    pub reloads_total: AtomicU64,
    pub match_latency_us_sum: AtomicU64,
    pub match_latency_count: AtomicU64,
    /// Latency histogram upper bounds in microseconds: 100us, 500us, 1ms, 5ms, 25ms, 100ms, 500ms, +Inf.
    pub match_latency_buckets: [AtomicU64; 8],
}

const LATENCY_BUCKET_BOUNDS_US: [u64; 7] = [100, 500, 1_000, 5_000, 25_000, 100_000, 500_000];
const LATENCY_BUCKET_LABELS: [&str; 7] = ["0.0001", "0.0005", "0.001", "0.005", "0.025", "0.1", "0.5"];

impl ServiceMetrics {
    fn observe_match_latency(&self, elapsed_us: u64) {
        self.match_latency_us_sum.fetch_add(elapsed_us, Ordering::Relaxed);
        self.match_latency_count.fetch_add(1, Ordering::Relaxed);
        for (i, &bound) in LATENCY_BUCKET_BOUNDS_US.iter().enumerate() {
            if elapsed_us <= bound {
                self.match_latency_buckets[i].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.match_latency_buckets[7].fetch_add(1, Ordering::Relaxed);
    }

    fn observe_batch_latency(&self, elapsed_us: u64) {
        self.match_batch_latency_us_sum.fetch_add(elapsed_us, Ordering::Relaxed);
        self.match_batch_latency_count.fetch_add(1, Ordering::Relaxed);
    }

    fn render_prometheus(&self, idx: &RmatchIndex) -> String {
        let mut s = String::with_capacity(2048);
        let _ = writeln!(s, "# HELP rmatch_index_records Total records in the active RMATCH01 index.");
        let _ = writeln!(s, "# TYPE rmatch_index_records gauge");
        let _ = writeln!(s, "rmatch_index_records {}", idx.record_count());
        let _ =
            writeln!(s, "# HELP rmatch_index_clusters Total resolved entity clusters in the active RMATCH01 index.");
        let _ = writeln!(s, "# TYPE rmatch_index_clusters gauge");
        let _ = writeln!(s, "rmatch_index_clusters {}", idx.cluster_count());
        let _ = writeln!(s, "# HELP rmatch_index_mapped_bytes Size of mapped RMATCH01 file in bytes.");
        let _ = writeln!(s, "# TYPE rmatch_index_mapped_bytes gauge");
        let _ = writeln!(s, "rmatch_index_mapped_bytes {}", idx.provenance.mapped_bytes);

        let _ = writeln!(s, "# HELP rmatch_requests_total Total HTTP requests handled by rmatchd.");
        let _ = writeln!(s, "# TYPE rmatch_requests_total counter");
        let _ = writeln!(s, "rmatch_requests_total {}", self.requests_total.load(Ordering::Relaxed));
        let _ = writeln!(s, "# HELP rmatch_match_requests_total Total /v1/match requests.");
        let _ = writeln!(s, "# TYPE rmatch_match_requests_total counter");
        let _ = writeln!(s, "rmatch_match_requests_total {}", self.match_requests_total.load(Ordering::Relaxed));
        let _ = writeln!(s, "# HELP rmatch_match_batch_requests_total Total /v1/match/batch requests.");
        let _ = writeln!(s, "# TYPE rmatch_match_batch_requests_total counter");
        let _ = writeln!(
            s,
            "rmatch_match_batch_requests_total {}",
            self.match_batch_requests_total.load(Ordering::Relaxed)
        );
        let _ = writeln!(s, "# HELP rmatch_match_batch_records_total Total records scored via /v1/match/batch.");
        let _ = writeln!(s, "# TYPE rmatch_match_batch_records_total counter");
        let _ =
            writeln!(s, "rmatch_match_batch_records_total {}", self.match_batch_records_total.load(Ordering::Relaxed));
        let _ = writeln!(s, "# HELP rmatch_explain_requests_total Total /v1/explain requests.");
        let _ = writeln!(s, "# TYPE rmatch_explain_requests_total counter");
        let _ = writeln!(s, "rmatch_explain_requests_total {}", self.explain_requests_total.load(Ordering::Relaxed));
        let _ = writeln!(s, "# HELP rmatch_mcp_requests_total Total /mcp JSON-RPC requests.");
        let _ = writeln!(s, "# TYPE rmatch_mcp_requests_total counter");
        let _ = writeln!(s, "rmatch_mcp_requests_total {}", self.mcp_requests_total.load(Ordering::Relaxed));
        let _ = writeln!(
            s,
            "# HELP rmatch_auth_rejected_total Total requests rejected with 401 Unauthorized or 403 Forbidden."
        );
        let _ = writeln!(s, "# TYPE rmatch_auth_rejected_total counter");
        let _ = writeln!(s, "rmatch_auth_rejected_total {}", self.auth_rejected_total.load(Ordering::Relaxed));
        let _ = writeln!(s, "# HELP rmatch_index_reloads_total Total successful atomic hot-reloads.");
        let _ = writeln!(s, "# TYPE rmatch_index_reloads_total counter");
        let _ = writeln!(s, "rmatch_index_reloads_total {}", self.reloads_total.load(Ordering::Relaxed));

        let _ = writeln!(s, "# HELP rmatch_match_duration_seconds Latency of /v1/match queries in seconds.");
        let _ = writeln!(s, "# TYPE rmatch_match_duration_seconds histogram");
        for (i, label) in LATENCY_BUCKET_LABELS.iter().enumerate() {
            let cnt = self.match_latency_buckets[i].load(Ordering::Relaxed);
            let _ = writeln!(s, "rmatch_match_duration_seconds_bucket{{le=\"{label}\"}} {cnt}");
        }
        let inf_cnt = self.match_latency_buckets[7].load(Ordering::Relaxed);
        let _ = writeln!(s, "rmatch_match_duration_seconds_bucket{{le=\"+Inf\"}} {inf_cnt}");
        #[expect(
            clippy::cast_precision_loss,
            reason = "Prometheus cumulative latency seconds counter is intentionally formatted as f64"
        )]
        let sum_sec = self.match_latency_us_sum.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        let _ = writeln!(s, "rmatch_match_duration_seconds_sum {sum_sec:.6}");
        let _ = writeln!(s, "rmatch_match_duration_seconds_count {}", self.match_latency_count.load(Ordering::Relaxed));
        #[expect(
            clippy::cast_precision_loss,
            reason = "Prometheus cumulative batch latency seconds counter is intentionally formatted as f64"
        )]
        let batch_sum_sec = self.match_batch_latency_us_sum.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        let _ = writeln!(s, "# HELP rmatch_match_batch_duration_seconds_sum Cumulative latency of /v1/match/batch.");
        let _ = writeln!(s, "# TYPE rmatch_match_batch_duration_seconds_sum counter");
        let _ = writeln!(s, "rmatch_match_batch_duration_seconds_sum {batch_sum_sec:.6}");
        let _ = writeln!(s, "# HELP rmatch_match_batch_duration_seconds_count Total completed /v1/match/batch calls.");
        let _ = writeln!(s, "# TYPE rmatch_match_batch_duration_seconds_count counter");
        let _ = writeln!(
            s,
            "rmatch_match_batch_duration_seconds_count {}",
            self.match_batch_latency_count.load(Ordering::Relaxed)
        );
        s
    }
}

/// Strictly parsed HTTP `Origin` (`scheme://host[:port]`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedOrigin {
    scheme: String,
    host: String,
    port: u16,
}

/// Validate an `Origin` allowlist entry (`http://host[:port]` or `https://host[:port]`).
#[must_use]
pub fn validate_origin_entry(raw: &str) -> bool {
    parse_origin(raw.trim()).is_some()
}

fn parse_origin(raw: &str) -> Option<ParsedOrigin> {
    let (scheme_raw, rest) = raw.split_once("://")?;
    let (scheme, default_port) = if scheme_raw.eq_ignore_ascii_case("http") {
        ("http", 80u16)
    } else if scheme_raw.eq_ignore_ascii_case("https") {
        ("https", 443u16)
    } else {
        return None;
    };
    // RFC 6454 Origin: strictly `scheme "://" host [ ":" port ]`, no userinfo, path, query, fragment, or whitespace.
    if rest.is_empty()
        || rest.bytes().any(|b| matches!(b, b'/' | b'?' | b'#' | b'@' | b'\\') || b.is_ascii_whitespace())
    {
        return None;
    }
    let (host, port_opt) = parse_host_port(rest)?;
    Some(ParsedOrigin { scheme: scheme.to_string(), host, port: port_opt.unwrap_or(default_port) })
}

fn parse_host_port(raw: &str) -> Option<(String, Option<u16>)> {
    if raw.is_empty() || raw.bytes().any(|b| matches!(b, b'/' | b'?' | b'#' | b'@' | b'\\') || b.is_ascii_whitespace())
    {
        return None;
    }
    if let Some(after_open) = raw.strip_prefix('[') {
        let (ipv6, tail) = after_open.split_once(']')?;
        let addr = ipv6.parse::<std::net::Ipv6Addr>().ok()?;
        let port = if tail.is_empty() {
            None
        } else {
            let p_str = tail.strip_prefix(':')?;
            if p_str.is_empty() || !p_str.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            Some(p_str.parse::<u16>().ok()?)
        };
        return Some((format!("[{addr}]"), port));
    }
    if let Some((h, p_str)) = raw.split_once(':') {
        if h.is_empty() || p_str.is_empty() || !p_str.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        if !is_valid_host_label(h) {
            return None;
        }
        let port = p_str.parse::<u16>().ok()?;
        Some((h.to_ascii_lowercase(), Some(port)))
    } else {
        if !is_valid_host_label(raw) {
            return None;
        }
        Some((raw.to_ascii_lowercase(), None))
    }
}

fn is_valid_host_label(host: &str) -> bool {
    !host.is_empty() && host.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
}

type BatchJob = Box<dyn FnOnce() + Send + 'static>;

/// Bounded fixed-size OS worker pool for `/v1/match/batch` so concurrent requests never cause thread explosion.
struct BatchWorkerPool {
    tx: Option<mpsc::Sender<BatchJob>>,
    workers: Vec<std::thread::JoinHandle<()>>,
    num_threads: usize,
}

impl std::fmt::Debug for BatchWorkerPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchWorkerPool").field("num_threads", &self.num_threads).finish_non_exhaustive()
    }
}

impl BatchWorkerPool {
    fn new(num_threads: usize) -> io::Result<Self> {
        if num_threads <= 1 {
            return Ok(Self::inline());
        }
        let n = num_threads.min(16);
        let (tx, rx) = mpsc::channel::<BatchJob>();
        let rx = Arc::new(Mutex::new(rx));
        let mut workers = Vec::with_capacity(n);
        for i in 0..n {
            let rx_c = Arc::clone(&rx);
            match std::thread::Builder::new().name(format!("rmatch-batch-{i}")).spawn(move || {
                loop {
                    let job = {
                        let guard = rx_c.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        guard.recv()
                    };
                    match job {
                        Ok(task) => {
                            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task));
                        }
                        Err(_) => break,
                    }
                }
            }) {
                Ok(handle) => workers.push(handle),
                Err(e) => {
                    drop(tx);
                    for w in workers {
                        let _ = w.join();
                    }
                    return Err(e);
                }
            }
        }
        Ok(Self { tx: Some(tx), workers, num_threads: n })
    }

    const fn inline() -> Self {
        Self { tx: None, workers: Vec::new(), num_threads: 1 }
    }

    fn execute_batch(
        &self,
        idx: &Arc<RmatchIndex>,
        records: Vec<std::collections::HashMap<String, String>>,
        top_k: usize,
        min_prob: f64,
        group_by_cluster: bool,
    ) -> Result<Vec<MatchBatchItemResponse>, &'static str> {
        let total = records.len();
        if total < 16 || self.num_threads <= 1 {
            return Ok(records
                .iter()
                .enumerate()
                .map(|(i, rec)| {
                    let resp = idx.match_record_grouped(rec, top_k, min_prob, group_by_cluster);
                    MatchBatchItemResponse {
                        index: i,
                        candidates_evaluated: resp.candidates_evaluated,
                        hits: resp.hits,
                    }
                })
                .collect());
        }
        let Some(ref tx) = self.tx else {
            return Err("batch worker pool closed");
        };
        let chunks = self.num_threads.min(total);
        let chunk_size = total.div_ceil(chunks).max(1);
        let shared_records = Arc::new(records);
        let (done_tx, done_rx) = mpsc::channel::<(usize, Vec<MatchBatchItemResponse>)>();
        let mut dispatched = 0usize;
        for chunk_idx in 0..chunks {
            let start = chunk_idx * chunk_size;
            if start >= total {
                break;
            }
            let end = (start + chunk_size).min(total);
            let idx_c = Arc::clone(idx);
            let recs_c = Arc::clone(&shared_records);
            let done_c = done_tx.clone();
            tx.send(Box::new(move || {
                let mut part = Vec::with_capacity(end - start);
                for i in start..end {
                    let resp = idx_c.match_record_grouped(&recs_c[i], top_k, min_prob, group_by_cluster);
                    part.push(MatchBatchItemResponse {
                        index: i,
                        candidates_evaluated: resp.candidates_evaluated,
                        hits: resp.hits,
                    });
                }
                let _ = done_c.send((chunk_idx, part));
            }))
            .map_err(|_| "batch worker pool disconnected")?;
            dispatched += 1;
        }
        drop(done_tx);
        let mut ordered: Vec<Option<Vec<MatchBatchItemResponse>>> = (0..dispatched).map(|_| None).collect();
        for (cidx, part) in done_rx {
            if cidx < ordered.len() {
                ordered[cidx] = Some(part);
            }
        }
        let mut out = Vec::with_capacity(total);
        for slot in ordered {
            let Some(part) = slot else {
                return Err("batch worker failed to complete chunk");
            };
            out.extend(part);
        }
        Ok(out)
    }
}

impl Drop for BatchWorkerPool {
    fn drop(&mut self) {
        self.tx.take();
        let workers = std::mem::take(&mut self.workers);
        if workers.is_empty() {
            return;
        }
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            // Avoid blocking a Tokio async worker thread on OS thread joins during drop.
            handle.spawn_blocking(move || {
                for w in workers {
                    let _ = w.join();
                }
            });
        } else {
            for w in workers {
                let _ = w.join();
            }
        }
    }
}

/// Shared service state wrapping an atomically hot-reloadable zero-copy `RMATCH01` index.
#[derive(Clone)]
pub struct ServiceState {
    pub index: Arc<RwLock<Arc<RmatchIndex>>>,
    pub index_path: Arc<RwLock<Option<PathBuf>>>,
    pub snapshot_dir: Option<PathBuf>,
    pub verify_mode: VerifyMode,
    pub warm_mode: WarmMode,
    pub api_key: Option<Arc<str>>,
    pub admin_api_key: Option<Arc<str>>,
    pub public_metrics: bool,
    allowed_origins: Arc<Vec<ParsedOrigin>>,
    pub max_batch_size: usize,
    pub semaphore: Arc<Semaphore>,
    batch_pool: Arc<BatchWorkerPool>,
    reload_in_progress: Arc<AtomicBool>,
    pub metrics: Arc<ServiceMetrics>,
    #[cfg(feature = "enterprise-auth")]
    pub enterprise_auth: Option<Arc<enterprise_auth::RmatchAuthRuntime>>,
}

impl fmt::Debug for ServiceState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("ServiceState");
        s.field("index_path", &self.index_path)
            .field("snapshot_dir", &self.snapshot_dir)
            .field("verify_mode", &self.verify_mode)
            .field("warm_mode", &self.warm_mode)
            .field("api_key", &redacted_opt(self.api_key.as_ref()))
            .field("admin_api_key", &redacted_opt(self.admin_api_key.as_ref()))
            .field("public_metrics", &self.public_metrics)
            .field("allowed_origins", &self.allowed_origins)
            .field("max_batch_size", &self.max_batch_size)
            .field("batch_pool", &self.batch_pool)
            .field("reload_in_progress", &self.reload_in_progress)
            .field("metrics", &self.metrics);
        #[cfg(feature = "enterprise-auth")]
        s.field("enterprise_auth", &self.enterprise_auth);
        s.finish_non_exhaustive()
    }
}

impl ServiceState {
    fn active_index(&self) -> Arc<RmatchIndex> {
        Arc::clone(&self.index.read().unwrap_or_else(std::sync::PoisonError::into_inner))
    }
}

/// Request payload for `POST /v1/match`.
#[derive(Debug, Deserialize)]
pub struct MatchRequest {
    pub record: Value,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_min_prob")]
    pub min_probability: f64,
    #[serde(default)]
    pub group_by_cluster: bool,
}

/// Request payload for `POST /v1/match/batch`.
#[derive(Debug, Deserialize)]
pub struct MatchBatchRequest {
    pub records: Vec<Value>,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_min_prob")]
    pub min_probability: f64,
    #[serde(default)]
    pub group_by_cluster: bool,
}

const fn default_top_k() -> usize {
    10
}
const fn default_min_prob() -> f64 {
    0.5
}

/// Response payload for `POST /v1/match`.
#[derive(Debug, Serialize)]
pub struct MatchApiResponse {
    pub latency_ms: f64,
    pub candidates_evaluated: usize,
    pub hits: Vec<MatchHit>,
}

/// One record's result inside `POST /v1/match/batch`.
#[derive(Debug, Serialize)]
pub struct MatchBatchItemResponse {
    pub index: usize,
    pub candidates_evaluated: usize,
    pub hits: Vec<MatchHit>,
}

/// Response payload for `POST /v1/match/batch`.
#[derive(Debug, Serialize)]
pub struct MatchBatchApiResponse {
    pub latency_ms: f64,
    pub count: usize,
    pub results: Vec<MatchBatchItemResponse>,
}

/// Request payload for `POST /v1/explain`.
#[derive(Debug, Deserialize)]
pub struct ExplainRequest {
    pub left_id: Option<String>,
    pub right_id: Option<String>,
    pub record_a: Option<Value>,
    pub record_b: Option<Value>,
}

/// Optional request payload for `POST /admin/reload`.
#[derive(Debug, Default, Deserialize)]
pub struct ReloadRequest {
    pub path: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ClustersQuery {
    #[serde(default = "default_clusters_limit")]
    pub limit: usize,
    #[serde(default = "default_min_size")]
    pub min_size: usize,
}

const fn default_clusters_limit() -> usize {
    25
}
const fn default_min_size() -> usize {
    2
}

const LIMIT_RELOAD_BYTES: usize = 16 * 1024;
const LIMIT_SINGLE_JSON_BYTES: usize = 256 * 1024;
const LIMIT_MCP_BYTES: usize = 1024 * 1024;
const LIMIT_BATCH_JSON_BYTES: usize = 16 * 1024 * 1024;

/// Build the Axum HTTP router with default options (no API key, no reload path).
pub fn build_router(index: Arc<RmatchIndex>) -> Router {
    build_router_with_options(index, ServiceOptions::default())
}

/// Build the Axum HTTP router with production options (auth, snapshot containment, concurrency, warm policy).
///
/// Falls back to inline single-threaded batch execution if OS worker thread creation fails;
/// prefer [`try_build_router_with_options`] when startup should fail fast on thread spawn errors.
pub fn build_router_with_options(index: Arc<RmatchIndex>, opts: ServiceOptions) -> Router {
    let cpus = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    let default_permits = cpus.saturating_mul(2).clamp(4, 64);
    let permits = opts.max_concurrency.unwrap_or(default_permits).clamp(1, 256);
    let batch_threads = cpus.min(8).min(permits).max(1);
    let batch_pool = BatchWorkerPool::new(batch_threads).unwrap_or_else(|_| BatchWorkerPool::inline());
    build_router_inner(index, opts, permits, batch_pool)
}

/// Fallible counterpart to [`build_router_with_options`] that propagates OS worker-pool spawn errors.
///
/// # Errors
///
/// Returns an I/O error if spawning the batch worker pool threads fails.
pub fn try_build_router_with_options(index: Arc<RmatchIndex>, opts: ServiceOptions) -> io::Result<Router> {
    let cpus = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    let default_permits = cpus.saturating_mul(2).clamp(4, 64);
    let permits = opts.max_concurrency.unwrap_or(default_permits).clamp(1, 256);
    let batch_threads = cpus.min(8).min(permits).max(1);
    let batch_pool = BatchWorkerPool::new(batch_threads)?;
    Ok(build_router_inner(index, opts, permits, batch_pool))
}

fn build_router_inner(
    index: Arc<RmatchIndex>,
    opts: ServiceOptions,
    permits: usize,
    batch_pool: BatchWorkerPool,
) -> Router {
    let api_key: Option<Arc<str>> = opts.api_key.filter(|k| !k.trim().is_empty()).map(Arc::from);
    let admin_api_key: Option<Arc<str>> = opts.admin_api_key.filter(|k| !k.trim().is_empty()).map(Arc::from);
    let snapshot_dir = opts
        .snapshot_dir
        .or_else(|| {
            opts.index_path
                .as_deref()
                .and_then(Path::parent)
                .map(|p| if p.as_os_str().is_empty() { PathBuf::from(".") } else { p.to_path_buf() })
        })
        .map(|d| std::fs::canonicalize(&d).unwrap_or(d));
    let allowed_origins =
        Arc::new(opts.allowed_origins.iter().filter_map(|raw| parse_origin(raw.trim())).collect::<Vec<_>>());
    #[cfg(feature = "enterprise-auth")]
    let enterprise_auth = opts.enterprise_auth;
    let state = ServiceState {
        index: Arc::new(RwLock::new(index)),
        index_path: Arc::new(RwLock::new(opts.index_path)),
        snapshot_dir,
        verify_mode: opts.verify_mode,
        warm_mode: opts.warm_mode,
        api_key,
        admin_api_key,
        public_metrics: opts.public_metrics,
        allowed_origins,
        max_batch_size: opts.max_batch_size.max(1),
        semaphore: Arc::new(Semaphore::new(permits)),
        batch_pool: Arc::new(batch_pool),
        reload_in_progress: Arc::new(AtomicBool::new(false)),
        metrics: Arc::new(ServiceMetrics::default()),
        #[cfg(feature = "enterprise-auth")]
        enterprise_auth: enterprise_auth.clone(),
    };
    let app = Router::new()
        .route("/", get(handle_explorer))
        .route("/healthz", get(handle_healthz))
        .route("/readyz", get(handle_readyz))
        .route("/metrics", get(handle_metrics))
        .route("/openapi.json", get(handle_openapi))
        .route("/v1/stats", get(handle_stats))
        .route("/v1/match", post(handle_match).layer(DefaultBodyLimit::max(LIMIT_SINGLE_JSON_BYTES)))
        .route("/v1/match/batch", post(handle_match_batch).layer(DefaultBodyLimit::max(LIMIT_BATCH_JSON_BYTES)))
        .route("/v1/explain", post(handle_explain).layer(DefaultBodyLimit::max(LIMIT_SINGLE_JSON_BYTES)))
        .route("/v1/entity/{id}", get(handle_get_entity))
        .route("/v1/cluster/{id}", get(handle_get_cluster))
        .route("/v1/clusters", get(handle_list_clusters))
        .route("/admin/reload", post(handle_admin_reload).layer(DefaultBodyLimit::max(LIMIT_RELOAD_BYTES)))
        .route("/mcp", post(handle_mcp).layer(DefaultBodyLimit::max(LIMIT_MCP_BYTES)))
        .layer(middleware::from_fn_with_state(state.clone(), auth_and_metrics_middleware))
        .layer(middleware::from_fn_with_state(state.clone(), validate_origin_middleware))
        .with_state(state);
    #[cfg(feature = "enterprise-auth")]
    let app = if let Some(rt) = enterprise_auth { rt.mount_routes(app) } else { app };
    app
}

/// Constant-time byte-slice comparison (fixed minimum iterations + `black_box` to avoid length-knee leaks).
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = std::hint::black_box(a.len() ^ b.len());
    let span = a.len().max(b.len()).max(64);
    for i in 0..span {
        let ba = if i < a.len() { a[i] } else { 0 };
        let bb = if i < b.len() { b[i] } else { 0 };
        diff |= usize::from(std::hint::black_box(ba ^ bb));
    }
    std::hint::black_box(diff) == 0
}

fn extract_bearer(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    if raw.len() > 7 && raw[..7].eq_ignore_ascii_case("bearer ") {
        let tok = raw[7..].trim();
        if !tok.is_empty() {
            return Some(tok);
        }
    }
    None
}

async fn auth_and_metrics_middleware(
    State(st): State<ServiceState>,
    #[cfg_attr(
        not(feature = "enterprise-auth"),
        expect(unused_mut, reason = "enterprise-auth inserts ResolvedRmatchIdentity into request extensions")
    )]
    mut req: Request<axum::body::Body>,
    next: Next,
) -> Response {
    st.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
    let path = req.uri().path().to_string();
    let is_admin_path = path.starts_with("/admin/");
    let is_public = matches!(path.as_str(), "/" | "/healthz" | "/readyz" | "/openapi.json")
        || (path == "/metrics" && st.public_metrics);

    #[cfg(feature = "enterprise-auth")]
    if let Some(ref rt) = st.enterprise_auth
        && !is_public
    {
        let peer_ip = req.extensions().get::<axum::extract::ConnectInfo<SocketAddr>>().map(|ci| ci.0.ip());
        match rt.authenticate_request(req.headers(), req.method(), is_admin_path, peer_ip).await {
            Ok(Some(identity)) => {
                req.extensions_mut().insert(identity);
                return next.run(req).await;
            }
            Err(rejection) => {
                st.metrics.auth_rejected_total.fetch_add(1, Ordering::Relaxed);
                return rejection.into_response();
            }
            Ok(None) => {
                let has_legacy = if is_admin_path { st.admin_api_key.is_some() } else { st.api_key.is_some() };
                if !has_legacy {
                    st.metrics.auth_rejected_total.fetch_add(1, Ordering::Relaxed);
                    return (
                        StatusCode::UNAUTHORIZED,
                        [(header::WWW_AUTHENTICATE, "Bearer realm=\"rmatchd\"")],
                        Json(json!({ "error": "authentication required" })),
                    )
                        .into_response();
                }
            }
        }
    }

    let provided = extract_bearer(req.headers());

    // Dedicated admin authentication for `/admin/*`:
    // - If `admin_api_key` is set, require `admin_api_key` (return 403 if a read-only `api_key` was presented, 401 otherwise).
    // - If `admin_api_key` is NOT set but `api_key` IS set, forbid `/admin/*` with 403 (read keys must not execute admin reloads).
    if is_admin_path {
        if let Some(ref admin_key) = st.admin_api_key {
            let is_admin = provided.is_some_and(|tok| ct_eq(tok.as_bytes(), admin_key.as_bytes()));
            if !is_admin {
                st.metrics.auth_rejected_total.fetch_add(1, Ordering::Relaxed);
                let is_read_only = st
                    .api_key
                    .as_ref()
                    .is_some_and(|rk| provided.is_some_and(|tok| ct_eq(tok.as_bytes(), rk.as_bytes())));
                if is_read_only {
                    return (
                        StatusCode::FORBIDDEN,
                        Json(json!({ "error": "admin Bearer token required for /admin/* endpoints" })),
                    )
                        .into_response();
                }
                return (
                    StatusCode::UNAUTHORIZED,
                    [(header::WWW_AUTHENTICATE, "Bearer realm=\"rmatchd-admin\"")],
                    Json(json!({ "error": "missing or invalid admin Bearer token" })),
                )
                    .into_response();
            }
        } else if st.api_key.is_some() {
            st.metrics.auth_rejected_total.fetch_add(1, Ordering::Relaxed);
            return (
                StatusCode::FORBIDDEN,
                Json(json!({ "error": "admin_api_key is not configured; /admin/* endpoints are disabled when api_key is enabled" })),
            )
                .into_response();
        }
        return next.run(req).await;
    }

    if let Some(ref expected) = st.api_key
        && !is_public
    {
        let ok = provided.is_some_and(|tok| ct_eq(tok.as_bytes(), expected.as_bytes()));
        if !ok {
            st.metrics.auth_rejected_total.fetch_add(1, Ordering::Relaxed);
            return (
                StatusCode::UNAUTHORIZED,
                [(header::WWW_AUTHENTICATE, "Bearer realm=\"rmatchd\"")],
                Json(json!({ "error": "missing or invalid Bearer token" })),
            )
                .into_response();
        }
    }

    next.run(req).await
}

async fn validate_origin_middleware(
    State(st): State<ServiceState>,
    req: Request<axum::body::Body>,
    next: Next,
) -> Response {
    let mut origins = req.headers().get_all(header::ORIGIN).iter();
    if let Some(first) = origins.next()
        && (origins.next().is_some() || !is_allowed_origin(first, req.headers(), &st.allowed_origins))
    {
        return (StatusCode::FORBIDDEN, Json(json!({ "error": "disallowed Origin header" }))).into_response();
    }
    next.run(req).await
}

fn is_allowed_origin(origin: &HeaderValue, headers: &HeaderMap, allowlist: &[ParsedOrigin]) -> bool {
    let Ok(origin_str) = origin.to_str() else {
        return false;
    };
    let Some(parsed) = parse_origin(origin_str) else {
        return false;
    };
    if allowlist.iter().any(|allowed| allowed == &parsed) {
        return true;
    }
    if let Some(req_host_raw) = headers.get(header::HOST).and_then(|v| v.to_str().ok())
        && let Some((req_host, req_port_opt)) = parse_host_port(req_host_raw.trim())
    {
        let expected_port = req_port_opt.unwrap_or(if parsed.scheme == "https" { 443 } else { 80 });
        return parsed.host == req_host && parsed.port == expected_port;
    }
    false
}

async fn run_blocking<T, F>(st: &ServiceState, f: F) -> Result<T, Response>
where
    T: Send + 'static,
    F: FnOnce(Arc<RmatchIndex>) -> T + Send + 'static,
{
    let Ok(permit) = Arc::clone(&st.semaphore).acquire_owned().await else {
        return Err((StatusCode::SERVICE_UNAVAILABLE, Json(json!({ "error": "server shutting down" }))).into_response());
    };
    let idx = st.active_index();
    // Move `OwnedSemaphorePermit` INSIDE `spawn_blocking` so the concurrency slot stays held
    // until CPU work finishes even if the client disconnects and cancels the outer HTTP future.
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        f(idx)
    })
    .await
    .map_err(|e| {
        (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": format!("worker error: {e}") }))).into_response()
    })
}

async fn handle_explorer() -> impl IntoResponse {
    (
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8")),
            (
                header::CONTENT_SECURITY_POLICY,
                HeaderValue::from_static(
                    "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'none'",
                ),
            ),
            (header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff")),
            (header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY")),
            (header::REFERRER_POLICY, HeaderValue::from_static("no-referrer")),
        ],
        EXPLORER_HTML,
    )
}

async fn handle_healthz() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

async fn handle_readyz() -> impl IntoResponse {
    (StatusCode::OK, Json(json!({ "ready": true })))
}

async fn handle_metrics(State(st): State<ServiceState>) -> impl IntoResponse {
    let idx = st.active_index();
    let body = st.metrics.render_prometheus(&idx);
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")], body)
}

async fn handle_openapi() -> Json<Value> {
    Json(openapi_spec())
}

async fn handle_stats(State(st): State<ServiceState>) -> Json<Value> {
    let idx = st.active_index();
    Json(json!({
        "provenance": idx.provenance,
        "model": idx.model,
        "columns": idx.column_names,
        "sources": idx.source_names,
        "metadata": idx.metadata,
    }))
}

async fn handle_match(State(st): State<ServiceState>, Json(req): Json<MatchRequest>) -> impl IntoResponse {
    st.metrics.match_requests_total.fetch_add(1, Ordering::Relaxed);
    if !req.min_probability.is_finite() {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": "min_probability must be finite" }))).into_response();
    }
    let record = match json_value_to_record_map(&req.record) {
        Ok(m) => m,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "error": format!("invalid record: {e}") }))).into_response();
        }
    };
    let top_k = req.top_k.min(200);
    let min_prob = req.min_probability.clamp(0.0, 1.0);
    let group_by_cluster = req.group_by_cluster;
    let t0 = Instant::now();
    let resp = match run_blocking(&st, move |idx| idx.match_record_grouped(&record, top_k, min_prob, group_by_cluster))
        .await
    {
        Ok(r) => r,
        Err(err_resp) => return err_resp,
    };
    let elapsed = t0.elapsed();
    st.metrics.observe_match_latency(u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX));
    let latency_ms = elapsed.as_secs_f64() * 1000.0;
    (
        StatusCode::OK,
        Json(MatchApiResponse { latency_ms, candidates_evaluated: resp.candidates_evaluated, hits: resp.hits }),
    )
        .into_response()
}

async fn handle_match_batch(State(st): State<ServiceState>, Json(req): Json<MatchBatchRequest>) -> impl IntoResponse {
    st.metrics.match_batch_requests_total.fetch_add(1, Ordering::Relaxed);
    if !req.min_probability.is_finite() {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": "min_probability must be finite" }))).into_response();
    }
    if req.records.len() > st.max_batch_size {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(json!({ "error": format!("batch size {} exceeds max_batch_size {}", req.records.len(), st.max_batch_size) })),
        )
            .into_response();
    }
    let mut parsed_records = Vec::with_capacity(req.records.len());
    for (i, rec_val) in req.records.iter().enumerate() {
        match json_value_to_record_map(rec_val) {
            Ok(m) => parsed_records.push(m),
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": format!("invalid record at index {i}: {e}") })),
                )
                    .into_response();
            }
        }
    }
    let count = parsed_records.len();
    st.metrics.match_batch_records_total.fetch_add(count as u64, Ordering::Relaxed);
    let top_k = req.top_k.min(200);
    let min_prob = req.min_probability.clamp(0.0, 1.0);
    let group_by_cluster = req.group_by_cluster;
    let t0 = Instant::now();

    let pool = Arc::clone(&st.batch_pool);
    let results =
        match run_blocking(&st, move |idx| pool.execute_batch(&idx, parsed_records, top_k, min_prob, group_by_cluster))
            .await
        {
            Ok(Ok(r)) => r,
            Ok(Err(msg)) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": msg }))).into_response();
            }
            Err(err_resp) => return err_resp,
        };

    let elapsed = t0.elapsed();
    st.metrics.observe_batch_latency(u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX));
    let latency_ms = elapsed.as_secs_f64() * 1000.0;
    (StatusCode::OK, Json(MatchBatchApiResponse { latency_ms, count, results })).into_response()
}

async fn handle_explain(State(st): State<ServiceState>, Json(req): Json<ExplainRequest>) -> impl IntoResponse {
    st.metrics.explain_requests_total.fetch_add(1, Ordering::Relaxed);
    if let (Some(l), Some(r)) = (req.left_id, req.right_id) {
        let res = match run_blocking(&st, move |idx| {
            let Some(lid) = idx.resolve_key(&l) else {
                return Err((StatusCode::NOT_FOUND, format!("left_id '{l}' not found")));
            };
            let Some(rid) = idx.resolve_key(&r) else {
                return Err((StatusCode::NOT_FOUND, format!("right_id '{r}' not found")));
            };
            idx.explain_ids(lid, rid).ok_or_else(|| (StatusCode::BAD_REQUEST, "record id out of range".to_string()))
        })
        .await
        {
            Ok(v) => v,
            Err(err_resp) => return err_resp,
        };
        return match res {
            Ok(expl) => (StatusCode::OK, Json(json!(expl))).into_response(),
            Err((code, msg)) => (code, Json(json!({ "error": msg }))).into_response(),
        };
    }
    if let (Some(a), Some(b)) = (req.record_a.as_ref(), req.record_b.as_ref()) {
        let (Ok(ma), Ok(mb)) = (json_value_to_record_map(a), json_value_to_record_map(b)) else {
            return (StatusCode::BAD_REQUEST, Json(json!({ "error": "record_a and record_b must be JSON objects" })))
                .into_response();
        };
        let expl = match run_blocking(&st, move |idx| {
            let tf_refs = idx.tf_col_refs();
            explain_record_maps_tf(&idx.model, &tf_refs, "record_a", &ma, "record_b", &mb)
        })
        .await
        {
            Ok(v) => v,
            Err(err_resp) => return err_resp,
        };
        return (StatusCode::OK, Json(json!(expl))).into_response();
    }
    (StatusCode::BAD_REQUEST, Json(json!({ "error": "provide either (left_id, right_id) or (record_a, record_b)" })))
        .into_response()
}

async fn handle_get_entity(State(st): State<ServiceState>, AxumPath(id): AxumPath<String>) -> impl IntoResponse {
    let res = match run_blocking(&st, move |idx| {
        let rid = idx.resolve_key(&id).ok_or_else(|| format!("entity '{id}' not found"))?;
        idx.get_entity(rid).ok_or_else(|| "entity out of range".to_string())
    })
    .await
    {
        Ok(v) => v,
        Err(err_resp) => return err_resp,
    };
    match res {
        Ok(view) => (StatusCode::OK, Json(json!(view))).into_response(),
        Err(msg) => (StatusCode::NOT_FOUND, Json(json!({ "error": msg }))).into_response(),
    }
}

async fn handle_get_cluster(State(st): State<ServiceState>, AxumPath(id): AxumPath<u32>) -> impl IntoResponse {
    let view = match run_blocking(&st, move |idx| idx.get_cluster(ClusterId(id))).await {
        Ok(v) => v,
        Err(err_resp) => return err_resp,
    };
    match view {
        Some(view) => (StatusCode::OK, Json(json!(view))).into_response(),
        None => (StatusCode::NOT_FOUND, Json(json!({ "error": format!("cluster {id} not found") }))).into_response(),
    }
}

async fn handle_list_clusters(State(st): State<ServiceState>, Query(q): Query<ClustersQuery>) -> impl IntoResponse {
    let limit = q.limit.clamp(1, 200);
    let min_size = q.min_size.max(1);
    let clusters = match run_blocking(&st, move |idx| idx.top_clusters(limit, min_size)).await {
        Ok(c) => c,
        Err(err_resp) => return err_resp,
    };
    (StatusCode::OK, Json(json!({ "count": clusters.len(), "clusters": clusters }))).into_response()
}

struct ReloadGuard {
    flag: Arc<AtomicBool>,
}

impl Drop for ReloadGuard {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

fn strip_verbatim_prefix(path: &Path) -> &Path {
    #[cfg(windows)]
    {
        if let Some(s) = path.to_str()
            && let Some(stripped) = s.strip_prefix(r"\\?\")
        {
            return Path::new(stripped);
        }
    }
    path
}

fn validate_reload_path(
    requested: Option<&str>,
    current_path: Option<PathBuf>,
    snapshot_dir: Option<&Path>,
) -> Result<PathBuf, (StatusCode, String)> {
    let (raw_target, is_abs_or_rooted) = if let Some(req_p) = requested {
        if req_p.is_empty() || req_p.contains('\0') {
            return Err((StatusCode::BAD_REQUEST, "reload path must be non-empty without null bytes".to_string()));
        }
        let p = Path::new(req_p);
        if p.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err((StatusCode::FORBIDDEN, "reload path must not contain parent traversal ('..')".to_string()));
        }
        let Some(base_dir) = snapshot_dir else {
            return Err((
                StatusCode::FORBIDDEN,
                "snapshot_dir is not configured; custom reload paths are rejected".to_string(),
            ));
        };
        let rooted = p.is_absolute() || p.components().any(|c| matches!(c, Component::Prefix(_) | Component::RootDir));
        if rooted { (p.to_path_buf(), true) } else { (base_dir.join(p), false) }
    } else if let Some(cur) = current_path {
        if cur.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err((StatusCode::FORBIDDEN, "reload path must not contain parent traversal ('..')".to_string()));
        }
        let rooted =
            cur.is_absolute() || cur.components().any(|c| matches!(c, Component::Prefix(_) | Component::RootDir));
        (cur, rooted)
    } else {
        return Err((
            StatusCode::BAD_REQUEST,
            "no index path configured; pass {\"path\": \"...\"} inside snapshot_dir".to_string(),
        ));
    };

    if let Some(base_dir) = snapshot_dir {
        let canon_dir = std::fs::canonicalize(base_dir).map_err(|e| {
            (StatusCode::INTERNAL_SERVER_ERROR, format!("invalid snapshot_dir {}: {e}", base_dir.display()))
        })?;
        let clean_target: PathBuf = raw_target.components().filter(|c| !matches!(c, Component::CurDir)).collect();
        let clean_base: PathBuf = base_dir.components().filter(|c| !matches!(c, Component::CurDir)).collect();
        let plain_canon_dir = strip_verbatim_prefix(&canon_dir);
        let lexically_inside = clean_target.starts_with(&canon_dir)
            || clean_target.starts_with(plain_canon_dir)
            || (clean_base.is_absolute() && clean_target.starts_with(&clean_base));
        let canon_target = match std::fs::canonicalize(&raw_target) {
            Ok(p) => p,
            Err(e) => {
                if is_abs_or_rooted && !lexically_inside {
                    return Err((
                        StatusCode::FORBIDDEN,
                        "reload target resolves outside configured snapshot_dir".to_string(),
                    ));
                }
                return Err((
                    StatusCode::BAD_REQUEST,
                    format!("failed to resolve reload target {}: {e}", raw_target.display()),
                ));
            }
        };
        if !canon_target.starts_with(&canon_dir) {
            return Err((StatusCode::FORBIDDEN, "reload target resolves outside configured snapshot_dir".to_string()));
        }
        return Ok(canon_target);
    }

    Ok(raw_target)
}

async fn handle_admin_reload(
    State(st): State<ServiceState>,
    #[cfg_attr(
        not(feature = "enterprise-auth"),
        expect(unused_variables, reason = "extensions used only when enterprise-auth audit is enabled")
    )]
    extensions: axum::http::Extensions,
    body: String,
) -> impl IntoResponse {
    if st.reload_in_progress.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
        return (StatusCode::CONFLICT, Json(json!({ "error": "another reload is already in progress" })))
            .into_response();
    }
    let reload_guard = ReloadGuard { flag: Arc::clone(&st.reload_in_progress) };

    let req: ReloadRequest = if body.trim().is_empty() {
        ReloadRequest::default()
    } else {
        match serde_json::from_str(&body) {
            Ok(r) => r,
            Err(e) => {
                return (StatusCode::BAD_REQUEST, Json(json!({ "error": format!("invalid reload payload: {e}") })))
                    .into_response();
            }
        }
    };

    let st_c = st.clone();
    let req_path = req.path;
    let t0 = Instant::now();
    // Move `reload_guard`, `validate_reload_path` (sync FS canonicalize), index open/warm, and the atomic
    // state swap INSIDE `spawn_blocking` so client disconnect/timeout cannot release `reload_in_progress`
    // while a reload is still executing and sync FS calls never block a Tokio async worker thread.
    let outcome =
        tokio::task::spawn_blocking(move || -> Result<(PathBuf, Arc<RmatchIndex>, u64), (StatusCode, String)> {
            let _reload_guard = reload_guard;
            let current_path = st_c.index_path.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
            let target_path = validate_reload_path(req_path.as_deref(), current_path, st_c.snapshot_dir.as_deref())?;
            let idx = RmatchIndex::open(&target_path, st_c.verify_mode)
                .map_err(|e| (StatusCode::BAD_REQUEST, format!("failed to open {}: {e}", target_path.display())))?;
            st_c.warm_mode.apply(&idx);
            let new_idx = Arc::new(idx);
            {
                let mut guard = st_c.index.write().unwrap_or_else(std::sync::PoisonError::into_inner);
                *guard = Arc::clone(&new_idx);
            }
            {
                let mut p_guard = st_c.index_path.write().unwrap_or_else(std::sync::PoisonError::into_inner);
                *p_guard = Some(target_path.clone());
            }
            let reloads = st_c.metrics.reloads_total.fetch_add(1, Ordering::Relaxed) + 1;
            Ok((target_path, new_idx, reloads))
        })
        .await;

    #[cfg(feature = "enterprise-auth")]
    let peer_ip = extensions.get::<axum::extract::ConnectInfo<SocketAddr>>().map(|ci| ci.0.ip().to_string());
    #[cfg(feature = "enterprise-auth")]
    let auth_identity = extensions.get::<enterprise_auth::ResolvedRmatchIdentity>().cloned();

    let (target_path, new_idx, reloads) = match outcome {
        Ok(Ok(v)) => v,
        Ok(Err((code, msg))) => {
            #[cfg(feature = "enterprise-auth")]
            if let (Some(rt), Some(id)) = (&st.enterprise_auth, &auth_identity) {
                rt.audit_admin_reload(id, false, &msg, peer_ip).await;
            }
            return (code, Json(json!({ "error": msg }))).into_response();
        }
        Err(e) => {
            let msg = format!("reload worker error: {e}");
            #[cfg(feature = "enterprise-auth")]
            if let (Some(rt), Some(id)) = (&st.enterprise_auth, &auth_identity) {
                rt.audit_admin_reload(id, false, &msg, peer_ip).await;
            }
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": msg }))).into_response();
        }
    };
    let reload_ms = t0.elapsed().as_secs_f64() * 1000.0;

    #[cfg(feature = "enterprise-auth")]
    if let (Some(rt), Some(id)) = (&st.enterprise_auth, &auth_identity) {
        let detail = format!("reloaded {} (records={})", target_path.display(), new_idx.record_count());
        rt.audit_admin_reload(id, true, &detail, peer_ip).await;
    }

    (
        StatusCode::OK,
        Json(json!({
            "status": "reloaded",
            "path": target_path.display().to_string(),
            "dataset": new_idx.provenance.dataset,
            "records": new_idx.record_count(),
            "clusters": new_idx.cluster_count(),
            "reload_ms": reload_ms,
            "reloads_total": reloads,
        })),
    )
        .into_response()
}

async fn handle_mcp(State(st): State<ServiceState>, body: String) -> impl IntoResponse {
    st.metrics.mcp_requests_total.fetch_add(1, Ordering::Relaxed);
    let req: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::OK,
                Json(json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                })),
            )
                .into_response();
        }
    };
    let resp_opt = match run_blocking(&st, move |idx| mcp::handle_mcp_request(&idx, &req)).await {
        Ok(v) => v,
        Err(err_resp) => return err_resp,
    };
    match resp_opt {
        Some(resp) => (StatusCode::OK, Json(resp)).into_response(),
        None => StatusCode::ACCEPTED.into_response(),
    }
}

#[expect(clippy::too_many_lines, reason = "OpenAPI 3.1.0 JSON schema enumerates all rmatchd HTTP endpoints")]
fn openapi_spec() -> Value {
    let bearer_sec = json!([{ "bearerAuth": [] }]);
    json!({
        "openapi": "3.1.0",
        "info": {
            "title": "rmatchd Real-Time Entity Resolution API",
            "version": env!("CARGO_PKG_VERSION"),
            "description": "Zero-copy mmap RMATCH01 Fellegi-Sunter matching daemon with Waterfall explainability, batch matching, atomic hot-reload, Prometheus metrics, and MCP 2025-03-26."
        },
        "components": {
            "securitySchemes": {
                "bearerAuth": { "type": "http", "scheme": "bearer" }
            }
        },
        "paths": {
            "/healthz": { "get": { "summary": "Liveness probe", "responses": { "200": { "description": "OK" } } } },
            "/readyz": { "get": { "summary": "Readiness probe", "responses": { "200": { "description": "Ready" } } } },
            "/metrics": { "get": { "summary": "Prometheus text exposition metrics", "responses": { "200": { "description": "Prometheus metrics" } } } },
            "/openapi.json": { "get": { "summary": "OpenAPI 3.1 specification", "responses": { "200": { "description": "OpenAPI JSON" } } } },
            "/v1/stats": {
                "get": {
                    "summary": "Index provenance, model, and cluster telemetry",
                    "security": bearer_sec,
                    "responses": { "200": { "description": "Stats JSON" }, "401": { "description": "Unauthorized" } }
                }
            },
            "/v1/match": {
                "post": {
                    "summary": "Real-time single-record match with Waterfall explainability and optional group_by_cluster",
                    "security": bearer_sec,
                    "requestBody": {
                        "required": true,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["record"],
                                    "properties": {
                                        "record": { "type": "object", "additionalProperties": true },
                                        "top_k": { "type": "integer", "minimum": 0, "maximum": 200, "default": 10 },
                                        "min_probability": { "type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5 },
                                        "group_by_cluster": { "type": "boolean", "default": false }
                                    }
                                }
                            }
                        }
                    },
                    "responses": { "200": { "description": "Match hits" }, "400": { "description": "Bad request" }, "401": { "description": "Unauthorized" } }
                }
            },
            "/v1/match/batch": {
                "post": {
                    "summary": "Parallel batch record matching over up to max_batch_size records",
                    "security": bearer_sec,
                    "requestBody": {
                        "required": true,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["records"],
                                    "properties": {
                                        "records": { "type": "array", "items": { "type": "object", "additionalProperties": true } },
                                        "top_k": { "type": "integer", "minimum": 0, "maximum": 200, "default": 10 },
                                        "min_probability": { "type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5 },
                                        "group_by_cluster": { "type": "boolean", "default": false }
                                    }
                                }
                            }
                        }
                    },
                    "responses": { "200": { "description": "Batch match results" }, "400": { "description": "Bad request" }, "413": { "description": "Payload too large" } }
                }
            },
            "/v1/explain": {
                "post": {
                    "summary": "Fellegi-Sunter Waterfall explanation for two indexed record IDs or two inline records",
                    "security": bearer_sec,
                    "requestBody": {
                        "required": true,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "left_id": { "type": "string" },
                                        "right_id": { "type": "string" },
                                        "record_a": { "type": "object", "additionalProperties": true },
                                        "record_b": { "type": "object", "additionalProperties": true }
                                    }
                                }
                            }
                        }
                    },
                    "responses": { "200": { "description": "MatchExplanation JSON" }, "400": { "description": "Bad request" } }
                }
            },
            "/v1/entity/{id}": {
                "get": {
                    "summary": "Fetch an indexed entity record and its cluster membership",
                    "security": bearer_sec,
                    "parameters": [
                        { "name": "id", "in": "path", "required": true, "schema": { "type": "string" }, "description": "Record key or numeric record_id" }
                    ],
                    "responses": { "200": { "description": "EntityRecordView" }, "404": { "description": "Not found" } }
                }
            },
            "/v1/cluster/{id}": {
                "get": {
                    "summary": "Fetch all members and confidence for a resolved entity cluster",
                    "security": bearer_sec,
                    "parameters": [
                        { "name": "id", "in": "path", "required": true, "schema": { "type": "integer", "minimum": 0 }, "description": "Numeric cluster_id" }
                    ],
                    "responses": { "200": { "description": "ClusterView" }, "404": { "description": "Not found" } }
                }
            },
            "/v1/clusters": {
                "get": {
                    "summary": "List top resolved entity clusters by size",
                    "security": bearer_sec,
                    "parameters": [
                        { "name": "limit", "in": "query", "required": false, "schema": { "type": "integer", "minimum": 1, "maximum": 200, "default": 25 } },
                        { "name": "min_size", "in": "query", "required": false, "schema": { "type": "integer", "minimum": 1, "default": 2 } }
                    ],
                    "responses": { "200": { "description": "Cluster list" } }
                }
            },
            "/admin/reload": {
                "post": {
                    "summary": "Atomically hot-reload the underlying RMATCH01 mmap index",
                    "security": bearer_sec,
                    "requestBody": {
                        "required": false,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": { "path": { "type": "string" } }
                                }
                            }
                        }
                    },
                    "responses": { "200": { "description": "Reloaded" }, "403": { "description": "Path disallowed" } }
                }
            },
            "/mcp": {
                "post": {
                    "summary": "Model Context Protocol (MCP 2025-03-26) JSON-RPC 2.0 endpoint",
                    "security": bearer_sec,
                    "responses": { "200": { "description": "JSON-RPC response" }, "202": { "description": "Notification accepted" } }
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmatch_core::model::ModelSpec;
    use rmatch_core::pipeline::{RunOptions, generate_synthetic_kz_dataset, run_resolution};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn http_request(addr: std::net::SocketAddr, req: &str) -> String {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream.write_all(req.as_bytes()).await.unwrap();
        stream.flush().await.unwrap();
        let mut buf = String::new();
        stream.read_to_string(&mut buf).await.unwrap();
        buf
    }

    #[tokio::test]
    #[expect(clippy::too_many_lines, reason = "end-to-end HTTP, Explorer, Origin, Metrics, and MCP integration test")]
    async fn http_match_explorer_and_mcp_work_end_to_end() {
        let (table, _) = generate_synthetic_kz_dataset(40, 77);
        let model = ModelSpec::default_person_kz();
        let res = run_resolution(&table, &model, &RunOptions::default()).unwrap();
        let idx = Arc::new(RmatchIndex::build("test_srv", &table, &model, &res.clusters, res.blocking_stats));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = build_router(Arc::clone(&idx));
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        // 1. GET / Explorer UI security headers, /healthz, /readyz, /openapi.json
        let ui_resp = http_request(addr, "GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").await;
        assert!(ui_resp.contains("200 OK"));
        assert!(ui_resp.contains("rmatchd Explorer"));
        let ui_lower = ui_resp.to_ascii_lowercase();
        assert!(ui_lower.contains("content-security-policy:"));
        assert!(ui_lower.contains("x-content-type-options: nosniff"));
        assert!(ui_lower.contains("x-frame-options: deny"));
        assert!(ui_lower.contains("referrer-policy: no-referrer"));

        let hz_resp = http_request(addr, "GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").await;
        assert!(hz_resp.contains("200 OK") && hz_resp.contains("\"status\":\"ok\""));
        assert!(!hz_resp.contains("test_srv"), "/healthz should not leak dataset name");

        let ready_resp =
            http_request(addr, "GET /readyz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").await;
        assert!(ready_resp.contains("200 OK") && ready_resp.contains("\"ready\":true"));
        assert!(!ready_resp.contains("test_srv"), "/readyz should not leak dataset name");

        let openapi_resp =
            http_request(addr, "GET /openapi.json HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").await;
        assert!(openapi_resp.contains("200 OK") && openapi_resp.contains("\"openapi\":\"3.1.0\""));

        // 2. POST /v1/match (with group_by_cluster) and POST /v1/match/batch
        let q = table.row_map(rmatch_core::storage::RecordId(0));
        let body = serde_json::to_string(
            &json!({ "record": q, "top_k": 5, "min_probability": 0.5, "group_by_cluster": true }),
        )
        .unwrap();
        let post_req = format!(
            "POST /v1/match HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let match_resp = http_request(addr, &post_req).await;
        assert!(match_resp.contains("200 OK"));
        assert!(match_resp.contains("\"hits\""));
        assert!(match_resp.contains("\"explanation\""));

        let batch_body = serde_json::to_string(&json!({
            "records": [q, table.row_map(rmatch_core::storage::RecordId(1))],
            "top_k": 3,
            "min_probability": 0.5,
            "group_by_cluster": true
        }))
        .unwrap();
        let batch_req = format!(
            "POST /v1/match/batch HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{batch_body}",
            batch_body.len()
        );
        let batch_resp = http_request(addr, &batch_req).await;
        assert!(batch_resp.contains("200 OK") && batch_resp.contains("\"count\":2"));

        // 2b. POST /v1/match accepts numeric and null scalar fields cleanly
        let mixed_body = serde_json::to_string(&json!({
            "record": { "name": q.get("name"), "dob": q.get("dob"), "phone": 87_015_551_234_u64, "iin_bin": null },
            "top_k": 5,
            "min_probability": 0.0
        }))
        .unwrap();
        let mixed_req = format!(
            "POST /v1/match HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{mixed_body}",
            mixed_body.len()
        );
        let mixed_resp = http_request(addr, &mixed_req).await;
        assert!(mixed_resp.contains("200 OK"), "mixed scalar JSON should succeed: {mixed_resp}");

        // 3. POST /mcp initialize (2025-03-26), rmatch_stats, and rmatch_list_clusters
        let init_body = serde_json::to_string(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize" })).unwrap();
        let init_req = format!(
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{init_body}",
            init_body.len()
        );
        let init_resp = http_request(addr, &init_req).await;
        assert!(init_resp.contains("2025-03-26"));

        let list_cl_body = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": { "name": "rmatch_list_clusters", "arguments": { "limit": 5, "min_size": 2 } }
        }))
        .unwrap();
        let list_cl_req = format!(
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{list_cl_body}",
            list_cl_body.len()
        );
        let list_cl_resp = http_request(addr, &list_cl_req).await;
        assert!(list_cl_resp.contains("200 OK") && list_cl_resp.contains("clusters"));

        // 4. POST /mcp notifications MUST return 202 Accepted
        for notif_val in [
            json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
            json!({ "jsonrpc": "2.0", "method": "ping" }),
        ] {
            assert!(mcp::handle_mcp_request(&idx, &notif_val).is_none());
            let notif_body = serde_json::to_string(&notif_val).unwrap();
            let notif_req = format!(
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{notif_body}",
                notif_body.len()
            );
            let notif_resp = http_request(addr, &notif_req).await;
            assert!(notif_resp.contains("202 Accepted"), "expected 202 Accepted, got {notif_resp}");
        }

        // 5. Malformed JSON to POST /mcp MUST return JSON-RPC -32700 parse error
        let bad_mcp = "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 4\r\nConnection: close\r\n\r\n{bad";
        let bad_mcp_resp = http_request(addr, bad_mcp).await;
        assert!(bad_mcp_resp.contains("-32700"));

        // 6. Strict (scheme, host, port) Origin validation
        for evil_origin in [
            "https://evil.example",
            "http://localhost.evil.com",
            "http://localhost:80@evil.example",
            "http://[::1]evil.example",
            "http://localhost/path",
            "http://localhost?evil=1",
            "http://localhost:9999",
            "http://127.0.0.1:8090",
        ] {
            let evil_req = format!(
                "GET /v1/stats HTTP/1.1\r\nHost: localhost:8090\r\nOrigin: {evil_origin}\r\nConnection: close\r\n\r\n"
            );
            let evil_resp = http_request(addr, &evil_req).await;
            assert!(evil_resp.contains("403 Forbidden"), "origin {evil_origin} should be rejected: {evil_resp}");
        }
        for (host_hdr, ok_origin) in [
            ("localhost:8090", "http://LOCALHOST:8090"),
            ("[::1]:8090", "http://[::1]:8090"),
            ("127.0.0.1:8090", "http://127.0.0.1:8090"),
            ("localhost", "http://localhost"),
        ] {
            let ok_req = format!(
                "GET /v1/stats HTTP/1.1\r\nHost: {host_hdr}\r\nOrigin: {ok_origin}\r\nConnection: close\r\n\r\n"
            );
            let ok_resp = http_request(addr, &ok_req).await;
            assert!(ok_resp.contains("200 OK"), "origin {ok_origin} for Host {host_hdr} failed: {ok_resp}");
        }

        // 7. Prometheus metrics reflect recorded requests
        let metrics_resp =
            http_request(addr, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").await;
        assert!(metrics_resp.contains("200 OK"));
        assert!(metrics_resp.contains("rmatch_match_requests_total 2"));
        assert!(metrics_resp.contains("rmatch_match_batch_records_total 2"));

        server.abort();
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end auth and atomic hot-reload test exercises read/admin keys, containment, and reload swap"
    )]
    async fn bearer_auth_and_atomic_hot_reload_work() {
        let tmp = std::env::temp_dir().join(format!("rmatchd_reload_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let model = ModelSpec::default_person_kz();
        let (t1, _) = generate_synthetic_kz_dataset(20, 1);
        let r1 = run_resolution(&t1, &model, &RunOptions::default()).unwrap();
        let idx1 = Arc::new(RmatchIndex::build("v1_ds", &t1, &model, &r1.clusters, r1.blocking_stats));
        let p1 = tmp.join("idx_v1.rmatch");
        idx1.write_to_path(&p1).unwrap();

        let (t2, _) = generate_synthetic_kz_dataset(35, 2);
        let r2 = run_resolution(&t2, &model, &RunOptions::default()).unwrap();
        let idx2 = RmatchIndex::build("v2_ds", &t2, &model, &r2.clusters, r2.blocking_stats);
        let p2 = tmp.join("idx_v2.rmatch");
        idx2.write_to_path(&p2).unwrap();

        let outside_dir = std::env::temp_dir().join(format!("rmatchd_outside_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&outside_dir);
        std::fs::create_dir_all(&outside_dir).unwrap();
        let outside_file = outside_dir.join("escape.rmatch");
        idx2.write_to_path(&outside_file).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = build_router_with_options(
            idx1,
            ServiceOptions {
                index_path: Some(p1.clone()),
                snapshot_dir: Some(tmp.clone()),
                api_key: Some("read-secret-token".to_string()),
                admin_api_key: Some("admin-secret-token".to_string()),
                public_metrics: false,
                allowed_origins: vec!["https://console.example.com".to_string()],
                ..ServiceOptions::default()
            },
        );
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        // Public minimal probes remain accessible without Bearer token (and leak zero internal details)
        let hz = http_request(addr, "GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").await;
        assert!(hz.contains("200 OK") && hz.contains("\"status\":\"ok\"") && !hz.contains("v1_ds"));

        // /metrics is protected when api_key is enabled and public_metrics = false
        let metrics_unauth =
            http_request(addr, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").await;
        assert!(metrics_unauth.contains("401 Unauthorized"));

        let metrics_auth = http_request(
            addr,
            "GET /metrics HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer read-secret-token\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(metrics_auth.contains("200 OK") && metrics_auth.contains("rmatch_index_records 20"));

        // Explicit allowlisted Origin passes even with different Host
        let allow_req = "GET /v1/stats HTTP/1.1\r\nHost: internal:8090\r\nOrigin: https://console.example.com\r\nAuthorization: Bearer read-secret-token\r\nConnection: close\r\n\r\n";
        let allow_resp = http_request(addr, allow_req).await;
        assert!(allow_resp.contains("200 OK") && allow_resp.contains("v1_ds"));

        // Protected endpoint rejects missing/wrong token with 401
        let unauth = http_request(addr, "GET /v1/stats HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").await;
        assert!(unauth.contains("401 Unauthorized"));

        let wrong = http_request(
            addr,
            "GET /v1/stats HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(wrong.contains("401 Unauthorized"));

        // Read-only Bearer token is rejected with 403 Forbidden on /admin/reload
        let reload_body = serde_json::to_string(&json!({ "path": "idx_v2.rmatch" })).unwrap();
        let read_reload = format!(
            "POST /admin/reload HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer read-secret-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reload_body}",
            reload_body.len()
        );
        let read_reload_resp = http_request(addr, &read_reload).await;
        assert!(read_reload_resp.contains("403 Forbidden"), "read key must not reload: {read_reload_resp}");

        // Path traversal ('..') and absolute paths outside snapshot_dir are rejected with 403 Forbidden
        for bad_path in ["../escape.rmatch", &outside_file.display().to_string()] {
            let bad_body = serde_json::to_string(&json!({ "path": bad_path })).unwrap();
            let bad_req = format!(
                "POST /admin/reload HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer admin-secret-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{bad_body}",
                bad_body.len()
            );
            let bad_resp = http_request(addr, &bad_req).await;
            assert!(bad_resp.contains("403 Forbidden"), "path {bad_path} should be rejected: {bad_resp}");
        }

        // Valid admin Bearer token succeeds and triggers atomic hot-reload to v2_ds inside snapshot_dir
        let reload_req = format!(
            "POST /admin/reload HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer admin-secret-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reload_body}",
            reload_body.len()
        );
        let reload_resp = http_request(addr, &reload_req).await;
        assert!(reload_resp.contains("200 OK") && reload_resp.contains("\"dataset\":\"v2_ds\""));

        // Subsequent authenticated /v1/stats immediately sees v2_ds with 35 records
        let stats2 = http_request(
            addr,
            "GET /v1/stats HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer read-secret-token\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(stats2.contains("v2_ds") && stats2.contains("\"record_count\":35"));

        // Per-route body limit rejects oversized /admin/reload (> 16 KiB) with 413 Payload Too Large
        let big_body = "x".repeat(20 * 1024);
        let big_req = format!(
            "POST /admin/reload HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer admin-secret-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{big_body}",
            big_body.len()
        );
        let big_resp = http_request(addr, &big_req).await;
        assert!(big_resp.contains("413"), "oversized reload body should return 413: {big_resp}");

        // Case-insensitive Bearer scheme (RFC 9110) works
        let lower_bearer = http_request(
            addr,
            "GET /v1/stats HTTP/1.1\r\nHost: localhost\r\nAuthorization: bearer read-secret-token\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(lower_bearer.contains("200 OK"), "case-insensitive bearer must pass: {lower_bearer}");

        server.abort();
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&outside_dir);
    }

    #[tokio::test]
    #[expect(clippy::too_many_lines, reason = "end-to-end origin, auth, reload conflict, and worker pool test")]
    async fn origin_edge_cases_admin_without_key_reload_conflict_and_bare_snapshot_dir() {
        let (table, _) = generate_synthetic_kz_dataset(20, 11);
        let model = ModelSpec::default_person_kz();
        let res = run_resolution(&table, &model, &RunOptions::default()).unwrap();
        let idx = Arc::new(RmatchIndex::build("edge_srv", &table, &model, &res.clusters, res.blocking_stats));

        // 1. validate_origin_entry & canonical IPv6 / case-insensitive scheme parsing
        assert!(validate_origin_entry("HTTPS://Console.Example.COM"));
        assert!(validate_origin_entry("http://[0:0:0:0:0:0:0:1]:8090"));
        assert!(!validate_origin_entry("https://evil.example/path"));
        assert!(!validate_origin_entry("http://[not-ipv6]:8090"));
        assert!(!validate_origin_entry("ftp://example.com"));

        // 2. api_key set WITHOUT admin_api_key -> /admin/reload returns 403 Forbidden;
        //    duplicate Origin headers -> 403 Forbidden;
        //    case-insensitive HTTPS:// + expanded IPv6 Origin matches Host: [::1]:8090.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = build_router_with_options(
            Arc::clone(&idx),
            ServiceOptions {
                index_path: Some(PathBuf::from("entities.rmatch")),
                api_key: Some("read-only-token".to_string()),
                admin_api_key: None,
                allowed_origins: vec!["HTTPS://Console.Example.COM".to_string()],
                ..ServiceOptions::default()
            },
        );
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        // Explorer UI CSP hardening check
        let ui_resp = http_request(addr, "GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").await;
        assert!(ui_resp.contains("base-uri 'none'"));
        assert!(ui_resp.contains("object-src 'none'"));
        assert!(ui_resp.contains("form-action 'none'"));

        // Duplicate Origin headers MUST be rejected with 403 Forbidden
        let dup_origin_req = "GET /v1/stats HTTP/1.1\r\nHost: localhost:8090\r\nOrigin: http://localhost:8090\r\nOrigin: https://evil.example\r\nAuthorization: Bearer read-only-token\r\nConnection: close\r\n\r\n";
        let dup_resp = http_request(addr, dup_origin_req).await;
        assert!(dup_resp.contains("403 Forbidden"), "duplicate Origin must be rejected: {dup_resp}");

        // Case-insensitive HTTPS:// allowlist match
        let ci_scheme_req = "GET /v1/stats HTTP/1.1\r\nHost: internal:8090\r\nOrigin: HTTPS://CONSOLE.EXAMPLE.COM:443\r\nAuthorization: Bearer read-only-token\r\nConnection: close\r\n\r\n";
        let ci_resp = http_request(addr, ci_scheme_req).await;
        assert!(ci_resp.contains("200 OK"), "case-insensitive HTTPS Origin should match: {ci_resp}");

        // Expanded IPv6 Origin matching compressed Host: [::1]:8090
        let ipv6_req = "GET /v1/stats HTTP/1.1\r\nHost: [::1]:8090\r\nOrigin: HTTP://[0:0:0:0:0:0:0:1]:8090\r\nAuthorization: Bearer read-only-token\r\nConnection: close\r\n\r\n";
        let ipv6_resp = http_request(addr, ipv6_req).await;
        assert!(ipv6_resp.contains("200 OK"), "canonical IPv6 Origin should match Host [::1]:8090: {ipv6_resp}");

        // api_key set without admin_api_key -> /admin/reload returns 403 Forbidden even with valid read token
        let reload_req = "POST /admin/reload HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer read-only-token\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
        let reload_resp = http_request(addr, reload_req).await;
        assert!(
            reload_resp.contains("403 Forbidden"),
            "api_key without admin_api_key must disable /admin/reload with 403: {reload_resp}"
        );

        server.abort();

        // 3. Bare filename index_path defaults snapshot_dir to "." (canonicalized CWD), never None,
        //    so relative paths inside CWD pass containment (returning 400 if missing, NOT 403 "snapshot_dir not configured"),
        //    and non-existent absolute paths outside snapshot_dir return 403 Forbidden without leaking existence.
        let bare_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bare_addr = bare_listener.local_addr().unwrap();
        let bare_router = build_router_with_options(
            Arc::clone(&idx),
            ServiceOptions {
                index_path: Some(PathBuf::from("entities.rmatch")),
                snapshot_dir: None,
                ..ServiceOptions::default()
            },
        );
        let bare_server = tokio::spawn(async move {
            let _ = axum::serve(bare_listener, bare_router).await;
        });
        let rel_body = r#"{"path":"definitely_missing_local_file_xyz.rmatch"}"#;
        let rel_req = format!(
            "POST /admin/reload HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rel_body}",
            rel_body.len()
        );
        let rel_resp = http_request(bare_addr, &rel_req).await;
        assert!(
            rel_resp.contains("400 Bad Request"),
            "bare index_path should default snapshot_dir to '.' (expected 400 for missing local file, not 403): {rel_resp}"
        );
        let canon_cwd = std::fs::canonicalize(".").unwrap();
        let nonexistent_outside = std::env::temp_dir().join("rmatch_nonexistent_outside_999999.rmatch");
        if !nonexistent_outside.starts_with(&canon_cwd) {
            let out_body =
                serde_json::to_string(&json!({ "path": nonexistent_outside.display().to_string() })).unwrap();
            let out_req = format!(
                "POST /admin/reload HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{out_body}",
                out_body.len()
            );
            let out_resp = http_request(bare_addr, &out_req).await;
            assert!(
                out_resp.contains("403 Forbidden"),
                "non-existent outside path must return 403 without leaking existence: {out_resp}"
            );
        }
        bare_server.abort();

        // 4. 409 Conflict when reload_in_progress is already true
        let state = ServiceState {
            index: Arc::new(RwLock::new(Arc::clone(&idx))),
            index_path: Arc::new(RwLock::new(None)),
            snapshot_dir: Some(canon_cwd),
            verify_mode: VerifyMode::Structural,
            warm_mode: WarmMode::None,
            api_key: None,
            admin_api_key: None,
            public_metrics: false,
            allowed_origins: Arc::new(Vec::new()),
            max_batch_size: 100,
            semaphore: Arc::new(Semaphore::new(4)),
            batch_pool: Arc::new(BatchWorkerPool::new(2).unwrap()),
            reload_in_progress: Arc::new(AtomicBool::new(true)),
            metrics: Arc::new(ServiceMetrics::default()),
            #[cfg(feature = "enterprise-auth")]
            enterprise_auth: None,
        };
        let conflict_resp =
            handle_admin_reload(State(state), axum::http::Extensions::new(), "{}".to_string()).await.into_response();
        assert_eq!(conflict_resp.status(), StatusCode::CONFLICT);

        // 5. BatchWorkerPool survives a panicked job and continues serving subsequent work
        let pool = BatchWorkerPool::new(2).unwrap();
        pool.tx
            .as_ref()
            .unwrap()
            .send(Box::new(|| {
                panic!("simulated worker panic");
            }))
            .unwrap();
        let mut batch_recs = Vec::with_capacity(20);
        for i in 0..20usize {
            let rid = u32::try_from(i % table.len()).unwrap();
            batch_recs.push(table.row_map(rmatch_core::storage::RecordId(rid)));
        }
        let batch_out = pool.execute_batch(&idx, batch_recs, 3, 0.5, false).expect("pool must survive prior panic");
        assert_eq!(batch_out.len(), 20);
    }

    #[tokio::test]
    async fn service_config_admin_key_top_k_zero_openapi_and_mcp_validation() {
        // 1. ServiceConfig rejects unknown TOML fields
        let bad_toml = "bind = \"127.0.0.1:8090\"\ntypo_field = 123\n";
        assert!(ServiceConfig::from_toml_str(bad_toml).is_err());

        let (table, _) = generate_synthetic_kz_dataset(20, 99);
        let model = ModelSpec::default_person_kz();
        let res = run_resolution(&table, &model, &RunOptions::default()).unwrap();
        let idx = Arc::new(RmatchIndex::build("sec_ds", &table, &model, &res.clusters, r1_stats(&res)));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = build_router_with_options(
            Arc::clone(&idx),
            ServiceOptions {
                api_key: Some("read-key".into()),
                admin_api_key: Some("admin-key".into()),
                ..ServiceOptions::default()
            },
        );
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        // 2. Separate admin_api_key protects /admin/reload from regular read-key (returns 403 Forbidden)
        let reload_with_read = http_request(
            addr,
            "POST /admin/reload HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer read-key\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(
            reload_with_read.contains("403 Forbidden"),
            "read-only token on /admin must return 403: {reload_with_read}"
        );

        // 3. top_k == 0 returns 0 hits cleanly
        let q = table.row_map(rmatch_core::storage::RecordId(0));
        let tk0_body = serde_json::to_string(&json!({ "record": q, "top_k": 0, "min_probability": 0.0 })).unwrap();
        let tk0_req = format!(
            "POST /v1/match HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer read-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{tk0_body}",
            tk0_body.len()
        );
        let tk0_resp = http_request(addr, &tk0_req).await;
        assert!(tk0_resp.contains("200 OK") && tk0_resp.contains("\"hits\":[]"), "top_k=0 failed: {tk0_resp}");

        // 4. OpenAPI spec includes path parameter definitions
        let spec = openapi_spec();
        assert!(spec["paths"]["/v1/entity/{id}"]["get"]["parameters"].is_array());
        assert!(spec["paths"]["/v1/cluster/{id}"]["get"]["parameters"].is_array());

        // 5. MCP strict type validation and rmatch_match_batch
        let bad_type = mcp::handle_mcp_request(
            &idx,
            &json!({
                "jsonrpc": "2.0", "id": 10, "method": "tools/call",
                "params": { "name": "rmatch_match", "arguments": { "record": {"name":"A"}, "top_k": "five" } }
            }),
        )
        .unwrap();
        assert_eq!(
            bad_type["result"]["isError"].as_bool(),
            Some(true),
            "wrong MCP top_k type must return MCP tool error: {bad_type}"
        );
        assert!(bad_type["result"]["content"][0]["text"].as_str().unwrap_or("").contains("top_k"));

        let batch_mcp = mcp::handle_mcp_request(
            &idx,
            &json!({
                "jsonrpc": "2.0", "id": 11, "method": "tools/call",
                "params": { "name": "rmatch_match_batch", "arguments": { "records": [q], "top_k": 3, "group_by_cluster": true } }
            }),
        )
        .unwrap();
        assert!(batch_mcp.get("result").is_some(), "rmatch_match_batch must succeed: {batch_mcp}");

        server.abort();
    }

    fn r1_stats(res: &rmatch_core::pipeline::ResolutionOutput) -> rmatch_core::blocking::BlockingStats {
        res.blocking_stats.clone()
    }

    #[test]
    fn debug_redacts_secrets_and_config_validates_strictly() {
        let cfg = ServiceConfig {
            api_key: Some("super-secret-read-key".to_string()),
            admin_api_key: Some("super-secret-admin-key".to_string()),
            ..ServiceConfig::default()
        };
        let cfg_dbg = format!("{cfg:?}");
        assert!(!cfg_dbg.contains("super-secret-read-key"), "ServiceConfig Debug leaked api_key: {cfg_dbg}");
        assert!(!cfg_dbg.contains("super-secret-admin-key"), "ServiceConfig Debug leaked admin_api_key: {cfg_dbg}");
        assert!(cfg_dbg.contains("api_key: Some(\"[redacted]\")"), "unexpected Debug format: {cfg_dbg}");
        let cfg_none_dbg = format!("{:?}", ServiceConfig::default());
        assert!(cfg_none_dbg.contains("api_key: None"), "unexpected None Debug format: {cfg_none_dbg}");

        let opts = ServiceOptions {
            api_key: Some("opts-read-secret".to_string()),
            admin_api_key: Some("opts-admin-secret".to_string()),
            ..ServiceOptions::default()
        };
        let opts_dbg = format!("{opts:?}");
        assert!(!opts_dbg.contains("opts-read-secret"), "ServiceOptions Debug leaked api_key: {opts_dbg}");
        assert!(!opts_dbg.contains("opts-admin-secret"), "ServiceOptions Debug leaked admin_api_key: {opts_dbg}");
        assert!(opts_dbg.contains("api_key: Some(\"[redacted]\")"), "unexpected Debug format: {opts_dbg}");

        let (table, _) = generate_synthetic_kz_dataset(10, 7);
        let model = ModelSpec::default_person_kz();
        let res = run_resolution(&table, &model, &RunOptions::default()).unwrap();
        let idx = Arc::new(RmatchIndex::build("dbg_test", &table, &model, &res.clusters, res.blocking_stats));
        let state = ServiceState {
            index: Arc::new(RwLock::new(Arc::clone(&idx))),
            index_path: Arc::new(RwLock::new(None)),
            snapshot_dir: None,
            verify_mode: VerifyMode::Structural,
            warm_mode: WarmMode::None,
            api_key: Some(Arc::from("state-read-secret")),
            admin_api_key: Some(Arc::from("state-admin-secret")),
            public_metrics: false,
            allowed_origins: Arc::new(Vec::new()),
            max_batch_size: 100,
            semaphore: Arc::new(Semaphore::new(2)),
            batch_pool: Arc::new(BatchWorkerPool::inline()),
            reload_in_progress: Arc::new(AtomicBool::new(false)),
            metrics: Arc::new(ServiceMetrics::default()),
            #[cfg(feature = "enterprise-auth")]
            enterprise_auth: None,
        };
        let state_dbg = format!("{state:?}");
        assert!(!state_dbg.contains("state-read-secret"), "ServiceState Debug leaked api_key: {state_dbg}");
        assert!(!state_dbg.contains("state-admin-secret"), "ServiceState Debug leaked admin_api_key: {state_dbg}");
        assert!(state_dbg.contains("api_key: Some(\"[redacted]\")"), "unexpected Debug format: {state_dbg}");

        // BatchWorkerPool::new(1) stays inline with zero idle OS threads and still serves >=16 record batches
        let single_pool = BatchWorkerPool::new(1).unwrap();
        assert_eq!(single_pool.workers.len(), 0);
        let batch_records: Vec<_> = (0..20usize)
            .map(|i| table.row_map(rmatch_core::storage::RecordId(u32::try_from(i % table.len()).unwrap())))
            .collect();
        assert_eq!(single_pool.execute_batch(&idx, batch_records, 3, 0.5, false).unwrap().len(), 20);

        // ServiceConfig rejects unknown fields and parses typed verify_mode (including "trusted" alias)
        assert!(ServiceConfig::from_toml_str("unknown_field = 123\n").is_err());
        assert!(ServiceConfig::from_toml_str("verify_mode = \"bogus\"\n").is_err());
        let trusted = ServiceConfig::from_toml_str("verify_mode = \"trusted\"\n").unwrap();
        assert_eq!(trusted.verify_mode, VerifyMode::HeaderOnly);
        let full = ServiceConfig::from_toml_str("verify_mode = \"full\"\n").unwrap();
        assert_eq!(full.verify_mode, VerifyMode::Full);

        // Bind auth policy: loopback allowed without api_key; 0.0.0.0 / [::] rejected unless api_key or allow_unauthenticated
        let loopback: SocketAddr = "127.0.0.1:8090".parse().unwrap();
        let any_v4: SocketAddr = "0.0.0.0:8090".parse().unwrap();
        let any_v6: SocketAddr = "[::]:8090".parse().unwrap();
        assert!(check_bind_auth_policy(loopback, false, false).is_ok());
        assert!(check_bind_auth_policy(any_v4, false, false).is_err());
        assert!(check_bind_auth_policy(any_v6, false, false).is_err());
        assert!(check_bind_auth_policy(any_v4, true, false).is_ok());
        assert!(check_bind_auth_policy(any_v4, false, true).is_ok());
    }
}
