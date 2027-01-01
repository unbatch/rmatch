//! `rmatch-service`: Production HTTP/1.1 read-only real-time matching service (`rmatchd`),
//! multi-index routing (`/v1/indexes/{name}/...`), R2/S3 manifest `/admin/sync`, embedded
//! Waterfall/Cluster Explorer UI, Prometheus metrics, `OpenAPI` 3.1, atomic hot-reload,
//! constant-time Bearer token auth, and native MCP endpoint (`POST /mcp`).

#![forbid(unsafe_code)]

pub mod enterprise_auth;
pub mod mcp;
pub mod sync;

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::io;
use std::net::SocketAddr;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock, mpsc};
use std::time::{Duration, Instant};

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

/// Validate a named index identifier used in `/v1/indexes/{name}/...` routes and persisted
/// snapshot filenames (`^[a-z0-9][a-z0-9_-]{0,63}$`).
///
/// Rejects path traversal (`..`), slashes, percent encodings, uppercase letters, leading dashes or
/// underscores, and overly long identifiers.
#[must_use]
pub fn is_valid_index_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    if !(bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit()) {
        return false;
    }
    bytes[1..].iter().all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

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

/// Per-index TOML configuration entry (`[indexes.<name>]` in `rmatchd.toml`).
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndexConfig {
    pub index: PathBuf,
    #[serde(default)]
    pub snapshot_dir: Option<PathBuf>,
    #[serde(default)]
    pub verify_mode: Option<VerifyMode>,
    #[serde(default)]
    pub warm_mode: Option<WarmMode>,
    #[serde(default)]
    pub manifest_url: Option<String>,
    #[serde(default)]
    pub sync_interval_secs: Option<u64>,
}

impl fmt::Debug for IndexConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IndexConfig")
            .field("index", &self.index)
            .field("snapshot_dir", &self.snapshot_dir)
            .field("verify_mode", &self.verify_mode)
            .field("warm_mode", &self.warm_mode)
            .field("manifest_url", &self.manifest_url.as_deref().map(sync::redact_url))
            .field("sync_interval_secs", &self.sync_interval_secs)
            .finish()
    }
}

/// Declarative TOML service configuration (`rmatchd.toml`).
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "declarative server config exposes independent security and sync policy flags"
)]
pub struct ServiceConfig {
    pub index: Option<PathBuf>,
    /// Allowed root directory for `POST /admin/reload` and `/admin/sync` target files (defaults to `index.parent()` when omitted).
    #[serde(default)]
    pub snapshot_dir: Option<PathBuf>,
    /// Name of the default index served on single-index `/v1/*` and `/admin/*` routes (default `"default"`).
    #[serde(default = "default_index_name")]
    pub default_index: String,
    /// Optional named multi-index registry (`[indexes.<name>]`).
    #[serde(default)]
    pub indexes: BTreeMap<String, IndexConfig>,
    /// Optional `manifest.json` URL for R2/S3 `/admin/sync` on the default index.
    #[serde(default)]
    pub manifest_url: Option<String>,
    /// Optional background sync polling interval in seconds for the default index.
    #[serde(default)]
    pub sync_interval_secs: Option<u64>,
    /// Allow `file://` URLs during `/admin/sync` (disabled by default for security).
    #[serde(default)]
    pub allow_file_sync: bool,
    /// Allow private/loopback/link-local IP targets during HTTP(S) `/admin/sync` (disabled by default for SSRF defense).
    #[serde(default)]
    pub allow_private_sync_urls: bool,
    /// Allow plaintext `http://` URLs during `/admin/sync` instead of requiring `https://` (disabled by default).
    #[serde(default)]
    pub allow_insecure_http_sync: bool,
    /// Maximum compressed or uncompressed `RMATCH01` artifact size accepted by `/admin/sync` (default: 32 GiB).
    #[serde(default = "default_max_sync_download_bytes")]
    pub max_sync_download_bytes: u64,
    /// Optional PEM CA certificate bundle path for outbound HTTPS `/admin/sync` (falls back to `SSL_CERT_FILE`).
    #[serde(default)]
    pub sync_ca_cert_file: Option<PathBuf>,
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
            .field("default_index", &self.default_index)
            .field("indexes", &self.indexes)
            .field("manifest_url", &self.manifest_url.as_deref().map(sync::redact_url))
            .field("sync_interval_secs", &self.sync_interval_secs)
            .field("allow_file_sync", &self.allow_file_sync)
            .field("allow_private_sync_urls", &self.allow_private_sync_urls)
            .field("allow_insecure_http_sync", &self.allow_insecure_http_sync)
            .field("max_sync_download_bytes", &self.max_sync_download_bytes)
            .field("sync_ca_cert_file", &self.sync_ca_cert_file)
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

fn default_index_name() -> String {
    "default".to_string()
}

const fn default_max_sync_download_bytes() -> u64 {
    sync::DEFAULT_MAX_SYNC_DOWNLOAD_BYTES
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
            default_index: default_index_name(),
            indexes: BTreeMap::new(),
            manifest_url: None,
            sync_interval_secs: None,
            allow_file_sync: false,
            allow_private_sync_urls: false,
            allow_insecure_http_sync: false,
            max_sync_download_bytes: default_max_sync_download_bytes(),
            sync_ca_cert_file: None,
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
        let cfg: Self = toml::from_str(raw)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("invalid rmatchd.toml: {e}")))?;
        if !is_valid_index_name(&cfg.default_index) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid default_index '{}': must match ^[a-z0-9][a-z0-9_-]{{0,63}}$", cfg.default_index),
            ));
        }
        for name in cfg.indexes.keys() {
            if !is_valid_index_name(name) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid index name '{name}': must match ^[a-z0-9][a-z0-9_-]{{0,63}}$"),
                ));
            }
        }
        if cfg.max_sync_download_bytes == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "max_sync_download_bytes must be > 0"));
        }
        Ok(cfg)
    }

    /// Parse a `rmatchd.toml` configuration file (bounded to 4 MiB on a regular file).
    ///
    /// # Errors
    ///
    /// Returns an I/O error if `path` cannot be read, is not a regular file, or exceeds 4 MiB, or
    /// [`io::ErrorKind::InvalidData`] if the file is not valid `rmatchd.toml`.
    pub fn from_toml_path(path: &Path) -> io::Result<Self> {
        use std::io::Read as _;
        const MAX_CONFIG_BYTES: u64 = 4 << 20;
        let fin = std::fs::File::open(path)?;
        let meta = fin.metadata()?;
        if !meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("config path '{}' is not a regular file", path.display()),
            ));
        }
        if meta.len() > MAX_CONFIG_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("config file '{}' exceeds 4 MiB limit", path.display()),
            ));
        }
        let mut raw = String::new();
        fin.take(MAX_CONFIG_BYTES.saturating_add(1)).read_to_string(&mut raw)?;
        if (raw.len() as u64) > MAX_CONFIG_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("config file '{}' exceeds 4 MiB limit", path.display()),
            ));
        }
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

/// Additional named index slot supplied programmatically in [`ServiceOptions::extra_indexes`].
#[derive(Clone)]
pub struct ExtraIndexOptions {
    pub index: Arc<RmatchIndex>,
    pub index_path: Option<PathBuf>,
    pub snapshot_dir: Option<PathBuf>,
    pub verify_mode: VerifyMode,
    pub warm_mode: WarmMode,
    pub manifest_url: Option<String>,
    pub sync_interval: Option<Duration>,
}

impl fmt::Debug for ExtraIndexOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExtraIndexOptions")
            .field("index_path", &self.index_path)
            .field("snapshot_dir", &self.snapshot_dir)
            .field("verify_mode", &self.verify_mode)
            .field("warm_mode", &self.warm_mode)
            .field("manifest_url", &self.manifest_url.as_deref().map(sync::redact_url))
            .field("sync_interval", &self.sync_interval)
            .finish_non_exhaustive()
    }
}

/// Runtime options passed to [`build_router_with_options`] and [`try_build_router_with_options`].
#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "runtime server options expose independent security and sync policy switches"
)]
pub struct ServiceOptions {
    pub index_path: Option<PathBuf>,
    pub snapshot_dir: Option<PathBuf>,
    /// Name of the default index mounted at `/v1/*` and `/v1/indexes/{default_index}/*` (default `"default"`).
    pub default_index: String,
    /// Additional named indexes mounted under `/v1/indexes/{name}/*`.
    pub extra_indexes: BTreeMap<String, ExtraIndexOptions>,
    /// Optional `manifest.json` URL for R2/S3 `/admin/sync` on the default index.
    pub manifest_url: Option<String>,
    /// Optional background sync polling interval for the default index.
    pub sync_interval: Option<Duration>,
    /// Allow `file://` URLs during `/admin/sync` (default `false`).
    pub allow_file_sync: bool,
    /// Allow private/loopback/link-local IP targets during HTTP(S) `/admin/sync` (default `false`).
    pub allow_private_sync_urls: bool,
    /// Allow plaintext `http://` sync URLs instead of requiring `https://` (default `false`).
    pub allow_insecure_http_sync: bool,
    /// Maximum compressed or uncompressed artifact size accepted by `/admin/sync`.
    pub max_sync_download_bytes: u64,
    /// Optional PEM CA certificate bundle path for outbound HTTPS `/admin/sync`.
    pub sync_ca_cert_file: Option<PathBuf>,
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
            .field("default_index", &self.default_index)
            .field("extra_indexes", &self.extra_indexes)
            .field("manifest_url", &self.manifest_url.as_deref().map(sync::redact_url))
            .field("sync_interval", &self.sync_interval)
            .field("allow_file_sync", &self.allow_file_sync)
            .field("allow_private_sync_urls", &self.allow_private_sync_urls)
            .field("allow_insecure_http_sync", &self.allow_insecure_http_sync)
            .field("max_sync_download_bytes", &self.max_sync_download_bytes)
            .field("sync_ca_cert_file", &self.sync_ca_cert_file)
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
            default_index: default_index_name(),
            extra_indexes: BTreeMap::new(),
            manifest_url: None,
            sync_interval: None,
            allow_file_sync: false,
            allow_private_sync_urls: false,
            allow_insecure_http_sync: false,
            max_sync_download_bytes: default_max_sync_download_bytes(),
            sync_ca_cert_file: None,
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

    fn render_prometheus(&self, indexes: &BTreeMap<String, Arc<IndexSlot>>) -> String {
        let mut total_records = 0u64;
        let mut total_clusters = 0u64;
        let mut total_mapped_bytes = 0u64;
        for slot in indexes.values() {
            let idx = slot.active_index();
            total_records = total_records.saturating_add(u64::from(idx.provenance.record_count));
            total_clusters = total_clusters.saturating_add(u64::from(idx.provenance.cluster_count));
            total_mapped_bytes = total_mapped_bytes.saturating_add(idx.provenance.mapped_bytes as u64);
        }
        let mut s = String::with_capacity(2048);
        let _ = writeln!(s, "# HELP rmatch_index_records Total records across active RMATCH01 indexes.");
        let _ = writeln!(s, "# TYPE rmatch_index_records gauge");
        let _ = writeln!(s, "rmatch_index_records {total_records}");
        let _ =
            writeln!(s, "# HELP rmatch_index_clusters Total resolved entity clusters across active RMATCH01 indexes.");
        let _ = writeln!(s, "# TYPE rmatch_index_clusters gauge");
        let _ = writeln!(s, "rmatch_index_clusters {total_clusters}");
        let _ = writeln!(s, "# HELP rmatch_index_mapped_bytes Total size of mapped RMATCH01 files in bytes.");
        let _ = writeln!(s, "# TYPE rmatch_index_mapped_bytes gauge");
        let _ = writeln!(s, "rmatch_index_mapped_bytes {total_mapped_bytes}");
        let _ = writeln!(s, "# HELP rmatch_indexes_configured Number of named RMATCH01 indexes loaded.");
        let _ = writeln!(s, "# TYPE rmatch_indexes_configured gauge");
        let _ = writeln!(s, "rmatch_indexes_configured {}", indexes.len());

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

/// Per-index runtime slot owning its active `RMATCH01` mapping, reload/sync serialization lock,
/// `snapshot_dir` containment root, and live [`sync::SyncStatus`].
pub struct IndexSlot {
    pub name: String,
    index: RwLock<Arc<RmatchIndex>>,
    index_path: RwLock<Option<PathBuf>>,
    pub snapshot_dir: Option<PathBuf>,
    pub verify_mode: VerifyMode,
    pub warm_mode: WarmMode,
    pub manifest_url: Option<String>,
    pub sync_interval: Option<Duration>,
    reload_in_progress: AtomicBool,
    sync_status: RwLock<sync::SyncStatus>,
    synced_files: Mutex<Vec<PathBuf>>,
}

impl fmt::Debug for IndexSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IndexSlot")
            .field("name", &self.name)
            .field("index_path", &self.index_path)
            .field("snapshot_dir", &self.snapshot_dir)
            .field("verify_mode", &self.verify_mode)
            .field("warm_mode", &self.warm_mode)
            .field("manifest_url", &self.manifest_url.as_deref().map(sync::redact_url))
            .field("sync_interval", &self.sync_interval)
            .field("reload_in_progress", &self.reload_in_progress)
            .finish_non_exhaustive()
    }
}

impl IndexSlot {
    fn new(name: String, opts: ExtraIndexOptions) -> Arc<Self> {
        let resolved_snap_dir = opts
            .snapshot_dir
            .or_else(|| {
                opts.index_path
                    .as_deref()
                    .and_then(Path::parent)
                    .map(|p| if p.as_os_str().is_empty() { PathBuf::from(".") } else { p.to_path_buf() })
            })
            .map(|d| std::fs::canonicalize(&d).unwrap_or(d));
        if let Some(ref d) = resolved_snap_dir {
            sync::sweep_stale_temps(d);
        }
        let initial_sync = sync::SyncStatus::initial(opts.manifest_url.clone(), opts.sync_interval);
        Arc::new(Self {
            name,
            index: RwLock::new(opts.index),
            index_path: RwLock::new(opts.index_path),
            snapshot_dir: resolved_snap_dir,
            verify_mode: opts.verify_mode,
            warm_mode: opts.warm_mode,
            manifest_url: opts.manifest_url,
            sync_interval: opts.sync_interval,
            reload_in_progress: AtomicBool::new(false),
            sync_status: RwLock::new(initial_sync),
            synced_files: Mutex::new(Vec::new()),
        })
    }

    #[must_use]
    pub fn active_index(&self) -> Arc<RmatchIndex> {
        Arc::clone(&self.index.read().unwrap_or_else(PoisonError::into_inner))
    }

    #[must_use]
    pub fn current_path(&self) -> Option<PathBuf> {
        self.index_path.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    pub(crate) fn swap_index(&self, new_idx: Arc<RmatchIndex>, new_path: PathBuf) -> Arc<RmatchIndex> {
        let old = {
            let mut guard = self.index.write().unwrap_or_else(PoisonError::into_inner);
            std::mem::replace(&mut *guard, new_idx)
        };
        {
            let mut p_guard = self.index_path.write().unwrap_or_else(PoisonError::into_inner);
            *p_guard = Some(new_path);
        }
        old
    }

    /// Clear cached sync digests after a manual `/admin/reload` so a subsequent `/admin/sync`
    /// hashes the actual live index instead of falsely skipping against a stale pre-reload digest.
    pub(crate) fn clear_sync_digests_on_manual_reload(&self) {
        let mut st = self.sync_status.write().unwrap_or_else(PoisonError::into_inner);
        st.current_sha256 = None;
        st.current_artifact_sha256 = None;
        st.state = "idle".to_string();
    }

    pub(crate) fn try_begin_reload(&self) -> bool {
        self.reload_in_progress.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_ok()
    }

    pub(crate) fn finish_reload(&self) {
        self.reload_in_progress.store(false, Ordering::Release);
    }

    #[must_use]
    pub fn sync_status(&self) -> sync::SyncStatus {
        self.sync_status.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    pub(crate) fn set_initial_sha256_if_unset(&self, sha256: String) -> sync::SyncStatus {
        let mut st = self.sync_status.write().unwrap_or_else(PoisonError::into_inner);
        if st.current_sha256.is_none() {
            st.current_sha256 = Some(sha256);
        }
        st.clone()
    }

    pub(crate) fn record_sync_up_to_date(&self, safe_url: &str, checked_at: i64) -> sync::SyncStatus {
        let mut st = self.sync_status.write().unwrap_or_else(PoisonError::into_inner);
        st.manifest_url = Some(sync::redact_url(safe_url));
        st.state = "up_to_date".to_string();
        st.last_checked_at = Some(checked_at);
        st.last_error = None;
        st.clone()
    }

    pub(crate) fn record_sync_error(&self, safe_url: &str, checked_at: i64, err: &str) {
        let mut st = self.sync_status.write().unwrap_or_else(PoisonError::into_inner);
        st.manifest_url = Some(sync::redact_url(safe_url));
        st.state = "error".to_string();
        st.last_checked_at = Some(checked_at);
        st.last_error = Some(err.to_string());
    }

    pub(crate) fn record_sync_success(
        &self,
        safe_url: &str,
        checked_at: i64,
        synced_at: i64,
        uncompressed_sha: String,
        artifact_sha: String,
        live_path: PathBuf,
    ) -> (sync::SyncStatus, Vec<PathBuf>) {
        let status = {
            let mut st = self.sync_status.write().unwrap_or_else(PoisonError::into_inner);
            st.manifest_url = Some(sync::redact_url(safe_url));
            st.state = "synced".to_string();
            st.current_sha256 = Some(uncompressed_sha);
            st.current_artifact_sha256 = Some(artifact_sha);
            st.last_checked_at = Some(checked_at);
            st.last_synced_at = Some(synced_at);
            st.last_error = None;
            st.sync_count = st.sync_count.saturating_add(1);
            st.clone()
        };
        let superseded = {
            let mut tracked = self.synced_files.lock().unwrap_or_else(PoisonError::into_inner);
            let old: Vec<PathBuf> = tracked.iter().filter(|p| **p != live_path).cloned().collect();
            if !tracked.contains(&live_path) {
                tracked.push(live_path);
            }
            old
        };
        (status, superseded)
    }

    pub(crate) fn mark_superseded_removed(&self, removed: &[PathBuf]) {
        let mut tracked = self.synced_files.lock().unwrap_or_else(PoisonError::into_inner);
        tracked.retain(|p| !removed.contains(p));
    }
}

/// Shared service state wrapping one or more atomically hot-reloadable zero-copy `RMATCH01` indexes.
#[derive(Clone)]
pub struct ServiceState {
    pub default_index: String,
    pub indexes: Arc<BTreeMap<String, Arc<IndexSlot>>>,
    pub api_key: Option<Arc<str>>,
    pub admin_api_key: Option<Arc<str>>,
    pub public_metrics: bool,
    allowed_origins: Arc<Vec<ParsedOrigin>>,
    pub max_batch_size: usize,
    pub semaphore: Arc<Semaphore>,
    batch_pool: Arc<BatchWorkerPool>,
    pub metrics: Arc<ServiceMetrics>,
    pub(crate) sync_client: Result<reqwest::Client, String>,
    pub(crate) sync_policy: sync::SyncPolicy,
    #[cfg(feature = "enterprise-auth")]
    pub enterprise_auth: Option<Arc<enterprise_auth::RmatchAuthRuntime>>,
}

impl fmt::Debug for ServiceState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("ServiceState");
        s.field("default_index", &self.default_index)
            .field("indexes", &self.indexes)
            .field("api_key", &redacted_opt(self.api_key.as_ref()))
            .field("admin_api_key", &redacted_opt(self.admin_api_key.as_ref()))
            .field("public_metrics", &self.public_metrics)
            .field("allowed_origins", &self.allowed_origins)
            .field("max_batch_size", &self.max_batch_size)
            .field("batch_pool", &self.batch_pool)
            .field("sync_policy", &self.sync_policy)
            .field("metrics", &self.metrics);
        #[cfg(feature = "enterprise-auth")]
        s.field("enterprise_auth", &self.enterprise_auth);
        s.finish_non_exhaustive()
    }
}

impl ServiceState {
    fn default_slot(&self) -> Option<Arc<IndexSlot>> {
        self.indexes.get(&self.default_index).or_else(|| self.indexes.values().next()).cloned()
    }

    fn resolve_slot(&self, name: Option<&str>) -> Result<Arc<IndexSlot>, Response> {
        match name {
            None => self.default_slot().ok_or_else(|| {
                (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": "no default index loaded" }))).into_response()
            }),
            Some(raw) => {
                if !is_valid_index_name(raw) {
                    return Err((
                        StatusCode::BAD_REQUEST,
                        Json(json!({ "error": "invalid index name: must match ^[a-z0-9][a-z0-9_-]{0,63}$" })),
                    )
                        .into_response());
                }
                self.indexes.get(raw).cloned().ok_or_else(|| {
                    (StatusCode::NOT_FOUND, Json(json!({ "error": format!("index '{raw}' not found") })))
                        .into_response()
                })
            }
        }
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
/// prefer [`try_build_router_with_options`] when startup should fail fast on invalid config,
/// CA bundle, or thread spawn errors.
pub fn build_router_with_options(index: Arc<RmatchIndex>, opts: ServiceOptions) -> Router {
    let cpus = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    let default_permits = cpus.saturating_mul(2).clamp(4, 64);
    let permits = opts.max_concurrency.unwrap_or(default_permits).clamp(1, 256);
    let batch_threads = cpus.min(8).min(permits).max(1);
    let batch_pool = BatchWorkerPool::new(batch_threads).unwrap_or_else(|_| BatchWorkerPool::inline());
    let fallback_policy = sync::SyncPolicy {
        allow_file_sync: opts.allow_file_sync,
        allow_private_sync_urls: opts.allow_private_sync_urls,
        allow_insecure_http_sync: opts.allow_insecure_http_sync,
        max_sync_download_bytes: opts.max_sync_download_bytes,
        ca_cert_file: opts.sync_ca_cert_file.clone(),
    };
    let sync_client = sync::build_http_client(&fallback_policy);
    build_router_inner(index, opts, permits, batch_pool, sync_client).0
}

/// Fallible counterpart to [`build_router_with_options`] that validates index names, custom CA
/// bundles, and OS worker-pool creation.
///
/// # Errors
///
/// Returns an I/O error if any index name is invalid, the sync CA certificate bundle cannot be
/// loaded, or spawning the batch worker pool threads fails.
pub fn try_build_router_with_options(index: Arc<RmatchIndex>, opts: ServiceOptions) -> io::Result<Router> {
    try_build_service(index, opts).map(|(router, _state)| router)
}

/// Fallible builder returning both the Axum [`Router`] and [`ServiceState`] (allowing `rmatchd`
/// to spawn background periodic `/admin/sync` watchers).
///
/// # Errors
///
/// Returns an I/O error if any index name fails [`is_valid_index_name`], the sync HTTP client /
/// `SSL_CERT_FILE` CA bundle fails to initialize, or worker thread spawning fails.
pub fn try_build_service(index: Arc<RmatchIndex>, opts: ServiceOptions) -> io::Result<(Router, ServiceState)> {
    if !is_valid_index_name(&opts.default_index) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid default_index '{}': must match ^[a-z0-9][a-z0-9_-]{{0,63}}$", opts.default_index),
        ));
    }
    for name in opts.extra_indexes.keys() {
        if !is_valid_index_name(name) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid index name '{name}': must match ^[a-z0-9][a-z0-9_-]{{0,63}}$"),
            ));
        }
    }
    let sync_policy = sync::SyncPolicy {
        allow_file_sync: opts.allow_file_sync,
        allow_private_sync_urls: opts.allow_private_sync_urls,
        allow_insecure_http_sync: opts.allow_insecure_http_sync,
        max_sync_download_bytes: opts.max_sync_download_bytes,
        ca_cert_file: opts.sync_ca_cert_file.clone(),
    };
    let sync_client =
        sync::build_http_client(&sync_policy).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;

    let cpus = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    let default_permits = cpus.saturating_mul(2).clamp(4, 64);
    let permits = opts.max_concurrency.unwrap_or(default_permits).clamp(1, 256);
    let batch_threads = cpus.min(8).min(permits).max(1);
    let batch_pool = BatchWorkerPool::new(batch_threads)?;
    Ok(build_router_inner(index, opts, permits, batch_pool, Ok(sync_client)))
}

#[expect(clippy::too_many_lines, reason = "router assembly registers all single-index and multi-index routes")]
fn build_router_inner(
    index: Arc<RmatchIndex>,
    opts: ServiceOptions,
    permits: usize,
    batch_pool: BatchWorkerPool,
    sync_client: Result<reqwest::Client, String>,
) -> (Router, ServiceState) {
    let api_key: Option<Arc<str>> = opts.api_key.filter(|k| !k.trim().is_empty()).map(Arc::from);
    let admin_api_key: Option<Arc<str>> = opts.admin_api_key.filter(|k| !k.trim().is_empty()).map(Arc::from);
    let allowed_origins =
        Arc::new(opts.allowed_origins.iter().filter_map(|raw| parse_origin(raw.trim())).collect::<Vec<_>>());
    let default_name = if is_valid_index_name(&opts.default_index) { opts.default_index } else { default_index_name() };
    let mut indexes = BTreeMap::new();
    let default_slot = IndexSlot::new(
        default_name.clone(),
        ExtraIndexOptions {
            index,
            index_path: opts.index_path,
            snapshot_dir: opts.snapshot_dir,
            verify_mode: opts.verify_mode,
            warm_mode: opts.warm_mode,
            manifest_url: opts.manifest_url,
            sync_interval: opts.sync_interval,
        },
    );
    indexes.insert(default_name.clone(), default_slot);
    for (name, extra) in opts.extra_indexes {
        if !is_valid_index_name(&name) || indexes.contains_key(&name) {
            continue;
        }
        let slot = IndexSlot::new(name.clone(), extra);
        indexes.insert(name, slot);
    }

    let sync_policy = sync::SyncPolicy {
        allow_file_sync: opts.allow_file_sync,
        allow_private_sync_urls: opts.allow_private_sync_urls,
        allow_insecure_http_sync: opts.allow_insecure_http_sync,
        max_sync_download_bytes: opts.max_sync_download_bytes,
        ca_cert_file: opts.sync_ca_cert_file,
    };

    #[cfg(feature = "enterprise-auth")]
    let enterprise_auth = opts.enterprise_auth;
    let state = ServiceState {
        default_index: default_name,
        indexes: Arc::new(indexes),
        api_key,
        admin_api_key,
        public_metrics: opts.public_metrics,
        allowed_origins,
        max_batch_size: opts.max_batch_size.max(1),
        semaphore: Arc::new(Semaphore::new(permits)),
        batch_pool: Arc::new(batch_pool),
        metrics: Arc::new(ServiceMetrics::default()),
        sync_client,
        sync_policy,
        #[cfg(feature = "enterprise-auth")]
        enterprise_auth: enterprise_auth.clone(),
    };
    let app = Router::new()
        .route("/", get(handle_explorer))
        .route("/healthz", get(handle_healthz))
        .route("/readyz", get(handle_readyz))
        .route("/metrics", get(handle_metrics))
        .route("/openapi.json", get(handle_openapi))
        // Single-index default routes (100% backward-compatible)
        .route("/v1/stats", get(handle_stats))
        .route("/v1/match", post(handle_match).layer(DefaultBodyLimit::max(LIMIT_SINGLE_JSON_BYTES)))
        .route("/v1/match/batch", post(handle_match_batch).layer(DefaultBodyLimit::max(LIMIT_BATCH_JSON_BYTES)))
        .route("/v1/explain", post(handle_explain).layer(DefaultBodyLimit::max(LIMIT_SINGLE_JSON_BYTES)))
        .route("/v1/entity/{id}", get(handle_get_entity))
        .route("/v1/cluster/{id}", get(handle_get_cluster))
        .route("/v1/clusters", get(handle_list_clusters))
        .route("/admin/reload", post(handle_admin_reload).layer(DefaultBodyLimit::max(LIMIT_RELOAD_BYTES)))
        .route(
            "/admin/sync",
            get(handle_admin_sync_get).post(handle_admin_sync_post).layer(DefaultBodyLimit::max(LIMIT_RELOAD_BYTES)),
        )
        // Multi-index v1 namespace
        .route("/v1/indexes", get(handle_list_indexes))
        .route("/v1/indexes/{name}/stats", get(handle_stats_named))
        .route(
            "/v1/indexes/{name}/match",
            post(handle_match_named).layer(DefaultBodyLimit::max(LIMIT_SINGLE_JSON_BYTES)),
        )
        .route(
            "/v1/indexes/{name}/match/batch",
            post(handle_match_batch_named).layer(DefaultBodyLimit::max(LIMIT_BATCH_JSON_BYTES)),
        )
        .route(
            "/v1/indexes/{name}/explain",
            post(handle_explain_named).layer(DefaultBodyLimit::max(LIMIT_SINGLE_JSON_BYTES)),
        )
        .route("/v1/indexes/{name}/entity/{id}", get(handle_get_entity_named))
        .route("/v1/indexes/{name}/cluster/{id}", get(handle_get_cluster_named))
        .route("/v1/indexes/{name}/clusters", get(handle_list_clusters_named))
        .route(
            "/v1/indexes/{name}/admin/reload",
            post(handle_admin_reload_named).layer(DefaultBodyLimit::max(LIMIT_RELOAD_BYTES)),
        )
        .route(
            "/v1/indexes/{name}/admin/sync",
            get(handle_admin_sync_get_named)
                .post(handle_admin_sync_post_named)
                .layer(DefaultBodyLimit::max(LIMIT_RELOAD_BYTES)),
        )
        .route("/mcp", post(handle_mcp).layer(DefaultBodyLimit::max(LIMIT_MCP_BYTES)))
        .layer(middleware::from_fn_with_state(state.clone(), auth_and_metrics_middleware))
        .layer(middleware::from_fn_with_state(state.clone(), validate_origin_middleware))
        .with_state(state.clone());
    #[cfg(feature = "enterprise-auth")]
    let app = if let Some(rt) = enterprise_auth { rt.mount_routes(app) } else { app };
    (app, state)
}

/// Constant-time byte-slice comparison (fixed minimum iterations + `black_box` to avoid length-knee leaks).
pub(crate) fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = std::hint::black_box(a.len() ^ b.len());
    let span = a.len().max(b.len()).max(64);
    for i in 0..span {
        let ba = if i < a.len() { a[i] } else { 0 };
        let bb = if i < b.len() { b[i] } else { 0 };
        diff |= usize::from(std::hint::black_box(ba ^ bb));
    }
    std::hint::black_box(diff) == 0
}

fn is_admin_route(path: &str) -> bool {
    if path == "/admin" || path.starts_with("/admin/") {
        return true;
    }
    if let Some(rest) = path.strip_prefix("/v1/indexes/")
        && let Some((_, after_name)) = rest.split_once('/')
    {
        return after_name == "admin" || after_name.starts_with("admin/");
    }
    false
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
    let is_admin_path = is_admin_route(&path);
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

async fn run_blocking_on_slot<T, F>(st: &ServiceState, slot: &Arc<IndexSlot>, f: F) -> Result<T, Response>
where
    T: Send + 'static,
    F: FnOnce(Arc<RmatchIndex>) -> T + Send + 'static,
{
    let Ok(permit) = Arc::clone(&st.semaphore).acquire_owned().await else {
        return Err((StatusCode::SERVICE_UNAVAILABLE, Json(json!({ "error": "server shutting down" }))).into_response());
    };
    let idx = slot.active_index();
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
    let body = st.metrics.render_prometheus(&st.indexes);
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")], body)
}

async fn handle_openapi() -> Json<Value> {
    Json(openapi_spec())
}

async fn handle_list_indexes(State(st): State<ServiceState>) -> impl IntoResponse {
    let mut list = Vec::with_capacity(st.indexes.len());
    for (name, slot) in st.indexes.iter() {
        let idx = slot.active_index();
        let sync = slot.sync_status();
        list.push(json!({
            "name": name,
            "default": name == &st.default_index,
            "dataset": idx.provenance.dataset,
            "record_count": idx.record_count(),
            "cluster_count": idx.cluster_count(),
            "mapped_bytes": idx.provenance.mapped_bytes,
            "model_name": idx.model.name,
            "sync_state": sync.state,
            "last_synced_at": sync.last_synced_at,
            "sync_count": sync.sync_count,
        }));
    }
    Json(json!({
        "default_index": st.default_index,
        "count": list.len(),
        "indexes": list,
    }))
}

async fn handle_stats(State(st): State<ServiceState>) -> Response {
    handle_stats_impl(&st, None)
}

async fn handle_stats_named(State(st): State<ServiceState>, AxumPath(name): AxumPath<String>) -> Response {
    handle_stats_impl(&st, Some(&name))
}

fn handle_stats_impl(st: &ServiceState, index_name: Option<&str>) -> Response {
    let slot = match st.resolve_slot(index_name) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let idx = slot.active_index();
    Json(json!({
        "index": slot.name,
        "provenance": idx.provenance,
        "model": idx.model,
        "columns": idx.column_names,
        "sources": idx.source_names,
        "metadata": idx.metadata,
    }))
    .into_response()
}

async fn handle_match(State(st): State<ServiceState>, Json(req): Json<MatchRequest>) -> Response {
    handle_match_impl(st, None, req).await
}

async fn handle_match_named(
    State(st): State<ServiceState>,
    AxumPath(name): AxumPath<String>,
    Json(req): Json<MatchRequest>,
) -> Response {
    handle_match_impl(st, Some(name), req).await
}

async fn handle_match_impl(st: ServiceState, index_name: Option<String>, req: MatchRequest) -> Response {
    st.metrics.match_requests_total.fetch_add(1, Ordering::Relaxed);
    let slot = match st.resolve_slot(index_name.as_deref()) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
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
    let resp = match run_blocking_on_slot(&st, &slot, move |idx| {
        idx.match_record_grouped(&record, top_k, min_prob, group_by_cluster)
    })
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

async fn handle_match_batch(State(st): State<ServiceState>, Json(req): Json<MatchBatchRequest>) -> Response {
    handle_match_batch_impl(st, None, req).await
}

async fn handle_match_batch_named(
    State(st): State<ServiceState>,
    AxumPath(name): AxumPath<String>,
    Json(req): Json<MatchBatchRequest>,
) -> Response {
    handle_match_batch_impl(st, Some(name), req).await
}

async fn handle_match_batch_impl(st: ServiceState, index_name: Option<String>, req: MatchBatchRequest) -> Response {
    st.metrics.match_batch_requests_total.fetch_add(1, Ordering::Relaxed);
    let slot = match st.resolve_slot(index_name.as_deref()) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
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
    let results = match run_blocking_on_slot(&st, &slot, move |idx| {
        pool.execute_batch(&idx, parsed_records, top_k, min_prob, group_by_cluster)
    })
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

async fn handle_explain(State(st): State<ServiceState>, Json(req): Json<ExplainRequest>) -> Response {
    handle_explain_impl(st, None, req).await
}

async fn handle_explain_named(
    State(st): State<ServiceState>,
    AxumPath(name): AxumPath<String>,
    Json(req): Json<ExplainRequest>,
) -> Response {
    handle_explain_impl(st, Some(name), req).await
}

async fn handle_explain_impl(st: ServiceState, index_name: Option<String>, req: ExplainRequest) -> Response {
    st.metrics.explain_requests_total.fetch_add(1, Ordering::Relaxed);
    let slot = match st.resolve_slot(index_name.as_deref()) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    if let (Some(l), Some(r)) = (req.left_id, req.right_id) {
        let res = match run_blocking_on_slot(&st, &slot, move |idx| {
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
        let expl = match run_blocking_on_slot(&st, &slot, move |idx| {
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

async fn handle_get_entity(State(st): State<ServiceState>, AxumPath(id): AxumPath<String>) -> Response {
    handle_get_entity_impl(st, None, id).await
}

async fn handle_get_entity_named(
    State(st): State<ServiceState>,
    AxumPath((name, id)): AxumPath<(String, String)>,
) -> Response {
    handle_get_entity_impl(st, Some(name), id).await
}

async fn handle_get_entity_impl(st: ServiceState, index_name: Option<String>, id: String) -> Response {
    let slot = match st.resolve_slot(index_name.as_deref()) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let res = match run_blocking_on_slot(&st, &slot, move |idx| {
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

async fn handle_get_cluster(State(st): State<ServiceState>, AxumPath(id): AxumPath<u32>) -> Response {
    handle_get_cluster_impl(st, None, id).await
}

async fn handle_get_cluster_named(
    State(st): State<ServiceState>,
    AxumPath((name, id)): AxumPath<(String, u32)>,
) -> Response {
    handle_get_cluster_impl(st, Some(name), id).await
}

async fn handle_get_cluster_impl(st: ServiceState, index_name: Option<String>, id: u32) -> Response {
    let slot = match st.resolve_slot(index_name.as_deref()) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let view = match run_blocking_on_slot(&st, &slot, move |idx| idx.get_cluster(ClusterId(id))).await {
        Ok(v) => v,
        Err(err_resp) => return err_resp,
    };
    match view {
        Some(view) => (StatusCode::OK, Json(json!(view))).into_response(),
        None => (StatusCode::NOT_FOUND, Json(json!({ "error": format!("cluster {id} not found") }))).into_response(),
    }
}

async fn handle_list_clusters(State(st): State<ServiceState>, Query(q): Query<ClustersQuery>) -> Response {
    handle_list_clusters_impl(st, None, q).await
}

async fn handle_list_clusters_named(
    State(st): State<ServiceState>,
    AxumPath(name): AxumPath<String>,
    Query(q): Query<ClustersQuery>,
) -> Response {
    handle_list_clusters_impl(st, Some(name), q).await
}

async fn handle_list_clusters_impl(st: ServiceState, index_name: Option<String>, q: ClustersQuery) -> Response {
    let slot = match st.resolve_slot(index_name.as_deref()) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let limit = q.limit.clamp(1, 200);
    let min_size = q.min_size.max(1);
    let clusters = match run_blocking_on_slot(&st, &slot, move |idx| idx.top_clusters(limit, min_size)).await {
        Ok(c) => c,
        Err(err_resp) => return err_resp,
    };
    (StatusCode::OK, Json(json!({ "count": clusters.len(), "clusters": clusters }))).into_response()
}

struct SlotReloadGuard {
    slot: Arc<IndexSlot>,
}

impl Drop for SlotReloadGuard {
    fn drop(&mut self) {
        self.slot.finish_reload();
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

#[cfg(feature = "enterprise-auth")]
fn enforce_handler_admin_defense(extensions: &axum::http::Extensions) -> Result<(), Response> {
    if let Some(id) = extensions.get::<enterprise_auth::ResolvedRmatchIdentity>()
        && !id.is_admin
    {
        return Err((StatusCode::FORBIDDEN, Json(json!({ "error": "admin privileges required" }))).into_response());
    }
    Ok(())
}

async fn handle_admin_reload(
    State(st): State<ServiceState>,
    extensions: axum::http::Extensions,
    body: String,
) -> Response {
    handle_admin_reload_impl(st, None, extensions, body).await
}

async fn handle_admin_reload_named(
    State(st): State<ServiceState>,
    AxumPath(name): AxumPath<String>,
    extensions: axum::http::Extensions,
    body: String,
) -> Response {
    handle_admin_reload_impl(st, Some(name), extensions, body).await
}

async fn handle_admin_reload_impl(
    st: ServiceState,
    index_name: Option<String>,
    #[cfg_attr(
        not(feature = "enterprise-auth"),
        expect(unused_variables, reason = "extensions used only when enterprise-auth audit is enabled")
    )]
    extensions: axum::http::Extensions,
    body: String,
) -> Response {
    #[cfg(feature = "enterprise-auth")]
    if let Err(resp) = enforce_handler_admin_defense(&extensions) {
        return resp;
    }

    let slot = match st.resolve_slot(index_name.as_deref()) {
        Ok(s) => s,
        Err(resp) => return resp,
    };

    if !slot.try_begin_reload() {
        return (StatusCode::CONFLICT, Json(json!({ "error": "another reload is already in progress" })))
            .into_response();
    }
    let reload_guard = SlotReloadGuard { slot: Arc::clone(&slot) };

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
    let slot_c = Arc::clone(&slot);
    let req_path = req.path;
    let t0 = Instant::now();
    // Move `reload_guard`, `validate_reload_path` (sync FS canonicalize), index open/warm, and the atomic
    // state swap INSIDE `spawn_blocking` so client disconnect/timeout cannot release `reload_in_progress`
    // while a reload is still executing and sync FS calls never block a Tokio async worker thread.
    let outcome =
        tokio::task::spawn_blocking(move || -> Result<(PathBuf, Arc<RmatchIndex>, u64), (StatusCode, String)> {
            let _reload_guard = reload_guard;
            let current_path = slot_c.current_path();
            let target_path = validate_reload_path(req_path.as_deref(), current_path, slot_c.snapshot_dir.as_deref())?;
            let idx = RmatchIndex::open(&target_path, slot_c.verify_mode)
                .map_err(|e| (StatusCode::BAD_REQUEST, format!("failed to open {}: {e}", target_path.display())))?;
            slot_c.warm_mode.apply(&idx);
            let new_idx = Arc::new(idx);
            let old = slot_c.swap_index(Arc::clone(&new_idx), target_path.clone());
            slot_c.clear_sync_digests_on_manual_reload();
            drop(old);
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
        let detail =
            format!("reloaded index={} path={} (records={})", slot.name, target_path.display(), new_idx.record_count());
        rt.audit_admin_reload(id, true, &detail, peer_ip).await;
    }

    (
        StatusCode::OK,
        Json(json!({
            "status": "reloaded",
            "index": slot.name,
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

async fn handle_admin_sync_get(State(st): State<ServiceState>, extensions: axum::http::Extensions) -> Response {
    handle_admin_sync_get_impl(&st, None, &extensions)
}

async fn handle_admin_sync_get_named(
    State(st): State<ServiceState>,
    AxumPath(name): AxumPath<String>,
    extensions: axum::http::Extensions,
) -> Response {
    handle_admin_sync_get_impl(&st, Some(&name), &extensions)
}

fn handle_admin_sync_get_impl(
    st: &ServiceState,
    index_name: Option<&str>,
    #[cfg_attr(
        not(feature = "enterprise-auth"),
        expect(unused_variables, reason = "extensions used only when enterprise-auth defense check is enabled")
    )]
    extensions: &axum::http::Extensions,
) -> Response {
    #[cfg(feature = "enterprise-auth")]
    if let Err(resp) = enforce_handler_admin_defense(extensions) {
        return resp;
    }
    let slot = match st.resolve_slot(index_name) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    (StatusCode::OK, Json(slot.sync_status())).into_response()
}

async fn handle_admin_sync_post(
    State(st): State<ServiceState>,
    extensions: axum::http::Extensions,
    body: String,
) -> Response {
    handle_admin_sync_post_impl(st, None, extensions, body).await
}

async fn handle_admin_sync_post_named(
    State(st): State<ServiceState>,
    AxumPath(name): AxumPath<String>,
    extensions: axum::http::Extensions,
    body: String,
) -> Response {
    handle_admin_sync_post_impl(st, Some(name), extensions, body).await
}

async fn handle_admin_sync_post_impl(
    st: ServiceState,
    index_name: Option<String>,
    #[cfg_attr(
        not(feature = "enterprise-auth"),
        expect(unused_variables, reason = "extensions used only when enterprise-auth audit is enabled")
    )]
    extensions: axum::http::Extensions,
    body: String,
) -> Response {
    #[cfg(feature = "enterprise-auth")]
    if let Err(resp) = enforce_handler_admin_defense(&extensions) {
        return resp;
    }
    let slot = match st.resolve_slot(index_name.as_deref()) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let req: sync::SyncRequest = if body.trim().is_empty() {
        sync::SyncRequest::default()
    } else {
        match serde_json::from_str(&body) {
            Ok(r) => r,
            Err(e) => {
                return (StatusCode::BAD_REQUEST, Json(json!({ "error": format!("invalid sync payload: {e}") })))
                    .into_response();
            }
        }
    };

    #[cfg(feature = "enterprise-auth")]
    let peer_ip = extensions.get::<axum::extract::ConnectInfo<SocketAddr>>().map(|ci| ci.0.ip().to_string());
    #[cfg(feature = "enterprise-auth")]
    let auth_identity = extensions.get::<enterprise_auth::ResolvedRmatchIdentity>().cloned();

    match sync::sync_index(&st, &slot, req.manifest_url.as_deref()).await {
        Ok(out) => {
            #[cfg(feature = "enterprise-auth")]
            if let (Some(rt), Some(id)) = (&st.enterprise_auth, &auth_identity) {
                let detail = format!(
                    "synced index={} reloaded={} skipped={} records={}",
                    out.index, out.reloaded, out.skipped, out.records
                );
                rt.audit_admin_sync(id, true, &detail, peer_ip).await;
            }
            (StatusCode::OK, Json(out)).into_response()
        }
        Err(err) => {
            let (code, msg) = match err {
                sync::SyncError::Busy(m) => (StatusCode::CONFLICT, m),
                sync::SyncError::NotConfigured(m) | sync::SyncError::Failed(m) => (StatusCode::BAD_REQUEST, m),
            };
            #[cfg(feature = "enterprise-auth")]
            if let (Some(rt), Some(id)) = (&st.enterprise_auth, &auth_identity) {
                rt.audit_admin_sync(id, false, &msg, peer_ip).await;
            }
            (code, Json(json!({ "error": msg }))).into_response()
        }
    }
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
    let Ok(permit) = Arc::clone(&st.semaphore).acquire_owned().await else {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({ "error": "server shutting down" }))).into_response();
    };
    let st_c = st.clone();
    let resp_opt = match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        mcp::handle_mcp_request_multi(&req, |opt_name| match opt_name {
            None => st_c.default_slot().map(|s| s.active_index()).ok_or_else(|| "no default index loaded".to_string()),
            Some(name) => {
                if !is_valid_index_name(name) {
                    return Err("invalid index name: must match ^[a-z0-9][a-z0-9_-]{0,63}$".to_string());
                }
                st_c.indexes.get(name).map(|s| s.active_index()).ok_or_else(|| format!("index '{name}' not found"))
            }
        })
    })
    .await
    {
        Ok(v) => v,
        Err(e) => {
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": format!("worker error: {e}") })))
                .into_response();
        }
    };
    match resp_opt {
        Some(resp) => (StatusCode::OK, Json(resp)).into_response(),
        None => StatusCode::ACCEPTED.into_response(),
    }
}

/// Return the machine-readable `OpenAPI` 3.1.0 specification served by `GET /openapi.json`.
#[must_use]
#[expect(clippy::too_many_lines, reason = "OpenAPI 3.1.0 JSON schema enumerates all rmatchd HTTP endpoints")]
pub fn openapi_spec() -> Value {
    let bearer_sec = json!([{ "bearerAuth": [] }]);
    let name_param = json!({
        "name": "name",
        "in": "path",
        "required": true,
        "schema": { "type": "string", "pattern": "^[a-z0-9][a-z0-9_-]{0,63}$" },
        "description": "Named RMATCH01 index identifier"
    });
    let match_body = json!({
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
    });
    let match_batch_body = json!({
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
    });
    let explain_body = json!({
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
    });
    let reload_body = json!({
        "required": false,
        "content": {
            "application/json": {
                "schema": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } }
                }
            }
        }
    });
    let sync_body = json!({
        "required": false,
        "content": {
            "application/json": {
                "schema": {
                    "type": "object",
                    "properties": { "manifest_url": { "type": "string" } }
                }
            }
        }
    });
    let entity_id_param = json!({
        "name": "id",
        "in": "path",
        "required": true,
        "schema": { "type": "string" },
        "description": "Record key or numeric record_id"
    });
    let cluster_id_param = json!({
        "name": "id",
        "in": "path",
        "required": true,
        "schema": { "type": "integer", "minimum": 0 },
        "description": "Numeric cluster_id"
    });
    let clusters_query_params = json!([
        { "name": "limit", "in": "query", "required": false, "schema": { "type": "integer", "minimum": 1, "maximum": 200, "default": 25 } },
        { "name": "min_size", "in": "query", "required": false, "schema": { "type": "integer", "minimum": 1, "default": 2 } }
    ]);
    let named_clusters_params = json!([
        name_param,
        { "name": "limit", "in": "query", "required": false, "schema": { "type": "integer", "minimum": 1, "maximum": 200, "default": 25 } },
        { "name": "min_size", "in": "query", "required": false, "schema": { "type": "integer", "minimum": 1, "default": 2 } }
    ]);

    let mut paths = serde_json::Map::new();
    paths.insert(
        "/healthz".into(),
        json!({ "get": { "summary": "Liveness probe", "responses": { "200": { "description": "OK" } } } }),
    );
    paths.insert(
        "/readyz".into(),
        json!({ "get": { "summary": "Readiness probe", "responses": { "200": { "description": "Ready" } } } }),
    );
    paths.insert(
        "/metrics".into(),
        json!({ "get": { "summary": "Prometheus text exposition metrics", "responses": { "200": { "description": "Prometheus metrics" } } } }),
    );
    paths.insert(
        "/openapi.json".into(),
        json!({ "get": { "summary": "OpenAPI 3.1 specification", "responses": { "200": { "description": "OpenAPI JSON" } } } }),
    );
    paths.insert(
        "/v1/indexes".into(),
        json!({
            "get": {
                "summary": "List configured named RMATCH01 indexes and sync status",
                "security": bearer_sec,
                "responses": { "200": { "description": "Index catalog" }, "401": { "description": "Unauthorized" }, "403": { "description": "Forbidden" } }
            }
        }),
    );
    paths.insert(
        "/v1/stats".into(),
        json!({
            "get": {
                "summary": "Default index provenance, model, and cluster telemetry",
                "security": bearer_sec,
                "responses": { "200": { "description": "Stats JSON" }, "401": { "description": "Unauthorized" } }
            }
        }),
    );
    paths.insert(
        "/v1/match".into(),
        json!({
            "post": {
                "summary": "Real-time single-record match against default index",
                "security": bearer_sec,
                "requestBody": match_body,
                "responses": { "200": { "description": "Match hits" }, "400": { "description": "Bad request" }, "401": { "description": "Unauthorized" } }
            }
        }),
    );
    paths.insert(
        "/v1/match/batch".into(),
        json!({
            "post": {
                "summary": "Parallel batch record matching against default index",
                "security": bearer_sec,
                "requestBody": match_batch_body,
                "responses": { "200": { "description": "Batch match results" }, "400": { "description": "Bad request" }, "413": { "description": "Payload too large" } }
            }
        }),
    );
    paths.insert(
        "/v1/explain".into(),
        json!({
            "post": {
                "summary": "Fellegi-Sunter Waterfall explanation on default index",
                "security": bearer_sec,
                "requestBody": explain_body,
                "responses": { "200": { "description": "MatchExplanation JSON" }, "400": { "description": "Bad request" } }
            }
        }),
    );
    paths.insert(
        "/v1/entity/{id}".into(),
        json!({
            "get": {
                "summary": "Fetch an indexed entity record and its cluster membership from default index",
                "security": bearer_sec,
                "parameters": [entity_id_param],
                "responses": { "200": { "description": "EntityRecordView" }, "404": { "description": "Not found" } }
            }
        }),
    );
    paths.insert(
        "/v1/cluster/{id}".into(),
        json!({
            "get": {
                "summary": "Fetch all members and confidence for a resolved entity cluster from default index",
                "security": bearer_sec,
                "parameters": [cluster_id_param],
                "responses": { "200": { "description": "ClusterView" }, "404": { "description": "Not found" } }
            }
        }),
    );
    paths.insert(
        "/v1/clusters".into(),
        json!({
            "get": {
                "summary": "List top resolved entity clusters by size on default index",
                "security": bearer_sec,
                "parameters": clusters_query_params,
                "responses": { "200": { "description": "Cluster list" } }
            }
        }),
    );
    paths.insert(
        "/admin/reload".into(),
        json!({
            "post": {
                "summary": "Atomically hot-reload the default RMATCH01 mmap index",
                "security": bearer_sec,
                "requestBody": reload_body,
                "responses": { "200": { "description": "Reloaded" }, "401": { "description": "Unauthorized" }, "403": { "description": "Forbidden" }, "409": { "description": "Reload in progress" } }
            }
        }),
    );
    paths.insert(
        "/admin/sync".into(),
        json!({
            "get": {
                "summary": "Inspect R2/S3 manifest sync status for default index",
                "security": bearer_sec,
                "responses": { "200": { "description": "SyncStatus JSON" }, "401": { "description": "Unauthorized" }, "403": { "description": "Forbidden" } }
            },
            "post": {
                "summary": "Trigger verified SHA-256 + RMATCH01 manifest sync for default index",
                "security": bearer_sec,
                "requestBody": sync_body,
                "responses": { "200": { "description": "SyncResultOut JSON" }, "400": { "description": "Invalid manifest or verification failed" }, "401": { "description": "Unauthorized" }, "403": { "description": "Forbidden" }, "409": { "description": "Sync in progress" } }
            }
        }),
    );
    paths.insert(
        "/v1/indexes/{name}/stats".into(),
        json!({
            "get": {
                "summary": "Named index provenance, model, and cluster telemetry",
                "security": bearer_sec,
                "parameters": [name_param],
                "responses": { "200": { "description": "Stats JSON" }, "400": { "description": "Invalid index name" }, "401": { "description": "Unauthorized" }, "403": { "description": "Forbidden" }, "404": { "description": "Index not found" } }
            }
        }),
    );
    paths.insert(
        "/v1/indexes/{name}/match".into(),
        json!({
            "post": {
                "summary": "Real-time single-record match against named index",
                "security": bearer_sec,
                "parameters": [name_param],
                "requestBody": match_body,
                "responses": { "200": { "description": "Match hits" }, "400": { "description": "Bad request" }, "401": { "description": "Unauthorized" }, "403": { "description": "Forbidden" }, "404": { "description": "Index not found" } }
            }
        }),
    );
    paths.insert(
        "/v1/indexes/{name}/match/batch".into(),
        json!({
            "post": {
                "summary": "Parallel batch record matching against named index",
                "security": bearer_sec,
                "parameters": [name_param],
                "requestBody": match_batch_body,
                "responses": { "200": { "description": "Batch match results" }, "400": { "description": "Bad request" }, "401": { "description": "Unauthorized" }, "403": { "description": "Forbidden" }, "404": { "description": "Index not found" }, "413": { "description": "Payload too large" } }
            }
        }),
    );
    paths.insert(
        "/v1/indexes/{name}/explain".into(),
        json!({
            "post": {
                "summary": "Fellegi-Sunter Waterfall explanation on named index",
                "security": bearer_sec,
                "parameters": [name_param],
                "requestBody": explain_body,
                "responses": { "200": { "description": "MatchExplanation JSON" }, "400": { "description": "Bad request" }, "401": { "description": "Unauthorized" }, "403": { "description": "Forbidden" }, "404": { "description": "Index not found" } }
            }
        }),
    );
    paths.insert(
        "/v1/indexes/{name}/entity/{id}".into(),
        json!({
            "get": {
                "summary": "Fetch an indexed entity record from named index",
                "security": bearer_sec,
                "parameters": [name_param, entity_id_param],
                "responses": { "200": { "description": "EntityRecordView" }, "400": { "description": "Invalid index name" }, "401": { "description": "Unauthorized" }, "403": { "description": "Forbidden" }, "404": { "description": "Not found" } }
            }
        }),
    );
    paths.insert(
        "/v1/indexes/{name}/cluster/{id}".into(),
        json!({
            "get": {
                "summary": "Fetch a resolved entity cluster from named index",
                "security": bearer_sec,
                "parameters": [name_param, cluster_id_param],
                "responses": { "200": { "description": "ClusterView" }, "400": { "description": "Invalid index name" }, "401": { "description": "Unauthorized" }, "403": { "description": "Forbidden" }, "404": { "description": "Not found" } }
            }
        }),
    );
    paths.insert(
        "/v1/indexes/{name}/clusters".into(),
        json!({
            "get": {
                "summary": "List top resolved entity clusters on named index",
                "security": bearer_sec,
                "parameters": named_clusters_params,
                "responses": { "200": { "description": "Cluster list" }, "400": { "description": "Invalid index name" }, "401": { "description": "Unauthorized" }, "403": { "description": "Forbidden" }, "404": { "description": "Index not found" } }
            }
        }),
    );
    paths.insert(
        "/v1/indexes/{name}/admin/reload".into(),
        json!({
            "post": {
                "summary": "Atomically hot-reload a named RMATCH01 mmap index",
                "security": bearer_sec,
                "parameters": [name_param],
                "requestBody": reload_body,
                "responses": { "200": { "description": "Reloaded" }, "400": { "description": "Bad request" }, "401": { "description": "Unauthorized" }, "403": { "description": "Forbidden" }, "404": { "description": "Index not found" }, "409": { "description": "Reload in progress" } }
            }
        }),
    );
    paths.insert(
        "/v1/indexes/{name}/admin/sync".into(),
        json!({
            "get": {
                "summary": "Inspect R2/S3 manifest sync status for a named index",
                "security": bearer_sec,
                "parameters": [name_param],
                "responses": { "200": { "description": "SyncStatus JSON" }, "400": { "description": "Invalid index name" }, "401": { "description": "Unauthorized" }, "403": { "description": "Forbidden" }, "404": { "description": "Index not found" } }
            },
            "post": {
                "summary": "Trigger verified SHA-256 + RMATCH01 manifest sync for a named index",
                "security": bearer_sec,
                "parameters": [name_param],
                "requestBody": sync_body,
                "responses": { "200": { "description": "SyncResultOut JSON" }, "400": { "description": "Invalid manifest or verification failed" }, "401": { "description": "Unauthorized" }, "403": { "description": "Forbidden" }, "404": { "description": "Index not found" }, "409": { "description": "Sync in progress" } }
            }
        }),
    );
    paths.insert(
        "/mcp".into(),
        json!({
            "post": {
                "summary": "Model Context Protocol (MCP 2025-03-26) JSON-RPC 2.0 endpoint",
                "security": bearer_sec,
                "responses": { "200": { "description": "JSON-RPC response" }, "202": { "description": "Notification accepted" } }
            }
        }),
    );

    json!({
        "openapi": "3.1.0",
        "info": {
            "title": "rmatchd Real-Time Entity Resolution API",
            "version": env!("CARGO_PKG_VERSION"),
            "description": "Zero-copy mmap RMATCH01 multi-index Fellegi-Sunter matching daemon with Waterfall explainability, batch matching, atomic hot-reload, R2/S3 manifest sync, Prometheus metrics, and MCP 2025-03-26."
        },
        "components": {
            "securitySchemes": {
                "bearerAuth": { "type": "http", "scheme": "bearer" }
            }
        },
        "paths": Value::Object(paths)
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
        let (_, state) = try_build_service(
            Arc::clone(&idx),
            ServiceOptions { snapshot_dir: Some(canon_cwd), warm_mode: WarmMode::None, ..ServiceOptions::default() },
        )
        .unwrap();
        assert!(state.default_slot().unwrap().try_begin_reload());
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
        let (_, state) = try_build_service(
            Arc::clone(&idx),
            ServiceOptions {
                api_key: Some("state-read-secret".to_string()),
                admin_api_key: Some("state-admin-secret".to_string()),
                manifest_url: Some("https://user:pw@r2.example.com/m.json?sig=topsecret".to_string()),
                warm_mode: WarmMode::None,
                ..ServiceOptions::default()
            },
        )
        .unwrap();
        let state_dbg = format!("{state:?}");
        assert!(!state_dbg.contains("state-read-secret"), "ServiceState Debug leaked api_key: {state_dbg}");
        assert!(!state_dbg.contains("state-admin-secret"), "ServiceState Debug leaked admin_api_key: {state_dbg}");
        assert!(!state_dbg.contains("topsecret"), "ServiceState Debug leaked manifest_url query token: {state_dbg}");
        assert!(!state_dbg.contains("user:pw"), "ServiceState Debug leaked manifest_url userinfo: {state_dbg}");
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
