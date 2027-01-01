//! Built-in R2 / S3 / HTTPS / `file://` `manifest.json` sync puller for zero-downtime `RMATCH01`
//! index updates.
//!
//! Security & reliability invariants:
//! - Enforces HTTPS-only by default (`allow_insecure_http_sync = false`), disables proxies
//!   (`.no_proxy()`), disables HTTP redirects (`Policy::none()`), rejects URL userinfo (`@`),
//!   honors custom CA bundles via `SSL_CERT_FILE` / `ca_cert_file`, and enforces DNS-pinned
//!   SSRF protection (`SsrfSafeDnsResolver` + literal-IP validation) unless
//!   `allow_private_sync_urls = true`.
//! - Caps manifest size (`MAX_MANIFEST_BYTES = 4 MiB`) and artifact / gzip-decompressed sizes
//!   (`max_sync_download_bytes`) BEFORE allocating RAM and during streaming reads (gzip-bomb defense).
//! - Verifies SHA-256 digests in constant time without leaking actual computed digests to clients.
//! - Validates `RMATCH01` with `VerifyMode::Full` BEFORE atomic rename & `RwLock` swap.
//! - Uses RAII `TempFileGuard` cleanup and versioned filenames inside `snapshot_dir` so failed,
//!   corrupt, or cancelled syncs never leak temp files and never delete the last known-good index.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use flate2::read::MultiGzDecoder;
use reqwest::Url;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use rmatch_core::index::{RmatchIndex, VerifyMode};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{IndexSlot, ServiceState, ct_eq};

static SYNC_SEQ: AtomicU64 = AtomicU64::new(1);

/// Maximum `manifest.json` payload size accepted by sync (4 MiB).
pub const MAX_MANIFEST_BYTES: usize = 4 << 20;
/// Maximum CA bundle size loaded from `SSL_CERT_FILE` / `sync_ca_cert_file` (4 MiB).
pub const MAX_CA_CERT_FILE_BYTES: u64 = 4 << 20;
/// Default maximum compressed or uncompressed `RMATCH01` artifact size accepted by sync (32 GiB).
pub const DEFAULT_MAX_SYNC_DOWNLOAD_BYTES: u64 = 32u64 << 30;

/// Security and size policy governing outbound manifest/artifact synchronization.
#[derive(Debug, Clone)]
pub struct SyncPolicy {
    /// Allow `file://` URLs for local manifest/artifact sync (default `false`).
    pub allow_file_sync: bool,
    /// Allow private/loopback/link-local IP targets during HTTP(S) sync (default `false`).
    pub allow_private_sync_urls: bool,
    /// Allow plaintext `http://` sync URLs instead of requiring `https://` (default `false`).
    pub allow_insecure_http_sync: bool,
    /// Maximum compressed download size and maximum uncompressed `RMATCH01` size in bytes.
    pub max_sync_download_bytes: u64,
    /// Optional explicit PEM CA bundle path (falls back to `SSL_CERT_FILE` env var when `None`).
    pub ca_cert_file: Option<PathBuf>,
}

impl Default for SyncPolicy {
    fn default() -> Self {
        Self {
            allow_file_sync: false,
            allow_private_sync_urls: false,
            allow_insecure_http_sync: false,
            max_sync_download_bytes: DEFAULT_MAX_SYNC_DOWNLOAD_BYTES,
            ca_cert_file: None,
        }
    }
}

/// Live synchronization status stored on each [`IndexSlot`] and returned by `GET /admin/sync`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SyncStatus {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub manifest_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sync_interval_secs: Option<u64>,
    pub state: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current_artifact_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_checked_at: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_synced_at: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    pub sync_count: u64,
}

impl SyncStatus {
    #[must_use]
    pub fn initial(manifest_url: Option<String>, sync_interval: Option<Duration>) -> Self {
        Self {
            manifest_url: manifest_url.map(|u| redact_url(&u)),
            sync_interval_secs: sync_interval.map(|d| d.as_secs()),
            state: "idle".to_string(),
            current_sha256: None,
            current_artifact_sha256: None,
            last_checked_at: None,
            last_synced_at: None,
            last_error: None,
            sync_count: 0,
        }
    }
}

/// Optional request body for `POST /admin/sync` and `POST /v1/indexes/{name}/admin/sync`.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SyncRequest {
    #[serde(default, alias = "manifestUrl")]
    pub manifest_url: Option<String>,
}

/// Response payload returned by `POST /admin/sync` and `POST /v1/indexes/{name}/admin/sync`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncResultOut {
    pub index: String,
    pub reloaded: bool,
    pub skipped: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub dataset: String,
    pub records: u32,
    pub clusters: u32,
    pub status: SyncStatus,
}

/// Failure modes surfaced by [`sync_index`].
#[derive(Debug)]
pub enum SyncError {
    /// No `manifest_url` configured or supplied in request.
    NotConfigured(String),
    /// Another reload or sync is currently running for this index slot.
    Busy(String),
    /// Network, SSRF/HTTPS policy, manifest parse, SHA-256 mismatch, or invalid `RMATCH01` payload.
    Failed(String),
}

impl std::fmt::Display for SyncError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotConfigured(m) | Self::Busy(m) | Self::Failed(m) => f.write_str(m),
        }
    }
}

#[derive(Debug, Deserialize)]
struct Manifest {
    #[serde(default, alias = "schemaVersion")]
    schema_version: Option<u32>,
    #[serde(default)]
    dataset: Option<String>,
    #[serde(default)]
    files: BTreeMap<String, ManifestFile>,
}

#[derive(Debug, Deserialize)]
struct ManifestFile {
    #[serde(default, alias = "sizeBytes")]
    size_bytes: Option<u64>,
    sha256: String,
    #[serde(default)]
    url: Option<String>,
}

#[derive(Debug, Clone)]
struct TargetArtifact {
    filename: String,
    url: String,
    sha256: String,
    gzipped: bool,
    size_bytes: Option<u64>,
    uncompressed_size_bytes: Option<u64>,
    expected_uncompressed_sha256: Option<String>,
}

/// RAII cleanup guard for temporary sync files.
struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    const fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }

    async fn remove_async(mut self) {
        if self.armed {
            self.armed = false;
            let p = std::mem::take(&mut self.path);
            let _ = tokio::task::spawn_blocking(move || {
                let _ = fs::remove_file(p);
            })
            .await;
        }
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            let p = std::mem::take(&mut self.path);
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                drop(handle.spawn_blocking(move || {
                    let _ = fs::remove_file(p);
                }));
            } else {
                let _ = fs::remove_file(p);
            }
        }
    }
}

struct OwnedSlotReloadGuard(Arc<IndexSlot>);

impl Drop for OwnedSlotReloadGuard {
    fn drop(&mut self) {
        self.0.finish_reload();
    }
}

fn now_unix() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

fn is_valid_sha256(raw: &str) -> bool {
    raw.len() == 64 && raw.bytes().all(|b| b.is_ascii_hexdigit())
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0f)] as char);
    }
    out
}

/// Strip userinfo (`user:pass@`), query strings (`?token=...`), and fragments (`#...`) from a URL
/// before storing it in [`SyncStatus`], error messages, or audit logs.
#[must_use]
pub(crate) fn redact_url(url: &str) -> String {
    if let Ok(mut parsed) = Url::parse(url) {
        if !parsed.username().is_empty() || parsed.password().is_some() {
            let _ = parsed.set_username("");
            let _ = parsed.set_password(None);
        }
        parsed.set_query(None);
        parsed.set_fragment(None);
        return parsed.into();
    }
    let no_qf = url.split(['?', '#']).next().unwrap_or(url);
    if let Some((scheme, rest)) = no_qf.split_once("://") {
        let authority_end = rest.find('/').unwrap_or(rest.len());
        let authority = &rest[..authority_end];
        let tail = &rest[authority_end..];
        if let Some((_, host_part)) = authority.rsplit_once('@') {
            return format!("{scheme}://{host_part}{tail}");
        }
    }
    no_qf.to_string()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Reject percent-encoded `.` (`%2e`), `/` (`%2f`), `\` (`%5c`), NUL (`%00`), or raw NUL bytes.
fn has_forbidden_percent_encoding(input: &str) -> bool {
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == 0 {
            return true;
        }
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
        {
            let decoded = (hi << 4) | lo;
            if matches!(decoded, 0 | b'.' | b'/' | b'\\') {
                return true;
            }
            i += 3;
            continue;
        }
        i += 1;
    }
    false
}

fn strip_prefix_ignore_ascii_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.len() >= prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix) {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

fn percent_decode_path(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_file_url(url: &str) -> Result<PathBuf, String> {
    let rest = strip_prefix_ignore_ascii_case(url, "file://").ok_or_else(|| "invalid file URL".to_string())?;
    let without_qf = rest.split(['?', '#']).next().unwrap_or(rest);
    if has_forbidden_percent_encoding(without_qf) {
        return Err("file:// URL contains forbidden percent-encoded path character".to_string());
    }
    let path_part = if let Some(after_local) = strip_prefix_ignore_ascii_case(without_qf, "localhost/") {
        format!("/{after_local}")
    } else if without_qf.starts_with('/') {
        without_qf.to_string()
    } else {
        return Err("file:// URL must use local absolute path (remote hosts and UNC paths are rejected)".to_string());
    };
    if path_part.starts_with("//") || path_part.contains('\\') {
        return Err("file:// URL contains UNC prefix or backslash".to_string());
    }
    let decoded = percent_decode_path(&path_part);
    if decoded.contains('\0') || decoded.starts_with("//") || decoded.starts_with("\\\\") || decoded.contains('\\') {
        return Err("file:// URL decoded to unsafe UNC or backslash path".to_string());
    }
    let candidate = {
        #[cfg(windows)]
        {
            let bytes = decoded.as_bytes();
            if bytes.len() >= 3 && bytes[0] == b'/' && bytes[1].is_ascii_alphabetic() && bytes[2] == b':' {
                PathBuf::from(&decoded[1..])
            } else {
                PathBuf::from(&decoded)
            }
        }
        #[cfg(not(windows))]
        {
            PathBuf::from(&decoded)
        }
    };
    if !candidate.is_absolute() {
        return Err("file:// URL must resolve to an absolute path".to_string());
    }
    if candidate.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err("file:// URL must not contain '..' traversal segments".to_string());
    }
    Ok(candidate)
}

fn is_http_scheme(url: &str) -> bool {
    strip_prefix_ignore_ascii_case(url, "http://").is_some()
        || strip_prefix_ignore_ascii_case(url, "https://").is_some()
}

fn is_file_scheme(url: &str) -> bool {
    strip_prefix_ignore_ascii_case(url, "file://").is_some()
}

fn is_forbidden_v4(v4: Ipv4Addr) -> bool {
    let octets = v4.octets();
    v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_multicast()
        || v4.is_unspecified()
        || v4.is_broadcast()
        || octets[0] == 0
        || (octets[0] == 100 && (octets[1] & 0xc0) == 64)
        || (octets[0] == 192 && octets[1] == 0 && octets[2] == 0)
        || (octets[0] == 198 && (octets[1] & 0xfe) == 18)
        || octets[0] >= 240
}

fn is_forbidden_v6(v6: Ipv6Addr) -> bool {
    if let Some(mapped) = v6.to_ipv4_mapped() {
        return is_forbidden_v4(mapped);
    }
    if let Some(compat) = v6.to_ipv4() {
        return is_forbidden_v4(compat);
    }
    let segs = v6.segments();
    let first = segs[0];
    let is_nat64 = segs[0] == 0x0064 && segs[1] == 0xff9b && (segs[2] == 0x0001 || segs[2..6] == [0; 4]);
    let is_v4_translated = segs[0..4] == [0; 4] && segs[4] == 0xffff && segs[5] == 0;
    let is_discard = segs[0] == 0x0100 && segs[1] == 0 && segs[2] == 0 && segs[3] == 0;
    let is_teredo = segs[0] == 0x2001 && segs[1] == 0x0000;
    let is_6to4 = segs[0] == 0x2002;
    v6.is_loopback()
        || v6.is_unspecified()
        || v6.is_multicast()
        || is_nat64
        || is_v4_translated
        || is_discard
        || is_teredo
        || is_6to4
        || (first & 0xfe00) == 0xfc00
        || (first & 0xffc0) == 0xfe80
        || (first & 0xffc0) == 0xfec0
}

/// Timeout enforced on outbound DNS resolution so hanging resolvers cannot stall `/admin/sync`
/// or hold the slot reload lock indefinitely.
const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(15);

/// Classify whether an IP address is disallowed for outbound sync (loopback, RFC1918, CGNAT,
/// link-local/IMDS, multicast, unspecified, ULA, NAT64, IPv4-mapped/translated).
#[must_use]
pub(crate) fn is_forbidden_sync_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_forbidden_v4(v4),
        IpAddr::V6(v6) => is_forbidden_v6(v6),
    }
}

/// Custom `reqwest` DNS resolver enforcing [`is_forbidden_sync_ip`] on the exact resolved socket
/// addresses used for dialing, preventing DNS-rebinding TOCTOU attacks.
struct SsrfSafeDnsResolver;

impl Resolve for SsrfSafeDnsResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let host = name.as_str().to_string();
        Box::pin(async move {
            let lookup = tokio::time::timeout(DNS_LOOKUP_TIMEOUT, tokio::net::lookup_host((host.as_str(), 0)))
                .await
                .map_err(|_| -> Box<dyn std::error::Error + Send + Sync> {
                Box::new(io::Error::new(io::ErrorKind::TimedOut, "DNS resolution timed out"))
            })??;
            let addrs: Vec<SocketAddr> = lookup.collect();
            if addrs.is_empty() {
                let err: Box<dyn std::error::Error + Send + Sync> =
                    Box::new(io::Error::new(io::ErrorKind::AddrNotAvailable, "DNS resolution returned no addresses"));
                return Err(err);
            }
            for sa in &addrs {
                if is_forbidden_sync_ip(sa.ip()) {
                    let err: Box<dyn std::error::Error + Send + Sync> = Box::new(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "sync URL resolved to forbidden private/loopback/link-local address",
                    ));
                    return Err(err);
                }
            }
            let iter: Addrs = Box::new(addrs.into_iter());
            Ok(iter)
        })
    }
}

async fn validate_http_url_ssrf(url: &str, policy: &SyncPolicy) -> Result<(), String> {
    let safe_url = redact_url(url);
    let parsed = Url::parse(url).map_err(|e| format!("invalid sync URL '{safe_url}': {e}"))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(format!("sync URL '{safe_url}' must not embed userinfo ('@')"));
    }
    match parsed.scheme() {
        "https" => {}
        "http" if policy.allow_insecure_http_sync => {}
        "http" => {
            return Err(format!(
                "sync URL '{safe_url}' uses plaintext http:// (HTTPS required unless allow_insecure_http_sync = true)"
            ));
        }
        _ => return Err(format!("unsupported sync URL scheme in '{safe_url}'")),
    }
    let Some(host) = parsed.host_str() else {
        return Err(format!("sync URL '{safe_url}' is missing a host"));
    };
    let Some(port) = parsed.port_or_known_default() else {
        return Err(format!("sync URL '{safe_url}' has no port"));
    };
    if policy.allow_private_sync_urls {
        return Ok(());
    }
    let bare_host = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = bare_host.parse::<IpAddr>() {
        if is_forbidden_sync_ip(ip) {
            return Err(format!("sync URL '{safe_url}' targets forbidden private/loopback/link-local address"));
        }
        return Ok(());
    }
    let addrs = tokio::time::timeout(DNS_LOOKUP_TIMEOUT, tokio::net::lookup_host((bare_host, port)))
        .await
        .map_err(|_| format!("DNS resolution timed out for '{safe_url}'"))?
        .map_err(|e| format!("DNS resolution failed for '{safe_url}': {e}"))?;
    let mut resolved_any = false;
    for sa in addrs {
        resolved_any = true;
        if is_forbidden_sync_ip(sa.ip()) {
            return Err(format!("sync URL '{safe_url}' resolves to forbidden private/loopback/link-local address"));
        }
    }
    if !resolved_any {
        return Err(format!("DNS resolution returned no addresses for '{safe_url}'"));
    }
    Ok(())
}

fn resolve_artifact_url(manifest_url: &str, relative_or_abs: &str, allow_file_sync: bool) -> Result<String, String> {
    let target = relative_or_abs.trim();
    if target.is_empty() {
        return Err("empty artifact URL in manifest".to_string());
    }

    if is_http_scheme(manifest_url) {
        if target.contains("://") {
            let target_lower = target.to_ascii_lowercase();
            if target_lower.starts_with("file://") {
                return Err("http(s) manifest cannot reference file:// artifact URL".to_string());
            }
            if !(target_lower.starts_with("http://") || target_lower.starts_with("https://")) {
                return Err(format!("unsupported URL scheme in artifact '{}'", redact_url(target)));
            }
            let m_parsed = Url::parse(manifest_url)
                .map_err(|e| format!("invalid manifest URL '{}': {e}", redact_url(manifest_url)))?;
            let t_parsed =
                Url::parse(target).map_err(|e| format!("invalid artifact URL '{}': {e}", redact_url(target)))?;
            if !t_parsed.username().is_empty() || t_parsed.password().is_some() {
                return Err(format!("artifact URL '{}' must not embed userinfo ('@')", redact_url(target)));
            }
            if t_parsed.origin() != m_parsed.origin() {
                return Err(format!(
                    "cross-origin artifact URL '{}' rejected (must match manifest origin)",
                    redact_url(target)
                ));
            }
            return Ok(target.to_string());
        }
        if has_forbidden_percent_encoding(target) {
            return Err("artifact path contains forbidden percent-encoded character".to_string());
        }
        if target.starts_with('/')
            || target.starts_with('\\')
            || target.contains(':')
            || target.split(['/', '\\']).any(|seg| seg.is_empty() || seg == "." || seg == "..")
        {
            return Err(format!("unsafe relative artifact path '{target}' in manifest"));
        }
        let without_query = manifest_url.split(['?', '#']).next().unwrap_or(manifest_url);
        let base = match without_query.rfind('/') {
            Some(pos) => &without_query[..=pos],
            None => {
                return Err(format!(
                    "cannot resolve relative artifact '{target}' against '{}'",
                    redact_url(manifest_url)
                ));
            }
        };
        return Ok(format!("{base}{target}"));
    }

    if is_file_scheme(manifest_url) {
        if !allow_file_sync {
            return Err("file:// sync URLs are disabled (set allow_file_sync = true to opt in)".to_string());
        }
        if target.contains("://") {
            if !is_file_scheme(target) {
                return Err("file:// manifest can only reference file:// or relative artifacts".to_string());
            }
            let _ = parse_file_url(target)?;
            return Ok(target.to_string());
        }
        if has_forbidden_percent_encoding(target) {
            return Err("artifact path contains forbidden percent-encoded character".to_string());
        }
        if target.starts_with('/')
            || target.starts_with('\\')
            || target.contains(':')
            || target.split(['/', '\\']).any(|seg| seg.is_empty() || seg == "." || seg == "..")
        {
            return Err(format!("unsafe relative artifact path '{target}' in manifest"));
        }
        let without_query = manifest_url.split(['?', '#']).next().unwrap_or(manifest_url);
        let base = match without_query.rfind('/') {
            Some(pos) => &without_query[..=pos],
            None => {
                return Err(format!(
                    "cannot resolve relative artifact '{target}' against '{}'",
                    redact_url(manifest_url)
                ));
            }
        };
        let resolved = format!("{base}{target}");
        let _ = parse_file_url(&resolved)?;
        return Ok(resolved);
    }

    Err(format!("unsupported manifest URL scheme '{}'", redact_url(manifest_url)))
}

fn select_artifact(manifest_url: &str, manifest: &Manifest, allow_file_sync: bool) -> Result<TargetArtifact, String> {
    if let Some(v) = manifest.schema_version
        && v != 1
    {
        return Err(format!("unsupported manifest schemaVersion {v} (expected 1)"));
    }
    let mut gz_candidate: Option<(&String, &ManifestFile)> = None;
    let mut raw_candidate: Option<(&String, &ManifestFile)> = None;

    if let Some(ref ds) = manifest.dataset {
        let pref_gz = format!("{ds}.rmatch.gz");
        let pref_raw = format!("{ds}.rmatch");
        if let Some((k, v)) = manifest.files.get_key_value(&pref_gz) {
            gz_candidate = Some((k, v));
        }
        if let Some((k, v)) = manifest.files.get_key_value(&pref_raw) {
            raw_candidate = Some((k, v));
        }
    }

    for (name, entry) in &manifest.files {
        if name.ends_with(".rmatch.gz") && gz_candidate.is_none() {
            gz_candidate = Some((name, entry));
        } else if name.ends_with(".rmatch") && raw_candidate.is_none() {
            raw_candidate = Some((name, entry));
        }
    }

    let (chosen_name, chosen_entry, gzipped) = if let Some((n, e)) = gz_candidate {
        (n, e, true)
    } else if let Some((n, e)) = raw_candidate {
        (n, e, false)
    } else {
        return Err("manifest.json contains no .rmatch or .rmatch.gz file entries".to_string());
    };

    if !is_valid_sha256(&chosen_entry.sha256) {
        return Err(format!("manifest file '{chosen_name}' has invalid sha256"));
    }

    let paired_raw =
        if gzipped { chosen_name.strip_suffix(".gz").and_then(|stem| manifest.files.get(stem)) } else { None };
    let expected_uncompressed_sha256 = if gzipped {
        paired_raw.and_then(|e| is_valid_sha256(&e.sha256).then(|| e.sha256.to_ascii_lowercase()))
    } else {
        Some(chosen_entry.sha256.to_ascii_lowercase())
    };
    let uncompressed_size_bytes = if gzipped { paired_raw.and_then(|e| e.size_bytes) } else { chosen_entry.size_bytes };

    let raw_ref = chosen_entry.url.as_deref().unwrap_or(chosen_name.as_str());
    let url = resolve_artifact_url(manifest_url, raw_ref, allow_file_sync)?;

    Ok(TargetArtifact {
        filename: chosen_name.clone(),
        url,
        sha256: chosen_entry.sha256.to_ascii_lowercase(),
        gzipped,
        size_bytes: chosen_entry.size_bytes,
        uncompressed_size_bytes,
        expected_uncompressed_sha256,
    })
}

fn load_custom_ca_certs(explicit_path: Option<&Path>) -> Result<Vec<reqwest::Certificate>, String> {
    let resolved_path: Option<PathBuf> = match explicit_path {
        Some(p) => Some(p.to_path_buf()),
        None => std::env::var_os("SSL_CERT_FILE").filter(|v| !v.is_empty()).map(PathBuf::from),
    };
    let Some(ca_path) = resolved_path else {
        return Ok(Vec::new());
    };
    let fin = File::open(&ca_path)
        .map_err(|e| format!("failed to open CA certificate bundle '{}': {e}", ca_path.display()))?;
    let meta =
        fin.metadata().map_err(|e| format!("failed to stat CA certificate bundle '{}': {e}", ca_path.display()))?;
    if !meta.is_file() {
        return Err(format!("CA certificate bundle '{}' is not a regular file", ca_path.display()));
    }
    if meta.len() > MAX_CA_CERT_FILE_BYTES {
        return Err(format!(
            "CA certificate bundle '{}' exceeds {} byte limit",
            ca_path.display(),
            MAX_CA_CERT_FILE_BYTES
        ));
    }
    let mut pem = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    fin.take(MAX_CA_CERT_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut pem)
        .map_err(|e| format!("failed to read CA certificate bundle '{}': {e}", ca_path.display()))?;
    if (pem.len() as u64) > MAX_CA_CERT_FILE_BYTES {
        return Err(format!(
            "CA certificate bundle '{}' exceeds {} byte limit",
            ca_path.display(),
            MAX_CA_CERT_FILE_BYTES
        ));
    }
    let certs = reqwest::Certificate::from_pem_bundle(&pem)
        .map_err(|e| format!("invalid PEM CA certificate bundle '{}': {e}", ca_path.display()))?;
    if certs.is_empty() {
        return Err(format!("CA certificate bundle '{}' contains no PEM certificates", ca_path.display()));
    }
    Ok(certs)
}

/// Build the shared [`reqwest::Client`] enforcing HTTPS/SSRF/redirect/proxy policies and custom CA
/// certificates (`sync_ca_cert_file` or `SSL_CERT_FILE`).
///
/// # Errors
///
/// Returns an error string if the custom CA bundle cannot be read/parsed or the HTTP client
/// fails to initialize.
pub(crate) fn build_http_client(policy: &SyncPolicy) -> Result<reqwest::Client, String> {
    #[expect(deprecated, reason = "intentionally use ring CryptoProvider to keep pure-Rust CMake-free builds")]
    let _ = rustls::crypto::ring::default_provider().install_default();
    let custom_certs = load_custom_ca_certs(policy.ca_cert_file.as_deref())?;

    let mut builder = reqwest::Client::builder()
        .user_agent(format!("rmatchd/{}", env!("CARGO_PKG_VERSION")))
        .use_rustls_tls()
        .no_proxy()
        .https_only(!policy.allow_insecure_http_sync)
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(600));

    if !policy.allow_private_sync_urls {
        builder = builder.dns_resolver(Arc::new(SsrfSafeDnsResolver));
    }
    for cert in custom_certs {
        builder = builder.add_root_certificate(cert);
    }

    builder.build().map_err(|e| format!("failed to build sync HTTP client: {}", e.without_url()))
}

/// Best-effort cleanup of stale `.sync-*.part` / `.sync-*.tmp` files left in `snap_dir` after a
/// previous crash.
pub(crate) fn sweep_stale_temps(snap_dir: &Path) {
    let Ok(entries) = fs::read_dir(snap_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let is_tmp_ext =
            path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("part") || ext.eq_ignore_ascii_case("tmp"));
        if name.starts_with(".sync-") && is_tmp_ext {
            let _ = fs::remove_file(&path);
        }
    }
}

async fn fetch_manifest_bytes(
    client: &reqwest::Client,
    url: &str,
    policy: &SyncPolicy,
) -> Result<(Vec<u8>, Option<PathBuf>), String> {
    let safe_url = redact_url(url);
    if is_file_scheme(url) {
        if !policy.allow_file_sync {
            return Err("file:// sync URLs are disabled (set allow_file_sync = true to opt in)".to_string());
        }
        let path = parse_file_url(url)?;
        return tokio::task::spawn_blocking(move || -> Result<(Vec<u8>, Option<PathBuf>), String> {
            let sym_meta =
                fs::symlink_metadata(&path).map_err(|e| format!("failed to stat manifest '{safe_url}': {e}"))?;
            if sym_meta.file_type().is_symlink() {
                return Err(format!("refusing to read symlink manifest '{safe_url}'"));
            }
            let canonical =
                fs::canonicalize(&path).map_err(|e| format!("failed to canonicalize manifest '{safe_url}': {e}"))?;
            let fin = File::open(&canonical).map_err(|e| format!("failed to open manifest '{safe_url}': {e}"))?;
            let meta = fin.metadata().map_err(|e| format!("failed to stat manifest '{safe_url}': {e}"))?;
            if !meta.is_file() {
                return Err(format!("manifest path '{safe_url}' is not a regular file"));
            }
            if meta.len() > MAX_MANIFEST_BYTES as u64 {
                return Err(format!("manifest.json from '{safe_url}' exceeds 4 MiB limit"));
            }
            let mut buf = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0).min(MAX_MANIFEST_BYTES));
            fin.take((MAX_MANIFEST_BYTES as u64).saturating_add(1))
                .read_to_end(&mut buf)
                .map_err(|e| format!("failed to read manifest '{safe_url}': {e}"))?;
            if buf.len() > MAX_MANIFEST_BYTES {
                return Err(format!("manifest.json from '{safe_url}' exceeds 4 MiB limit"));
            }
            let dir = canonical.parent().map(Path::to_path_buf);
            Ok((buf, dir))
        })
        .await
        .map_err(|e| format!("file read worker failed: {e}"))?;
    }

    if !is_http_scheme(url) {
        return Err(format!("unsupported manifest URL scheme '{safe_url}' (expected https://)"));
    }

    validate_http_url_ssrf(url, policy).await?;

    let mut resp =
        client.get(url).send().await.map_err(|e| format!("HTTP GET '{safe_url}' failed: {}", e.without_url()))?;
    let status = resp.status();
    if status.is_redirection() {
        return Err(format!("HTTP redirect ({status}) rejected for '{safe_url}'"));
    }
    if !status.is_success() {
        return Err(format!("HTTP GET '{safe_url}' returned status {status}"));
    }
    if let Some(cl) = resp.content_length()
        && cl > MAX_MANIFEST_BYTES as u64
    {
        return Err(format!("manifest.json from '{safe_url}' exceeds 4 MiB limit"));
    }
    let mut buf = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("failed to read manifest body from '{safe_url}': {}", e.without_url()))?
    {
        if buf.len().saturating_add(chunk.len()) > MAX_MANIFEST_BYTES {
            return Err(format!("manifest.json from '{safe_url}' exceeds 4 MiB limit"));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok((buf, None))
}

fn sha256_file_blocking(path: &Path) -> io::Result<String> {
    let mut fin = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = fin.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

#[expect(clippy::too_many_lines, reason = "streaming download + SHA-256 pipeline kept inline")]
async fn download_to_file_with_sha256(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    max_bytes: u64,
    policy: &SyncPolicy,
    manifest_dir: Option<&Path>,
) -> Result<String, String> {
    let safe_url = redact_url(url);
    if is_file_scheme(url) {
        if !policy.allow_file_sync {
            return Err("file:// sync URLs are disabled (set allow_file_sync = true to opt in)".to_string());
        }
        let Some(base_dir) = manifest_dir.map(Path::to_path_buf) else {
            return Err("file:// artifact requires a file:// manifest".to_string());
        };
        let src = parse_file_url(url)?;
        let dest_owned = dest.to_path_buf();
        return tokio::task::spawn_blocking(move || -> Result<String, String> {
            let sym_meta = fs::symlink_metadata(&src).map_err(|e| format!("failed to stat '{safe_url}': {e}"))?;
            if sym_meta.file_type().is_symlink() {
                return Err(format!("refusing to read symlink artifact '{safe_url}'"));
            }
            let canonical_src =
                fs::canonicalize(&src).map_err(|e| format!("failed to canonicalize artifact '{safe_url}': {e}"))?;
            if !canonical_src.starts_with(&base_dir) {
                return Err(format!("file:// artifact '{safe_url}' escapes manifest directory"));
            }
            let mut fin = File::open(&canonical_src).map_err(|e| format!("failed to open '{safe_url}': {e}"))?;
            let meta = fin.metadata().map_err(|e| format!("failed to stat '{safe_url}': {e}"))?;
            if !meta.is_file() {
                return Err(format!("file:// artifact '{safe_url}' is not a regular file"));
            }
            if meta.len() > max_bytes {
                return Err(format!("artifact '{safe_url}' exceeds maximum allowed download size ({max_bytes} bytes)"));
            }
            let file = create_new_temp_file(&dest_owned)?;
            let mut fout = BufWriter::with_capacity(256 * 1024, file);
            let mut hasher = Sha256::new();
            let mut buf = vec![0u8; 256 * 1024];
            let mut total = 0u64;
            loop {
                let n = fin.read(&mut buf).map_err(|e| format!("read '{safe_url}': {e}"))?;
                if n == 0 {
                    break;
                }
                total = total.saturating_add(n as u64);
                if total > max_bytes {
                    return Err(format!(
                        "artifact '{safe_url}' exceeds maximum allowed download size ({max_bytes} bytes)"
                    ));
                }
                hasher.update(&buf[..n]);
                fout.write_all(&buf[..n]).map_err(|e| format!("write '{}': {e}", dest_owned.display()))?;
            }
            let inner = fout.into_inner().map_err(|e| format!("flush '{}': {e}", dest_owned.display()))?;
            inner.sync_all().map_err(|e| format!("sync '{}': {e}", dest_owned.display()))?;
            Ok(hex_encode(&hasher.finalize()))
        })
        .await
        .map_err(|e| format!("file copy worker failed: {e}"))?;
    }

    validate_http_url_ssrf(url, policy).await?;

    let mut resp =
        client.get(url).send().await.map_err(|e| format!("HTTP GET '{safe_url}' failed: {}", e.without_url()))?;
    let status = resp.status();
    if status.is_redirection() {
        return Err(format!("HTTP redirect ({status}) rejected for '{safe_url}'"));
    }
    if !status.is_success() {
        return Err(format!("HTTP GET '{safe_url}' returned status {status}"));
    }
    if let Some(cl) = resp.content_length()
        && cl > max_bytes
    {
        return Err(format!("artifact '{safe_url}' exceeds maximum allowed download size ({max_bytes} bytes)"));
    }

    let dest_owned = dest.to_path_buf();
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Bytes>(8);
    let writer = tokio::task::spawn_blocking(move || -> Result<String, String> {
        let file = create_new_temp_file(&dest_owned)?;
        let mut fout = BufWriter::with_capacity(256 * 1024, file);
        let mut hasher = Sha256::new();
        let mut written = 0u64;
        while let Some(chunk) = rx.blocking_recv() {
            written = written.saturating_add(chunk.len() as u64);
            if written > max_bytes {
                return Err(format!("downloaded artifact exceeds maximum allowed size ({max_bytes} bytes)"));
            }
            hasher.update(&chunk);
            fout.write_all(&chunk).map_err(|e| format!("write temp file '{}': {e}", dest_owned.display()))?;
        }
        let inner = fout.into_inner().map_err(|e| format!("flush temp file '{}': {e}", dest_owned.display()))?;
        inner.sync_all().map_err(|e| format!("sync temp file '{}': {e}", dest_owned.display()))?;
        Ok(hex_encode(&hasher.finalize()))
    });

    let mut stream_err: Option<String> = None;
    let mut received = 0u64;
    while let Some(chunk_res) = resp
        .chunk()
        .await
        .map_err(|e| format!("stream error downloading '{safe_url}': {}", e.without_url()))
        .transpose()
    {
        match chunk_res {
            Ok(chunk) => {
                received = received.saturating_add(chunk.len() as u64);
                if received > max_bytes {
                    stream_err = Some(format!(
                        "artifact '{safe_url}' exceeds maximum allowed download size ({max_bytes} bytes)"
                    ));
                    break;
                }
                if tx.send(chunk).await.is_err() {
                    break;
                }
            }
            Err(e) => {
                stream_err = Some(e);
                break;
            }
        }
    }
    drop(tx);
    let write_res = writer.await.map_err(|e| format!("download writer worker failed: {e}"))?;
    if let Some(e) = stream_err {
        return Err(e);
    }
    write_res
}

fn create_new_temp_file(path: &Path) -> Result<File, String> {
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    opts.open(path).map_err(|e| format!("failed to create temp file '{}': {e}", path.display()))
}

fn decompress_gzip_with_sha256(src: &Path, dst: &Path, max_uncompressed_bytes: u64) -> Result<String, String> {
    let fin = File::open(src).map_err(|e| format!("open gzip '{}': {e}", src.display()))?;
    let mut decoder = MultiGzDecoder::new(fin).take(max_uncompressed_bytes.saturating_add(1));
    let file = create_new_temp_file(dst)?;
    let mut fout = BufWriter::with_capacity(256 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut total = 0u64;
    loop {
        let n = decoder.read(&mut buf).map_err(|e| format!("gzip decompress failed: {e}"))?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > max_uncompressed_bytes {
            return Err(format!(
                "gzip decompressed output exceeds maximum allowed size ({max_uncompressed_bytes} bytes)"
            ));
        }
        hasher.update(&buf[..n]);
        fout.write_all(&buf[..n]).map_err(|e| format!("write decompressed '{}': {e}", dst.display()))?;
    }
    let inner = fout.into_inner().map_err(|e| format!("flush decompressed '{}': {e}", dst.display()))?;
    inner.sync_all().map_err(|e| format!("sync decompressed '{}': {e}", dst.display()))?;
    Ok(hex_encode(&hasher.finalize()))
}

fn rename_atomic(src: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        if let Ok(meta) = fs::symlink_metadata(dst) {
            if meta.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "refusing to overwrite symlink snapshot target",
                ));
            }
            let _ = fs::remove_file(dst);
        }
    }
    fs::rename(src, dst)
}

/// Synchronize one named [`IndexSlot`] against its configured (or overridden) `manifest.json` URL.
///
/// Executes inside a detached Tokio task awaited via oneshot so client disconnects cannot release
/// the slot reload lock prematurely or leak `.sync-*` temporary files.
///
/// # Errors
///
/// Returns [`SyncError`] if no `manifest_url` is configured, another reload/sync is in progress,
/// policy/network/SHA-256/`RMATCH01` verification fails, or persisting/opening the snapshot fails.
pub async fn sync_index(
    state: &ServiceState,
    slot: &Arc<IndexSlot>,
    manifest_url_override: Option<&str>,
) -> Result<SyncResultOut, SyncError> {
    let url = manifest_url_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or_else(|| slot.manifest_url.clone())
        .ok_or_else(|| SyncError::NotConfigured(format!("index '{}' has no manifest_url configured", slot.name)))?;

    if !slot.try_begin_reload() {
        return Err(SyncError::Busy(format!(
            "another reload or sync is already in progress for index '{}'",
            slot.name
        )));
    }
    let reload_guard = OwnedSlotReloadGuard(Arc::clone(slot));
    let st = state.clone();
    let sl = Arc::clone(slot);
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let res = sync_index_inner(st, sl, reload_guard, url).await;
        let _ = tx.send(res);
    });
    rx.await.map_err(|_| SyncError::Failed("sync task terminated unexpectedly".to_string()))?
}

#[expect(
    clippy::too_many_lines,
    reason = "sequential manifest fetch, SHA-256 verification, RMATCH01 validation, atomic persist, and swap pipeline"
)]
async fn sync_index_inner(
    state: ServiceState,
    slot: Arc<IndexSlot>,
    _reload_guard: OwnedSlotReloadGuard,
    url: String,
) -> Result<SyncResultOut, SyncError> {
    let safe_url = redact_url(&url);
    let checked_at = now_unix();
    let client = match &state.sync_client {
        Ok(c) => c,
        Err(e) => {
            slot.record_sync_error(&safe_url, checked_at, e);
            return Err(SyncError::Failed(e.clone()));
        }
    };
    let policy = &state.sync_policy;

    let Some(snap_dir) = slot.snapshot_dir.clone() else {
        let msg = format!("index '{}' has no snapshot_dir configured for /admin/sync", slot.name);
        slot.record_sync_error(&safe_url, checked_at, &msg);
        return Err(SyncError::NotConfigured(msg));
    };

    let (manifest_bytes, manifest_dir) = match fetch_manifest_bytes(client, &url, policy).await {
        Ok(pair) => pair,
        Err(e) => {
            slot.record_sync_error(&safe_url, checked_at, &e);
            return Err(SyncError::Failed(e));
        }
    };
    let manifest: Manifest = match serde_json::from_slice(&manifest_bytes) {
        Ok(m) => m,
        Err(e) => {
            let msg = format!("invalid manifest.json from '{safe_url}': {e}");
            slot.record_sync_error(&safe_url, checked_at, &msg);
            return Err(SyncError::Failed(msg));
        }
    };
    let target = match select_artifact(&url, &manifest, policy.allow_file_sync) {
        Ok(t) => t,
        Err(e) => {
            slot.record_sync_error(&safe_url, checked_at, &e);
            return Err(SyncError::Failed(e));
        }
    };

    let cfg_max_bytes = policy.max_sync_download_bytes;
    let max_download_bytes = match target.size_bytes {
        Some(sz) if sz > cfg_max_bytes => {
            let msg = format!(
                "manifest artifact '{}' size ({sz} bytes) exceeds max_sync_download_bytes ({cfg_max_bytes})",
                target.filename
            );
            slot.record_sync_error(&safe_url, checked_at, &msg);
            return Err(SyncError::Failed(msg));
        }
        Some(sz) => sz,
        None => cfg_max_bytes,
    };
    let max_uncompressed_bytes = match target.uncompressed_size_bytes {
        Some(sz) if sz > cfg_max_bytes => {
            let msg = format!(
                "manifest uncompressed index '{}' size ({sz} bytes) exceeds max_sync_download_bytes ({cfg_max_bytes})",
                target.filename
            );
            slot.record_sync_error(&safe_url, checked_at, &msg);
            return Err(SyncError::Failed(msg));
        }
        Some(sz) => sz,
        None => cfg_max_bytes,
    };

    // Lazily hash the startup index file once so fresh restarts skip redundant downloads when
    // the local file already matches `manifest.json`.
    let mut prev_status = slot.sync_status();
    if prev_status.current_sha256.is_none()
        && target.expected_uncompressed_sha256.is_some()
        && let Some(initial_path) = slot.current_path()
        && let Ok(Ok(digest)) = tokio::task::spawn_blocking(move || sha256_file_blocking(&initial_path)).await
    {
        prev_status = slot.set_initial_sha256_if_unset(digest);
    }

    let unchanged = prev_status
        .current_artifact_sha256
        .as_deref()
        .is_some_and(|cur| ct_eq(cur.as_bytes(), target.sha256.as_bytes()))
        || target.expected_uncompressed_sha256.as_deref().is_some_and(|exp| {
            prev_status.current_sha256.as_deref().is_some_and(|cur| ct_eq(cur.as_bytes(), exp.as_bytes()))
        });
    if unchanged {
        let status = slot.record_sync_up_to_date(&safe_url, checked_at);
        let live = slot.active_index();
        return Ok(SyncResultOut {
            index: slot.name.clone(),
            reloaded: false,
            skipped: true,
            artifact: Some(target.filename),
            sha256: status.current_sha256.clone().or(Some(target.sha256)),
            dataset: live.provenance.dataset.clone(),
            records: live.provenance.record_count,
            clusters: live.provenance.cluster_count,
            status,
        });
    }

    let dir_for_create = snap_dir.clone();
    let canon_snap_dir = match tokio::task::spawn_blocking(move || -> io::Result<PathBuf> {
        fs::create_dir_all(&dir_for_create)?;
        let sym = fs::symlink_metadata(&dir_for_create)?;
        if sym.file_type().is_symlink() {
            return Err(io::Error::new(io::ErrorKind::PermissionDenied, "snapshot_dir must not be a symlink"));
        }
        fs::canonicalize(&dir_for_create)
    })
    .await
    {
        Ok(Ok(d)) => d,
        Ok(Err(e)) => {
            let msg = format!("failed to prepare snapshot_dir '{}': {e}", snap_dir.display());
            slot.record_sync_error(&safe_url, checked_at, &msg);
            return Err(SyncError::Failed(msg));
        }
        Err(e) => {
            let msg = format!("snapshot_dir worker failed: {e}");
            slot.record_sync_error(&safe_url, checked_at, &msg);
            return Err(SyncError::Failed(msg));
        }
    };

    let seq = SYNC_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dl_path = canon_snap_dir.join(format!(".sync-{}-{pid}-{seq}.part", slot.name));
    let dl_guard = TempFileGuard::new(dl_path);

    let actual_artifact_sha = match download_to_file_with_sha256(
        client,
        &target.url,
        dl_guard.path(),
        max_download_bytes,
        policy,
        manifest_dir.as_deref(),
    )
    .await
    {
        Ok(h) => h,
        Err(e) => {
            dl_guard.remove_async().await;
            slot.record_sync_error(&safe_url, checked_at, &e);
            return Err(SyncError::Failed(e));
        }
    };

    if !ct_eq(actual_artifact_sha.as_bytes(), target.sha256.as_bytes()) {
        // Never leak actual computed digest in client response (avoids hash oracle).
        let msg = format!("artifact SHA-256 mismatch for '{}'", target.filename);
        dl_guard.remove_async().await;
        slot.record_sync_error(&safe_url, checked_at, &msg);
        return Err(SyncError::Failed(msg));
    }

    let (mut rmatch_guard, uncompressed_sha) = if target.gzipped {
        let src_gz = dl_guard.path().to_path_buf();
        let out_tmp = canon_snap_dir.join(format!(".sync-{}-{pid}-{seq}.rmatch.tmp", slot.name));
        let guard = TempFileGuard::new(out_tmp.clone());
        let dec_res = tokio::task::spawn_blocking(move || {
            let res = decompress_gzip_with_sha256(&src_gz, &out_tmp, max_uncompressed_bytes);
            let _ = fs::remove_file(&src_gz);
            res
        })
        .await
        .map_err(|e| format!("decompress worker failed: {e}"));
        let mut dl_guard = dl_guard;
        dl_guard.disarm();
        let unc_sha = match dec_res {
            Ok(Ok(h)) => h,
            Ok(Err(e)) | Err(e) => {
                guard.remove_async().await;
                slot.record_sync_error(&safe_url, checked_at, &e);
                return Err(SyncError::Failed(e));
            }
        };
        if let Some(ref expected_unc) = target.expected_uncompressed_sha256
            && !ct_eq(unc_sha.as_bytes(), expected_unc.as_bytes())
        {
            let msg = format!("decompressed artifact SHA-256 mismatch for '{}'", target.filename);
            guard.remove_async().await;
            slot.record_sync_error(&safe_url, checked_at, &msg);
            return Err(SyncError::Failed(msg));
        }
        (guard, unc_sha)
    } else {
        (dl_guard, actual_artifact_sha.clone())
    };

    // Validate RMATCH01 integrity with VerifyMode::Full BEFORE persisting/swapping.
    // Drop the verified mmap handle before atomic rename (required on Windows).
    let verify_path = rmatch_guard.path().to_path_buf();
    let verify_res = tokio::task::spawn_blocking(move || -> io::Result<()> {
        let verified = RmatchIndex::open(&verify_path, VerifyMode::Full)?;
        drop(verified);
        Ok(())
    })
    .await;

    match verify_res {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            let msg = format!("RMATCH01 verification failed for synced index: {e}");
            rmatch_guard.remove_async().await;
            slot.record_sync_error(&safe_url, checked_at, &msg);
            return Err(SyncError::Failed(msg));
        }
        Err(e) => {
            let msg = format!("sync verification worker failed: {e}");
            rmatch_guard.remove_async().await;
            slot.record_sync_error(&safe_url, checked_at, &msg);
            return Err(SyncError::Failed(msg));
        }
    }

    // Persist atomically to versioned `idx-<name>-<sha12>.rmatch` inside `canon_snap_dir`.
    let sha12 = uncompressed_sha[..12].to_string();
    let current_loaded_path = slot.current_path();
    let slot_name = slot.name.clone();
    let src_tmp_path = rmatch_guard.path().to_path_buf();
    let snap_dir_for_persist = canon_snap_dir.clone();

    let persist_res = tokio::task::spawn_blocking(move || -> io::Result<PathBuf> {
        let candidate_final = snap_dir_for_persist.join(format!("idx-{slot_name}-{sha12}.rmatch"));
        let final_path =
            if current_loaded_path.as_deref() == Some(candidate_final.as_path()) || candidate_final.exists() {
                snap_dir_for_persist.join(format!("idx-{slot_name}-{sha12}-{seq}.rmatch"))
            } else {
                candidate_final
            };
        rename_atomic(&src_tmp_path, &final_path)?;
        Ok(final_path)
    })
    .await;

    let final_path = match persist_res {
        Ok(Ok(p)) => {
            rmatch_guard.disarm();
            p
        }
        Ok(Err(e)) => {
            let msg = format!("failed to persist synced index: {e}");
            rmatch_guard.remove_async().await;
            slot.record_sync_error(&safe_url, checked_at, &msg);
            return Err(SyncError::Failed(msg));
        }
        Err(e) => {
            let msg = format!("sync persist worker failed: {e}");
            rmatch_guard.remove_async().await;
            slot.record_sync_error(&safe_url, checked_at, &msg);
            return Err(SyncError::Failed(msg));
        }
    };

    // Guard `final_path` until final mmap open and warmup succeed.
    let mut final_guard = TempFileGuard::new(final_path.clone());
    let path_for_open = final_path.clone();
    let warm_mode = slot.warm_mode;
    let open_res = tokio::task::spawn_blocking(move || -> io::Result<Arc<RmatchIndex>> {
        // Freshly verified with VerifyMode::Full immediately above before atomic rename.
        let idx = RmatchIndex::open(&path_for_open, VerifyMode::HeaderOnly)?;
        warm_mode.apply(&idx);
        Ok(Arc::new(idx))
    })
    .await;

    let new_idx = match open_res {
        Ok(Ok(idx)) => idx,
        Ok(Err(e)) => {
            let msg = format!("failed to open persisted synced index: {e}");
            final_guard.remove_async().await;
            slot.record_sync_error(&safe_url, checked_at, &msg);
            return Err(SyncError::Failed(msg));
        }
        Err(e) => {
            let msg = format!("sync open worker failed: {e}");
            final_guard.remove_async().await;
            slot.record_sync_error(&safe_url, checked_at, &msg);
            return Err(SyncError::Failed(msg));
        }
    };

    // Disarm guard before atomic swap so the live file is preserved.
    final_guard.disarm();
    let dataset = new_idx.provenance.dataset.clone();
    let records = new_idx.provenance.record_count;
    let clusters = new_idx.provenance.cluster_count;
    let old_idx = slot.swap_index(new_idx, final_path.clone());
    drop(old_idx);

    state.metrics.reloads_total.fetch_add(1, Ordering::Relaxed);
    let synced_at = now_unix();
    let (status, superseded) = slot.record_sync_success(
        &safe_url,
        checked_at,
        synced_at,
        uncompressed_sha.clone(),
        actual_artifact_sha,
        final_path,
    );

    if !superseded.is_empty() {
        let removed = tokio::task::spawn_blocking(move || {
            let mut done = Vec::new();
            for old_path in superseded {
                if fs::remove_file(&old_path).is_ok() || !old_path.exists() {
                    done.push(old_path);
                }
            }
            done
        })
        .await
        .unwrap_or_default();
        slot.mark_superseded_removed(&removed);
    }

    Ok(SyncResultOut {
        index: slot.name.clone(),
        reloaded: true,
        skipped: false,
        artifact: Some(target.filename),
        sha256: Some(uncompressed_sha),
        dataset,
        records,
        clusters,
        status,
    })
}

/// Spawn background periodic sync watchers for all index slots configured with `manifest_url` and
/// a positive `sync_interval`.
#[must_use]
pub fn spawn_sync_watchers(state: &ServiceState) -> Vec<tokio::task::JoinHandle<()>> {
    let mut handles = Vec::new();
    for slot in state.indexes.values() {
        let Some(interval) = slot.sync_interval else {
            continue;
        };
        if slot.manifest_url.is_none() || interval.is_zero() {
            continue;
        }
        let st = state.clone();
        let sl = Arc::clone(slot);
        handles.push(tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                ticker.tick().await;
                let _ = sync_index(&st, &sl, None).await;
            }
        }));
    }
    handles
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_manifest_relative_same_origin_and_rejects_traversal_and_cross_origin() {
        assert_eq!(
            resolve_artifact_url("https://r2.example.com/indexes/crm/manifest.json", "crm.rmatch.gz", false).unwrap(),
            "https://r2.example.com/indexes/crm/crm.rmatch.gz"
        );
        assert_eq!(
            resolve_artifact_url(
                "https://r2.example.com/a/manifest.json?token=secret",
                "https://r2.example.com/b/idx.rmatch",
                false
            )
            .unwrap(),
            "https://r2.example.com/b/idx.rmatch"
        );
        // Cross-origin, HTTPS->HTTP downgrade, embedded userinfo, file:// from https, traversal rejected.
        assert!(
            resolve_artifact_url("https://r2.example.com/a/manifest.json", "https://cdn.example.com/b.rmatch", false)
                .is_err()
        );
        assert!(
            resolve_artifact_url("https://r2.example.com/a/manifest.json", "http://r2.example.com/b.rmatch", false)
                .is_err()
        );
        assert!(
            resolve_artifact_url(
                "https://r2.example.com/a/manifest.json",
                "https://user:pass@r2.example.com/b.rmatch",
                false
            )
            .is_err()
        );
        assert!(resolve_artifact_url("https://r2.example.com/a/manifest.json", "file:///etc/passwd", true).is_err());
        assert!(resolve_artifact_url("https://r2.example.com/a/manifest.json", "../secret.rmatch", false).is_err());
        assert!(resolve_artifact_url("https://r2.example.com/a/manifest.json", "%2e%2e/secret.rmatch", false).is_err());
        assert!(resolve_artifact_url("https://r2.example.com/a/manifest.json", "a%2f..%2fb.rmatch", false).is_err());
        assert!(resolve_artifact_url("https://r2.example.com/a/manifest.json", "a%5cb.rmatch", false).is_err());
        assert!(resolve_artifact_url("https://r2.example.com/a/manifest.json", "a%00.rmatch", false).is_err());
    }

    #[test]
    fn hardens_file_urls_redaction_and_ssrf_ip_classification() {
        assert!(parse_file_url("file://server/share/idx.rmatch").is_err());
        assert!(parse_file_url("file:////server/share/idx.rmatch").is_err());
        assert!(parse_file_url("file:///C:/foo/%2e%2e/bar.rmatch").is_err());
        assert!(parse_file_url("file:///tmp/%2fetc/passwd").is_err());
        assert!(parse_file_url("file:///tmp/a%00b.rmatch").is_err());
        assert!(parse_file_url("file:///tmp/../etc/passwd").is_err());

        assert_eq!(
            redact_url("https://user:supersecret@r2.example.com/ds/manifest.json?X-Amz-Signature=deadbeef#frag"),
            "https://r2.example.com/ds/manifest.json"
        );

        for bad in [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "0.0.0.0",
            "224.0.0.1",
            "100.64.0.1",
            "192.0.0.1",
            "198.18.0.1",
            "198.19.255.254",
            "::1",
            "::",
            "fe80::1",
            "fc00::1",
            "ff02::1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "64:ff9b::1",
            "100::1",
            "2001::4136:e378:8000:63bf:3fff:fdd2",
            "2002:7f00:1::1",
            "2002:c000:204::1",
        ] {
            let ip: IpAddr = bad.parse().unwrap();
            assert!(is_forbidden_sync_ip(ip), "expected {bad} to be forbidden");
        }
        for good in ["1.1.1.1", "8.8.8.8", "93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"] {
            let ip: IpAddr = good.parse().unwrap();
            assert!(!is_forbidden_sync_ip(ip), "expected {good} to be allowed");
        }
    }

    #[test]
    fn custom_ca_bundle_fails_closed_on_missing_or_malformed_pem() {
        let missing = std::env::temp_dir().join("rmatch_nonexistent_ca_bundle_999.pem");
        assert!(load_custom_ca_certs(Some(&missing)).is_err());

        let bad_pem = std::env::temp_dir().join(format!("rmatch_bad_ca_{}.pem", std::process::id()));
        fs::write(&bad_pem, b"not a pem certificate").unwrap();
        let res = load_custom_ca_certs(Some(&bad_pem));
        let _ = fs::remove_file(&bad_pem);
        assert!(res.is_err());
    }

    #[test]
    fn select_artifact_only_pairs_matching_uncompressed_stem() {
        let sha_gz = "a".repeat(64);
        let sha_other = "b".repeat(64);
        let sha_same = "c".repeat(64);

        let mismatched = Manifest {
            schema_version: Some(1),
            dataset: Some("crm".to_string()),
            files: BTreeMap::from([
                (
                    "crm.rmatch.gz".to_string(),
                    ManifestFile { size_bytes: Some(100), sha256: sha_gz.clone(), url: None },
                ),
                ("unrelated.rmatch".to_string(), ManifestFile { size_bytes: Some(500), sha256: sha_other, url: None }),
            ]),
        };
        let picked = select_artifact("https://r2.example.com/bundle/manifest.json", &mismatched, false).unwrap();
        assert_eq!(picked.filename, "crm.rmatch.gz");
        assert!(picked.expected_uncompressed_sha256.is_none());
        assert!(picked.uncompressed_size_bytes.is_none());

        let matched = Manifest {
            schema_version: Some(1),
            dataset: Some("crm".to_string()),
            files: BTreeMap::from([
                ("crm.rmatch.gz".to_string(), ManifestFile { size_bytes: Some(100), sha256: sha_gz, url: None }),
                ("crm.rmatch".to_string(), ManifestFile { size_bytes: Some(500), sha256: sha_same.clone(), url: None }),
            ]),
        };
        let picked2 = select_artifact("https://r2.example.com/bundle/manifest.json", &matched, false).unwrap();
        assert_eq!(picked2.expected_uncompressed_sha256.as_deref(), Some(sha_same.as_str()));
        assert_eq!(picked2.uncompressed_size_bytes, Some(500));
    }
}
