//! `rmatchd`: production read-only real-time HTTP/1.1 entity matching daemon, multi-index
//! routing, R2/S3 manifest `/admin/sync`, Explorer UI, Prometheus metrics, `OpenAPI` 3.1, Bearer
//! auth, atomic hot-reload, and MCP 2025-03-26 endpoint.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{self, Read as _};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rmatch_core::index::{RmatchIndex, VerifyMode};
use rmatch_service::{
    ExtraIndexOptions, ServiceConfig, ServiceOptions, WarmMode, check_bind_auth_policy, is_valid_index_name,
    sync::spawn_sync_watchers, try_build_service, validate_origin_entry,
};
use tokio::net::TcpListener;

const MAX_CONFIG_FILE_BYTES: u64 = 4 << 20;

fn read_config_file_bounded(path: &Path) -> io::Result<String> {
    let fin = File::open(path)?;
    let meta = fin.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("config path '{}' is not a regular file", path.display()),
        ));
    }
    if meta.len() > MAX_CONFIG_FILE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("config file '{}' exceeds 4 MiB limit", path.display()),
        ));
    }
    let mut raw = String::new();
    fin.take(MAX_CONFIG_FILE_BYTES.saturating_add(1)).read_to_string(&mut raw)?;
    if (raw.len() as u64) > MAX_CONFIG_FILE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("config file '{}' exceeds 4 MiB limit", path.display()),
        ));
    }
    Ok(raw)
}

#[derive(Default)]
struct DefaultIndexCliOverrides {
    index: Option<PathBuf>,
    snapshot_dir: Option<PathBuf>,
    verify: Option<VerifyMode>,
    warm: Option<WarmMode>,
    manifest_url: Option<String>,
    sync_interval_secs: Option<u64>,
}

type ResolvedDefaultIndex = (PathBuf, Option<PathBuf>, VerifyMode, WarmMode, Option<String>, Option<u64>);

fn resolve_default_index_settings(
    cfg: &ServiceConfig,
    cli: &DefaultIndexCliOverrides,
) -> Result<ResolvedDefaultIndex, String> {
    if cfg.max_sync_download_bytes == 0 {
        return Err("max_sync_download_bytes must be > 0".to_string());
    }
    if let Some(ic) = cfg.indexes.get(&cfg.default_index) {
        Ok((
            cli.index.clone().unwrap_or_else(|| ic.index.clone()),
            cli.snapshot_dir.clone().or_else(|| ic.snapshot_dir.clone()).or_else(|| cfg.snapshot_dir.clone()),
            cli.verify.or(ic.verify_mode).unwrap_or(cfg.verify_mode),
            cli.warm.or(ic.warm_mode).unwrap_or(cfg.warm_mode),
            cli.manifest_url.clone().or_else(|| ic.manifest_url.clone()).or_else(|| cfg.manifest_url.clone()),
            cli.sync_interval_secs.or(ic.sync_interval_secs).or(cfg.sync_interval_secs),
        ))
    } else {
        let path = cli.index.clone().or_else(|| cfg.index.clone()).ok_or_else(|| {
            "missing required --index <INDEX.rmatch> (or index / [indexes.<name>] in --config)".to_string()
        })?;
        Ok((
            path,
            cli.snapshot_dir.clone().or_else(|| cfg.snapshot_dir.clone()),
            cli.verify.unwrap_or(cfg.verify_mode),
            cli.warm.unwrap_or(cfg.warm_mode),
            cli.manifest_url.clone().or_else(|| cfg.manifest_url.clone()),
            cli.sync_interval_secs.or(cfg.sync_interval_secs),
        ))
    }
}

const USAGE: &str = "\
rmatchd — Production Real-Time Entity Resolution Daemon (HTTP/1.1 + Explorer UI + MCP 2025-03-26)

USAGE:
  rmatchd --index <INDEX.rmatch> [OPTIONS]
  rmatchd --config <rmatchd.toml> [OPTIONS]

OPTIONS:
  --config <FILE>          Load declarative rmatchd.toml configuration (CLI flags override file)
  --index <FILE>           Path to RMATCH01 binary index
  --snapshot-dir <DIR>     Allowed root directory for POST /admin/reload (default: index parent dir)
  --bind <ADDR>            Bind address (default: 127.0.0.1:8090 or RMATCH_BIND)
  --api-key <TOKEN>        Require constant-time Bearer token on /v1/*, /mcp, /metrics (or RMATCH_API_KEY)
  --admin-api-key <TOKEN>  Dedicated Bearer token required for /admin/* endpoints (or RMATCH_ADMIN_API_KEY)
  --allow-unauthenticated  Allow binding a non-loopback address without --api-key (trusted private networks only)
  --public-metrics         Allow unauthenticated GET /metrics even when --api-key is set
  --allowed-origin <URL>   Allowlisted browser Origin (repeatable, e.g. https://ui.example.com)
  --verify                 Full CRC32C section verification on open & hot-reload
  --trusted-open           Header-only CRC32C verification (<1 ms open for trusted snapshots)
  --warm-hybrid            Advise MADV_RANDOM on cold blobs + prefault hot fence/TF headers (default)
  --warm                   Prefault all hot index arrays into RAM
  --no-warm                Leave OS page cache completely lazy
  --max-concurrency <N>    Max concurrent blocking query workers
  --max-batch-size <N>     Max records per POST /v1/match/batch request (default: 1000)
  --manifest-url <URL>     R2/S3/HTTPS manifest.json URL for /admin/sync on default index
  --sync-interval <SECS>   Periodic background manifest sync interval in seconds
  --allow-file-sync        Allow file:// URLs during /admin/sync (local testing only)
  --allow-private-sync     Allow private/loopback/link-local targets during /admin/sync
  --allow-http-sync        Allow plaintext http:// URLs during /admin/sync (default: HTTPS only)
  --sync-ca-cert <FILE>    Custom PEM CA certificate bundle for HTTPS /admin/sync (or SSL_CERT_FILE)
  -h, --help               Print help
  -V, --version            Print version

ENVIRONMENT:
  RMATCH_BIND              Default bind address when --bind and config are omitted
  RMATCH_API_KEY           Default read/query Bearer API key when --api-key and config are omitted
  RMATCH_ADMIN_API_KEY     Default admin Bearer API key when --admin-api-key and config are omitted
  RMATCH_SNAPSHOT_DIR      Default allowed root directory for /admin/reload
";

/// Normalize `--flag=value` into `["--flag", "value"]` while preserving standalone flags and values.
fn normalize_cli_args(raw: Vec<String>) -> Vec<String> {
    let mut out = Vec::with_capacity(raw.len());
    let mut expect_val = false;
    for a in raw {
        if expect_val {
            out.push(a);
            expect_val = false;
            continue;
        }
        if let Some((k, v)) = a.split_once('=')
            && matches!(
                k,
                "--config"
                    | "--index"
                    | "--snapshot-dir"
                    | "--bind"
                    | "--api-key"
                    | "--admin-api-key"
                    | "--allowed-origin"
                    | "--max-concurrency"
                    | "--max-batch-size"
                    | "--manifest-url"
                    | "--sync-interval"
                    | "--sync-ca-cert"
            )
        {
            out.push(k.to_string());
            out.push(v.to_string());
            continue;
        }
        if matches!(
            a.as_str(),
            "--config"
                | "--index"
                | "--snapshot-dir"
                | "--bind"
                | "--api-key"
                | "--admin-api-key"
                | "--allowed-origin"
                | "--max-concurrency"
                | "--max-batch-size"
                | "--manifest-url"
                | "--sync-interval"
                | "--sync-ca-cert"
        ) {
            expect_val = true;
        }
        out.push(a);
    }
    out
}

#[tokio::main]
#[expect(
    clippy::too_many_lines,
    reason = "daemon entrypoint parses CLI, env, and TOML config before starting HTTP server"
)]
async fn main() -> ExitCode {
    let args = normalize_cli_args(env::args().skip(1).collect());
    if args.is_empty() {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }

    // Pass 1: parse CLI flags properly (skipping flag values so e.g. `--api-key -h` never prints help)
    // and locate optional `--config <rmatchd.toml>`.
    let mut config_path: Option<PathBuf> = None;
    {
        let mut i = 0usize;
        while i < args.len() {
            match args[i].as_str() {
                "--help" | "-h" => {
                    print!("{USAGE}");
                    return ExitCode::SUCCESS;
                }
                "--version" | "-V" => {
                    println!("rmatchd {}", env!("CARGO_PKG_VERSION"));
                    return ExitCode::SUCCESS;
                }
                "--config" => {
                    if i + 1 >= args.len() {
                        eprintln!("error: flag '--config' requires a value");
                        return ExitCode::FAILURE;
                    }
                    config_path = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                }
                "--index" | "--snapshot-dir" | "--bind" | "--api-key" | "--admin-api-key" | "--allowed-origin"
                | "--max-concurrency" | "--max-batch-size" | "--manifest-url" | "--sync-interval"
                | "--sync-ca-cert" => {
                    if i + 1 >= args.len() {
                        eprintln!("error: flag '{}' requires a value", args[i]);
                        return ExitCode::FAILURE;
                    }
                    i += 2;
                }
                "--allow-unauthenticated"
                | "--public-metrics"
                | "--verify"
                | "--trusted-open"
                | "--warm"
                | "--warm-hybrid"
                | "--no-warm"
                | "--allow-file-sync"
                | "--allow-private-sync"
                | "--allow-http-sync" => {
                    i += 1;
                }
                other => {
                    eprintln!("unknown argument: {other}");
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    // Precedence: built-in defaults < env vars (RMATCH_BIND / RMATCH_API_KEY) < rmatchd.toml < CLI flags.
    // Read `rmatchd.toml` once and parse both table presence and typed config from the same string.
    let mut cfg = ServiceConfig::default();
    let mut config_set_bind = false;
    if let Some(ref cp) = config_path {
        let raw = match read_config_file_bounded(cp) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error reading {}: {e}", cp.display());
                return ExitCode::FAILURE;
            }
        };
        let tbl: toml::Table = match raw.parse() {
            Ok(t) => t,
            Err(e) => {
                eprintln!("error parsing {}: {e}", cp.display());
                return ExitCode::FAILURE;
            }
        };
        config_set_bind = tbl.contains_key("bind");
        match toml::Value::Table(tbl).try_into::<ServiceConfig>() {
            Ok(file_cfg) => cfg = file_cfg,
            Err(e) => {
                eprintln!("error parsing {}: {e}", cp.display());
                return ExitCode::FAILURE;
            }
        }
    }
    if !config_set_bind
        && let Ok(env_bind) = env::var("RMATCH_BIND")
        && !env_bind.trim().is_empty()
    {
        cfg.bind = env_bind;
    }
    if cfg.api_key.as_ref().is_none_or(|k| k.trim().is_empty())
        && let Ok(env_key) = env::var("RMATCH_API_KEY")
        && !env_key.trim().is_empty()
    {
        cfg.api_key = Some(env_key);
    }
    if cfg.admin_api_key.as_ref().is_none_or(|k| k.trim().is_empty())
        && let Ok(env_admin) = env::var("RMATCH_ADMIN_API_KEY")
        && !env_admin.trim().is_empty()
    {
        cfg.admin_api_key = Some(env_admin);
    }
    if cfg.snapshot_dir.is_none()
        && let Ok(env_dir) = env::var("RMATCH_SNAPSHOT_DIR")
        && !env_dir.trim().is_empty()
    {
        cfg.snapshot_dir = Some(PathBuf::from(env_dir));
    }

    let mut cli_overrides = DefaultIndexCliOverrides::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" if i + 1 < args.len() => {
                i += 2;
            }
            "--index" if i + 1 < args.len() => {
                let p = PathBuf::from(&args[i + 1]);
                cfg.index = Some(p.clone());
                cli_overrides.index = Some(p);
                i += 2;
            }
            "--snapshot-dir" if i + 1 < args.len() => {
                let p = PathBuf::from(&args[i + 1]);
                cfg.snapshot_dir = Some(p.clone());
                cli_overrides.snapshot_dir = Some(p);
                i += 2;
            }
            "--bind" if i + 1 < args.len() => {
                cfg.bind = args[i + 1].clone();
                i += 2;
            }
            "--api-key" if i + 1 < args.len() => {
                if args[i + 1].trim().is_empty() {
                    eprintln!("error: --api-key must not be empty or whitespace-only");
                    return ExitCode::FAILURE;
                }
                cfg.api_key = Some(args[i + 1].clone());
                i += 2;
            }
            "--admin-api-key" if i + 1 < args.len() => {
                if args[i + 1].trim().is_empty() {
                    eprintln!("error: --admin-api-key must not be empty or whitespace-only");
                    return ExitCode::FAILURE;
                }
                cfg.admin_api_key = Some(args[i + 1].clone());
                i += 2;
            }
            "--allowed-origin" if i + 1 < args.len() => {
                cfg.allowed_origins.push(args[i + 1].clone());
                i += 2;
            }
            "--allow-unauthenticated" => {
                cfg.allow_unauthenticated = true;
                i += 1;
            }
            "--public-metrics" => {
                cfg.public_metrics = true;
                i += 1;
            }
            "--max-concurrency" if i + 1 < args.len() => {
                if let Ok(n) = args[i + 1].parse::<usize>() {
                    cfg.max_concurrency = Some(n);
                    i += 2;
                } else {
                    eprintln!("error: invalid integer for --max-concurrency: {}", args[i + 1]);
                    return ExitCode::FAILURE;
                }
            }
            "--max-batch-size" if i + 1 < args.len() => match args[i + 1].parse::<usize>() {
                Ok(n) if n > 0 => {
                    cfg.max_batch_size = n;
                    i += 2;
                }
                _ => {
                    eprintln!("error: invalid positive integer for --max-batch-size: {}", args[i + 1]);
                    return ExitCode::FAILURE;
                }
            },
            "--verify" => {
                cli_overrides.verify = Some(VerifyMode::Full);
                i += 1;
            }
            "--trusted-open" => {
                cli_overrides.verify = Some(VerifyMode::HeaderOnly);
                i += 1;
            }
            "--warm" => {
                cli_overrides.warm = Some(WarmMode::Full);
                i += 1;
            }
            "--warm-hybrid" => {
                cli_overrides.warm = Some(WarmMode::Hybrid);
                i += 1;
            }
            "--no-warm" => {
                cli_overrides.warm = Some(WarmMode::None);
                i += 1;
            }
            "--manifest-url" if i + 1 < args.len() => {
                let u = args[i + 1].clone();
                cfg.manifest_url = Some(u.clone());
                cli_overrides.manifest_url = Some(u);
                i += 2;
            }
            "--sync-interval" if i + 1 < args.len() => match args[i + 1].parse::<u64>() {
                Ok(n) if n > 0 => {
                    cfg.sync_interval_secs = Some(n);
                    cli_overrides.sync_interval_secs = Some(n);
                    i += 2;
                }
                _ => {
                    eprintln!("error: invalid positive integer for --sync-interval: {}", args[i + 1]);
                    return ExitCode::FAILURE;
                }
            },
            "--sync-ca-cert" if i + 1 < args.len() => {
                cfg.sync_ca_cert_file = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--allow-file-sync" => {
                cfg.allow_file_sync = true;
                i += 1;
            }
            "--allow-private-sync" => {
                cfg.allow_private_sync_urls = true;
                i += 1;
            }
            "--allow-http-sync" => {
                cfg.allow_insecure_http_sync = true;
                i += 1;
            }
            other => {
                eprintln!("unknown argument: {other}");
                return ExitCode::FAILURE;
            }
        }
    }

    if let Err(msg) = cfg.auth.validate() {
        eprintln!("error: invalid [auth] configuration: {msg}");
        return ExitCode::FAILURE;
    }

    for origin in &cfg.allowed_origins {
        if !validate_origin_entry(origin) {
            eprintln!(
                "error: invalid allowed_origin '{origin}': expected http(s)://host[:port] without path, query, or userinfo"
            );
            return ExitCode::FAILURE;
        }
    }
    let verify = cli_overrides.verify.unwrap_or(cfg.verify_mode);
    let warm_mode = cli_overrides.warm.unwrap_or(cfg.warm_mode);

    let has_api = cfg.api_key.as_ref().is_some_and(|k| !k.trim().is_empty());
    let has_admin = cfg.admin_api_key.as_ref().is_some_and(|k| !k.trim().is_empty());
    let has_auth = has_api || cfg.auth.enabled;
    if let Ok(parsed_addr) = cfg.bind.parse::<SocketAddr>()
        && let Err(msg) = check_bind_auth_policy(parsed_addr, has_auth, cfg.allow_unauthenticated)
    {
        eprintln!("error: {msg}");
        return ExitCode::FAILURE;
    }

    if !is_valid_index_name(&cfg.default_index) {
        eprintln!("error: invalid default_index '{}': must match ^[a-z0-9][a-z0-9_-]{{0,63}}$", cfg.default_index);
        return ExitCode::FAILURE;
    }
    for name in cfg.indexes.keys() {
        if !is_valid_index_name(name) {
            eprintln!("error: invalid index name '{name}': must match ^[a-z0-9][a-z0-9_-]{{0,63}}$");
            return ExitCode::FAILURE;
        }
    }

    let (default_path, default_snap_dir, default_verify, default_warm, default_manifest, default_sync_secs) =
        match resolve_default_index_settings(&cfg, &cli_overrides) {
            Ok(resolved) => resolved,
            Err(msg) => {
                eprintln!("error: {msg}");
                return ExitCode::FAILURE;
            }
        };

    let t0 = Instant::now();
    let idx = match RmatchIndex::open(&default_path, default_verify) {
        Ok(idx) => {
            default_warm.apply(&idx);
            Arc::new(idx)
        }
        Err(e) => {
            eprintln!("error opening {}: {e}", default_path.display());
            return ExitCode::FAILURE;
        }
    };
    let open_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut extra_indexes = BTreeMap::new();
    for (name, ic) in &cfg.indexes {
        if name == &cfg.default_index {
            continue;
        }
        let vm = cli_overrides.verify.or(ic.verify_mode).unwrap_or(verify);
        let wm = cli_overrides.warm.or(ic.warm_mode).unwrap_or(warm_mode);
        let opened = match RmatchIndex::open(&ic.index, vm) {
            Ok(i) => {
                wm.apply(&i);
                Arc::new(i)
            }
            Err(e) => {
                eprintln!("error opening index '{name}' ({}): {e}", ic.index.display());
                return ExitCode::FAILURE;
            }
        };
        extra_indexes.insert(
            name.clone(),
            ExtraIndexOptions {
                index: opened,
                index_path: Some(ic.index.clone()),
                snapshot_dir: ic.snapshot_dir.clone().or_else(|| cfg.snapshot_dir.clone()),
                verify_mode: vm,
                warm_mode: wm,
                manifest_url: ic.manifest_url.clone(),
                sync_interval: ic.sync_interval_secs.filter(|&s| s > 0).map(Duration::from_secs),
            },
        );
    }

    let listener = match TcpListener::bind(&cfg.bind).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error binding {}: {e}", cfg.bind);
            return ExitCode::FAILURE;
        }
    };
    if let Ok(local_addr) = listener.local_addr()
        && let Err(msg) = check_bind_auth_policy(local_addr, has_auth, cfg.allow_unauthenticated)
    {
        eprintln!("error: {msg}");
        return ExitCode::FAILURE;
    }

    #[cfg(feature = "enterprise-auth")]
    let enterprise_auth = if cfg.auth.enabled {
        match rmatch_service::enterprise_auth::RmatchAuthRuntime::from_config(&cfg.auth).await {
            Ok(rt) => Some(Arc::new(rt)),
            Err(e) => {
                eprintln!("error initializing enterprise [auth]: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let auth_label = match (cfg.auth.enabled, has_api, has_admin) {
        (true, true, _) => "enterprise+bearer",
        (true, false, _) => "enterprise-auth",
        (false, true, true) => "bearer+admin",
        (false, true, false) => "bearer-auth",
        (false, false, true) => "admin-only",
        (false, false, false) => "open",
    };
    println!(
        "rmatchd listening on http://{} | default_index={} ({}, {} records, {} clusters, opened in {open_ms:.2} ms, extra_indexes={}, warm={default_warm:?}, auth={auth_label})",
        cfg.bind,
        cfg.default_index,
        default_path.display(),
        idx.record_count(),
        idx.cluster_count(),
        extra_indexes.len(),
    );
    println!("  Explorer UI:  http://{}/", cfg.bind);
    println!("  Match API:    POST http://{}/v1/match (+ /v1/indexes/{{name}}/match)", cfg.bind);
    println!("  OpenAPI 3.1:  GET  http://{}/openapi.json", cfg.bind);
    println!("  Metrics:      GET  http://{}/metrics", cfg.bind);
    println!("  MCP endpoint: POST http://{}/mcp (2025-03-26)", cfg.bind);
    if cfg.auth.enabled {
        println!("  Auth routes:  http://{}{}/login", cfg.bind, cfg.auth.mount_prefix);
    }

    let (app, state) = match try_build_service(
        idx,
        ServiceOptions {
            index_path: Some(default_path),
            snapshot_dir: default_snap_dir,
            default_index: cfg.default_index,
            extra_indexes,
            manifest_url: default_manifest,
            sync_interval: default_sync_secs.filter(|&s| s > 0).map(Duration::from_secs),
            allow_file_sync: cfg.allow_file_sync,
            allow_private_sync_urls: cfg.allow_private_sync_urls,
            allow_insecure_http_sync: cfg.allow_insecure_http_sync,
            max_sync_download_bytes: cfg.max_sync_download_bytes,
            sync_ca_cert_file: cfg.sync_ca_cert_file,
            verify_mode: default_verify,
            warm_mode: default_warm,
            api_key: cfg.api_key,
            admin_api_key: cfg.admin_api_key,
            public_metrics: cfg.public_metrics,
            allowed_origins: cfg.allowed_origins,
            max_concurrency: cfg.max_concurrency,
            max_batch_size: cfg.max_batch_size,
            #[cfg(feature = "enterprise-auth")]
            enterprise_auth: enterprise_auth.clone(),
        },
    ) {
        Ok(pair) => pair,
        Err(e) => {
            eprintln!("error initializing service: {e}");
            return ExitCode::FAILURE;
        }
    };
    let watchers = spawn_sync_watchers(&state);
    let serve_res = axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>())
        .with_graceful_shutdown(shutdown_signal())
        .await;
    for w in watchers {
        w.abort();
    }
    #[cfg(feature = "enterprise-auth")]
    if let Some(rt) = enterprise_auth {
        rt.shutdown().await;
    }
    if let Err(e) = serve_res {
        eprintln!("server error: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmatch_service::IndexConfig;

    #[test]
    fn cli_overrides_win_over_named_default_index_table_and_zero_sync_limit_is_rejected() {
        let mut cfg = ServiceConfig {
            default_index: "crm".to_string(),
            snapshot_dir: Some(PathBuf::from("/top/snaps")),
            verify_mode: VerifyMode::Structural,
            warm_mode: WarmMode::Hybrid,
            manifest_url: Some("https://top.example.com/manifest.json".to_string()),
            sync_interval_secs: Some(60),
            ..ServiceConfig::default()
        };
        cfg.indexes.insert(
            "crm".to_string(),
            IndexConfig {
                index: PathBuf::from("/cfg/crm.rmatch"),
                snapshot_dir: Some(PathBuf::from("/cfg/snaps")),
                verify_mode: Some(VerifyMode::HeaderOnly),
                warm_mode: Some(WarmMode::Full),
                manifest_url: Some("https://cfg.example.com/manifest.json".to_string()),
                sync_interval_secs: Some(120),
            },
        );

        // Without CLI overrides, [indexes.crm] wins over top-level defaults.
        let none = DefaultIndexCliOverrides::default();
        let (path, snap, verify, warm, manifest, interval) =
            resolve_default_index_settings(&cfg, &none).expect("valid config");
        assert_eq!(path, PathBuf::from("/cfg/crm.rmatch"));
        assert_eq!(snap, Some(PathBuf::from("/cfg/snaps")));
        assert_eq!(verify, VerifyMode::HeaderOnly);
        assert_eq!(warm, WarmMode::Full);
        assert_eq!(manifest.as_deref(), Some("https://cfg.example.com/manifest.json"));
        assert_eq!(interval, Some(120));

        // Explicit CLI overrides MUST win over [indexes.crm].
        let cli = DefaultIndexCliOverrides {
            index: Some(PathBuf::from("/cli/override.rmatch")),
            snapshot_dir: Some(PathBuf::from("/cli/snaps")),
            verify: Some(VerifyMode::Full),
            warm: Some(WarmMode::None),
            manifest_url: Some("https://cli.example.com/manifest.json".to_string()),
            sync_interval_secs: Some(30),
        };
        let (path, snap, verify, warm, manifest, interval) =
            resolve_default_index_settings(&cfg, &cli).expect("valid cli override");
        assert_eq!(path, PathBuf::from("/cli/override.rmatch"));
        assert_eq!(snap, Some(PathBuf::from("/cli/snaps")));
        assert_eq!(verify, VerifyMode::Full);
        assert_eq!(warm, WarmMode::None);
        assert_eq!(manifest.as_deref(), Some("https://cli.example.com/manifest.json"));
        assert_eq!(interval, Some(30));

        // Zero max_sync_download_bytes must be rejected.
        cfg.max_sync_download_bytes = 0;
        assert!(resolve_default_index_settings(&cfg, &none).is_err());
    }

    #[test]
    fn read_config_file_bounded_rejects_directories_and_oversized_files() {
        let dir = std::env::temp_dir().join(format!("rmatchd_cfg_bound_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        assert!(read_config_file_bounded(&dir).is_err());

        let big_file = dir.join("oversized.toml");
        let oversize = vec![b'#'; usize::try_from(MAX_CONFIG_FILE_BYTES).unwrap() + 16];
        std::fs::write(&big_file, oversize).unwrap();
        assert!(read_config_file_bounded(&big_file).is_err());

        let ok_file = dir.join("ok.toml");
        std::fs::write(&ok_file, "bind = \"127.0.0.1:8090\"\n").unwrap();
        assert_eq!(read_config_file_bounded(&ok_file).unwrap(), "bind = \"127.0.0.1:8090\"\n");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
