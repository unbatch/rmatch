//! `rmatchd`: production read-only real-time HTTP/1.1 entity matching daemon, Explorer UI,
//! Prometheus metrics, `OpenAPI` 3.1, Bearer auth, atomic hot-reload, and MCP 2025-03-26 endpoint.

use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use rmatch_core::index::{RmatchIndex, VerifyMode};
use rmatch_service::{
    ServiceConfig, ServiceOptions, WarmMode, check_bind_auth_policy, try_build_router_with_options,
    validate_origin_entry,
};
use tokio::net::TcpListener;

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
                | "--max-concurrency" | "--max-batch-size" => {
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
                | "--no-warm" => {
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
        let raw = match std::fs::read_to_string(cp) {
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

    let mut verify_override: Option<VerifyMode> = None;
    let mut warm_mode = cfg.warm_mode;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" if i + 1 < args.len() => {
                i += 2;
            }
            "--index" if i + 1 < args.len() => {
                cfg.index = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--snapshot-dir" if i + 1 < args.len() => {
                cfg.snapshot_dir = Some(PathBuf::from(&args[i + 1]));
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
                verify_override = Some(VerifyMode::Full);
                i += 1;
            }
            "--trusted-open" => {
                verify_override = Some(VerifyMode::HeaderOnly);
                i += 1;
            }
            "--warm" => {
                warm_mode = WarmMode::Full;
                i += 1;
            }
            "--warm-hybrid" => {
                warm_mode = WarmMode::Hybrid;
                i += 1;
            }
            "--no-warm" => {
                warm_mode = WarmMode::None;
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
    let verify = verify_override.unwrap_or(cfg.verify_mode);

    let has_api = cfg.api_key.as_ref().is_some_and(|k| !k.trim().is_empty());
    let has_admin = cfg.admin_api_key.as_ref().is_some_and(|k| !k.trim().is_empty());
    let has_auth = has_api || cfg.auth.enabled;
    if let Ok(parsed_addr) = cfg.bind.parse::<SocketAddr>()
        && let Err(msg) = check_bind_auth_policy(parsed_addr, has_auth, cfg.allow_unauthenticated)
    {
        eprintln!("error: {msg}");
        return ExitCode::FAILURE;
    }

    let Some(path) = cfg.index.clone() else {
        eprintln!("error: missing required --index <INDEX.rmatch> (or index in --config)");
        return ExitCode::FAILURE;
    };

    let t0 = Instant::now();
    let idx = match RmatchIndex::open(&path, verify) {
        Ok(idx) => {
            warm_mode.apply(&idx);
            Arc::new(idx)
        }
        Err(e) => {
            eprintln!("error opening {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
    };
    let open_ms = t0.elapsed().as_secs_f64() * 1000.0;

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
        "rmatchd listening on http://{} | index={} ({} records, {} clusters, opened in {open_ms:.2} ms, warm={warm_mode:?}, auth={auth_label})",
        cfg.bind,
        path.display(),
        idx.record_count(),
        idx.cluster_count(),
    );
    println!("  Explorer UI:  http://{}/", cfg.bind);
    println!("  Match API:    POST http://{}/v1/match (+ /v1/match/batch)", cfg.bind);
    println!("  OpenAPI 3.1:  GET  http://{}/openapi.json", cfg.bind);
    println!("  Metrics:      GET  http://{}/metrics", cfg.bind);
    println!("  MCP endpoint: POST http://{}/mcp (2025-03-26)", cfg.bind);
    if cfg.auth.enabled {
        println!("  Auth routes:  http://{}{}/login", cfg.bind, cfg.auth.mount_prefix);
    }

    let app = match try_build_router_with_options(
        idx,
        ServiceOptions {
            index_path: Some(path),
            snapshot_dir: cfg.snapshot_dir,
            verify_mode: verify,
            warm_mode,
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
        Ok(app) => app,
        Err(e) => {
            eprintln!("error initializing service worker pool: {e}");
            return ExitCode::FAILURE;
        }
    };
    let serve_res = axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>())
        .with_graceful_shutdown(shutdown_signal())
        .await;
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
