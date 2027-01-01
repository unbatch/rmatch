//! End-to-end integration tests for multi-index routing (`/v1/indexes`, `/v1/indexes/{name}/...`)
//! and R2/S3 `manifest.json` `/admin/sync` (SHA-256 verification, gzip decompression & bomb defense,
//! `RMATCH01` full verification before atomic swap, SSRF/HTTPS/userinfo/file:// policies, redaction,
//! and concurrent `409 Conflict` lock).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use axum::Router;
use axum::extract::{Path as AxumPath, State as AxumState};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::get;
use flate2::Compression;
use flate2::write::GzEncoder;
use rmatch_core::index::{RmatchIndex, VerifyMode};
use rmatch_core::model::ModelSpec;
use rmatch_core::pipeline::{RunOptions, generate_synthetic_kz_dataset, run_resolution};
use rmatch_service::{ExtraIndexOptions, ServiceOptions, WarmMode, is_valid_index_name, try_build_service};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

struct HttpResp {
    status: u16,
    body: String,
}

#[expect(clippy::unwrap_used, clippy::expect_used, clippy::panic, reason = "integration test HTTP client helper")]
async fn send_http(addr: SocketAddr, method: &str, path: &str, token: Option<&str>, body: Option<&str>) -> HttpResp {
    let stream = TcpStream::connect(addr).await.expect("connect");
    let payload = body.unwrap_or("");
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if let Some(tok) = token {
        let _ = write!(req, "Authorization: Bearer {tok}\r\n");
    }
    if body.is_some() {
        req.push_str("Content-Type: application/json\r\n");
        let _ = write!(req, "Content-Length: {}\r\n", payload.len());
    }
    req.push_str("\r\n");
    req.push_str(payload);
    let (mut rd, mut wr) = stream.into_split();
    let write_fut = async {
        if let Err(err) = wr.write_all(req.as_bytes()).await {
            match err.kind() {
                std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset => {}
                _ => panic!("write: {err:?}"),
            }
        }
    };
    let mut raw = Vec::new();
    let read_fut = async {
        match rd.read_to_end(&mut raw).await {
            Ok(_) => {}
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::ConnectionAborted
                ) && !raw.is_empty() => {}
            Err(err) => panic!("read: {err:?}"),
        }
    };
    tokio::join!(write_fut, read_fut);
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body_raw) = text.split_once("\r\n\r\n").expect("valid HTTP response");
    let status: u16 = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        decode_chunked(body_raw)
    } else {
        body_raw.to_string()
    };
    HttpResp { status, body }
}

fn decode_chunked(mut s: &str) -> String {
    let mut out = String::new();
    while let Some((len_hex, rest)) = s.split_once("\r\n") {
        let len = usize::from_str_radix(len_hex.trim(), 16).unwrap_or(0);
        if len == 0 {
            break;
        }
        out.push_str(&rest[..len]);
        s = &rest[len + 2..];
    }
    out
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

#[expect(clippy::expect_used, reason = "integration test gzip helper")]
fn gzip_bytes(raw: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(raw).expect("gzip write");
    enc.finish().expect("gzip finish")
}

#[expect(clippy::expect_used, reason = "integration test index builder helper")]
fn build_index_bytes(dataset: &str, n_records: usize, seed: u64) -> (Arc<RmatchIndex>, Vec<u8>) {
    let (table, _) = generate_synthetic_kz_dataset(n_records, seed);
    let model = ModelSpec::default_person_kz();
    let res = run_resolution(&table, &model, &RunOptions::default()).expect("resolve");
    let idx = RmatchIndex::build(dataset, &table, &model, &res.clusters, res.blocking_stats);
    let bytes = idx.to_bytes().expect("to_bytes");
    (Arc::new(idx), bytes)
}

struct MockR2State {
    files: RwLock<HashMap<String, Vec<u8>>>,
    artifact_downloads: AtomicUsize,
}

#[expect(clippy::unwrap_used, reason = "integration test mock R2 handler")]
async fn mock_r2_get(
    AxumState(st): AxumState<Arc<MockR2State>>,
    AxumPath(name): AxumPath<String>,
) -> impl IntoResponse {
    if name.ends_with(".rmatch") || name.ends_with(".rmatch.gz") {
        st.artifact_downloads.fetch_add(1, Ordering::Relaxed);
    }
    let guard = st.files.read().unwrap();
    match guard.get(&name) {
        Some(bytes) => (StatusCode::OK, bytes.clone()).into_response(),
        None => (StatusCode::NOT_FOUND, b"not found".to_vec()).into_response(),
    }
}

#[expect(clippy::unwrap_used, reason = "integration test manifest serializer")]
fn build_manifest_json(dataset: &str, raw_name: &str, raw_bytes: &[u8], gz_name: &str, gz_bytes: &[u8]) -> Vec<u8> {
    let manifest = json!({
        "schemaVersion": 1,
        "dataset": dataset,
        "builtAt": "2026-12-29T00:00:00Z",
        "files": {
            raw_name: {
                "sizeBytes": raw_bytes.len(),
                "sha256": sha256_hex(raw_bytes),
            },
            gz_name: {
                "sizeBytes": gz_bytes.len(),
                "sha256": sha256_hex(gz_bytes),
            }
        }
    });
    serde_json::to_vec_pretty(&manifest).unwrap()
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end multi-index routing, name validation, MCP selection, and R2/file sync integration test"
)]
async fn multi_index_routing_name_validation_and_r2_sync_work_end_to_end() {
    // 1. Unit check on strict index name validator `^[a-z0-9][a-z0-9_-]{0,63}$`.
    assert!(is_valid_index_name("default"));
    assert!(is_valid_index_name("crm_2026-v1"));
    assert!(is_valid_index_name("a"));
    assert!(is_valid_index_name(&"a".repeat(64)));
    for bad in ["", "-bad", "_bad", "Upper", "a/b", "a\\b", "..", "a..b", "bad.name", "a b", &"a".repeat(65)] {
        assert!(!is_valid_index_name(bad), "expected '{bad}' to be rejected");
    }

    let dir = std::env::temp_dir().join(format!("rmatch_multi_sync_it_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let snap_dir = dir.join("snaps");
    let file_bundle_dir = dir.join("file_bundle");
    fs::create_dir_all(&snap_dir).unwrap();
    fs::create_dir_all(&file_bundle_dir).unwrap();

    let (crm_v0_idx, crm_v0_raw) = build_index_bytes("crm-v0", 18, 10);
    let crm_v0_path = snap_dir.join("crm-v0.rmatch");
    fs::write(&crm_v0_path, &crm_v0_raw).unwrap();

    let (_, crm_v1_raw) = build_index_bytes("crm-v1", 26, 20);
    let crm_v1_gz = gzip_bytes(&crm_v1_raw);

    let (_, crm_v2_raw) = build_index_bytes("crm-v2", 34, 30);
    let crm_v2_gz = gzip_bytes(&crm_v2_raw);
    let crm_v2_sha = sha256_hex(&crm_v2_raw);

    let (sanc_v0_idx, sanc_v0_raw) = build_index_bytes("sanctions-v0", 12, 40);
    let sanc_v0_path = snap_dir.join("sanctions-v0.rmatch");
    fs::write(&sanc_v0_path, &sanc_v0_raw).unwrap();

    let (_, sanc_v1_raw) = build_index_bytes("sanctions-v1", 22, 50);
    let sanc_v1_gz = gzip_bytes(&sanc_v1_raw);
    fs::write(file_bundle_dir.join("sanctions.rmatch.gz"), &sanc_v1_gz).unwrap();
    let local_manifest_path = file_bundle_dir.join("manifest.json");
    fs::write(
        &local_manifest_path,
        build_manifest_json("sanctions-v1", "sanctions.rmatch", &sanc_v1_raw, "sanctions.rmatch.gz", &sanc_v1_gz),
    )
    .unwrap();
    let file_manifest_url =
        format!("file:///{}", local_manifest_path.to_string_lossy().replace('\\', "/").trim_start_matches('/'));

    // Mock R2 server hosting crm-v1
    let mock_r2 = Arc::new(MockR2State { files: RwLock::new(HashMap::new()), artifact_downloads: AtomicUsize::new(0) });
    {
        let mut f = mock_r2.files.write().unwrap();
        f.insert("crm.rmatch.gz".into(), crm_v1_gz.clone());
        f.insert(
            "manifest.json".into(),
            build_manifest_json("crm-v1", "crm.rmatch", &crm_v1_raw, "crm.rmatch.gz", &crm_v1_gz),
        );
    }
    let r2_router = Router::new().route("/bundle/{name}", get(mock_r2_get)).with_state(Arc::clone(&mock_r2));
    let r2_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock R2");
    let r2_addr = r2_listener.local_addr().unwrap();
    let r2_server = tokio::spawn(async move {
        let _ = axum::serve(r2_listener, r2_router).await;
    });
    let r2_manifest_url = format!("http://{r2_addr}/bundle/manifest.json");

    let read_tok = "read-token-multi-sync";
    let admin_tok = "admin-token-multi-sync";
    let mut extra_indexes = BTreeMap::new();
    extra_indexes.insert(
        "sanctions".to_string(),
        ExtraIndexOptions {
            index: Arc::clone(&sanc_v0_idx),
            index_path: Some(sanc_v0_path),
            snapshot_dir: Some(snap_dir.clone()),
            verify_mode: VerifyMode::Structural,
            warm_mode: WarmMode::None,
            manifest_url: Some(file_manifest_url),
            sync_interval: None,
        },
    );

    let (router, state) = try_build_service(
        Arc::clone(&crm_v0_idx),
        ServiceOptions {
            index_path: Some(crm_v0_path),
            snapshot_dir: Some(snap_dir.clone()),
            default_index: "crm".to_string(),
            extra_indexes,
            manifest_url: Some(r2_manifest_url),
            allow_file_sync: true,
            allow_private_sync_urls: true,
            allow_insecure_http_sync: true,
            warm_mode: WarmMode::None,
            api_key: Some(read_tok.to_string()),
            admin_api_key: Some(admin_tok.to_string()),
            ..ServiceOptions::default()
        },
    )
    .expect("build multi-index service");

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind rmatchd");
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    // 2. GET /v1/indexes lists both configured indexes.
    let list_resp = send_http(addr, "GET", "/v1/indexes", Some(read_tok), None).await;
    assert_eq!(list_resp.status, 200, "{}", list_resp.body);
    let list_j: Value = serde_json::from_str(&list_resp.body).unwrap();
    assert_eq!(list_j["default_index"], "crm");
    assert_eq!(list_j["count"], 2);

    // 3. Single-index backward-compatible /v1/stats serves default ("crm"), while /v1/indexes/sanctions/stats serves "sanctions".
    let def_stats: Value =
        serde_json::from_str(&send_http(addr, "GET", "/v1/stats", Some(read_tok), None).await.body).unwrap();
    assert_eq!(def_stats["provenance"]["dataset"], "crm-v0");
    assert_eq!(def_stats["provenance"]["record_count"], 18);

    let sanc_stats: Value =
        serde_json::from_str(&send_http(addr, "GET", "/v1/indexes/sanctions/stats", Some(read_tok), None).await.body)
            .unwrap();
    assert_eq!(sanc_stats["provenance"]["dataset"], "sanctions-v0");
    assert_eq!(sanc_stats["provenance"]["record_count"], 12);

    // 4. Invalid index names rejected with 400 (path traversal / uppercase / leading dash); unknown valid name -> 404.
    for bad_seg in ["Upper", "-leading", "_under", "a.b", "%2e%2e"] {
        let r = send_http(addr, "GET", &format!("/v1/indexes/{bad_seg}/stats"), Some(read_tok), None).await;
        assert_eq!(r.status, 400, "expected 400 for invalid index '{bad_seg}': {}", r.body);
    }
    let missing = send_http(addr, "GET", "/v1/indexes/unknown_idx/stats", Some(read_tok), None).await;
    assert_eq!(missing.status, 404, "expected 404 for unknown valid index: {}", missing.body);

    // 5. MCP supports optional "index" argument for multi-index targeting.
    let mcp_sanc = send_http(
        addr,
        "POST",
        "/mcp",
        Some(read_tok),
        Some(
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": { "name": "rmatch_stats", "arguments": { "index": "sanctions" } }
            })
            .to_string(),
        ),
    )
    .await;
    assert_eq!(mcp_sanc.status, 200);
    assert!(mcp_sanc.body.contains("sanctions-v0"), "MCP did not target named index: {}", mcp_sanc.body);

    // 6. Non-admin read token MUST be rejected with 403 on BOTH /admin/sync AND /v1/indexes/{name}/admin/sync!
    for admin_path in [
        "/admin/sync",
        "/v1/indexes/crm/admin/sync",
        "/v1/indexes/sanctions/admin/sync",
        "/v1/indexes/sanctions/admin/reload",
    ] {
        let r = send_http(addr, "POST", admin_path, Some(read_tok), Some("{}")).await;
        assert_eq!(r.status, 403, "read token must be forbidden on POST {admin_path}: {}", r.body);
    }
    let r_get = send_http(addr, "GET", "/v1/indexes/sanctions/admin/sync", Some(read_tok), None).await;
    assert_eq!(r_get.status, 403, "read token must be forbidden on GET named /admin/sync: {}", r_get.body);

    // 7. POST /admin/sync downloads crm-v1.rmatch.gz, verifies SHA-256 + RMATCH01, and swaps cleanly.
    let sync1 = send_http(addr, "POST", "/admin/sync", Some(admin_tok), Some("{}")).await;
    assert_eq!(sync1.status, 200, "sync v1 failed: {}", sync1.body);
    let sync1_j: Value = serde_json::from_str(&sync1.body).unwrap();
    assert_eq!(sync1_j["reloaded"], true);
    assert_eq!(sync1_j["skipped"], false);
    assert_eq!(sync1_j["dataset"], "crm-v1");
    assert_eq!(sync1_j["records"], 26);

    // 8. Re-syncing identical manifest skips without re-downloading!
    let dl_before = mock_r2.artifact_downloads.load(Ordering::Relaxed);
    let skip_resp = send_http(addr, "POST", "/admin/sync", Some(admin_tok), Some("{}")).await;
    assert_eq!(skip_resp.status, 200);
    let skip_j: Value = serde_json::from_str(&skip_resp.body).unwrap();
    assert_eq!(skip_j["reloaded"], false);
    assert_eq!(skip_j["skipped"], true);
    assert_eq!(mock_r2.artifact_downloads.load(Ordering::Relaxed), dl_before);

    // 9. Publish crm-v2 -> POST /v1/indexes/crm/admin/sync swaps to v2.
    {
        let mut f = mock_r2.files.write().unwrap();
        f.insert("crm.rmatch.gz".into(), crm_v2_gz.clone());
        f.insert(
            "manifest.json".into(),
            build_manifest_json("crm-v2", "crm.rmatch", &crm_v2_raw, "crm.rmatch.gz", &crm_v2_gz),
        );
    }
    let sync2 = send_http(addr, "POST", "/v1/indexes/crm/admin/sync", Some(admin_tok), Some("{}")).await;
    assert_eq!(sync2.status, 200, "sync v2 failed: {}", sync2.body);
    let sync2_j: Value = serde_json::from_str(&sync2.body).unwrap();
    assert_eq!(sync2_j["dataset"], "crm-v2");
    assert_eq!(sync2_j["records"], 34);
    assert_eq!(sync2_j["sha256"], crm_v2_sha);

    // 10. Tampered SHA-256 -> 400, no computed-hash oracle leak, live crm-v2 intact, zero temp leaks!
    let tampered = json!({
        "schemaVersion": 1,
        "dataset": "tampered",
        "files": { "crm.rmatch.gz": { "sizeBytes": crm_v1_gz.len(), "sha256": "0".repeat(64) } }
    });
    {
        let mut f = mock_r2.files.write().unwrap();
        f.insert("crm.rmatch.gz".into(), crm_v1_gz.clone());
        f.insert("manifest.json".into(), serde_json::to_vec(&tampered).unwrap());
    }
    let bad_sha = send_http(addr, "POST", "/admin/sync", Some(admin_tok), Some("{}")).await;
    assert_eq!(bad_sha.status, 400, "tampered SHA-256 must fail: {}", bad_sha.body);
    assert!(bad_sha.body.contains("SHA-256 mismatch"));
    assert!(!bad_sha.body.contains(&sha256_hex(&crm_v1_gz)), "must not leak actual computed digest");

    // 11. Valid gzip + valid SHA-256 wrapping INVALID RMATCH01 magic -> 400, live crm-v2 intact!
    let bad_magic_raw = b"NOT_RMATCH01_PAYLOAD_AT_ALL_0000".to_vec();
    let bad_magic_gz = gzip_bytes(&bad_magic_raw);
    {
        let mut f = mock_r2.files.write().unwrap();
        f.insert("bad.rmatch.gz".into(), bad_magic_gz.clone());
        f.insert(
            "manifest.json".into(),
            build_manifest_json("bad-magic", "bad.rmatch", &bad_magic_raw, "bad.rmatch.gz", &bad_magic_gz),
        );
    }
    let bad_magic = send_http(addr, "POST", "/admin/sync", Some(admin_tok), Some("{}")).await;
    assert_eq!(bad_magic.status, 400, "invalid RMATCH01 must fail: {}", bad_magic.body);
    assert!(bad_magic.body.contains("RMATCH01"));

    // Verify last known-good crm-v2 is completely intact and no temp files leaked.
    let live_stats: Value =
        serde_json::from_str(&send_http(addr, "GET", "/v1/stats", Some(read_tok), None).await.body).unwrap();
    assert_eq!(live_stats["provenance"]["dataset"], "crm-v2");
    for entry in fs::read_dir(&snap_dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.starts_with(".sync-"), "leaked temp file: {name}");
    }

    // 12. Named index file:// sync via POST /v1/indexes/sanctions/admin/sync.
    let sanc_sync = send_http(addr, "POST", "/v1/indexes/sanctions/admin/sync", Some(admin_tok), None).await;
    assert_eq!(sanc_sync.status, 200, "file:// sync failed: {}", sanc_sync.body);
    let sanc_j: Value = serde_json::from_str(&sanc_sync.body).unwrap();
    assert_eq!(sanc_j["index"], "sanctions");
    assert_eq!(sanc_j["dataset"], "sanctions-v1");
    assert_eq!(sanc_j["records"], 22);

    // 13. Real concurrent POST /admin/sync while a slow mock download is in-flight -> 409 Conflict!
    let slow_started = Arc::new(tokio::sync::Notify::new());
    let slow_release = Arc::new(tokio::sync::Notify::new());
    let s_start = Arc::clone(&slow_started);
    let s_rel = Arc::clone(&slow_release);
    let slow_v2_gz = crm_v2_gz.clone();
    let slow_manifest =
        build_manifest_json("crm-slow", "crm_slow.rmatch", &crm_v2_raw, "crm_slow.rmatch.gz", &crm_v2_gz);
    let slow_router = Router::new().route(
        "/slow/{name}",
        get(move |AxumPath(name): AxumPath<String>| {
            let s_start = Arc::clone(&s_start);
            let s_rel = Arc::clone(&s_rel);
            let m = slow_manifest.clone();
            let g = slow_v2_gz.clone();
            async move {
                if name == "manifest.json" {
                    s_start.notify_one();
                    s_rel.notified().await;
                    (StatusCode::OK, m).into_response()
                } else if name == "crm_slow.rmatch.gz" {
                    (StatusCode::OK, g).into_response()
                } else {
                    (StatusCode::NOT_FOUND, b"not found".to_vec()).into_response()
                }
            }
        }),
    );
    let slow_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let slow_addr = slow_listener.local_addr().unwrap();
    let slow_server = tokio::spawn(async move {
        let _ = axum::serve(slow_listener, slow_router).await;
    });
    let slow_body = json!({ "manifest_url": format!("http://{slow_addr}/slow/manifest.json") }).to_string();
    let first_fut = tokio::spawn({
        let body_c = slow_body.clone();
        async move { send_http(addr, "POST", "/v1/indexes/sanctions/admin/sync", Some(admin_tok), Some(&body_c)).await }
    });
    slow_started.notified().await;
    let conflict = send_http(addr, "POST", "/v1/indexes/sanctions/admin/sync", Some(admin_tok), Some(&slow_body)).await;
    assert_eq!(conflict.status, 409, "concurrent sync must fail with 409 Conflict: {}", conflict.body);
    slow_release.notify_one();
    let first_res = first_fut.await.unwrap();
    assert_eq!(first_res.status, 200, "in-flight sync should complete cleanly: {}", first_res.body);
    slow_server.abort();
    let _ = state;

    server.abort();
    r2_server.abort();
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn sync_security_enforces_https_ssrf_and_secret_redaction() {
    let dir = std::env::temp_dir().join(format!("rmatch_sync_sec_it_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let snap_dir = dir.join("snaps");
    fs::create_dir_all(&snap_dir).unwrap();

    let (v0_idx, v0_raw) = build_index_bytes("sec-v0", 12, 7);
    let v0_path = snap_dir.join("sec-v0.rmatch");
    fs::write(&v0_path, &v0_raw).unwrap();

    // Secure defaults block file://, plaintext http://, loopback SSRF, and embedded userinfo,
    // AND redact secrets from errors and GET /admin/sync status.
    let admin_tok = "sec-admin-token";
    let (sec_router, _) = try_build_service(
        Arc::clone(&v0_idx),
        ServiceOptions {
            index_path: Some(v0_path.clone()),
            snapshot_dir: Some(snap_dir.clone()),
            admin_api_key: Some(admin_tok.to_string()),
            warm_mode: WarmMode::None,
            ..ServiceOptions::default()
        },
    )
    .unwrap();
    let sec_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let sec_addr = sec_listener.local_addr().unwrap();
    let sec_server = tokio::spawn(async move {
        let _ = axum::serve(sec_listener, sec_router).await;
    });

    // file:// disabled by default
    let file_url = format!("file:///{}", v0_path.to_string_lossy().replace('\\', "/").trim_start_matches('/'));
    let file_rej = send_http(
        sec_addr,
        "POST",
        "/admin/sync",
        Some(admin_tok),
        Some(&json!({ "manifest_url": file_url }).to_string()),
    )
    .await;
    assert_eq!(file_rej.status, 400);
    assert!(file_rej.body.contains("allow_file_sync"));

    // Plaintext http:// with userinfo + query token blocked AND redacted!
    let secret_http = "http://user:topsecret@127.0.0.1:9999/bundle/manifest.json?token=supersecret123";
    let http_rej = send_http(
        sec_addr,
        "POST",
        "/admin/sync",
        Some(admin_tok),
        Some(&json!({ "manifest_url": secret_http }).to_string()),
    )
    .await;
    assert_eq!(http_rej.status, 400);
    assert!(!http_rej.body.contains("topsecret"), "error leaked password: {}", http_rej.body);
    assert!(!http_rej.body.contains("supersecret123"), "error leaked query token: {}", http_rej.body);

    let st_resp = send_http(sec_addr, "GET", "/admin/sync", Some(admin_tok), None).await;
    assert_eq!(st_resp.status, 200);
    assert!(!st_resp.body.contains("topsecret"));
    assert!(!st_resp.body.contains("supersecret123"));

    // HTTPS to loopback IP still blocked by SSRF check!
    let https_ssrf = send_http(
        sec_addr,
        "POST",
        "/admin/sync",
        Some(admin_tok),
        Some(r#"{"manifest_url":"https://127.0.0.1:8443/manifest.json"}"#),
    )
    .await;
    assert_eq!(https_ssrf.status, 400);
    assert!(https_ssrf.body.contains("forbidden private/loopback/link-local"));

    sec_server.abort();
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn sync_security_rejects_gzip_bomb_without_leaking_temp_files() {
    let dir = std::env::temp_dir().join(format!("rmatch_sync_bomb_it_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let snap_dir = dir.join("snaps");
    fs::create_dir_all(&snap_dir).unwrap();

    let (v0_idx, v0_raw) = build_index_bytes("bomb-v0", 12, 8);
    let v0_path = snap_dir.join("bomb-v0.rmatch");
    fs::write(&v0_path, &v0_raw).unwrap();

    // 2 MiB all-zero gzip bomb (~2 KiB compressed)
    let bomb_raw = vec![0u8; 2 << 20];
    let bomb_gz = gzip_bytes(&bomb_raw);
    let bomb_manifest = json!({
        "schemaVersion": 1,
        "dataset": "bomb",
        "files": { "bomb.rmatch.gz": { "sizeBytes": bomb_gz.len(), "sha256": sha256_hex(&bomb_gz) } }
    });
    let mock_r2 = Arc::new(MockR2State { files: RwLock::new(HashMap::new()), artifact_downloads: AtomicUsize::new(0) });
    {
        let mut f = mock_r2.files.write().unwrap();
        f.insert("bomb.rmatch.gz".into(), bomb_gz);
        f.insert("manifest.json".into(), serde_json::to_vec(&bomb_manifest).unwrap());
    }
    let r2_router = Router::new().route("/bundle/{name}", get(mock_r2_get)).with_state(Arc::clone(&mock_r2));
    let r2_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let r2_addr = r2_listener.local_addr().unwrap();
    let r2_server = tokio::spawn(async move {
        let _ = axum::serve(r2_listener, r2_router).await;
    });

    let admin_tok = "bomb-admin-token";
    let (bomb_router, _) = try_build_service(
        Arc::clone(&v0_idx),
        ServiceOptions {
            index_path: Some(v0_path),
            snapshot_dir: Some(snap_dir.clone()),
            manifest_url: Some(format!("http://{r2_addr}/bundle/manifest.json")),
            allow_private_sync_urls: true,
            allow_insecure_http_sync: true,
            max_sync_download_bytes: 64 * 1024,
            admin_api_key: Some(admin_tok.to_string()),
            warm_mode: WarmMode::None,
            ..ServiceOptions::default()
        },
    )
    .unwrap();
    let bomb_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let bomb_addr = bomb_listener.local_addr().unwrap();
    let bomb_server = tokio::spawn(async move {
        let _ = axum::serve(bomb_listener, bomb_router).await;
    });

    let bomb_resp = send_http(bomb_addr, "POST", "/admin/sync", Some(admin_tok), Some("{}")).await;
    assert_eq!(bomb_resp.status, 400, "gzip bomb must fail: {}", bomb_resp.body);
    assert!(bomb_resp.body.contains("exceeds maximum allowed size"));

    for entry in fs::read_dir(&snap_dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.starts_with(".sync-"), "leaked temp file after gzip bomb: {name}");
    }

    bomb_server.abort();
    r2_server.abort();
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn read_only_list_indexes_omits_admin_manifest_url_and_last_error() {
    let dir = std::env::temp_dir().join(format!("rmatch_list_idx_redaction_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let snap_dir = dir.join("snaps");
    fs::create_dir_all(&snap_dir).unwrap();

    let (v0_idx, v0_raw) = build_index_bytes("sec-list-v0", 12, 81);
    let v0_path = snap_dir.join("sec-list-v0.rmatch");
    fs::write(&v0_path, &v0_raw).unwrap();

    let read_tok = "read-only-tok";
    let admin_tok = "admin-only-tok";
    let internal_manifest = "https://r2-internal.example.invalid/private-bucket/manifest.json";
    let (router, _) = try_build_service(
        Arc::clone(&v0_idx),
        ServiceOptions {
            index_path: Some(v0_path),
            snapshot_dir: Some(snap_dir.clone()),
            manifest_url: Some(internal_manifest.to_string()),
            api_key: Some(read_tok.to_string()),
            admin_api_key: Some(admin_tok.to_string()),
            warm_mode: WarmMode::None,
            ..ServiceOptions::default()
        },
    )
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    // Trigger an admin sync failure so `last_error` is populated on the slot.
    let fail_resp = send_http(
        addr,
        "POST",
        "/admin/sync",
        Some(admin_tok),
        Some(r#"{"manifest_url":"https://127.0.0.1:8443/internal/manifest.json"}"#),
    )
    .await;
    assert_eq!(fail_resp.status, 400);

    // Admin endpoint sees full SyncStatus including `manifest_url` and `last_error`.
    let admin_status = send_http(addr, "GET", "/admin/sync", Some(admin_tok), None).await;
    assert_eq!(admin_status.status, 200);
    let admin_j: Value = serde_json::from_str(&admin_status.body).unwrap();
    assert!(admin_j["manifest_url"].is_string());
    assert!(admin_j["last_error"].is_string());

    // Read-only GET /v1/indexes MUST NOT leak `manifest_url`, `last_error`, or internal sync URLs/errors.
    let list_resp = send_http(addr, "GET", "/v1/indexes", Some(read_tok), None).await;
    assert_eq!(list_resp.status, 200);
    assert!(!list_resp.body.contains("manifest_url"), "GET /v1/indexes leaked manifest_url: {}", list_resp.body);
    assert!(!list_resp.body.contains("last_error"), "GET /v1/indexes leaked last_error: {}", list_resp.body);
    assert!(
        !list_resp.body.contains("r2-internal.example.invalid") && !list_resp.body.contains("127.0.0.1:8443"),
        "GET /v1/indexes leaked internal URL: {}",
        list_resp.body
    );
    let list_j: Value = serde_json::from_str(&list_resp.body).unwrap();
    let entry = &list_j["indexes"][0];
    assert_eq!(entry["sync_state"], "error");
    assert_eq!(entry["sync_count"], 0);
    assert!(entry.get("sync_status").is_none());

    server.abort();
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn manual_reload_clears_sync_digests_so_subsequent_sync_does_not_skip() {
    let dir = std::env::temp_dir().join(format!("rmatch_reload_then_sync_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let snap_dir = dir.join("snaps");
    let bundle_dir = dir.join("bundle");
    fs::create_dir_all(&snap_dir).unwrap();
    fs::create_dir_all(&bundle_dir).unwrap();

    let (v0_idx, v0_raw) = build_index_bytes("rev-v0", 12, 91);
    let v0_path = snap_dir.join("rev-v0.rmatch");
    fs::write(&v0_path, &v0_raw).unwrap();

    let (_, v1_raw) = build_index_bytes("rev-v1", 20, 92);
    let v1_gz = gzip_bytes(&v1_raw);
    fs::write(bundle_dir.join("rev.rmatch.gz"), &v1_gz).unwrap();
    let manifest_path = bundle_dir.join("manifest.json");
    fs::write(&manifest_path, build_manifest_json("rev-v1", "rev.rmatch", &v1_raw, "rev.rmatch.gz", &v1_gz)).unwrap();
    let manifest_url =
        format!("file:///{}", manifest_path.to_string_lossy().replace('\\', "/").trim_start_matches('/'));

    let (_, v2_raw) = build_index_bytes("rev-v2", 28, 93);
    let v2_path = snap_dir.join("rev-v2.rmatch");
    fs::write(&v2_path, &v2_raw).unwrap();

    let admin_tok = "reload-sync-admin";
    let (router, _) = try_build_service(
        Arc::clone(&v0_idx),
        ServiceOptions {
            index_path: Some(v0_path),
            snapshot_dir: Some(snap_dir.clone()),
            manifest_url: Some(manifest_url),
            allow_file_sync: true,
            admin_api_key: Some(admin_tok.to_string()),
            warm_mode: WarmMode::None,
            ..ServiceOptions::default()
        },
    )
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    // 1. Sync to v1.
    let s1 = send_http(addr, "POST", "/admin/sync", Some(admin_tok), Some("{}")).await;
    assert_eq!(s1.status, 200, "{}", s1.body);
    let s1_j: Value = serde_json::from_str(&s1.body).unwrap();
    assert_eq!(s1_j["reloaded"], true);
    assert_eq!(s1_j["dataset"], "rev-v1");

    // 2. Manual POST /admin/reload to v2.
    let rel = send_http(
        addr,
        "POST",
        "/admin/reload",
        Some(admin_tok),
        Some(&json!({ "path": "rev-v2.rmatch" }).to_string()),
    )
    .await;
    assert_eq!(rel.status, 200, "{}", rel.body);
    let stats_v2: Value = serde_json::from_str(&send_http(addr, "GET", "/v1/stats", None, None).await.body).unwrap();
    assert_eq!(stats_v2["provenance"]["dataset"], "rev-v2");

    // 3. Subsequent POST /admin/sync (manifest still points to v1) MUST reload v1 (NOT falsely skip).
    let s2 = send_http(addr, "POST", "/admin/sync", Some(admin_tok), Some("{}")).await;
    assert_eq!(s2.status, 200, "{}", s2.body);
    let s2_j: Value = serde_json::from_str(&s2.body).unwrap();
    assert_eq!(s2_j["reloaded"], true, "expected reload after manual swap, got: {s2_j}");
    assert_eq!(s2_j["skipped"], false, "sync must not falsely skip after manual reload: {s2_j}");
    assert_eq!(s2_j["dataset"], "rev-v1");

    let stats_after: Value = serde_json::from_str(&send_http(addr, "GET", "/v1/stats", None, None).await.body).unwrap();
    assert_eq!(stats_after["provenance"]["dataset"], "rev-v1");

    server.abort();
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "enterprise-auth")]
#[tokio::test]
async fn enterprise_auth_rbac_scopes_and_cef_audit_cover_named_admin_sync() {
    use std::collections::BTreeSet;

    use rmatch_service::enterprise_auth::{EnterpriseAuthConfig, RmatchAuthRuntime};
    use unbatch_auth::{MasterKey, RequestContext, SecretString};

    let dir = std::env::temp_dir().join(format!("rmatch_sync_ent_auth_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let snap_dir = dir.join("snaps");
    fs::create_dir_all(&snap_dir).unwrap();
    let cef_file = dir.join("audit.cef");

    let (v0_idx, v0_raw) = build_index_bytes("ent-v0", 12, 71);
    let v0_path = snap_dir.join("ent-v0.rmatch");
    fs::write(&v0_path, &v0_raw).unwrap();
    let (_, v1_raw) = build_index_bytes("ent-v1", 20, 72);
    let v1_gz = gzip_bytes(&v1_raw);
    fs::write(dir.join("ent.rmatch.gz"), &v1_gz).unwrap();
    let manifest_path = dir.join("manifest.json");
    fs::write(&manifest_path, build_manifest_json("ent-v1", "ent.rmatch", &v1_raw, "ent.rmatch.gz", &v1_gz)).unwrap();
    let file_url = format!("file:///{}", manifest_path.to_string_lossy().replace('\\', "/").trim_start_matches('/'));

    let auth_cfg = EnterpriseAuthConfig {
        enabled: true,
        cef_audit_file: Some(cef_file.clone()),
        allowed_origins: vec!["http://localhost".to_string()],
        ..EnterpriseAuthConfig::default()
    };
    let runtime = Arc::new(
        RmatchAuthRuntime::from_config_with_master_key(&auth_cfg, MasterKey::generate())
            .await
            .expect("init auth runtime"),
    );
    runtime.ensure_bootstrap_admin("ops_admin", SecretString::new("StrongAdminPass!2026")).await.expect("bootstrap");
    let ctx = RequestContext::new(Some("127.0.0.1".to_string()), None);
    let sess = runtime
        .service()
        .login_local("ops_admin", SecretString::new("StrongAdminPass!2026"), &ctx)
        .await
        .expect("admin login");
    let read_tok = runtime
        .service()
        .create_api_token(&sess.principal, "reader", BTreeSet::from(["rmatch:read".to_string()]), None, &ctx)
        .await
        .expect("read token");
    let admin_tok = runtime
        .service()
        .create_api_token(&sess.principal, "syncer", BTreeSet::from(["rmatch:admin".to_string()]), None, &ctx)
        .await
        .expect("admin token");

    let (router, _) = try_build_service(
        Arc::clone(&v0_idx),
        ServiceOptions {
            index_path: Some(v0_path),
            snapshot_dir: Some(snap_dir.clone()),
            default_index: "primary".to_string(),
            manifest_url: Some(file_url),
            allow_file_sync: true,
            warm_mode: WarmMode::None,
            enterprise_auth: Some(Arc::clone(&runtime)),
            ..ServiceOptions::default()
        },
    )
    .expect("build service");

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    // Read-scoped token MUST be rejected with 403 on GET & POST named /admin/sync!
    let denied_get =
        send_http(addr, "GET", "/v1/indexes/primary/admin/sync", Some(read_tok.token.expose()), None).await;
    assert_eq!(denied_get.status, 403, "read token must be denied on GET named /admin/sync: {}", denied_get.body);
    let denied =
        send_http(addr, "POST", "/v1/indexes/primary/admin/sync", Some(read_tok.token.expose()), Some("{}")).await;
    assert_eq!(denied.status, 403, "read token must be denied on POST named /admin/sync: {}", denied.body);

    // Admin-scoped token MUST succeed and emit a CEF audit record!
    let ok =
        send_http(addr, "POST", "/v1/indexes/primary/admin/sync", Some(admin_tok.token.expose()), Some("{}")).await;
    assert_eq!(ok.status, 200, "admin token sync failed: {}", ok.body);
    let ok_j: Value = serde_json::from_str(&ok.body).unwrap();
    assert_eq!(ok_j["dataset"], "ent-v1");
    assert_eq!(ok_j["reloaded"], true);

    runtime.shutdown().await;
    let cef = fs::read_to_string(&cef_file).unwrap_or_default();
    assert!(cef.contains("admin_sync"), "expected admin_sync CEF audit entry, got: {cef}");

    server.abort();
    let _ = fs::remove_dir_all(&dir);
}
