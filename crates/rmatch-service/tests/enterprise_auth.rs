//! End-to-end integration tests for `rmatch_service::enterprise_auth` (`--features enterprise-auth`).

#![cfg(feature = "enterprise-auth")]
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration test harness helpers panic on setup and assertion failures"
)]

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use unbatch_auth::crypto::now_unix_secs;
use unbatch_auth::providers::local::hash_password;
use unbatch_auth::{
    Amr, AuthMethod, BootstrapAdminConfig, MasterKey, Principal, RequestContext, SecretString, UserRecord,
};

use rmatch_service::enterprise_auth::{
    EnterpriseAuthConfig, ResolvedRmatchIdentity, RmatchAuthRuntime, map_principal_identity,
};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(1);

fn temp_file_path(label: &str, ext: &str) -> PathBuf {
    let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("rmatch-auth-test-{pid}-{id}-{label}.{ext}"))
}

struct HttpResp {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

impl HttpResp {
    fn cookie_value(&self, cookie_name: &str) -> Option<String> {
        let prefix = format!("{cookie_name}=");
        for (k, v) in &self.headers {
            if k.eq_ignore_ascii_case("set-cookie")
                && let Some(rest) = v.strip_prefix(&prefix)
            {
                let val = rest.split(';').next().unwrap_or("");
                if !val.is_empty() {
                    return Some(val.to_string());
                }
            }
        }
        None
    }
}

async fn send_http(
    addr: SocketAddr,
    method: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&str>,
) -> HttpResp {
    let stream = TcpStream::connect(addr).await.expect("connect to test auth server");
    let payload = body.unwrap_or("");
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    for (k, v) in extra_headers {
        let _ = write!(req, "{k}: {v}\r\n");
    }
    if body.is_some() {
        req.push_str("Content-Type: application/json\r\n");
        let _ = write!(req, "Content-Length: {}\r\n", payload.len());
    }
    req.push_str("\r\n");
    req.push_str(payload);

    let (mut rd, mut wr) = stream.into_split();
    let write_fut = async {
        wr.write_all(req.as_bytes()).await.expect("write request");
    };
    let mut raw = Vec::new();
    let read_fut = async {
        rd.read_to_end(&mut raw).await.expect("read response");
    };
    tokio::join!(write_fut, read_fut);

    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body_raw) = text.split_once("\r\n\r\n").expect("valid HTTP response");
    let mut lines = head.lines();
    let status_line = lines.next().expect("status line");
    let status: u16 = status_line.split_whitespace().nth(1).expect("status code").parse().expect("u16 status");
    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    HttpResp { status, headers, body: body_raw.to_string() }
}

async fn spawn_auth_server(runtime: &RmatchAuthRuntime) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local_addr");
    let router = runtime.mount_routes(axum::Router::new());
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router.into_make_service_with_connect_info::<SocketAddr>()).await;
    });
    (addr, handle)
}

fn base_auth_config(store_path: Option<PathBuf>, cef_file: Option<PathBuf>) -> EnterpriseAuthConfig {
    EnterpriseAuthConfig {
        enabled: true,
        mount_prefix: "/auth".to_string(),
        store_path,
        master_key_env: None,
        cookie_secure: false,
        cookie_name: "rmatch_session".to_string(),
        idle_timeout_secs: 3_600,
        absolute_timeout_secs: 43_200,
        allowed_origins: vec!["http://localhost".to_string()],
        allow_any_origin_insecure: false,
        allow_cookie_sessions: true,
        bootstrap_admin_username: None,
        bootstrap_admin_password_env: None,
        api_token_prefix: "rm_".to_string(),
        admin_roles: vec!["admin".to_string()],
        admin_groups: vec!["match-admins".to_string()],
        read_roles: vec!["analyst".to_string()],
        read_groups: vec!["compliance".to_string()],
        allow_all_authenticated_read: false,
        oidc_providers: Vec::new(),
        ldap_providers: Vec::new(),
        cef_audit_file: cef_file,
    }
}

async fn create_local_user(
    runtime: &RmatchAuthRuntime,
    id: &str,
    username: &str,
    password: &str,
    roles: &[&str],
    groups: &[&str],
) {
    let mut user = UserRecord::new(id, username, now_unix_secs());
    user.password_hash = Some(hash_password(SecretString::new(password)).await.expect("hash password"));
    for r in roles {
        user.roles.insert((*r).to_string());
    }
    for g in groups {
        user.groups.insert((*g).to_string());
    }
    runtime.service().users().create_user(user).await.expect("create user");
}

async fn verify_session_and_csrf_flow(
    runtime: &RmatchAuthRuntime,
    addr: SocketAddr,
    peer_ip: Option<IpAddr>,
) -> String {
    let login_body = r#"{"username":"admin","password":"AdminBootstrap!2026"}"#;
    let login_resp = send_http(
        addr,
        "POST",
        "/auth/login",
        &[("Origin", "http://localhost"), ("X-Requested-With", "rmatch-test")],
        Some(login_body),
    )
    .await;
    assert_eq!(login_resp.status, 200, "bootstrap admin login failed: {}", login_resp.body);
    let admin_cookie = login_resp.cookie_value("rmatch_session").expect("rmatch_session cookie must be set");

    let mut ok_headers = HeaderMap::new();
    ok_headers.insert(header::COOKIE, HeaderValue::from_str(&format!("rmatch_session={admin_cookie}")).unwrap());
    ok_headers.insert(header::ORIGIN, HeaderValue::from_static("http://localhost"));
    ok_headers.insert("x-requested-with", HeaderValue::from_static("rmatch-test"));

    let admin_id = runtime
        .authenticate_request(&ok_headers, &Method::POST, true, peer_ip)
        .await
        .expect("cookie + CSRF POST must succeed")
        .expect("identity must be present");
    assert_eq!(admin_id.username, "admin");
    assert!(admin_id.is_admin);
    assert!(admin_id.can_read);
    assert!(!admin_id.is_api_token);
    assert!(admin_id.session_id.is_some());

    // Missing CSRF header on POST -> 403 Forbidden.
    let mut no_csrf_headers = HeaderMap::new();
    no_csrf_headers.insert(header::COOKIE, HeaderValue::from_str(&format!("rmatch_session={admin_cookie}")).unwrap());
    no_csrf_headers.insert(header::ORIGIN, HeaderValue::from_static("http://localhost"));
    let csrf_err = runtime
        .authenticate_request(&no_csrf_headers, &Method::POST, false, peer_ip)
        .await
        .expect_err("missing CSRF header on POST must fail closed");
    assert_eq!(csrf_err.status, StatusCode::FORBIDDEN);

    // Wrong Origin on POST -> 403 Forbidden.
    let mut evil_origin = HeaderMap::new();
    evil_origin.insert(header::COOKIE, HeaderValue::from_str(&format!("rmatch_session={admin_cookie}")).unwrap());
    evil_origin.insert(header::ORIGIN, HeaderValue::from_static("https://evil.example"));
    evil_origin.insert("x-requested-with", HeaderValue::from_static("rmatch-test"));
    let evil_err = runtime
        .authenticate_request(&evil_origin, &Method::POST, false, peer_ip)
        .await
        .expect_err("disallowed Origin must fail closed");
    assert_eq!(evil_err.status, StatusCode::FORBIDDEN);

    // CSRF checked BEFORE session lookup: invalid cookie on POST without CSRF must return 403 (not 401).
    let mut forged_no_csrf = HeaderMap::new();
    forged_no_csrf.insert(header::COOKIE, HeaderValue::from_static("rmatch_session=bogus_invalid_cookie"));
    forged_no_csrf.insert(header::ORIGIN, HeaderValue::from_static("http://localhost"));
    let forged_csrf_err = runtime
        .authenticate_request(&forged_no_csrf, &Method::POST, false, peer_ip)
        .await
        .expect_err("CSRF must fail closed before session lookup");
    assert_eq!(forged_csrf_err.status, StatusCode::FORBIDDEN);

    // Safe GET with session cookie works without CSRF header.
    let get_id = runtime
        .authenticate_request(&no_csrf_headers, &Method::GET, false, peer_ip)
        .await
        .expect("safe GET with cookie must succeed")
        .expect("identity present");
    assert_eq!(get_id.username, "admin");
    admin_cookie
}

async fn verify_fail_closed_roles_and_groups(
    runtime: &RmatchAuthRuntime,
    addr: SocketAddr,
    peer_ip: Option<IpAddr>,
) -> (String, String) {
    // Alice has matching read_group ("Compliance", case-insensitive) -> can_read=true, is_admin=false.
    create_local_user(runtime, "u-analyst", "alice", "AnalystPass!2026", &[], &["Compliance"]).await;
    let alice_login = send_http(
        addr,
        "POST",
        "/auth/login",
        &[("Origin", "http://localhost"), ("X-Requested-With", "rmatch-test")],
        Some(r#"{"username":"alice","password":"AnalystPass!2026"}"#),
    )
    .await;
    assert_eq!(alice_login.status, 200, "alice login failed: {}", alice_login.body);
    let alice_cookie = alice_login.cookie_value("rmatch_session").expect("alice session cookie");

    let mut alice_headers = HeaderMap::new();
    alice_headers.insert(header::COOKIE, HeaderValue::from_str(&format!("rmatch_session={alice_cookie}")).unwrap());
    let alice_id = runtime
        .authenticate_request(&alice_headers, &Method::GET, false, peer_ip)
        .await
        .expect("alice GET must succeed")
        .expect("alice identity");
    assert!(alice_id.can_read);
    assert!(!alice_id.is_admin);

    let alice_admin_err = runtime
        .authenticate_request(&alice_headers, &Method::GET, true, peer_ip)
        .await
        .expect_err("non-admin must be denied require_admin=true");
    assert_eq!(alice_admin_err.status, StatusCode::FORBIDDEN);

    // Bob has NO matching admin/read role or group and allow_all_authenticated_read = false -> FAIL CLOSED (403)!
    create_local_user(runtime, "u-unprivileged", "bob", "NoRolePass!2026", &["viewer"], &["unmapped-team"]).await;
    let bob_login = send_http(
        addr,
        "POST",
        "/auth/login",
        &[("Origin", "http://localhost"), ("X-Requested-With", "rmatch-test")],
        Some(r#"{"username":"bob","password":"NoRolePass!2026"}"#),
    )
    .await;
    assert_eq!(bob_login.status, 200);
    let bob_cookie = bob_login.cookie_value("rmatch_session").expect("bob cookie");
    let mut bob_headers = HeaderMap::new();
    bob_headers.insert(header::COOKIE, HeaderValue::from_str(&format!("rmatch_session={bob_cookie}")).unwrap());
    let bob_err = runtime
        .authenticate_request(&bob_headers, &Method::GET, false, peer_ip)
        .await
        .expect_err("authenticated user without read/admin role/group must fail closed by default");
    assert_eq!(bob_err.status, StatusCode::FORBIDDEN);

    (alice_cookie, bob_cookie)
}

async fn verify_non_admin_token_escalation_denials(
    runtime: &RmatchAuthRuntime,
    alice_cookie: &str,
    bob_cookie: &str,
    peer_ip: Option<IpAddr>,
    ctx: &RequestContext,
) -> Vec<String> {
    // Non-admin (Alice) mints `rmatch:admin` token -> CANNOT escalate to admin!
    let alice_principal =
        runtime.service().authenticate_session_token(alice_cookie).await.expect("authenticate alice session");
    let alice_admin_tok = runtime
        .service()
        .create_api_token(&alice_principal, "attempted-esc", BTreeSet::from(["rmatch:admin".to_string()]), None, ctx)
        .await
        .expect("alice mint token");
    let mut alice_esc_headers = HeaderMap::new();
    alice_esc_headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_str(&format!("Bearer {}", alice_admin_tok.token.expose())).unwrap(),
    );
    let esc_err = runtime
        .authenticate_request(&alice_esc_headers, &Method::POST, true, peer_ip)
        .await
        .expect_err("non-admin must never escalate via rmatch:admin token scope");
    assert_eq!(esc_err.status, StatusCode::FORBIDDEN);

    // Unprivileged user (Bob) mints `rmatch:read` token -> CANNOT escalate to read when allow_all_authenticated_read = false!
    let bob_principal =
        runtime.service().authenticate_session_token(bob_cookie).await.expect("authenticate bob session");
    let bob_read_tok = runtime
        .service()
        .create_api_token(&bob_principal, "bob-read-esc", BTreeSet::from(["rmatch:read".to_string()]), None, ctx)
        .await
        .expect("bob mint token");
    let mut bob_tok_headers = HeaderMap::new();
    bob_tok_headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_str(&format!("Bearer {}", bob_read_tok.token.expose())).unwrap(),
    );
    let bob_tok_err = runtime
        .authenticate_request(&bob_tok_headers, &Method::GET, false, peer_ip)
        .await
        .expect_err("unprivileged user must not escalate to read via API token scope");
    assert_eq!(bob_tok_err.status, StatusCode::FORBIDDEN);

    vec![alice_admin_tok.token.expose().to_string(), bob_read_tok.token.expose().to_string()]
}

async fn verify_api_token_scopes(
    runtime: &RmatchAuthRuntime,
    cfg: &EnterpriseAuthConfig,
    admin_cookie: &str,
    alice_cookie: &str,
    bob_cookie: &str,
    peer_ip: Option<IpAddr>,
) -> (ResolvedRmatchIdentity, Vec<String>) {
    let admin_principal =
        runtime.service().authenticate_session_token(admin_cookie).await.expect("authenticate admin session");
    let ctx = RequestContext::new(Some("127.0.0.1".to_string()), None);

    // 1. Admin mints `rmatch:read` token -> can_read=true, is_admin=false (cannot call admin endpoints).
    let read_tok = runtime
        .service()
        .create_api_token(&admin_principal, "ci-readonly", BTreeSet::from(["rmatch:read".to_string()]), None, &ctx)
        .await
        .expect("mint rmatch:read API token");
    assert!(read_tok.token.expose().starts_with("rm_"));

    // Lowercase "bearer " scheme (RFC 9110 case-insensitive auth scheme).
    let mut read_tok_headers = HeaderMap::new();
    read_tok_headers
        .insert(header::AUTHORIZATION, HeaderValue::from_str(&format!("bearer {}", read_tok.token.expose())).unwrap());
    let read_tok_id = runtime
        .authenticate_request(&read_tok_headers, &Method::POST, false, peer_ip)
        .await
        .expect("rmatch:read token allowed for non-admin POST without CSRF")
        .expect("read token identity");
    assert!(read_tok_id.is_api_token);
    assert!(read_tok_id.can_read);
    assert!(!read_tok_id.is_admin, "rmatch:read token must never carry is_admin=true");
    assert!(read_tok_id.session_id.as_deref().is_some_and(|s| s.starts_with("tok:")));

    let read_tok_admin_err = runtime
        .authenticate_request(&read_tok_headers, &Method::POST, true, peer_ip)
        .await
        .expect_err("rmatch:read token must be denied require_admin=true even for admin owner");
    assert_eq!(read_tok_admin_err.status, StatusCode::FORBIDDEN);

    // 2. Admin mints `rmatch:admin` token -> is_admin=true, can_read=true.
    let admin_tok = runtime
        .service()
        .create_api_token(&admin_principal, "ops-admin", BTreeSet::from(["rmatch:admin".to_string()]), None, &ctx)
        .await
        .expect("mint rmatch:admin API token");
    let mut admin_tok_headers = HeaderMap::new();
    admin_tok_headers
        .insert(header::AUTHORIZATION, HeaderValue::from_str(&format!("Bearer {}", admin_tok.token.expose())).unwrap());
    let admin_tok_id = runtime
        .authenticate_request(&admin_tok_headers, &Method::POST, true, peer_ip)
        .await
        .expect("rmatch:admin token allowed for require_admin=true")
        .expect("admin token identity");
    assert!(admin_tok_id.is_api_token);
    assert!(admin_tok_id.is_admin);
    assert!(admin_tok_id.can_read);

    // 3. Admin mints generic `"read"` alias scope -> recognized.
    let generic_read = runtime
        .service()
        .create_api_token(&admin_principal, "generic-read", BTreeSet::from(["read".to_string()]), None, &ctx)
        .await
        .expect("mint read alias token");
    let mut generic_read_headers = HeaderMap::new();
    generic_read_headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_str(&format!("Bearer {}", generic_read.token.expose())).unwrap(),
    );
    let gr_id = runtime
        .authenticate_request(&generic_read_headers, &Method::GET, false, peer_ip)
        .await
        .expect("generic read scope passes")
        .expect("identity");
    assert!(gr_id.can_read && !gr_id.is_admin);

    // 4. Token lacking read/admin scope -> 403 Forbidden.
    let other_tok = runtime
        .service()
        .create_api_token(&admin_principal, "metrics-only", BTreeSet::from(["metrics".to_string()]), None, &ctx)
        .await
        .expect("mint metrics-only token");
    let mut other_tok_headers = HeaderMap::new();
    other_tok_headers
        .insert(header::AUTHORIZATION, HeaderValue::from_str(&format!("Bearer {}", other_tok.token.expose())).unwrap());
    let other_err = runtime
        .authenticate_request(&other_tok_headers, &Method::GET, false, peer_ip)
        .await
        .expect_err("token without read/admin scope must fail closed");
    assert_eq!(other_err.status, StatusCode::FORBIDDEN);
    let other_principal =
        runtime.service().authenticate_api_token(other_tok.token.expose()).await.expect("authenticate metrics token");
    let mapped_other = map_principal_identity(&other_principal, cfg);
    assert!(!mapped_other.is_admin);
    assert!(!mapped_other.can_read);

    let mut minted_secrets = vec![
        read_tok.token.expose().to_string(),
        admin_tok.token.expose().to_string(),
        generic_read.token.expose().to_string(),
        other_tok.token.expose().to_string(),
    ];
    minted_secrets
        .extend(verify_non_admin_token_escalation_denials(runtime, alice_cookie, bob_cookie, peer_ip, &ctx).await);
    (admin_tok_id, minted_secrets)
}

async fn verify_legacy_coexistence_and_cef(
    runtime: &RmatchAuthRuntime,
    admin_tok_id: &ResolvedRmatchIdentity,
    secrets_that_must_not_leak: &[String],
    peer_ip: Option<IpAddr>,
    cef_path: &Path,
) {
    // Unrecognized Bearer token (not starting with rm_) falls through cleanly as Ok(None).
    let mut legacy_headers = HeaderMap::new();
    legacy_headers.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer legacy_static_api_key_12345"));
    let legacy_res = runtime
        .authenticate_request(&legacy_headers, &Method::POST, false, peer_ip)
        .await
        .expect("non-prefix Bearer token must fall through cleanly");
    assert!(legacy_res.is_none());

    // Duplicate Authorization headers MUST fail closed with 401 Unauthorized.
    let mut dup_auth = HeaderMap::new();
    dup_auth.append(header::AUTHORIZATION, HeaderValue::from_static("Bearer legacy_static_api_key_12345"));
    dup_auth.append(header::AUTHORIZATION, HeaderValue::from_static("Bearer rm_second_header_token"));
    let dup_err = runtime
        .authenticate_request(&dup_auth, &Method::GET, false, peer_ip)
        .await
        .expect_err("duplicate Authorization headers must fail closed");
    assert_eq!(dup_err.status, StatusCode::UNAUTHORIZED);

    // Invalid rm_-prefixed Bearer token -> 401 Unauthorized.
    let mut bad_rm_headers = HeaderMap::new();
    bad_rm_headers.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer rm_forged_invalid_token_xyz"));
    let bad_rm_err = runtime
        .authenticate_request(&bad_rm_headers, &Method::GET, false, peer_ip)
        .await
        .expect_err("invalid rm_ token must return 401");
    assert_eq!(bad_rm_err.status, StatusCode::UNAUTHORIZED);

    // Emit admin reload audits (both success and failure).
    runtime.audit_admin_reload(admin_tok_id, true, "snapshot_v2.rmatch", Some("127.0.0.1".to_string())).await;
    runtime.audit_admin_reload(admin_tok_id, false, "crc_mismatch", Some("127.0.0.1".to_string())).await;

    let cef_contents = std::fs::read_to_string(cef_path).expect("read CEF audit file");
    let cef_lines: Vec<&str> = cef_contents.lines().collect();
    assert!(!cef_lines.is_empty(), "expected CEF audit lines to be written");
    for line in &cef_lines {
        assert!(line.starts_with("CEF:0|Unbatch|rmatchd|"), "malformed CEF line: {line}");
    }
    assert!(
        cef_lines.iter().any(|l| l.contains("|AUTH_ACCESS_DENIED|") && l.contains("csrf_check_failed")),
        "expected CSRF denial CEF line in:\n{cef_contents}"
    );
    assert!(
        cef_lines.iter().any(|l| l.contains("|AUTH_ACCESS_DENIED|") && l.contains("api_token_missing_admin_scope")),
        "expected API token admin scope denial CEF line in:\n{cef_contents}"
    );
    assert!(
        cef_lines.iter().any(|l| l.contains("|AUTH_ACCESS_DENIED|") && l.contains("api_token_missing_read_scope")),
        "expected API token read scope denial CEF line in:\n{cef_contents}"
    );
    assert!(
        cef_lines.iter().any(|l| l.contains("|AUTH_ACCESS_DENIED|") && l.contains("invalid_api_token")),
        "expected invalid API token CEF line in:\n{cef_contents}"
    );
    assert!(
        cef_lines.iter().any(|l| l.contains("|AUTH_ACCESS_DENIED|") && l.contains("duplicate_authorization_header")),
        "expected duplicate Authorization CEF line in:\n{cef_contents}"
    );
    assert!(
        cef_lines.iter().any(|l| l.contains("|AUTH_ACCESS_DENIED|") && l.contains("read_privileges_required")),
        "expected read_privileges_required CEF line in:\n{cef_contents}"
    );
    let expected_sid = admin_tok_id.session_id.as_deref().expect("token session_id");
    assert!(
        cef_lines.iter().any(|l| l.contains("admin_reload:snapshot_v2.rmatch") && l.contains(expected_sid)),
        "expected admin_reload success event with session_id in CEF:\n{cef_contents}"
    );
    assert!(
        cef_lines.iter().any(|l| l.contains("|AUTH_ACCESS_DENIED|") && l.contains("admin_reload_failed:crc_mismatch")),
        "expected admin_reload failure event in CEF:\n{cef_contents}"
    );
    for secret in secrets_that_must_not_leak {
        assert!(!cef_contents.contains(secret), "raw secret leaked into CEF audit log!");
    }
}

async fn exercise_full_auth_contract(runtime: &RmatchAuthRuntime, cfg: &EnterpriseAuthConfig, cef_path: &Path) {
    let (addr, server_handle) = spawn_auth_server(runtime).await;
    let peer_ip = Some(IpAddr::V4(Ipv4Addr::LOCALHOST));

    let admin_cookie = verify_session_and_csrf_flow(runtime, addr, peer_ip).await;
    let (alice_cookie, bob_cookie) = verify_fail_closed_roles_and_groups(runtime, addr, peer_ip).await;
    let (admin_tok_id, mut secrets) =
        verify_api_token_scopes(runtime, cfg, &admin_cookie, &alice_cookie, &bob_cookie, peer_ip).await;
    secrets.push(admin_cookie);
    secrets.push(alice_cookie);
    secrets.push(bob_cookie);
    verify_legacy_coexistence_and_cef(runtime, &admin_tok_id, &secrets, peer_ip, cef_path).await;

    server_handle.abort();
    runtime.shutdown().await;
}

#[tokio::test]
async fn memory_store_end_to_end_auth_csrf_roles_tokens_and_cef() {
    let cef_path = temp_file_path("mem", "cef");
    let cfg = base_auth_config(None, Some(cef_path.clone()));
    let runtime = RmatchAuthRuntime::from_config(&cfg).await.expect("init memory runtime");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(&cef_path).expect("cef metadata").permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "CEF audit file must be created with 0o600 on Unix");
    }

    runtime
        .service()
        .ensure_bootstrap_admin(
            BootstrapAdminConfig::new("admin", SecretString::new("AdminBootstrap!2026"))
                .with_must_change_password(false),
        )
        .await
        .expect("bootstrap admin");

    exercise_full_auth_contract(&runtime, &cfg, &cef_path).await;
    let _ = std::fs::remove_file(&cef_path);
}

#[tokio::test]
async fn redb_persistent_store_end_to_end_and_restart_survival() {
    let db_path = temp_file_path("persist", "redb");
    let cef_path = temp_file_path("persist", "cef");
    let cfg = base_auth_config(Some(db_path.clone()), Some(cef_path.clone()));

    // Persistent store_path without master_key_env MUST fail fast in from_config.
    let no_mk_err = RmatchAuthRuntime::from_config(&cfg)
        .await
        .expect_err("persistent store_path without master_key_env must fail fast");
    assert!(no_mk_err.contains("master_key_env"), "{no_mk_err}");

    let master_key = MasterKey::generate();
    let minted_token: String;
    {
        let runtime = RmatchAuthRuntime::from_config_with_master_key(&cfg, master_key.clone())
            .await
            .expect("init redb runtime with explicit master key");
        runtime
            .service()
            .ensure_bootstrap_admin(
                BootstrapAdminConfig::new("admin", SecretString::new("AdminBootstrap!2026"))
                    .with_must_change_password(false),
            )
            .await
            .expect("bootstrap admin in redb");

        exercise_full_auth_contract(&runtime, &cfg, &cef_path).await;

        let ctx = RequestContext::new(Some("127.0.0.1".to_string()), None);
        let issued = runtime
            .service()
            .login_local("admin", SecretString::new("AdminBootstrap!2026"), &ctx)
            .await
            .expect("login admin");
        let api_tok = runtime
            .service()
            .create_api_token(
                &issued.principal,
                "restart-surviving",
                BTreeSet::from(["rmatch:admin".to_string()]),
                None,
                &ctx,
            )
            .await
            .expect("mint persistent token");
        minted_token = api_tok.token.expose().to_string();
    }

    let reopened = RmatchAuthRuntime::from_config_with_master_key(&cfg, master_key).await.expect("reopen redb runtime");
    let mut headers = HeaderMap::new();
    headers.insert(header::AUTHORIZATION, HeaderValue::from_str(&format!("Bearer {minted_token}")).unwrap());
    let id = reopened
        .authenticate_request(&headers, &Method::POST, true, Some(IpAddr::V4(Ipv4Addr::LOCALHOST)))
        .await
        .expect("persisted API token must survive redb restart")
        .expect("identity present");
    assert_eq!(id.username, "admin");
    assert!(id.is_admin);
    assert!(id.can_read);
    assert!(id.is_api_token);

    reopened.shutdown().await;
    let _ = std::fs::remove_file(&db_path);
    let _ = std::fs::remove_file(&cef_path);
}

#[tokio::test]
async fn must_change_password_fails_closed_for_cookie_sessions_and_api_tokens() {
    let cef_path = temp_file_path("mcpw", "cef");
    let cfg = base_auth_config(None, Some(cef_path.clone()));
    let runtime = RmatchAuthRuntime::from_config(&cfg).await.expect("init runtime");
    let peer_ip = Some(IpAddr::V4(Ipv4Addr::LOCALHOST));
    let ctx = RequestContext::new(Some("127.0.0.1".to_string()), None);

    create_local_user(&runtime, "u-forcepw", "erin", "ErinInitial!2026", &["admin"], &[]).await;
    let sess =
        runtime.service().login_local("erin", SecretString::new("ErinInitial!2026"), &ctx).await.expect("erin login");
    let tok = runtime
        .service()
        .create_api_token(&sess.principal, "erin-admin", BTreeSet::from(["rmatch:admin".to_string()]), None, &ctx)
        .await
        .expect("mint token before forced password reset");

    let mut user = runtime.service().users().find_by_id("u-forcepw").await.expect("lookup").expect("exists");
    user.must_change_password = true;
    runtime.service().users().update_user(user).await.expect("set must_change_password");

    // Cookie session MUST be rejected with 403 Forbidden.
    let mut ck_headers = HeaderMap::new();
    ck_headers
        .insert(header::COOKIE, HeaderValue::from_str(&format!("rmatch_session={}", sess.token.expose())).unwrap());
    let ck_err = runtime
        .authenticate_request(&ck_headers, &Method::GET, false, peer_ip)
        .await
        .expect_err("must_change_password cookie session must be denied");
    assert_eq!(ck_err.status, StatusCode::FORBIDDEN);

    // API token MUST also be rejected with 403 Forbidden.
    let mut tok_headers = HeaderMap::new();
    tok_headers
        .insert(header::AUTHORIZATION, HeaderValue::from_str(&format!("Bearer {}", tok.token.expose())).unwrap());
    let tok_err = runtime
        .authenticate_request(&tok_headers, &Method::GET, false, peer_ip)
        .await
        .expect_err("must_change_password API token must be denied");
    assert_eq!(tok_err.status, StatusCode::FORBIDDEN);

    // map_principal_identity defense-in-depth also fails closed when must_change_password == true.
    let principal = runtime.service().authenticate_session_token(sess.token.expose()).await.expect("session exists");
    assert!(principal.must_change_password);
    let mapped = map_principal_identity(&principal, &cfg);
    assert!(!mapped.is_admin);
    assert!(!mapped.can_read);

    // Verify CEF logged password_change_required and did not leak tokens.
    let cef = std::fs::read_to_string(&cef_path).expect("read CEF");
    let pw_denials = cef.lines().filter(|l| l.contains("password_change_required")).count();
    assert!(pw_denials >= 2, "expected >= 2 password_change_required CEF lines, got:\n{cef}");
    assert!(!cef.contains(tok.token.expose()));
    assert!(!cef.contains(sess.token.expose()));

    runtime.shutdown().await;
    let _ = std::fs::remove_file(&cef_path);
}

#[tokio::test]
async fn policy_opt_in_read_admin_groups_cookie_disable_empty_origins_and_startup_failures() {
    let cef_path = temp_file_path("policy", "cef");
    let mut cfg = base_auth_config(None, Some(cef_path.clone()));
    cfg.allow_cookie_sessions = false;
    let runtime = RmatchAuthRuntime::from_config(&cfg).await.expect("init runtime");
    let ctx = RequestContext::new(Some("127.0.0.1".to_string()), None);

    // Group-based admin ("Match-Admins", case-insensitive) gets is_admin=true and can_read=true.
    create_local_user(&runtime, "u-gadmin", "carol", "CarolAdmin!2026", &[], &["Match-Admins"]).await;
    let carol_sess =
        runtime.service().login_local("carol", SecretString::new("CarolAdmin!2026"), &ctx).await.expect("carol login");
    let carol_id = map_principal_identity(&carol_sess.principal, &cfg);
    assert!(carol_id.is_admin);
    assert!(carol_id.can_read);

    // Cookie session rejected with 403 when allow_cookie_sessions = false.
    let mut ck_headers = HeaderMap::new();
    ck_headers.insert(
        header::COOKIE,
        HeaderValue::from_str(&format!("rmatch_session={}", carol_sess.token.expose())).unwrap(),
    );
    let ck_err = runtime
        .authenticate_request(&ck_headers, &Method::GET, false, Some(IpAddr::V4(Ipv4Addr::LOCALHOST)))
        .await
        .expect_err("cookie session must be rejected when allow_cookie_sessions = false");
    assert_eq!(ck_err.status, StatusCode::FORBIDDEN);
    let cef_contents = std::fs::read_to_string(&cef_path).expect("read CEF file");
    assert!(cef_contents.contains("cookie_sessions_disabled"), "expected CEF cookie disable log:\n{cef_contents}");
    runtime.shutdown().await;
    let _ = std::fs::remove_file(&cef_path);

    // Explicit opt-in: allow_all_authenticated_read = true grants can_read=true (still is_admin=false).
    let mut open_read_cfg = base_auth_config(None, None);
    open_read_cfg.allow_all_authenticated_read = true;
    let open_read_rt = RmatchAuthRuntime::from_config(&open_read_cfg).await.expect("init open-read runtime");
    create_local_user(&open_read_rt, "u-basic", "dave", "DaveBasic!2026", &[], &[]).await;
    let dave_sess = open_read_rt
        .service()
        .login_local("dave", SecretString::new("DaveBasic!2026"), &ctx)
        .await
        .expect("dave login");
    let mut dave_headers = HeaderMap::new();
    dave_headers.insert(
        header::COOKIE,
        HeaderValue::from_str(&format!("rmatch_session={}", dave_sess.token.expose())).unwrap(),
    );
    let dave_id = open_read_rt
        .authenticate_request(&dave_headers, &Method::GET, false, Some(IpAddr::V4(Ipv4Addr::LOCALHOST)))
        .await
        .expect("allow_all_authenticated_read=true must allow read")
        .expect("dave identity");
    assert!(dave_id.can_read);
    assert!(!dave_id.is_admin);
    let dave_admin_err = open_read_rt
        .authenticate_request(&dave_headers, &Method::GET, true, Some(IpAddr::V4(Ipv4Addr::LOCALHOST)))
        .await
        .expect_err("allow_all_authenticated_read must never grant admin");
    assert_eq!(dave_admin_err.status, StatusCode::FORBIDDEN);
    open_read_rt.shutdown().await;

    // Empty allowed_origins with allow_any_origin_insecure = false MUST fail closed (403) on POST.
    let mut empty_origin_cfg = base_auth_config(None, None);
    empty_origin_cfg.allowed_origins.clear();
    let empty_origin_rt = RmatchAuthRuntime::from_config(&empty_origin_cfg).await.expect("init empty-origin runtime");
    create_local_user(&empty_origin_rt, "u-eo", "frank", "FrankOrigin!2026", &["admin"], &[]).await;
    let frank_sess = empty_origin_rt
        .service()
        .login_local("frank", SecretString::new("FrankOrigin!2026"), &ctx)
        .await
        .expect("frank login");
    let mut post_headers = HeaderMap::new();
    post_headers.insert(
        header::COOKIE,
        HeaderValue::from_str(&format!("rmatch_session={}", frank_sess.token.expose())).unwrap(),
    );
    post_headers.insert(header::ORIGIN, HeaderValue::from_static("http://localhost"));
    post_headers.insert("x-requested-with", HeaderValue::from_static("rmatch-test"));
    let empty_origin_err = empty_origin_rt
        .authenticate_request(&post_headers, &Method::POST, false, Some(IpAddr::V4(Ipv4Addr::LOCALHOST)))
        .await
        .expect_err("empty allowed_origins must fail closed on mutating cookie requests");
    assert_eq!(empty_origin_err.status, StatusCode::FORBIDDEN);
    empty_origin_rt.shutdown().await;

    // Missing env var for master_key_env fails fast.
    let mut missing_mk_cfg = base_auth_config(None, None);
    missing_mk_cfg.master_key_env = Some("RMATCH_TEST_UNSET_MASTER_KEY_99999".to_string());
    let mk_err = RmatchAuthRuntime::from_config(&missing_mk_cfg).await.expect_err("unset master_key_env must fail");
    assert!(mk_err.contains("RMATCH_TEST_UNSET_MASTER_KEY_99999"), "{mk_err}");

    // Missing env var for bootstrap_admin_password_env fails fast.
    let mut missing_pw_cfg = base_auth_config(None, None);
    missing_pw_cfg.bootstrap_admin_username = Some("admin".to_string());
    missing_pw_cfg.bootstrap_admin_password_env = Some("RMATCH_TEST_UNSET_ADMIN_PW_99999".to_string());
    let pw_err = RmatchAuthRuntime::from_config(&missing_pw_cfg).await.expect_err("unset admin pw env must fail");
    assert!(pw_err.contains("RMATCH_TEST_UNSET_ADMIN_PW_99999"), "{pw_err}");

    // Directory path passed as cef_audit_file fails fast at startup.
    let dir_cef_cfg = base_auth_config(None, Some(std::env::temp_dir()));
    let dir_err = RmatchAuthRuntime::from_config(&dir_cef_cfg)
        .await
        .expect_err("directory path as cef_audit_file must fail fast at startup");
    assert!(dir_err.contains("directory"), "{dir_err}");

    // Same file for store_path and cef_audit_file fails fast even with explicit MasterKey.
    let shared_path = temp_file_path("same-target", "redb");
    let same_cfg = base_auth_config(Some(shared_path.clone()), Some(shared_path));
    let same_err = RmatchAuthRuntime::from_config_with_master_key(&same_cfg, MasterKey::generate())
        .await
        .expect_err("store_path == cef_audit_file must fail fast");
    assert!(same_err.contains("same file path"), "{same_err}");
}

#[tokio::test]
async fn custom_bootstrap_admin_role_oidc_ldap_audit_and_empty_token_scopes() {
    let cef_path = temp_file_path("secops-audit", "cef");
    let mut cfg = base_auth_config(None, Some(cef_path.clone()));
    cfg.admin_roles = vec!["secops".to_string()];
    let runtime = RmatchAuthRuntime::from_config(&cfg).await.expect("init runtime with custom admin_roles");

    // MEDIUM-1: bootstrap admin uses first configured admin_roles entry ("secops") and authorizes admin access.
    runtime
        .ensure_bootstrap_admin("secops-root", SecretString::new("SecOpsBootstrap!2026"))
        .await
        .expect("bootstrap custom-role admin");
    let created = runtime
        .service()
        .users()
        .find_by_username("secops-root")
        .await
        .expect("lookup")
        .expect("secops-root user exists");
    assert!(created.roles.contains("secops"), "expected secops role on bootstrap admin");
    assert!(!created.roles.contains("admin"), "bootstrap admin must use configured role, not hardcoded admin");

    let (addr, server) = spawn_auth_server(&runtime).await;
    let login = send_http(
        addr,
        "POST",
        "/auth/login",
        &[("Origin", "http://localhost"), ("X-Requested-With", "rmatch-test")],
        Some(r#"{"username":"secops-root","password":"SecOpsBootstrap!2026"}"#),
    )
    .await;
    assert_eq!(login.status, 200, "secops-root login failed: {}", login.body);
    let cookie = login.cookie_value("rmatch_session").expect("session cookie");
    let mut headers = HeaderMap::new();
    headers.insert(header::COOKIE, HeaderValue::from_str(&format!("rmatch_session={cookie}")).unwrap());
    headers.insert(header::ORIGIN, HeaderValue::from_static("http://localhost"));
    headers.insert("x-requested-with", HeaderValue::from_static("rmatch-test"));
    let id = runtime
        .authenticate_request(&headers, &Method::POST, true, Some(IpAddr::V4(Ipv4Addr::LOCALHOST)))
        .await
        .expect("secops bootstrap admin authorized")
        .expect("identity");
    assert!(id.is_admin && id.can_read);
    assert_eq!(id.auth_method, "local");
    server.abort();

    // MEDIUM-2: OIDC and LDAP Principal identities preserve auth_method and emit cs1=oidc / cs1=ldap in CEF.
    let now = now_unix_secs();
    let mut oidc_p =
        Principal::new("u-oidc", "sub-oidc", "oidc-ops", AuthMethod::Oidc, vec![Amr::Sso], "sid-o", now, now + 3600);
    oidc_p.roles.insert("secops".to_string());
    let oidc_id = map_principal_identity(&oidc_p, &cfg);
    assert_eq!(oidc_id.auth_method, "oidc");
    assert!(oidc_id.is_admin && oidc_id.can_read);

    let mut ldap_p =
        Principal::new("u-ldap", "cn=ldap", "ldap-ops", AuthMethod::Ldap, vec![Amr::Pwd], "sid-l", now, now + 3600);
    ldap_p.roles.insert("secops".to_string());
    let ldap_id = map_principal_identity(&ldap_p, &cfg);
    assert_eq!(ldap_id.auth_method, "ldap");
    assert!(ldap_id.is_admin && ldap_id.can_read);

    runtime.audit_admin_reload(&oidc_id, true, "oidc_snap.rmatch", Some("127.0.0.1".to_string())).await;
    runtime.audit_admin_reload(&ldap_id, true, "ldap_snap.rmatch", Some("127.0.0.1".to_string())).await;

    // LOW-4: CEF control-character injection in detail writes a single escaped CEF line without forging a second line.
    let before_lines = std::fs::read_to_string(&cef_path).expect("read CEF").lines().count();
    runtime
        .audit_admin_reload(
            &oidc_id,
            false,
            "bad\r\nCEF:0|Fake|Injected|1.0|EV|Name|10|msg=pwned|pipe=eq",
            Some("127.0.0.1".to_string()),
        )
        .await;
    let cef_after = std::fs::read_to_string(&cef_path).expect("read CEF after injection");
    let lines_after: Vec<&str> = cef_after.lines().collect();
    assert_eq!(lines_after.len(), before_lines + 1, "CRLF in detail must not forge an extra CEF line:\n{cef_after}");
    assert!(lines_after.iter().all(|l| l.starts_with("CEF:0|Unbatch|rmatchd|")));
    assert!(lines_after.iter().any(|l| l.contains("cs1=oidc") && l.contains("externalId=sid-o")));
    assert!(lines_after.iter().any(|l| l.contains("cs1=ldap") && l.contains("externalId=sid-l")));

    // LOW-4: Empty token_scopes (Some(BTreeSet::new())) fails closed in map_principal_identity even for an admin user.
    let mut empty_scope_tok =
        Principal::new("u-tok", "sub-tok", "tok-admin", AuthMethod::ApiToken, vec![], "tok:empty", now, now + 3600);
    empty_scope_tok.roles.insert("secops".to_string());
    empty_scope_tok.token_scopes = Some(BTreeSet::new());
    let mapped_empty = map_principal_identity(&empty_scope_tok, &cfg);
    assert!(!mapped_empty.can_read && !mapped_empty.is_admin, "empty token_scopes must fail closed");
    assert_eq!(mapped_empty.auth_method, "api_token");

    runtime.shutdown().await;
    let _ = std::fs::remove_file(&cef_path);
}

#[tokio::test]
async fn malformed_auth_dual_credentials_and_http_method_csrf_matrix() {
    let cef_path = temp_file_path("adversarial-http", "cef");
    let cfg = base_auth_config(None, Some(cef_path.clone()));
    let runtime = RmatchAuthRuntime::from_config(&cfg).await.expect("init runtime");
    let peer_ip = Some(IpAddr::V4(Ipv4Addr::LOCALHOST));
    let ctx = RequestContext::new(Some("127.0.0.1".to_string()), None);

    runtime.ensure_bootstrap_admin("admin", SecretString::new("AdminPass!2026")).await.expect("bootstrap");
    let sess =
        runtime.service().login_local("admin", SecretString::new("AdminPass!2026"), &ctx).await.expect("admin login");
    let cookie_val = HeaderValue::from_str(&format!("rmatch_session={}", sess.token.expose())).unwrap();

    // LOW-1: Malformed or non-Bearer Authorization headers fail closed with 401 + CEF malformed_authorization_header.
    let non_utf8 = HeaderValue::from_bytes(b"Bearer \xff\xfe").expect("opaque non-utf8 header value");
    for bad_hdr in [HeaderValue::from_static("Basic dXNlcjpwYXNz"), HeaderValue::from_static("Bearer "), non_utf8] {
        let mut h = HeaderMap::new();
        h.insert(header::AUTHORIZATION, bad_hdr);
        h.insert(header::COOKIE, cookie_val.clone());
        let err = runtime
            .authenticate_request(&h, &Method::GET, false, peer_ip)
            .await
            .expect_err("malformed Authorization header must fail closed with 401 (no cookie fallback)");
        assert_eq!(err.status, StatusCode::UNAUTHORIZED);
    }

    // LOW-4(a): Invalid rm_ Bearer + valid session cookie -> 401 Unauthorized (never falls back to cookie).
    let mut dual_bad_rm = HeaderMap::new();
    dual_bad_rm.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer rm_invalid_forged_token"));
    dual_bad_rm.insert(header::COOKIE, cookie_val.clone());
    let dual_rm_err = runtime
        .authenticate_request(&dual_bad_rm, &Method::GET, false, peer_ip)
        .await
        .expect_err("invalid rm_ Bearer must return 401 even when valid session cookie is present");
    assert_eq!(dual_rm_err.status, StatusCode::UNAUTHORIZED);

    // LOW-4(b): Legacy non-prefix Bearer + valid session cookie -> Ok(None) (no cookie fallback / no CSRF bypass).
    let mut dual_legacy = HeaderMap::new();
    dual_legacy.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer legacy_static_key_999"));
    dual_legacy.insert(header::COOKIE, cookie_val.clone());
    let dual_legacy_res = runtime
        .authenticate_request(&dual_legacy, &Method::POST, false, peer_ip)
        .await
        .expect("legacy non-prefix Bearer must fall through as Ok(None)");
    assert!(dual_legacy_res.is_none(), "must not authenticate via cookie when legacy Bearer header is present");

    // LOW-4: Safe methods (HEAD, OPTIONS) do NOT require CSRF; mutating methods (PUT, PATCH, DELETE, custom PURGE) DO.
    let mut cookie_only = HeaderMap::new();
    cookie_only.insert(header::COOKIE, cookie_val.clone());
    for safe in [Method::HEAD, Method::OPTIONS] {
        let id = runtime
            .authenticate_request(&cookie_only, &safe, false, peer_ip)
            .await
            .expect("safe method with cookie must succeed without CSRF")
            .expect("identity");
        assert_eq!(id.username, "admin");
    }

    let custom_purge = Method::from_bytes(b"PURGE").expect("custom method");
    let mut cookie_with_csrf = HeaderMap::new();
    cookie_with_csrf.insert(header::COOKIE, cookie_val);
    cookie_with_csrf.insert(header::ORIGIN, HeaderValue::from_static("http://localhost"));
    cookie_with_csrf.insert("x-requested-with", HeaderValue::from_static("rmatch-test"));
    for mutating in [Method::PUT, Method::PATCH, Method::DELETE, custom_purge] {
        let err = runtime
            .authenticate_request(&cookie_only, &mutating, false, peer_ip)
            .await
            .expect_err("mutating method without CSRF must fail closed with 403");
        assert_eq!(err.status, StatusCode::FORBIDDEN);

        let ok = runtime
            .authenticate_request(&cookie_with_csrf, &mutating, false, peer_ip)
            .await
            .expect("mutating method with Origin + CSRF header must succeed")
            .expect("identity");
        assert_eq!(ok.username, "admin");
    }

    let cef = std::fs::read_to_string(&cef_path).expect("read CEF");
    let malformed_count = cef.lines().filter(|l| l.contains("malformed_authorization_header")).count();
    assert_eq!(malformed_count, 3, "expected 3 malformed_authorization_header CEF lines:\n{cef}");
    assert!(!cef.contains(sess.token.expose()), "session cookie must not leak into CEF");

    runtime.shutdown().await;
    let _ = std::fs::remove_file(&cef_path);
}
