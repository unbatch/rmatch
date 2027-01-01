//! Contract freeze tests for the `v1.0` HTTP `/v1/` `OpenAPI` 3.1 specification and 7 frozen MCP tools.
//!
//! Any accidental removal or rename of a frozen `/v1/` endpoint, admin route, or MCP tool name
//! will immediately fail these tests before release.

use std::collections::{BTreeMap, BTreeSet};

use rmatch_service::mcp::{MCP_PROTOCOL_VERSION, tool_definitions};
use rmatch_service::openapi_spec;

#[test]
fn frozen_v1_http_endpoints_and_methods_remain_stable() {
    let doc = openapi_spec();
    assert_eq!(doc["openapi"].as_str(), Some("3.1.0"), "OpenAPI version must remain 3.1.0");
    assert_eq!(
        doc["components"]["securitySchemes"]["bearerAuth"]["scheme"].as_str(),
        Some("bearer"),
        "bearerAuth security scheme must remain stable"
    );

    let paths = doc["paths"].as_object().expect("OpenAPI paths must be an object");

    let expected_v1: BTreeMap<&str, Vec<&str>> = BTreeMap::from([
        // Single-index default v1 routes
        ("/v1/stats", vec!["get"]),
        ("/v1/match", vec!["post"]),
        ("/v1/match/batch", vec!["post"]),
        ("/v1/explain", vec!["post"]),
        ("/v1/entity/{id}", vec!["get"]),
        ("/v1/cluster/{id}", vec!["get"]),
        ("/v1/clusters", vec!["get"]),
        // Multi-index v1 namespace
        ("/v1/indexes", vec!["get"]),
        ("/v1/indexes/{name}/stats", vec!["get"]),
        ("/v1/indexes/{name}/match", vec!["post"]),
        ("/v1/indexes/{name}/match/batch", vec!["post"]),
        ("/v1/indexes/{name}/explain", vec!["post"]),
        ("/v1/indexes/{name}/entity/{id}", vec!["get"]),
        ("/v1/indexes/{name}/cluster/{id}", vec!["get"]),
        ("/v1/indexes/{name}/clusters", vec!["get"]),
        ("/v1/indexes/{name}/admin/reload", vec!["post"]),
        ("/v1/indexes/{name}/admin/sync", vec!["get", "post"]),
    ]);

    let actual_v1: BTreeSet<&str> = paths.keys().map(String::as_str).filter(|p| p.starts_with("/v1/")).collect();
    let expected_keys: BTreeSet<&str> = expected_v1.keys().copied().collect();
    assert_eq!(actual_v1, expected_keys, "frozen /v1/ path set changed");

    for (path, expected_methods) in &expected_v1 {
        let item = paths[*path].as_object().expect("path item object");
        let mut actual_methods: Vec<&str> = item.keys().map(String::as_str).collect();
        actual_methods.sort_unstable();
        assert_eq!(&actual_methods, expected_methods, "HTTP methods changed for frozen path {path}");

        if path.contains("{name}") {
            for method in expected_methods {
                let op = item[*method].as_object().expect("operation object");
                let params = op.get("parameters").and_then(|v| v.as_array()).expect("parameters array");
                assert!(
                    params.iter().any(|p| p["name"] == "name" && p["in"] == "path" && p["required"] == true),
                    "{method} {path} must declare required path parameter 'name'"
                );
                let resps = op.get("responses").and_then(|v| v.as_object()).expect("responses object");
                for status in ["400", "401", "403", "404"] {
                    assert!(resps.contains_key(status), "{method} {path} must document HTTP {status} response");
                }
            }
        }
    }

    // Core operational, admin, and MCP routes must also remain present.
    let expected_core: &[(&str, &[&str])] = &[
        ("/healthz", &["get"]),
        ("/readyz", &["get"]),
        ("/metrics", &["get"]),
        ("/openapi.json", &["get"]),
        ("/admin/reload", &["post"]),
        ("/admin/sync", &["get", "post"]),
        ("/mcp", &["post"]),
    ];
    for &(path, expected_methods) in expected_core {
        let item =
            paths.get(path).and_then(|v| v.as_object()).unwrap_or_else(|| panic!("missing core frozen path {path}"));
        let mut actual_methods: Vec<&str> = item.keys().map(String::as_str).collect();
        actual_methods.sort_unstable();
        assert_eq!(actual_methods.as_slice(), expected_methods, "methods changed for core path {path}");
    }
}

#[test]
fn frozen_v1_mcp_7_tools_and_required_inputs_remain_stable() {
    assert_eq!(MCP_PROTOCOL_VERSION, "2025-03-26", "MCP protocol version changed unexpectedly");

    let defs_val = tool_definitions();
    let defs = defs_val.as_array().expect("tool_definitions must return JSON array");
    let expected_tools: [(&str, &[&str]); 7] = [
        ("rmatch_match", &["record"]),
        ("rmatch_match_batch", &["records"]),
        ("rmatch_explain", &[]),
        ("rmatch_get_entity", &["id"]),
        ("rmatch_get_cluster", &["cluster_id"]),
        ("rmatch_list_clusters", &[]),
        ("rmatch_stats", &[]),
    ];

    let actual_names: Vec<&str> = defs.iter().map(|d| d["name"].as_str().expect("tool name string")).collect();
    let expected_names: Vec<&str> = expected_tools.iter().map(|(n, _)| *n).collect();
    assert_eq!(actual_names, expected_names, "frozen v1.0 MCP 7-tool set changed");

    for (def, (expected_name, expected_required)) in defs.iter().zip(expected_tools.iter()) {
        assert_eq!(def["name"].as_str(), Some(*expected_name));
        assert!(
            def["description"].as_str().is_some_and(|s| !s.trim().is_empty()),
            "tool '{expected_name}' must have a non-empty description"
        );
        let schema = def["inputSchema"].as_object().expect("inputSchema object");
        assert_eq!(schema.get("type").and_then(|v| v.as_str()), Some("object"));
        let props = schema.get("properties").and_then(|v| v.as_object()).expect("inputSchema.properties");
        assert!(props.contains_key("index"), "tool '{expected_name}' must accept optional 'index' parameter");

        let actual_required: Vec<&str> = schema
            .get("required")
            .and_then(|v| v.as_array())
            .map_or_default(|arr| arr.iter().map(|v| v.as_str().expect("required field name")).collect());
        assert_eq!(actual_required.as_slice(), *expected_required, "tool '{expected_name}' required arguments changed");
    }
}
