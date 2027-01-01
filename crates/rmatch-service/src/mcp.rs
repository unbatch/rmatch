//! Native Model Context Protocol (MCP) JSON-RPC 2.0 dispatcher shared by HTTP `POST /mcp`
//! and stdio `rmatch-mcp`.

use std::sync::Arc;

use rmatch_core::index::RmatchIndex;
use rmatch_core::scoring::{explain_record_maps_tf, json_value_to_record_map};
use rmatch_core::storage::ClusterId;
use serde_json::{Value, json};

/// MCP protocol version advertised during `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2025-03-26";

/// Handle a single JSON-RPC 2.0 MCP request over an [`RmatchIndex`].
///
/// Returns `None` for JSON-RPC 2.0 notifications (requests with no `id`, e.g. `notifications/initialized`),
/// which MUST NOT receive a response body per the JSON-RPC 2.0 and MCP specifications.
#[must_use]
pub fn handle_mcp_request(index: &RmatchIndex, req: &Value) -> Option<Value> {
    handle_mcp_request_inner(req, |opt_name| match opt_name {
        None => Ok(index),
        Some(name) => Err(format!("named index '{name}' is not available in single-index mode")),
    })
}

/// Handle a single JSON-RPC 2.0 MCP request across a multi-index registry.
///
/// When `arguments.index` is omitted, `resolve_index(None)` selects the default index.
#[must_use]
pub fn handle_mcp_request_multi<F>(req: &Value, resolve_index: F) -> Option<Value>
where
    F: FnOnce(Option<&str>) -> Result<Arc<RmatchIndex>, String>,
{
    let id_opt = req.get("id");
    let Some(method) = req.get("method").and_then(Value::as_str) else {
        let id = id_opt.cloned().unwrap_or(Value::Null);
        return Some(json_rpc_error(&id, -32600, "Invalid Request: missing method"));
    };
    let id = id_opt?.clone();
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    let resp = match method {
        "initialize" => initialize_response(&id),
        "notifications/initialized" | "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
        "tools/list" => json!({ "jsonrpc": "2.0", "id": id, "result": { "tools": tool_definitions() } }),
        "tools/call" => {
            let Some(tool_name) = params.get("name").and_then(Value::as_str) else {
                return Some(json_rpc_error(&id, -32602, "tools/call requires params.name"));
            };
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let opt_index = match args.get("index") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.as_str()),
                Some(_) => {
                    return Some(tool_result_response(&id, Err("'index' must be a string".to_string())));
                }
            };
            let out = resolve_index(opt_index).and_then(|idx| dispatch_tool(&idx, tool_name, &args));
            tool_result_response(&id, out)
        }
        other => json_rpc_error(&id, -32601, &format!("Method not found: {other}")),
    };
    Some(resp)
}

fn initialize_response(id: &Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": { "tools": {} },
            "serverInfo": {
                "name": "rmatch-mcp",
                "version": env!("CARGO_PKG_VERSION"),
            }
        }
    })
}

fn tool_result_response(id: &Value, outcome: Result<Value, String>) -> Value {
    match outcome {
        Ok(payload) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
                }],
                "isError": false
            }
        }),
        Err(msg) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "content": [{
                    "type": "text",
                    "text": msg
                }],
                "isError": true
            }
        }),
    }
}

fn handle_mcp_request_inner<'a, F>(req: &Value, resolve_index: F) -> Option<Value>
where
    F: FnOnce(Option<&str>) -> Result<&'a RmatchIndex, String>,
{
    let id_opt = req.get("id");
    let Some(method) = req.get("method").and_then(Value::as_str) else {
        let id = id_opt.cloned().unwrap_or(Value::Null);
        return Some(json_rpc_error(&id, -32600, "Invalid Request: missing method"));
    };
    let id = id_opt?.clone();
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    let resp = match method {
        "initialize" => initialize_response(&id),
        "notifications/initialized" | "ping" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {}
        }),
        "tools/list" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "tools": tool_definitions()
            }
        }),
        "tools/call" => {
            let Some(tool_name) = params.get("name").and_then(Value::as_str) else {
                return Some(json_rpc_error(&id, -32602, "tools/call requires params.name"));
            };
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let opt_index = match args.get("index") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.as_str()),
                Some(_) => {
                    return Some(tool_result_response(&id, Err("'index' must be a string".to_string())));
                }
            };
            let out = resolve_index(opt_index).and_then(|idx| dispatch_tool(idx, tool_name, &args));
            tool_result_response(&id, out)
        }
        other => json_rpc_error(&id, -32601, &format!("Method not found: {other}")),
    };
    Some(resp)
}

/// Return the JSON array of frozen v1.0 MCP tool definitions advertised by `tools/list`.
#[must_use]
pub fn tool_definitions() -> Value {
    json!([
        {
            "name": "rmatch_match",
            "description": "Match an incoming entity record against the RMATCH01 index with Fellegi-Sunter Waterfall explainability.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "index": { "type": "string", "description": "Optional named index on multi-index servers (defaults to default_index)" },
                    "record": { "type": "object", "additionalProperties": true },
                    "top_k": { "type": "integer", "minimum": 0, "maximum": 200, "default": 10 },
                    "min_probability": { "type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5 },
                    "group_by_cluster": { "type": "boolean", "default": false }
                },
                "required": ["record"]
            }
        },
        {
            "name": "rmatch_match_batch",
            "description": "Match a batch of entity records (up to 1000) against the RMATCH01 index.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "index": { "type": "string", "description": "Optional named index on multi-index servers (defaults to default_index)" },
                    "records": { "type": "array", "items": { "type": "object", "additionalProperties": true } },
                    "top_k": { "type": "integer", "minimum": 0, "maximum": 200, "default": 10 },
                    "min_probability": { "type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5 },
                    "group_by_cluster": { "type": "boolean", "default": false }
                },
                "required": ["records"]
            }
        },
        {
            "name": "rmatch_explain",
            "description": "Explain the pairwise Fellegi-Sunter Waterfall score between two indexed record keys or two inline JSON records.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "index": { "type": "string", "description": "Optional named index on multi-index servers (defaults to default_index)" },
                    "left_id": { "type": "string" },
                    "right_id": { "type": "string" },
                    "record_a": { "type": "object", "additionalProperties": true },
                    "record_b": { "type": "object", "additionalProperties": true }
                }
            }
        },
        {
            "name": "rmatch_get_entity",
            "description": "Fetch an indexed source record and its resolved cluster metadata by record_key or numeric record_id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "index": { "type": "string", "description": "Optional named index on multi-index servers (defaults to default_index)" },
                    "id": { "type": "string" }
                },
                "required": ["id"]
            }
        },
        {
            "name": "rmatch_get_cluster",
            "description": "Fetch all member records and confidence score for a resolved entity cluster_id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "index": { "type": "string", "description": "Optional named index on multi-index servers (defaults to default_index)" },
                    "cluster_id": { "type": "integer" }
                },
                "required": ["cluster_id"]
            }
        },
        {
            "name": "rmatch_list_clusters",
            "description": "List the largest resolved entity clusters ordered by member count.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "index": { "type": "string", "description": "Optional named index on multi-index servers (defaults to default_index)" },
                    "limit": { "type": "integer", "default": 25 },
                    "min_size": { "type": "integer", "default": 2 }
                }
            }
        },
        {
            "name": "rmatch_stats",
            "description": "Return index provenance, record/cluster counts, blocking index telemetry, and Fellegi-Sunter model metadata.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "index": { "type": "string", "description": "Optional named index on multi-index servers (defaults to default_index)" }
                }
            }
        }
    ])
}

fn parse_opt_usize(args: &Value, key: &str, default: usize) -> Result<usize, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| format!("'{key}' must be a non-negative integer"))?;
            usize::try_from(n).map_err(|_| format!("'{key}' out of range"))
        }
    }
}

fn parse_opt_f64(args: &Value, key: &str, default: f64) -> Result<f64, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let x = v.as_f64().ok_or_else(|| format!("'{key}' must be a number"))?;
            if !x.is_finite() {
                return Err(format!("'{key}' must be finite"));
            }
            Ok(x)
        }
    }
}

fn parse_opt_bool(args: &Value, key: &str, default: bool) -> Result<bool, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| format!("'{key}' must be a boolean")),
    }
}

fn dispatch_tool(index: &RmatchIndex, name: &str, args: &Value) -> Result<Value, String> {
    match name {
        "rmatch_match" => {
            let rec = json_value_to_record_map(args.get("record").ok_or("missing 'record' object")?)?;
            let top_k = parse_opt_usize(args, "top_k", 10)?.min(200);
            let min_prob = parse_opt_f64(args, "min_probability", 0.5)?;
            let group_by_cluster = parse_opt_bool(args, "group_by_cluster", false)?;
            let resp = index.match_record_grouped(&rec, top_k, min_prob.clamp(0.0, 1.0), group_by_cluster);
            serde_json::to_value(resp).map_err(|e| e.to_string())
        }
        "rmatch_match_batch" => {
            let arr = args.get("records").and_then(Value::as_array).ok_or("missing 'records' array")?;
            if arr.len() > 1_000 {
                return Err(format!("batch size {} exceeds MCP limit of 1000", arr.len()));
            }
            let top_k = parse_opt_usize(args, "top_k", 10)?.min(200);
            let min_prob = parse_opt_f64(args, "min_probability", 0.5)?.clamp(0.0, 1.0);
            let group_by_cluster = parse_opt_bool(args, "group_by_cluster", false)?;
            let mut results = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                let rec = json_value_to_record_map(item).map_err(|e| format!("record[{i}]: {e}"))?;
                let resp = index.match_record_grouped(&rec, top_k, min_prob, group_by_cluster);
                results.push(json!({
                    "index": i,
                    "candidates_evaluated": resp.candidates_evaluated,
                    "hits": resp.hits,
                }));
            }
            Ok(json!({ "count": results.len(), "results": results }))
        }
        "rmatch_explain" => {
            if let (Some(l), Some(r)) =
                (args.get("left_id").and_then(Value::as_str), args.get("right_id").and_then(Value::as_str))
            {
                let lid = index.resolve_key(l).ok_or_else(|| format!("left_id '{l}' not found"))?;
                let rid = index.resolve_key(r).ok_or_else(|| format!("right_id '{r}' not found"))?;
                let expl = index.explain_ids(lid, rid).ok_or("record id out of range")?;
                return serde_json::to_value(expl).map_err(|e| e.to_string());
            }
            if let (Some(a), Some(b)) = (args.get("record_a"), args.get("record_b")) {
                let ma = json_value_to_record_map(a)?;
                let mb = json_value_to_record_map(b)?;
                let tf_refs = index.tf_col_refs();
                let expl = explain_record_maps_tf(&index.model, &tf_refs, "record_a", &ma, "record_b", &mb);
                return serde_json::to_value(expl).map_err(|e| e.to_string());
            }
            Err("provide either (left_id, right_id) or (record_a, record_b)".to_string())
        }
        "rmatch_get_entity" => {
            let id_str = args.get("id").and_then(Value::as_str).ok_or("missing 'id'")?;
            let rid = index.resolve_key(id_str).ok_or_else(|| format!("entity '{id_str}' not found"))?;
            let view = index.get_entity(rid).ok_or("entity out of range")?;
            serde_json::to_value(view).map_err(|e| e.to_string())
        }
        "rmatch_get_cluster" => {
            let cid_u64 = args.get("cluster_id").and_then(Value::as_u64).ok_or("missing integer 'cluster_id'")?;
            let cid = u32::try_from(cid_u64).map_err(|_| format!("cluster_id {cid_u64} out of u32 range"))?;
            let view = index.get_cluster(ClusterId(cid)).ok_or_else(|| format!("cluster {cid} not found"))?;
            serde_json::to_value(view).map_err(|e| e.to_string())
        }
        "rmatch_list_clusters" => {
            let limit = parse_opt_usize(args, "limit", 25)?.clamp(1, 200);
            let min_size = parse_opt_usize(args, "min_size", 2)?.max(1);
            let clusters = index.top_clusters(limit, min_size);
            Ok(json!({ "count": clusters.len(), "clusters": clusters }))
        }
        "rmatch_stats" => Ok(json!({
            "provenance": index.provenance,
            "model_name": index.model.name,
            "columns": index.column_names,
            "sources": index.source_names,
            "cluster_summary": index.metadata.cluster_summary,
        })),
        other => Err(format!("unknown MCP tool '{other}'")),
    }
}

fn json_rpc_error(id: &Value, code: i32, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message }
    })
}
