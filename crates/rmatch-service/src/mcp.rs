//! Native Model Context Protocol (MCP) JSON-RPC 2.0 dispatcher shared by HTTP `POST /mcp`
//! and stdio `rmatch-mcp`.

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
    let id_opt = req.get("id");
    let Some(method) = req.get("method").and_then(Value::as_str) else {
        let id = id_opt.cloned().unwrap_or(Value::Null);
        return Some(json_rpc_error(&id, -32600, "Invalid Request: missing method"));
    };
    // Per JSON-RPC 2.0 §4.1 and MCP, any valid request without an `id` member is a notification
    // and MUST NOT receive a response body.
    let id = id_opt?.clone();
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    let resp = match method {
        "initialize" => json!({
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
        }),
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
            match dispatch_tool(index, tool_name, &args) {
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
        other => json_rpc_error(&id, -32601, &format!("Method not found: {other}")),
    };
    Some(resp)
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "rmatch_match",
            "description": "Match an incoming entity record against the RMATCH01 index with Fellegi-Sunter Waterfall explainability.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "record": { "type": "object", "additionalProperties": true },
                    "top_k": { "type": "integer", "default": 10 },
                    "min_probability": { "type": "number", "default": 0.5 },
                    "group_by_cluster": { "type": "boolean", "default": false }
                },
                "required": ["record"]
            }
        },
        {
            "name": "rmatch_explain",
            "description": "Explain the pairwise Fellegi-Sunter Waterfall score between two indexed record keys or two inline JSON records.",
            "inputSchema": {
                "type": "object",
                "properties": {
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
                "properties": { "id": { "type": "string" } },
                "required": ["id"]
            }
        },
        {
            "name": "rmatch_get_cluster",
            "description": "Fetch all member records and confidence score for a resolved entity cluster_id.",
            "inputSchema": {
                "type": "object",
                "properties": { "cluster_id": { "type": "integer" } },
                "required": ["cluster_id"]
            }
        },
        {
            "name": "rmatch_list_clusters",
            "description": "List the largest resolved entity clusters ordered by member count.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "default": 25 },
                    "min_size": { "type": "integer", "default": 2 }
                }
            }
        },
        {
            "name": "rmatch_stats",
            "description": "Return index provenance, record/cluster counts, blocking index telemetry, and Fellegi-Sunter model metadata.",
            "inputSchema": { "type": "object", "properties": {} }
        }
    ])
}

fn dispatch_tool(index: &RmatchIndex, name: &str, args: &Value) -> Result<Value, String> {
    match name {
        "rmatch_match" => {
            let rec = json_value_to_record_map(args.get("record").ok_or("missing 'record' object")?)?;
            let top_k =
                usize::try_from(args.get("top_k").and_then(Value::as_u64).unwrap_or(10)).unwrap_or(200).clamp(1, 200);
            let min_prob = args.get("min_probability").and_then(Value::as_f64).unwrap_or(0.5);
            if !min_prob.is_finite() {
                return Err("min_probability must be finite".to_string());
            }
            let group_by_cluster = args.get("group_by_cluster").and_then(Value::as_bool).unwrap_or(false);
            let resp = index.match_record_grouped(&rec, top_k, min_prob.clamp(0.0, 1.0), group_by_cluster);
            serde_json::to_value(resp).map_err(|e| e.to_string())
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
            let limit =
                usize::try_from(args.get("limit").and_then(Value::as_u64).unwrap_or(25)).unwrap_or(200).clamp(1, 200);
            let min_size =
                usize::try_from(args.get("min_size").and_then(Value::as_u64).unwrap_or(2)).unwrap_or(2).max(1);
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
