//! `rmatch-mcp`: Stdio JSON-RPC 2.0 MCP server over an `RMATCH01` index file.

#![forbid(unsafe_code)]

use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use rmatch_core::index::{RmatchIndex, VerifyMode};
use rmatch_service::{WarmMode, mcp::handle_mcp_request};

const MAX_STDIN_LINE_BYTES: usize = 1024 * 1024;

#[expect(
    clippy::too_many_lines,
    reason = "stdio MCP binary entrypoint handles CLI flags, framed/line JSON-RPC reading, and dispatch"
)]
fn main() -> ExitCode {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let mut args = Vec::with_capacity(raw_args.len());
    for a in raw_args {
        if let Some((k, v)) = a.split_once('=')
            && k == "--index"
        {
            args.push(k.to_string());
            args.push(v.to_string());
        } else {
            args.push(a);
        }
    }
    let mut index_path: Option<PathBuf> = None;
    let mut verify = VerifyMode::Structural;
    let mut warm_mode = WarmMode::Hybrid;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!(
                    "USAGE: rmatch-mcp --index <INDEX.rmatch> [--verify | --trusted-open] [--warm-hybrid | --warm | --no-warm] [-h | --help] [-V | --version]"
                );
                return ExitCode::SUCCESS;
            }
            "--version" | "-V" => {
                println!("rmatch-mcp {}", env!("CARGO_PKG_VERSION"));
                return ExitCode::SUCCESS;
            }
            "--index" => {
                if i + 1 >= args.len() {
                    eprintln!("error: --index requires a path argument");
                    return ExitCode::FAILURE;
                }
                index_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--verify" => {
                verify = VerifyMode::Full;
                i += 1;
            }
            "--trusted-open" => {
                verify = VerifyMode::HeaderOnly;
                i += 1;
            }
            "--warm-hybrid" => {
                warm_mode = WarmMode::Hybrid;
                i += 1;
            }
            "--warm" => {
                warm_mode = WarmMode::Full;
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

    let Some(path) = index_path else {
        eprintln!("error: missing required --index <INDEX.rmatch>");
        return ExitCode::FAILURE;
    };

    let idx = match RmatchIndex::open(&path, verify) {
        Ok(idx) => {
            warm_mode.apply(&idx);
            idx
        }
        Err(e) => {
            eprintln!("error opening {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
    };

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut stdout = io::stdout().lock();
    let mut buf = Vec::with_capacity(4096);
    loop {
        match read_bounded_stdin_line(&mut reader, &mut buf, MAX_STDIN_LINE_BYTES) {
            Ok(LineRead::TooLong) => {
                let err = serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32600, "message": format!("Request exceeds maximum line size of {MAX_STDIN_LINE_BYTES} bytes") }
                });
                if writeln!(stdout, "{err}").is_err() || stdout.flush().is_err() {
                    break;
                }
                continue;
            }
            Ok(LineRead::Ok) => {}
            Ok(LineRead::Eof) | Err(_) => break,
        }
        let Ok(line) = std::str::from_utf8(&buf) else {
            let err = serde_json::json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": { "code": -32700, "message": "Parse error: invalid UTF-8" }
            });
            if writeln!(stdout, "{err}").is_err() || stdout.flush().is_err() {
                break;
            }
            continue;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp_opt = match serde_json::from_str::<serde_json::Value>(trimmed) {
            Ok(req) => handle_mcp_request(&idx, &req),
            Err(e) => Some(serde_json::json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": { "code": -32700, "message": format!("Parse error: {e}") }
            })),
        };
        if let Some(resp) = resp_opt
            && (writeln!(stdout, "{resp}").is_err() || stdout.flush().is_err())
        {
            break;
        }
    }
    ExitCode::SUCCESS
}

enum LineRead {
    Ok,
    Eof,
    TooLong,
}

fn read_bounded_stdin_line<R: BufRead>(reader: &mut R, out: &mut Vec<u8>, max_bytes: usize) -> io::Result<LineRead> {
    out.clear();
    let mut oversized = false;
    loop {
        let chunk = match reader.fill_buf() {
            Ok(b) => b,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if chunk.is_empty() {
            if oversized {
                return Ok(LineRead::TooLong);
            }
            return Ok(if out.is_empty() { LineRead::Eof } else { LineRead::Ok });
        }
        if let Some(nl) = chunk.iter().position(|&b| b == b'\n') {
            if !oversized && out.len() + nl <= max_bytes {
                out.extend_from_slice(&chunk[..nl]);
            } else {
                oversized = true;
            }
            reader.consume(nl + 1);
            return Ok(if oversized { LineRead::TooLong } else { LineRead::Ok });
        }
        if !oversized && out.len() + chunk.len() <= max_bytes {
            out.extend_from_slice(chunk);
        } else {
            oversized = true;
        }
        let n = chunk.len();
        reader.consume(n);
    }
}
