// SPDX-License-Identifier: MIT
// Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
// Protocol: goldend-osai-omega/1
//
// Zero-crate std-only Rust MCP JSON-RPC 2.0 batch arena server & n >= 1e5 FFI/SWAR64 benchmark driver.
// Reserved per juniorcloud-stack.md for n >= 1e5 batch arena workloads on Mint / 3060 Ti / Apple Silicon.

mod ffi;

use std::env;
use std::io::{self, BufRead, Read, Write};
use std::time::Instant;

fn to_hex(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0F) as usize] as char);
    }
    out
}

fn extract_json_str<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{}\"", key);
    let idx = json.find(&pat)?;
    let rest = &json[idx + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('"') {
        return None;
    }
    let body = &after[1..];
    let end = body.find('"')?;
    Some(&body[..end])
}

fn extract_json_id(json: &str) -> String {
    if let Some(idx) = json.find("\"id\"") {
        let rest = &json[idx + 4..];
        if let Some(colon) = rest.find(':') {
            let after = rest[colon + 1..].trim_start();
            let end = after.find([',', '}', ' ', '\n', '\r']).unwrap_or(after.len());
            let tok = after[..end].trim();
            if !tok.is_empty() {
                return tok.to_string();
            }
        }
    }
    "1".to_string()
}

fn run_bench_n1e5() -> i32 {
    if let Err(code) = ffi::init_and_selftest() {
        eprintln!("FAIL: libjunior_trit_mcp selftest returned {}", code);
        return code;
    }
    let n: usize = 131_072;
    let q = ffi::embed_slice("zero multiply ternary i2s knockback elevator camera");
    let c = ffi::embed_slice("simTickTrit executes zero multiplies with scale_knockback false");
    let prep = ffi::PreparedQuerySwar64::from_sig(&q);

    let mut arena = vec![0u8; n * ffi::TRIT_PACKED_BYTES];
    let mut actives = vec![c.active; n];
    for i in 0..n {
        let start = i * ffi::TRIT_PACKED_BYTES;
        if (i & 7) == 0 {
            arena[start..start + ffi::TRIT_PACKED_BYTES].copy_from_slice(&q.bytes);
            actives[i] = q.active;
        } else {
            arena[start..start + ffi::TRIT_PACKED_BYTES].copy_from_slice(&c.bytes);
        }
    }

    let mut dots_ffi = vec![0i32; n];
    let mut dots_rs = vec![0i32; n];
    let mut scores = vec![0.0f32; n];

    let t0 = Instant::now();
    for _ in 0..10 {
        ffi::gemv_arena_rust_swar64(&prep, &arena, &mut dots_rs);
    }
    let rust_swar_ms = (t0.elapsed().as_secs_f64() * 1000.0) / 10.0;

    let t1 = Instant::now();
    for _ in 0..10 {
        ffi::gemv_arena_ffi(&q, &arena, &mut dots_ffi);
    }
    let neon_gemv_ms = (t1.elapsed().as_secs_f64() * 1000.0) / 10.0;
    assert_eq!(dots_rs, dots_ffi, "Rust SWAR64 vs C11/NEON FFI parity mismatch");

    let t2 = Instant::now();
    for _ in 0..10 {
        ffi::rank_arena(&q, &arena, &actives, &mut scores);
    }
    let avg_rank_ms = (t2.elapsed().as_secs_f64() * 1000.0) / 10.0;
    let macs = (n * ffi::TRIT_EMBED_DIM) as f64;
    let neon_gops = (macs / (neon_gemv_ms * 1e-3)) / 1e9;

    println!(
        "{{\"protocol\":\"goldend-osai-omega/1\",\"layer\":\"rust_std_zero_crate\",\"n_candidates\":{},\"rust_swar64_ms\":{:.4},\"c_neon_ffi_gemv_ms\":{:.4},\"c_neon_ffi_gops\":{:.2},\"avg_rank_ms\":{:.4},\"top_score\":{:.4}}}",
        n, rust_swar_ms, neon_gemv_ms, neon_gops, avg_rank_ms, scores[0]
    );
    0
}

fn handle_rpc(msg: &str) -> Option<String> {
    let id = extract_json_id(msg);
    let method = extract_json_str(msg, "method")?;
    match method {
        "notifications/initialized" | "notifications/cancelled" => None,
        "initialize" => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":\"juniorhome-trit-mcp-rs\",\"version\":\"0.2.0\"}}}}}}",
            id
        )),
        "ping" => Some(format!("{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{}}}}", id)),
        "tools/list" => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"tools\":[\
            {{\"name\":\"embed_i2s\",\"description\":\"Encode code/text into 256-trit packed I2_S hex signature via zero-crate Rust FFI\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"text\":{{\"type\":\"string\"}}}},\"required\":[\"text\"]}}}},\
            {{\"name\":\"dot_i2s\",\"description\":\"Exact 256-trit I2_S ternary dot product (pure-Rust SWAR64 + C11 NEON verified)\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"a\":{{\"type\":\"string\"}},\"b\":{{\"type\":\"string\"}}}},\"required\":[\"a\",\"b\"]}}}},\
            {{\"name\":\"bench_arena_n1e5\",\"description\":\"Run live N=131,072 (>=1e5 gate) contiguous I2_S batch arena benchmark\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{}}}}}}\
            ]}}}}",
            id
        )),
        "tools/call" => {
            let name = extract_json_str(msg, "name").unwrap_or("");
            let text_out = match name {
                "embed_i2s" => {
                    let txt = extract_json_str(msg, "text").unwrap_or("");
                    let sig = ffi::embed_slice(txt);
                    format!("active={}/256 i2s_hex={}", sig.active, to_hex(&sig.bytes))
                }
                "dot_i2s" => {
                    let a = ffi::embed_slice(extract_json_str(msg, "a").unwrap_or(""));
                    let b = ffi::embed_slice(extract_json_str(msg, "b").unwrap_or(""));
                    let prep = ffi::PreparedQuerySwar64::from_sig(&a);
                    let d_rs = prep.dot_candidate(&b.bytes);
                    let d_c = ffi::dot_i2s(&a, &b);
                    format!("dot_neon={} dot_rust_swar64={} parity={}", d_c, d_rs, d_c == d_rs)
                }
                "bench_arena_n1e5" => {
                    let q = ffi::embed_slice("zero multiply ternary i2s knockback elevator camera");
                    let arena = vec![0x55u8; 131_072 * ffi::TRIT_PACKED_BYTES];
                    let mut dots = vec![0i32; 131_072];
                    let t0 = Instant::now();
                    ffi::gemv_arena_ffi(&q, &arena, &mut dots);
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    format!("n=131072 gemv_ms={:.4} sample_dot={}", ms, dots[0])
                }
                _ => format!("unknown tool: {}", name),
            };
            Some(format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"{}\"}}],\"isError\":false}}}}",
                id, text_out
            ))
        }
        _ => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":-32601,\"message\":\"Method not found\"}}}}",
            id
        )),
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--selftest" || a == "--bench") {
        std::process::exit(run_bench_n1e5());
    }

    if ffi::init_and_selftest().is_err() {
        std::process::exit(1);
    }

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut stdout = io::stdout();
    let mut line = String::new();

    loop {
        line.clear();
        let n = match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Content-Length:") {
            let len: usize = rest.trim().parse().unwrap_or(0);
            // Drain header separator blank line
            let mut sep = String::new();
            let _ = reader.read_line(&mut sep);
            if len > 0 && len <= (1 << 20) {
                let mut body = vec![0u8; len];
                if reader.read_exact(&mut body).is_ok() {
                    if let Ok(body_str) = std::str::from_utf8(&body) {
                        if let Some(resp) = handle_rpc(body_str) {
                            let _ = write!(stdout, "Content-Length: {}\r\n\r\n{}", resp.len(), resp);
                            let _ = stdout.flush();
                        }
                    }
                }
            }
        } else if trimmed.starts_with('{') {
            if let Some(resp) = handle_rpc(trimmed) {
                let _ = writeln!(stdout, "{}", resp);
                let _ = stdout.flush();
            }
        }
    }
}
