//! Zero-dependency Production OpenAI `/v1/chat/completions` HTTP/1.1 + SSE Server for `qwen4-rs`.
//!
//! Features:
//! - Multi-threaded `TcpListener`: `/health` and `/v1/models` respond instantaneously without
//!   blocking behind active GPU inference.
//! - Supports `Content-Length` (up to 32 MiB) and `Transfer-Encoding: chunked` request bodies.
//! - Exact Qwen4 GGUF `tokenizer.chat_template`, `<think>` / prose / XML `<tool_call>`
//!   incremental streaming parser, and multi-byte UTF-8 boundary-safe streaming (`StreamUtf8Decoder`).
//! - Semantic multi-turn prefix reuse (`PrevTurnState`, exact port of `server.py:ChatController`),
//!   matching both clients that echo `reasoning_content` and clients that strip it.
//! - OpenAI-compatible SSE (`data: {...}\n\n`, `data: [DONE]\n\n`, `stream_options.include_usage`)
//!   and non-streaming JSON responses, plus `CHAT_READY` / `CHAT_METRIC` telemetry lines.

#![allow(dead_code)]

use crate::chat::{
    build_tool_param_types, canonical_msg_signature, normalize_messages,
    render_qwen4_chat_template, Qwen4StreamParser,
};
use crate::engine::{GenerateConfig, Qwen4RustEngine};
use crate::json::{self, Json};
use crate::tokenizer::{Qwen4Tokenizer, StreamUtf8Decoder};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, Default)]
pub struct ChatTemplateOptions {
    pub reasoning_effort: Option<String>,
    pub enable_thinking: Option<bool>,
    pub preserve_thinking: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub model_id: String,
    pub default_temperature: f32,
    pub default_top_p: f32,
    pub default_top_k: usize,
    pub default_min_p: f32,
    pub default_max_tokens: usize,
    pub max_moe_swaps_per_step: usize,
    pub block_verification: bool,
    pub dynamic_k_choices: Option<Vec<usize>>,
    pub dynamic_k_thresholds: Option<Vec<f64>>,
    pub dynamic_k_streak: usize,
    pub tree_verify_modes: Option<Vec<usize>>,
    pub pld_enabled: bool,
    pub pld_ngram: usize,
    pub adaptive_moe_swaps: bool,
    pub warmup_tokens: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8000".to_string(),
            model_id: "qwen4-35b-a3b".to_string(),
            default_temperature: 1.0,
            default_top_p: 0.95,
            default_top_k: 20,
            default_min_p: 0.0,
            default_max_tokens: 8192,
            max_moe_swaps_per_step: 4,
            block_verification: true,
            dynamic_k_choices: None,
            dynamic_k_thresholds: None,
            dynamic_k_streak: 0,
            tree_verify_modes: None,
            pld_enabled: false,
            pld_ngram: 5,
            adaptive_moe_swaps: true,
            warmup_tokens: 0,
        }
    }
}

/// Snapshot of the previous completed turn for exact semantic multi-turn prefix reuse.
#[derive(Debug, Clone)]
pub struct PrevTurnState {
    pub tools_sig: String,
    pub effort_key: (Option<String>, Option<bool>, Option<bool>),
    pub msg_count: usize,
    pub sigs: Vec<String>,
    pub rendered_prefix: String,
    pub cached_ids: Vec<u32>,
    pub trailing_ids: Vec<u32>,
}

/// Resolve prompt token IDs for the current request, seamlessly extending `prev` when the
/// conversation extends the last completed turn with matching tools & reasoning settings.
///
/// Returns `(prompt_ids, reused_prefix, start_pos, full_prompt)`.
pub fn resolve_prompt_ids<F>(
    norm_messages: &[Json],
    tools: &[Json],
    opts: &ChatTemplateOptions,
    prev: Option<&PrevTurnState>,
    engine_cached_ids: &[u32],
    im_end_id: u32,
    mut encode_fn: F,
) -> Result<(Vec<u32>, bool, usize, String), String>
where
    F: FnMut(&str) -> Result<Vec<u32>, String>,
{
    let tools_sig = Json::Array(tools.to_vec()).to_json_sorted();
    let effort_key = (
        opts.reasoning_effort.clone(),
        opts.enable_thinking,
        opts.preserve_thinking,
    );
    let full_prompt = render_qwen4_chat_template(
        norm_messages,
        tools,
        true,
        opts.reasoning_effort.as_deref(),
        opts.enable_thinking,
        opts.preserve_thinking,
    )?;

    if let Some(p) = prev {
        if p.tools_sig == tools_sig
            && p.effort_key == effort_key
            && norm_messages.len() > p.msg_count
            && !p.cached_ids.is_empty()
            && engine_cached_ids == p.cached_ids.as_slice()
        {
            let cur_prefix_sigs: Vec<String> = norm_messages[..p.msg_count]
                .iter()
                .map(canonical_msg_signature)
                .collect();
            if cur_prefix_sigs == p.sigs {
                let cur_rendered_prefix = render_qwen4_chat_template(
                    &norm_messages[..p.msg_count],
                    tools,
                    false,
                    opts.reasoning_effort.as_deref(),
                    opts.enable_thinking,
                    opts.preserve_thinking,
                )?;
                if let Some(suffix_text) = full_prompt.strip_prefix(&cur_rendered_prefix) {
                    let (glue_ids, suffix_ids) = if !p.trailing_ids.is_empty() {
                        let glue = p.trailing_ids.clone();
                        let sfx = if glue.last().copied() == Some(im_end_id) {
                            encode_fn(&format!("\n{}", suffix_text))?
                        } else {
                            encode_fn(&format!("<|im_end|>\n{}", suffix_text))?
                        };
                        (glue, sfx)
                    } else if p.cached_ids.last().copied() == Some(im_end_id) {
                        (Vec::new(), encode_fn(&format!("\n{}", suffix_text))?)
                    } else {
                        (
                            Vec::new(),
                            encode_fn(&format!("<|im_end|>\n{}", suffix_text))?,
                        )
                    };
                    let mut combined =
                        Vec::with_capacity(p.cached_ids.len() + glue_ids.len() + suffix_ids.len());
                    combined.extend_from_slice(&p.cached_ids);
                    combined.extend_from_slice(&glue_ids);
                    combined.extend_from_slice(&suffix_ids);
                    if combined.len() > p.cached_ids.len() {
                        return Ok((combined, true, p.cached_ids.len(), full_prompt));
                    }
                }
            }
        }
    }

    let prompt_ids = encode_fn(&full_prompt)?;
    Ok((prompt_ids, false, 0, full_prompt))
}

/// Build a `PrevTurnState` after a clean completion so the next turn can reuse KV/GDN/PLE state.
pub fn build_prev_turn_state(
    norm_messages: &[Json],
    assistant_msg: &Json,
    tools: &[Json],
    opts: &ChatTemplateOptions,
    prompt_ids: &[u32],
    emitted_ids: &[u32],
    committed_ids: &[u32],
) -> Option<PrevTurnState> {
    if committed_ids.is_empty() {
        return None;
    }
    let mut all_ids = Vec::with_capacity(prompt_ids.len() + emitted_ids.len());
    all_ids.extend_from_slice(prompt_ids);
    all_ids.extend_from_slice(emitted_ids);
    if committed_ids.len() > all_ids.len() || all_ids[..committed_ids.len()] != *committed_ids {
        return None;
    }
    let trailing_ids = all_ids[committed_ids.len()..].to_vec();
    let mut transcript = norm_messages.to_vec();
    let norm_asst = normalize_messages(std::slice::from_ref(assistant_msg));
    if let Some(m) = norm_asst.into_iter().next() {
        transcript.push(m);
    } else {
        return None;
    }
    let tools_sig = Json::Array(tools.to_vec()).to_json_sorted();
    let effort_key = (
        opts.reasoning_effort.clone(),
        opts.enable_thinking,
        opts.preserve_thinking,
    );
    let sigs: Vec<String> = transcript.iter().map(canonical_msg_signature).collect();
    let rendered_prefix = render_qwen4_chat_template(
        &transcript,
        tools,
        false,
        opts.reasoning_effort.as_deref(),
        opts.enable_thinking,
        opts.preserve_thinking,
    )
    .ok()?;
    Some(PrevTurnState {
        tools_sig,
        effort_key,
        msg_count: transcript.len(),
        sigs,
        rendered_prefix,
        cached_ids: committed_ids.to_vec(),
        trailing_ids,
    })
}

// ---------------------------------------------------------------------------
// HTTP/1.1 Request Parsing & Response Helpers (Zero External Dependencies)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

pub fn parse_http_request<R: BufRead>(reader: &mut R) -> Result<Option<HttpRequest>, String> {
    let mut request_line = String::new();
    let n = reader
        .read_line(&mut request_line)
        .map_err(|e| format!("read request line: {}", e))?;
    if n == 0 {
        return Ok(None);
    }
    let trimmed = request_line.trim_end_matches(&['\r', '\n'][..]);
    if trimmed.is_empty() {
        return Ok(None);
    }
    let mut parts = trimmed.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| "missing HTTP method".to_string())?
        .to_string();
    let raw_target = parts
        .next()
        .ok_or_else(|| "missing HTTP path".to_string())?;
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();

    let mut headers = Vec::new();
    loop {
        let mut line = String::new();
        let m = reader
            .read_line(&mut line)
            .map_err(|e| format!("read header: {}", e))?;
        if m == 0 {
            break;
        }
        let t = line.trim_end_matches(&['\r', '\n'][..]);
        if t.is_empty() {
            break;
        }
        if let Some((k, v)) = t.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }

    let is_chunked = headers
        .iter()
        .any(|(k, v)| k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked"));

    let mut body = Vec::new();
    if is_chunked {
        loop {
            let mut sz_line = String::new();
            let m = reader
                .read_line(&mut sz_line)
                .map_err(|e| format!("read chunk size: {}", e))?;
            if m == 0 {
                break;
            }
            let sz_str = sz_line
                .trim()
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            let chunk_len = usize::from_str_radix(sz_str, 16)
                .map_err(|e| format!("bad chunk size '{}': {}", sz_str, e))?;
            if chunk_len == 0 {
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer);
                break;
            }
            if body.len() + chunk_len > MAX_BODY_BYTES {
                return Err("request body exceeds 32 MiB limit".to_string());
            }
            let start = body.len();
            body.resize(start + chunk_len, 0);
            reader
                .read_exact(&mut body[start..])
                .map_err(|e| format!("read chunk payload: {}", e))?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if let Some((_, cl_str)) = headers.iter().find(|(k, _)| k == "content-length") {
        let cl = cl_str
            .parse::<usize>()
            .map_err(|e| format!("bad Content-Length '{}': {}", cl_str, e))?;
        if cl > MAX_BODY_BYTES {
            return Err("request body exceeds 32 MiB limit".to_string());
        }
        body.resize(cl, 0);
        if cl > 0 {
            reader
                .read_exact(&mut body)
                .map_err(|e| format!("read body ({} B): {}", cl, e))?;
        }
    }

    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
    }))
}

fn write_json_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    payload: &Json,
) -> std::io::Result<()> {
    let body = payload.to_json_compact();
    let header = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n",
        status,
        reason,
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn write_error_response(stream: &mut TcpStream, status: u16, reason: &str, msg: &str) {
    let payload = Json::obj(vec![(
        "error",
        Json::obj(vec![
            ("message", Json::Str(msg.to_string())),
            (
                "type",
                Json::Str(if status >= 500 {
                    "server_error".to_string()
                } else {
                    "invalid_request_error".to_string()
                }),
            ),
        ]),
    )]);
    let _ = write_json_response(stream, status, reason, &payload);
}

fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    let hdr = concat!(
        "HTTP/1.1 200 OK\r\n",
        "Content-Type: text/event-stream; charset=utf-8\r\n",
        "Cache-Control: no-cache\r\n",
        "Connection: close\r\n",
        "Access-Control-Allow-Origin: *\r\n",
        "Access-Control-Allow-Headers: *\r\n",
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n",
        "\r\n"
    );
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

pub fn format_sse_chunk(
    cid: &str,
    created: u64,
    model_id: &str,
    delta: Option<Json>,
    finish_reason: Option<&str>,
    usage: Option<Json>,
) -> String {
    let choices = match delta {
        Some(d) => Json::Array(vec![Json::obj(vec![
            ("index", Json::Int(0)),
            ("delta", d),
            (
                "finish_reason",
                match finish_reason {
                    Some(fr) => Json::Str(fr.to_string()),
                    None => Json::Null,
                },
            ),
        ])]),
        None => Json::Array(Vec::new()),
    };
    let mut fields = vec![
        ("id", Json::Str(cid.to_string())),
        ("object", Json::Str("chat.completion.chunk".to_string())),
        ("created", Json::Int(created as i64)),
        ("model", Json::Str(model_id.to_string())),
        ("choices", choices),
    ];
    if let Some(u) = usage {
        fields.push(("usage", u));
    }
    format!("data: {}\n\n", Json::obj(fields).to_json_compact())
}

/// Optional string stop-sequence filter over streamed assistant prose content.
#[derive(Debug, Default)]
pub struct StopSequenceFilter {
    stops: Vec<String>,
    max_len: usize,
    pending: String,
    pub matched: bool,
}

impl StopSequenceFilter {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            max_len,
            pending: String::new(),
            matched: false,
        }
    }

    pub fn is_active(&self) -> bool {
        !self.stops.is_empty()
    }

    /// Push prose text; returns `(safe_to_emit, hit_stop)`.
    pub fn push(&mut self, piece: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (piece.to_string(), false);
        }
        self.pending.push_str(piece);
        let mut earliest: Option<usize> = None;
        for s in &self.stops {
            if let Some(pos) = self.pending.find(s.as_str()) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(pos),
                    None => pos,
                });
            }
        }
        if let Some(pos) = earliest {
            self.matched = true;
            let emit = self.pending[..pos].to_string();
            self.pending.clear();
            return (emit, true);
        }
        let hold = self.max_len.saturating_sub(1);
        if self.pending.len() <= hold {
            return (String::new(), false);
        }
        let mut cut = self.pending.len() - hold;
        while cut > 0 && !self.pending.is_char_boundary(cut) {
            cut -= 1;
        }
        let emit = self.pending[..cut].to_string();
        self.pending.drain(..cut);
        (emit, false)
    }

    pub fn flush(&mut self) -> String {
        if self.matched {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn extract_stop_sequences(req: &Json) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(sv) = req.get_opt("stop") {
        match sv {
            Json::Str(s) if !s.is_empty() => out.push(s.clone()),
            Json::Array(arr) => {
                for item in arr {
                    if let Ok(s) = item.as_str() {
                        if !s.is_empty() {
                            out.push(s.to_string());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn parse_template_opts(req: &Json) -> ChatTemplateOptions {
    let ctk = req.get_opt("chat_template_kwargs");
    let reasoning_effort = req
        .get_opt("reasoning_effort")
        .and_then(|v| v.as_str().ok())
        .or_else(|| {
            ctk.and_then(|c| c.get_opt("reasoning_effort"))
                .and_then(|v| v.as_str().ok())
        })
        .map(|s| s.to_string());
    let enable_thinking = req
        .get_opt("enable_thinking")
        .and_then(|v| v.as_bool().ok())
        .or_else(|| {
            ctk.and_then(|c| c.get_opt("enable_thinking"))
                .and_then(|v| v.as_bool().ok())
        });
    let preserve_thinking = req
        .get_opt("preserve_thinking")
        .and_then(|v| v.as_bool().ok())
        .or_else(|| {
            ctk.and_then(|c| c.get_opt("preserve_thinking"))
                .and_then(|v| v.as_bool().ok())
        });
    ChatTemplateOptions {
        reasoning_effort,
        enable_thinking,
        preserve_thinking,
    }
}

// ---------------------------------------------------------------------------
// Shared Server State + Request Handler
// ---------------------------------------------------------------------------

struct EngineSession {
    engine: Qwen4RustEngine,
    prev: Option<PrevTurnState>,
    stop_ids: Vec<u32>,
    im_end_id: u32,
}

// SAFETY: All KFD file descriptors and mmap pointers in `Qwen4RustEngine` are process-global,
// and `EngineSession` is accessed exclusively under `Mutex<EngineSession>`.
unsafe impl Send for EngineSession {}

struct SharedServer {
    cfg: ServerConfig,
    max_context: usize,
    drafter: String,
    created_ts: u64,
    req_counter: AtomicU64,
    session: Mutex<EngineSession>,
}

fn handle_chat_completions(
    shared: &Arc<SharedServer>,
    req_body: &[u8],
    stream: &mut TcpStream,
) {
    let t_req = Instant::now();
    let body_str = match std::str::from_utf8(req_body) {
        Ok(s) => s,
        Err(e) => {
            write_error_response(stream, 400, "Bad Request", &format!("invalid UTF-8 body: {}", e));
            return;
        }
    };
    let req = match json::parse(body_str) {
        Ok(j) => j,
        Err(e) => {
            write_error_response(stream, 400, "Bad Request", &format!("invalid JSON: {}", e));
            return;
        }
    };

    let raw_messages = match req.get_opt("messages").and_then(|v| v.as_arr().ok()) {
        Some(arr) if !arr.is_empty() => arr.to_vec(),
        _ => {
            write_error_response(stream, 400, "Bad Request", "messages must be a non-empty list");
            return;
        }
    };

    let tool_choice = req
        .get_opt("tool_choice")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("auto");
    let tools: Vec<Json> = if tool_choice == "none" {
        Vec::new()
    } else {
        req.get_opt("tools")
            .and_then(|v| v.as_arr().ok())
            .map(|a| a.to_vec())
            .unwrap_or_default()
    };
    let norm_messages = normalize_messages(&raw_messages);
    let tpl_opts = parse_template_opts(&req);
    let is_stream = req
        .get_opt("stream")
        .and_then(|v| v.as_bool().ok())
        .unwrap_or(false);
    let include_usage = req
        .get_opt("stream_options")
        .and_then(|so| so.get_opt("include_usage"))
        .and_then(|v| v.as_bool().ok())
        .unwrap_or(false);

    let temperature = req
        .get_opt("temperature")
        .and_then(|v| v.as_f64().ok())
        .map(|x| x as f32)
        .unwrap_or(shared.cfg.default_temperature);
    let top_p = req
        .get_opt("top_p")
        .and_then(|v| v.as_f64().ok())
        .map(|x| x as f32)
        .unwrap_or(shared.cfg.default_top_p);
    let top_k = req
        .get_opt("top_k")
        .and_then(|v| v.as_u64().ok())
        .map(|x| x as usize)
        .unwrap_or(shared.cfg.default_top_k);
    let min_p = req
        .get_opt("min_p")
        .and_then(|v| v.as_f64().ok())
        .map(|x| x as f32)
        .unwrap_or(shared.cfg.default_min_p);
    let seed = req
        .get_opt("seed")
        .and_then(|v| v.as_u64().ok())
        .unwrap_or(0);
    let req_max = req
        .get_opt("max_completion_tokens")
        .or_else(|| req.get_opt("max_tokens"))
        .and_then(|v| v.as_u64().ok())
        .map(|x| x as usize);
    let stop_seqs = extract_stop_sequences(&req);
    let req_model = req
        .get_opt("model")
        .and_then(|v| v.as_str().ok())
        .filter(|s| !s.is_empty())
        .unwrap_or(&shared.cfg.model_id)
        .to_string();

    let req_num = shared.req_counter.fetch_add(1, Ordering::Relaxed) + 1;
    let created = unix_now_secs();
    let rid = format!(
        "{:012x}{:04x}",
        created.wrapping_mul(1_000_000) ^ req_num,
        req_num & 0xFFFF
    );
    let cid = format!("chatcmpl-{}", rid);

    let mut sess = match shared.session.lock() {
        Ok(g) => g,
        Err(e) => {
            write_error_response(
                stream,
                500,
                "Internal Server Error",
                &format!("session lock poisoned: {}", e),
            );
            return;
        }
    };

    let (prompt_ids, reused, start_pos, full_prompt) = {
        let EngineSession {
            ref engine,
            ref prev,
            im_end_id,
            ..
        } = *sess;
        match resolve_prompt_ids(
            &norm_messages,
            &tools,
            &tpl_opts,
            prev.as_ref(),
            &engine.cached_ids,
            im_end_id,
            |s| engine.tokenizer.encode(s),
        ) {
            Ok(v) => v,
            Err(e) => {
                write_error_response(stream, 400, "Bad Request", &format!("template/tokenize failed: {}", e));
                return;
            }
        }
    };

    if !reused {
        sess.engine.reset_prefix_cache();
    }
    sess.prev = None;

    let max_ctx = sess.engine.em.max_context;
    if prompt_ids.len() >= max_ctx {
        write_error_response(
            stream,
            400,
            "Bad Request",
            &format!(
                "prompt length ({}) exceeds max_context ({})",
                prompt_ids.len(),
                max_ctx
            ),
        );
        return;
    }
    let avail_ctx = max_ctx - prompt_ids.len();
    let max_tokens = req_max
        .unwrap_or(shared.cfg.default_max_tokens)
        .min(avail_ctx);
    if max_tokens == 0 {
        write_error_response(stream, 400, "Bad Request", "max_tokens must be >= 1");
        return;
    }

    let start_in_think = full_prompt.ends_with("<think>");
    let tool_param_types = build_tool_param_types(&tools);
    let mut parser = Qwen4StreamParser::new(
        start_in_think,
        format!("call_{}_", &rid[..12.min(rid.len())]),
        tool_param_types,
    );
    let mut utf8_dec = StreamUtf8Decoder::new();
    let mut stop_filter = StopSequenceFilter::new(stop_seqs);

    let mut client_broken = false;
    if is_stream {
        if write_sse_headers(stream).is_err() {
            return;
        }
        let role_chunk = format_sse_chunk(
            &cid,
            created,
            &req_model,
            Some(Json::obj(vec![("role", Json::Str("assistant".to_string()))])),
            None,
            None,
        );
        if stream.write_all(role_chunk.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }
    }

    let emit_delta_json = |delta: Json, stream_ref: &mut TcpStream, broken: &mut bool| {
        if !is_stream || *broken {
            return;
        }
        let chunk = format_sse_chunk(&cid, created, &req_model, Some(delta), None, None);
        if stream_ref.write_all(chunk.as_bytes()).is_err() || stream_ref.flush().is_err() {
            *broken = true;
        }
    };

    let gen_cfg = GenerateConfig {
        temperature,
        top_p,
        top_k,
        min_p,
        seed,
        block_verification: shared.cfg.block_verification,
        max_moe_swaps_per_step: shared.cfg.max_moe_swaps_per_step,
        stop_ids: sess.stop_ids.clone(),
        dynamic_k_choices: shared.cfg.dynamic_k_choices.clone(),
        dynamic_k_thresholds: shared.cfg.dynamic_k_thresholds.clone(),
        dynamic_k_streak: shared.cfg.dynamic_k_streak,
        profile_verify: false,
        tree_verify_modes: shared.cfg.tree_verify_modes.clone(),
        pld_enabled: shared.cfg.pld_enabled,
        pld_ngram: shared.cfg.pld_ngram,
        adaptive_moe_swaps: shared.cfg.adaptive_moe_swaps,
    };

    let stop_ids_copy = sess.stop_ids.clone();
    let mut emitted_ids: Vec<u32> = Vec::with_capacity(max_tokens.min(4096));
    let mut hit_stop_tok = false;
    let mut hit_stop_str = false;
    let mut t_first_tok: Option<Instant> = None;
    let mut t_first_delta: Option<f64> = None;

    let process_delta = |d: Json,
                             stop_filter: &mut StopSequenceFilter,
                             hit_stop_str: &mut bool,
                             t_first_delta: &mut Option<f64>,
                             stream: &mut TcpStream,
                             client_broken: &mut bool| {
        if stop_filter.is_active() {
            if let Some(cs) = d.get_opt("content").and_then(|v| v.as_str().ok()) {
                let (safe, matched) = stop_filter.push(cs);
                if !safe.is_empty() {
                    if t_first_delta.is_none() {
                        *t_first_delta = Some(t_req.elapsed().as_secs_f64());
                    }
                    emit_delta_json(Json::obj(vec![("content", Json::Str(safe))]), stream, client_broken);
                }
                if matched {
                    *hit_stop_str = true;
                }
                return;
            }
        }
        if t_first_delta.is_none() {
            *t_first_delta = Some(t_req.elapsed().as_secs_f64());
        }
        emit_delta_json(d, stream, client_broken);
    };

    let gen_res = sess.engine.generate_tokens_streaming(
        &prompt_ids,
        start_pos,
        max_tokens,
        &gen_cfg,
        |chunk_ids: &[u32], tok: &Qwen4Tokenizer| -> bool {
            let now = Instant::now();
            if t_first_tok.is_none() {
                t_first_tok = Some(now);
            }
            for &tid in chunk_ids {
                emitted_ids.push(tid);
                if stop_ids_copy.contains(&tid) {
                    hit_stop_tok = true;
                    break;
                }
                let piece = utf8_dec.push_tokens(tok, &[tid]);
                if !piece.is_empty() {
                    for d in parser.feed(&piece) {
                        process_delta(
                            d,
                            &mut stop_filter,
                            &mut hit_stop_str,
                            &mut t_first_delta,
                            stream,
                            &mut client_broken,
                        );
                        if hit_stop_str || client_broken {
                            break;
                        }
                    }
                }
                if hit_stop_str || client_broken {
                    break;
                }
            }
            !hit_stop_tok && !hit_stop_str && !client_broken
        },
    );

    let stats = match gen_res {
        Ok(st) => st,
        Err(e) => {
            eprintln!("[qwen4-rs serve ERROR] req=#{}: {}", req_num, e);
            if !is_stream {
                write_error_response(stream, 500, "Internal Server Error", &e);
            } else if !client_broken {
                let _ = stream.write_all(b"data: [DONE]\n\n");
                let _ = stream.flush();
            }
            return;
        }
    };

    // Flush incremental UTF-8 tail + parser tail + stop-filter tail
    let tail_utf8 = utf8_dec.flush();
    if !tail_utf8.is_empty() && !hit_stop_str {
        for d in parser.feed(&tail_utf8) {
            process_delta(
                d,
                &mut stop_filter,
                &mut hit_stop_str,
                &mut t_first_delta,
                stream,
                &mut client_broken,
            );
            if hit_stop_str {
                break;
            }
        }
    }
    if !hit_stop_str {
        for d in parser.finish() {
            process_delta(
                d,
                &mut stop_filter,
                &mut hit_stop_str,
                &mut t_first_delta,
                stream,
                &mut client_broken,
            );
            if hit_stop_str {
                break;
            }
        }
    }
    let tail_stop = stop_filter.flush();
    if !tail_stop.is_empty() {
        if t_first_delta.is_none() {
            t_first_delta = Some(t_req.elapsed().as_secs_f64());
        }
        emit_delta_json(
            Json::obj(vec![("content", Json::Str(tail_stop))]),
            stream,
            &mut client_broken,
        );
    }

    let wall_s = t_req.elapsed().as_secs_f64();
    let finish_reason = if !hit_stop_tok && !hit_stop_str && emitted_ids.len() >= max_tokens {
        "length"
    } else if !parser.calls.is_empty() {
        "tool_calls"
    } else {
        "stop"
    };

    let asst_msg = parser.assistant_message();

    // Save reusable multi-turn prefix state on clean completion
    if finish_reason != "length"
        && !hit_stop_str
        && !client_broken
        && !sess.engine.cached_ids.is_empty()
    {
        sess.prev = build_prev_turn_state(
            &norm_messages,
            &asst_msg,
            &tools,
            &tpl_opts,
            &prompt_ids,
            &emitted_ids,
            &sess.engine.cached_ids,
        );
    }

    let gen_count = emitted_ids.len();
    let cached_toks = stats.cached_prefix_tokens;
    let new_toks = stats.prefill_tokens;
    let pp_s = stats.prefill_ms / 1000.0;
    let pp_tok_s = if pp_s > 1e-9 { (new_toks as f64) / pp_s } else { 0.0 };
    let gen_s = stats.decode_ms / 1000.0;
    let ttft_s = t_first_tok
        .map(|t| t.duration_since(t_req).as_secs_f64())
        .unwrap_or(wall_s);
    let tg_tok_s = if stats.tok_per_s > 0.0 {
        stats.tok_per_s
    } else if gen_s > 1e-9 && gen_count > 0 {
        gen_count as f64 / gen_s
    } else {
        0.0
    };
    let tok_per_round = if stats.rounds > 0 {
        stats.accept_per_round
    } else {
        1.0
    };
    let ms_per_round = if stats.rounds > 0 {
        stats.decode_ms / (stats.rounds as f64)
    } else {
        0.0
    };

    let usage = Json::obj(vec![
        ("prompt_tokens", Json::Int(prompt_ids.len() as i64)),
        ("completion_tokens", Json::Int(gen_count as i64)),
        ("total_tokens", Json::Int((prompt_ids.len() + gen_count) as i64)),
        (
            "prompt_tokens_details",
            Json::obj(vec![("cached_tokens", Json::Int(cached_toks as i64))]),
        ),
    ]);

    let acc_hist_obj = Json::Object(
        stats
            .accept_hist
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 0)
            .map(|(i, &c)| (i.to_string(), Json::Int(c as i64)))
            .collect(),
    );
    let k_hist_obj = Json::Object(
        stats
            .k_hist
            .iter()
            .map(|(k, &c)| (k.to_string(), Json::Int(c as i64)))
            .collect(),
    );
    let metric_row = Json::obj(vec![
        ("request", Json::Str(rid.clone())),
        ("seed", Json::Int(seed as i64)),
        ("reused", Json::Bool(reused && cached_toks > 0)),
        ("cached_tokens", Json::Int(cached_toks as i64)),
        ("new_tokens", Json::Int(new_toks as i64)),
        ("pp_s", Json::Float((pp_s * 10000.0).round() / 10000.0)),
        ("pp_tok_s", Json::Float((pp_tok_s * 100.0).round() / 100.0)),
        ("ttft_s", Json::Float((ttft_s * 10000.0).round() / 10000.0)),
        (
            "first_delta_s",
            match t_first_delta {
                Some(v) => Json::Float((v * 10000.0).round() / 10000.0),
                None => Json::Null,
            },
        ),
        ("generated", Json::Int(gen_count as i64)),
        ("gen_s", Json::Float((gen_s * 10000.0).round() / 10000.0)),
        ("tg_tok_s", Json::Float((tg_tok_s * 100.0).round() / 100.0)),
        (
            "tok_per_round",
            Json::Float((tok_per_round * 1000.0).round() / 1000.0),
        ),
        ("rounds", Json::Int(stats.rounds as i64)),
        ("ms_per_round", Json::Float((ms_per_round * 100.0).round() / 100.0)),
        ("draft_ms", Json::Float((stats.draft_ms * 100.0).round() / 100.0)),
        ("verify_ms", Json::Float((stats.verify_ms * 100.0).round() / 100.0)),
        ("rewind_ms", Json::Float((stats.rewind_ms * 100.0).round() / 100.0)),
        ("ple_prefill_ms", Json::Float(((stats.ple_prefill_us / 1000.0) * 100.0).round() / 100.0)),
        ("ple_ms", Json::Float(((stats.ple_us / 1000.0) * 100.0).round() / 100.0)),
        ("moe_ms", Json::Float(((stats.moe_us / 1000.0) * 100.0).round() / 100.0)),
        ("moe_swaps", Json::Int(stats.moe_swaps as i64)),
        ("draft_ms_per_rnd", Json::Float(((if stats.rounds > 0 { stats.draft_ms / stats.rounds as f64 } else { 0.0 }) * 100.0).round() / 100.0)),
        ("verify_ms_per_rnd", Json::Float(((if stats.rounds > 0 { stats.verify_ms / stats.rounds as f64 } else { 0.0 }) * 100.0).round() / 100.0)),
        ("rewind_ms_per_rnd", Json::Float(((if stats.rounds > 0 { stats.rewind_ms / stats.rounds as f64 } else { 0.0 }) * 100.0).round() / 100.0)),
        ("ple_ms_per_rnd", Json::Float(((if stats.rounds > 0 { (stats.ple_us / 1000.0) / stats.rounds as f64 } else { 0.0 }) * 100.0).round() / 100.0)),
        ("moe_ms_per_rnd", Json::Float(((if stats.rounds > 0 { (stats.moe_us / 1000.0) / stats.rounds as f64 } else { 0.0 }) * 100.0).round() / 100.0)),
        ("accept_hist", acc_hist_obj),
        ("k_hist", k_hist_obj),
        ("pld_rounds", Json::Int(stats.pld_rounds as i64)),
        ("pld_acc", Json::Int(stats.pld_acc as i64)),
        (
            "moe_hit_rate",
            Json::Float((stats.moe_hit_rate * 10000.0).round() / 10000.0),
        ),
        (
            "ple_hit_rate",
            Json::Float((stats.ple_hit_rate * 10000.0).round() / 10000.0),
        ),
        ("tools", Json::Int(parser.calls.len() as i64)),
        ("finish_reason", Json::Str(finish_reason.to_string())),
        ("wall_s", Json::Float((wall_s * 10000.0).round() / 10000.0)),
    ]);
    println!("CHAT_METRIC {}", metric_row.to_json_compact());
    let _ = std::io::stdout().flush();

    let r_f = stats.rounds.max(1) as f64;
    let pld_tag = if stats.pld_rounds > 0 {
        format!(" pld={}({}acc)", stats.pld_rounds, stats.pld_acc)
    } else {
        String::new()
    };
    eprintln!(
        "[qwen4-rs serve] req=#{} hit={} new={} PP={:.1} t/s ({:.1}ms) | gen={} tok ({} rnd, {:.2} tok/rnd, {:.2} ms/rnd, TG={:.1} t/s) | d={:.2} v={:.2} r={:.2} p={:.2} m={:.2} ms/rnd | k={:?}{} | moe_hr={:.1}% ({} sw) ple_hr={:.1}% | finish={} ({} tools) wall={:.2}s",
        req_num,
        cached_toks,
        new_toks,
        pp_tok_s,
        stats.prefill_ms,
        gen_count,
        stats.rounds,
        tok_per_round,
        ms_per_round,
        tg_tok_s,
        stats.draft_ms / r_f,
        stats.verify_ms / r_f,
        stats.rewind_ms / r_f,
        (stats.ple_us / 1000.0) / r_f,
        (stats.moe_us / 1000.0) / r_f,
        stats.k_hist,
        pld_tag,
        stats.moe_hit_rate * 100.0,
        stats.moe_swaps,
        stats.ple_hit_rate * 100.0,
        finish_reason,
        parser.calls.len(),
        wall_s,
    );

    if is_stream {
        if !client_broken {
            let fin_chunk = format_sse_chunk(
                &cid,
                created,
                &req_model,
                Some(Json::Object(Vec::new())),
                Some(finish_reason),
                None,
            );
            let _ = stream.write_all(fin_chunk.as_bytes());
            if include_usage {
                let usage_chunk =
                    format_sse_chunk(&cid, created, &req_model, None, None, Some(usage));
                let _ = stream.write_all(usage_chunk.as_bytes());
            }
            let _ = stream.write_all(b"data: [DONE]\n\n");
            let _ = stream.flush();
        }
    } else {
        let resp = Json::obj(vec![
            ("id", Json::Str(cid)),
            ("object", Json::Str("chat.completion".to_string())),
            ("created", Json::Int(created as i64)),
            ("model", Json::Str(req_model)),
            (
                "choices",
                Json::Array(vec![Json::obj(vec![
                    ("index", Json::Int(0)),
                    ("message", asst_msg),
                    ("finish_reason", Json::Str(finish_reason.to_string())),
                ])]),
            ),
            ("usage", usage),
        ]);
        let _ = write_json_response(stream, 200, "OK", &resp);
    }
}

fn handle_connection(shared: Arc<SharedServer>, mut stream: TcpStream) {
    let _ = stream.set_nodelay(true);
    let read_clone = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut reader = BufReader::new(read_clone);
    let req = match parse_http_request(&mut reader) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(e) => {
            write_error_response(&mut stream, 400, "Bad Request", &e);
            return;
        }
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("OPTIONS", _) => {
            let resp = concat!(
                "HTTP/1.1 204 No Content\r\n",
                "Access-Control-Allow-Origin: *\r\n",
                "Access-Control-Allow-Headers: *\r\n",
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n",
                "Connection: close\r\n\r\n"
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
        ("GET", "/health") | ("GET", "/v1/health") => {
            let payload = Json::obj(vec![
                ("status", Json::Str("ok".to_string())),
                ("model", Json::Str(shared.cfg.model_id.clone())),
                ("drafter", Json::Str(shared.drafter.clone())),
                ("max_context", Json::Int(shared.max_context as i64)),
            ]);
            let _ = write_json_response(&mut stream, 200, "OK", &payload);
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let payload = Json::obj(vec![
                ("object", Json::Str("list".to_string())),
                (
                    "data",
                    Json::Array(vec![Json::obj(vec![
                        ("id", Json::Str(shared.cfg.model_id.clone())),
                        ("object", Json::Str("model".to_string())),
                        ("created", Json::Int(shared.created_ts as i64)),
                        ("owned_by", Json::Str("qwen4-rs".to_string())),
                    ])]),
                ),
            ]);
            let _ = write_json_response(&mut stream, 200, "OK", &payload);
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            handle_chat_completions(&shared, &req.body, &mut stream);
        }
        ("GET", _) | ("POST", _) => {
            write_error_response(
                &mut stream,
                404,
                "Not Found",
                &format!("unknown endpoint {} {}", req.method, req.path),
            );
        }
        _ => {
            write_error_response(&mut stream, 405, "Method Not Allowed", "unsupported HTTP method");
        }
    }
}

/// Start the blocking zero-Python OpenAI HTTP/1.1 + SSE server on `cfg.bind_addr`.
pub fn run_openai_server(mut engine: Qwen4RustEngine, cfg: ServerConfig) -> Result<(), String> {
    let stop_ids = engine.tokenizer.stop_token_ids();
    let im_end_id = engine.tokenizer.im_end_id();
    let max_context = engine.em.max_context;
    let drafter = engine.em.drafter.clone();
    let kv_device = engine.em.kv_device.clone();
    let dyn_k = cfg
        .dynamic_k_choices
        .clone()
        .unwrap_or_else(|| engine.em.dynamic_k_choices.clone());
    let dyn_thresholds: Vec<f64> = match cfg.dynamic_k_thresholds {
        Some(ref ts) if !ts.is_empty() => ts.clone(),
        _ => vec![engine.em.dynamic_k_thresh],
    };
    let dyn_thresh = dyn_thresholds[0];
    let load_ms = engine.load_ms;

    if cfg.warmup_tokens > 0 {
        eprintln!(
            "[qwen4-rs serve] Running {} warmup tokens to prime MoE VRAM banks & PLE cache...",
            cfg.warmup_tokens
        );
        let warm_prompt = engine
            .tokenizer
            .format_chat_prompt("Write a short hello world function in Rust.");
        let warm_cfg = GenerateConfig {
            temperature: cfg.default_temperature,
            top_p: cfg.default_top_p,
            top_k: cfg.default_top_k,
            min_p: cfg.default_min_p,
            seed: 42,
            block_verification: cfg.block_verification,
            max_moe_swaps_per_step: cfg.max_moe_swaps_per_step,
            stop_ids: stop_ids.clone(),
            dynamic_k_choices: cfg.dynamic_k_choices.clone(),
            dynamic_k_thresholds: cfg.dynamic_k_thresholds.clone(),
            dynamic_k_streak: cfg.dynamic_k_streak,
            profile_verify: false,
            tree_verify_modes: cfg.tree_verify_modes.clone(),
            pld_enabled: cfg.pld_enabled,
            pld_ngram: cfg.pld_ngram,
            adaptive_moe_swaps: cfg.adaptive_moe_swaps,
        };
        let st = engine.generate_with_config(&warm_prompt, cfg.warmup_tokens, false, &warm_cfg)?;
        engine.reset_prefix_cache();
        eprintln!(
            "[qwen4-rs serve] Warmup complete: {} tok in {} rnds ({:.1} tok/s, moe_hr={:.1}%, {} swaps)",
            st.generated_tokens,
            st.rounds,
            st.tok_per_s,
            st.moe_hit_rate * 100.0,
            st.moe_swaps
        );
    }

    let listener = TcpListener::bind(&cfg.bind_addr)
        .map_err(|e| format!("bind {}: {}", cfg.bind_addr, e))?;
    let local_addr = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| cfg.bind_addr.clone());

    let ready_json = Json::obj(vec![
        ("bind", Json::Str(local_addr.clone())),
        ("model", Json::Str(cfg.model_id.clone())),
        ("drafter", Json::Str(drafter.clone())),
        ("max_context", Json::Int(max_context as i64)),
        ("kv_device", Json::Str(kv_device)),
        (
            "dynamic_k",
            Json::Array(dyn_k.iter().map(|&k| Json::Int(k as i64)).collect()),
        ),
        ("dynamic_k_thresh", Json::Float(dyn_thresh)),
        (
            "dynamic_k_thresholds",
            Json::Array(dyn_thresholds.iter().map(|&t| Json::Float(t)).collect()),
        ),
        ("dynamic_k_streak", Json::Int(cfg.dynamic_k_streak as i64)),
        ("tree_verify", Json::Bool(cfg.tree_verify_modes.is_some())),
        (
            "tree_verify_modes",
            Json::Array(
                cfg.tree_verify_modes
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .map(|&m| Json::Int(m as i64))
                    .collect(),
            ),
        ),
        ("pld", Json::Bool(cfg.pld_enabled)),
        ("pld_ngram", Json::Int(cfg.pld_ngram as i64)),
        ("load_ms", Json::Float((load_ms * 100.0).round() / 100.0)),
    ]);
    println!("CHAT_READY {}", ready_json.to_json_compact());
    let _ = std::io::stdout().flush();
    eprintln!(
        "[qwen4-rs serve] Listening on http://{} (model={}, ctx={}, dyn_k={:?}@{:?} streak={} tree_verify={:?} pld={}(N={}), stop_ids={:?}, ZERO Python!)",
        local_addr, cfg.model_id, max_context, dyn_k, dyn_thresholds, cfg.dynamic_k_streak, cfg.tree_verify_modes, cfg.pld_enabled, cfg.pld_ngram, stop_ids
    );

    let shared = Arc::new(SharedServer {
        cfg,
        max_context,
        drafter,
        created_ts: unix_now_secs(),
        req_counter: AtomicU64::new(0),
        session: Mutex::new(EngineSession {
            engine,
            prev: None,
            stop_ids,
            im_end_id,
        }),
    });

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let s = Arc::clone(&shared);
                std::thread::spawn(move || handle_connection(s, stream));
            }
            Err(e) => {
                eprintln!("[qwen4-rs serve] accept error: {}", e);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Pure-CPU Unit Tests (HTTP parsing, Chunked TE, SSE, Stop filter, Prefix reuse)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_http_request_content_length_and_chunked() {
        let raw = concat!(
            "POST /v1/chat/completions?foo=1 HTTP/1.1\r\n",
            "Host: localhost:8000\r\n",
            "Content-Type: application/json\r\n",
            "Content-Length: 18\r\n",
            "\r\n",
            "{\"messages\":[123]}"
        );
        let mut rdr = Cursor::new(raw.as_bytes());
        let req = parse_http_request(&mut rdr).unwrap().unwrap();
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/chat/completions");
        assert_eq!(req.body, b"{\"messages\":[123]}");

        let chunked = concat!(
            "POST /v1/chat/completions HTTP/1.1\r\n",
            "Transfer-Encoding: chunked\r\n",
            "\r\n",
            "5\r\nhello\r\n",
            "6\r\n world\r\n",
            "0\r\n\r\n"
        );
        let mut rdr2 = Cursor::new(chunked.as_bytes());
        let req2 = parse_http_request(&mut rdr2).unwrap().unwrap();
        assert_eq!(req2.body, b"hello world");
    }

    #[test]
    fn test_stop_sequence_filter_across_chunk_boundaries() {
        let mut f = StopSequenceFilter::new(vec!["STOP_HERE".to_string()]);
        let (e1, m1) = f.push("Hello world ST");
        assert!(!m1);
        assert_eq!(e1, "Hello ");
        let (e2, m2) = f.push("OP_HERE trailing");
        assert!(m2);
        assert_eq!(e2, "world ");
        assert_eq!(f.flush(), "");
    }

    #[test]
    fn test_stream_utf8_decoder_splits_emoji_and_cjk() {
        let mut dec = StreamUtf8Decoder::new();
        let crab = "🦀你好!".as_bytes();
        assert_eq!(dec.push_bytes(&crab[..2]), "");
        assert_eq!(dec.push_bytes(&crab[2..5]), "🦀");
        assert_eq!(dec.push_bytes(&crab[5..]), "你好!");
        assert_eq!(dec.flush(), "");
    }

    #[test]
    fn test_multi_turn_semantic_prefix_reuse_with_stripped_reasoning() {
        let im_end_id = 248046u32;
        let encode = |s: &str| -> Result<Vec<u32>, String> {
            let mut out = Vec::new();
            let mut rest = s;
            while !rest.is_empty() {
                if let Some(after) = rest.strip_prefix("<|im_end|>") {
                    out.push(im_end_id);
                    rest = after;
                } else {
                    let b = rest.as_bytes()[0];
                    out.push(b as u32);
                    rest = &rest[1..];
                }
            }
            Ok(out)
        };

        let opts = ChatTemplateOptions::default();
        let tools = vec![Json::obj(vec![
            ("type", Json::Str("function".to_string())),
            (
                "function",
                Json::obj(vec![
                    ("name", Json::Str("shell".to_string())),
                    ("description", Json::Str("run cmd".to_string())),
                ]),
            ),
        ])];

        // Turn 0
        let turn0_msgs = normalize_messages(&[Json::obj(vec![
            ("role", Json::Str("user".to_string())),
            ("content", Json::Str("list files".to_string())),
        ])]);
        let (p0, reused0, sp0, _) =
            resolve_prompt_ids(&turn0_msgs, &tools, &opts, None, &[], im_end_id, encode).unwrap();
        assert!(!reused0);
        assert_eq!(sp0, 0);

        let emitted0 = encode("let me run ls</think><tool_call>\n<function=shell>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call><|im_end|>").unwrap();
        let mut all0 = p0.clone();
        all0.extend_from_slice(&emitted0);
        let committed0 = all0[..all0.len() - 1].to_vec();

        let asst_msg0 = Json::obj(vec![
            ("role", Json::Str("assistant".to_string())),
            ("content", Json::Null),
            ("reasoning_content", Json::Str("let me run ls".to_string())),
            (
                "tool_calls",
                Json::Array(vec![Json::obj(vec![
                    ("id", Json::Str("call_1".to_string())),
                    ("type", Json::Str("function".to_string())),
                    (
                        "function",
                        Json::obj(vec![
                            ("name", Json::Str("shell".to_string())),
                            ("arguments", Json::Str("{\"cmd\": \"ls\"}".to_string())),
                        ]),
                    ),
                ])]),
            ),
        ]);
        let prev = build_prev_turn_state(
            &turn0_msgs,
            &asst_msg0,
            &tools,
            &opts,
            &p0,
            &emitted0,
            &committed0,
        )
        .unwrap();
        assert_eq!(prev.trailing_ids, vec![im_end_id]);

        // Turn 1: client echoes assistant message WITHOUT reasoning_content + adds tool result!
        let asst_msg0_stripped = Json::obj(vec![
            ("role", Json::Str("assistant".to_string())),
            ("content", Json::Null),
            ("tool_calls", asst_msg0.get("tool_calls").unwrap().clone()),
        ]);
        let turn1_msgs = normalize_messages(&[
            turn0_msgs[0].clone(),
            asst_msg0_stripped,
            Json::obj(vec![
                ("role", Json::Str("tool".to_string())),
                ("tool_call_id", Json::Str("call_1".to_string())),
                ("content", Json::Str("Cargo.toml\nsrc".to_string())),
            ]),
        ]);
        let (p1, reused1, sp1, _) = resolve_prompt_ids(
            &turn1_msgs,
            &tools,
            &opts,
            Some(&prev),
            &committed0,
            im_end_id,
            encode,
        )
        .unwrap();
        assert!(reused1, "expected semantic prefix reuse even when client strips reasoning_content!");
        assert_eq!(sp1, committed0.len());
        assert_eq!(&p1[..sp1], committed0.as_slice());
        assert_eq!(p1[sp1], im_end_id);

        // Changing tools invalidates prefix reuse cleanly
        let (_, reused_diff_tools, sp_diff, _) = resolve_prompt_ids(
            &turn1_msgs,
            &[],
            &opts,
            Some(&prev),
            &committed0,
            im_end_id,
            encode,
        )
        .unwrap();
        assert!(!reused_diff_tools);
        assert_eq!(sp_diff, 0);
    }

    #[test]
    fn test_sse_chunk_format_valid_json() {
        let s = format_sse_chunk(
            "chatcmpl-123",
            1700000000,
            "inkling",
            Some(Json::obj(vec![("reasoning_content", Json::Str("thinking...".to_string()))])),
            None,
            None,
        );
        assert!(s.starts_with("data: "));
        assert!(s.ends_with("\n\n"));
        let j = json::parse(&s["data: ".len()..s.len() - 2]).unwrap();
        assert_eq!(j.get("object").unwrap().as_str().unwrap(), "chat.completion.chunk");
        assert_eq!(j.get("model").unwrap().as_str().unwrap(), "inkling");
    }
}
