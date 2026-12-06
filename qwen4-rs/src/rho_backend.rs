//! Thin `rho-inference-server` backend adapter for `qwen4-rs`.
//!
//! All transport (PQ `iroh`, `rho-iroh-auth`, `iroh-ipc-transport`, `senax-encoder`,
//! zstd framing, continuous bi-stream dispatch, cancellation, and `CTL_ALPN`)
//! lives in `rho-inference-server` inside `rho`.
//!
//! This file ONLY owns:
//! 1. Native Qwen4 token rendering for `rho_inference_server::protocol::Message`
//!    (zero OpenAI `/v1/chat/completions` shim, zero JSON escaping of Python code).
//! 2. Incremental token-ID session tracking for exact KV/GDN prefix reuse across
//!    turns on the same continuous QUIC bi-stream.
//! 3. Live streaming of Qwen4's XML `<parameter=code>` chunks into
//!    `ServerFrame::CallStart` / `ServerFrame::CodeDelta`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use rho_inference_server::protocol::{
    CodeCall, CompletedTurn, CtlRequest, FinishReason, Message, ReasoningEffort, ServerFrame,
    TokenUsage, ToolCall, ToolSpec, TurnMode, TurnRequest,
};
use rho_inference_server::{
    InferenceBackend, InferenceSession, ServerConfig, ServerHandle, TurnEmitter, TurnError,
};

use crate::chat::{
    build_tool_param_types, render_tool_calls, render_tools, Qwen4StreamParser, ToolParamTypes,
};
use crate::engine::GenerateConfig;
use crate::json::{self, Json};
use crate::server::SharedServer;
use crate::tokenizer::{Qwen4Tokenizer, StreamUtf8Decoder};

fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Preserves existing `~/.local/state/neon/iroh.redb` server identity on upgrade.
const NEON_SECRET_TABLE: &str = "neon_iroh_pq_secret_v1";

/// Exact Qwen4 `<tools>` header for `rho`'s code-mode `exec(code)` tool.
const QWEN4_EXEC_TOOLS_HEADER: &str = concat!(
    "# Tools\n\n",
    "You may call one or more functions to assist with the user query.\n\n",
    "You are provided with function signatures within <tools></tools> XML tags:\n",
    "<tools>\n",
    "{\"type\": \"function\", \"function\": {\"name\": \"exec\", \"description\": \"Run a Python cell in the persistent notebook.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"code\": {\"type\": \"string\", \"description\": \"Python source code to execute.\"}}, \"required\": [\"code\"]}}}\n",
    "</tools>\n\n",
    "If you choose to call a function, use exactly this format:\n",
    "<tool_call>\n",
    "<function={function-name}>\n",
    "<parameter={parameter-name}>\n",
    "{parameter-value}\n",
    "</parameter>\n",
    "</function>\n",
    "</tool_call>"
);

/// Exact Qwen4 XML header forced right after `</think>` when
/// `TurnMode::Code { force_exec: true }` is active. Matches Qwen4's native GGUF
/// assistant tool-call template byte-for-byte so DFlash-2 acceptance stays peak
/// and the model never wastes a turn on unreachable plain prose.
const QWEN4_FORCED_EXEC_PREFIX: &str = "<tool_call>\n<function=exec>\n<parameter=code>\n";

/// Default state directory (`~/.local/state/neon`) so existing server identity
/// and paired clients carry over seamlessly.
pub fn default_state_dir() -> Result<PathBuf, String> {
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME") {
        if !xdg.trim().is_empty() {
            return Ok(PathBuf::from(xdg).join("neon"));
        }
    }
    let home = std::env::var("HOME").map_err(|_| "HOME is not set".to_string())?;
    Ok(PathBuf::from(home).join(".local").join("state").join("neon"))
}

fn effort_str(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::Off => "off",
        ReasoningEffort::Low => "low",
        ReasoningEffort::Medium | ReasoningEffort::High => "high",
        ReasoningEffort::XHigh => "xhigh",
    }
}

fn tool_specs_to_json(tools: &[ToolSpec]) -> Result<Vec<Json>, String> {
    let mut out = Vec::with_capacity(tools.len());
    for spec in tools {
        let params = if spec.parameters_json.trim().is_empty() {
            Json::obj(vec![
                ("type", Json::Str("object".to_string())),
                ("properties", Json::Object(Vec::new())),
            ])
        } else {
            json::parse(&spec.parameters_json)
                .map_err(|e| format!("invalid parameters_json for tool `{}`: {}", spec.name, e))?
        };
        out.push(Json::obj(vec![
            ("type", Json::Str("function".to_string())),
            (
                "function",
                Json::obj(vec![
                    ("name", Json::Str(spec.name.clone())),
                    ("description", Json::Str(spec.description.clone())),
                    ("parameters", params),
                ]),
            ),
        ]));
    }
    Ok(out)
}

fn tool_calls_to_json(tool_calls: &[ToolCall]) -> Vec<Json> {
    tool_calls
        .iter()
        .map(|tc| {
            let trimmed = tc.arguments_json.trim();
            let args = if trimmed.is_empty() {
                Json::Object(Vec::new())
            } else {
                match json::parse(trimmed) {
                    Ok(obj @ Json::Object(_)) => obj,
                    Ok(other) => Json::obj(vec![("value", other)]),
                    Err(_) => Json::obj(vec![("raw", Json::Str(tc.arguments_json.clone()))]),
                }
            };
            Json::obj(vec![
                ("id", Json::Str(tc.id.clone())),
                ("type", Json::Str("function".to_string())),
                (
                    "function",
                    Json::obj(vec![
                        ("name", Json::Str(tc.name.clone())),
                        ("arguments", args),
                    ]),
                ),
            ])
        })
        .collect()
}

fn render_message(msg: &Message, out: &mut String) -> Result<(), String> {
    match msg {
        Message::System(content) => {
            out.push_str("<|im_start|>system\n");
            out.push_str(content);
            out.push_str("<|im_end|>\n");
        }
        Message::User { text, images } => {
            out.push_str("<|im_start|>user\n");
            for _ in images {
                out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
            }
            out.push_str(text);
            out.push_str("<|im_end|>\n");
        }
        Message::Assistant {
            content,
            reasoning,
            calls,
            tool_calls,
        } => {
            out.push_str("<|im_start|>assistant\n<think>");
            if let Some(r) = reasoning {
                out.push_str(r.trim());
            }
            out.push_str("</think>");
            if let Some(c) = content {
                out.push_str(c.trim());
            }
            for call in calls {
                out.push_str("<tool_call>\n<function=exec>\n<parameter=code>\n");
                out.push_str(&call.code);
                out.push_str("\n</parameter>\n</function>\n</tool_call>");
            }
            if !tool_calls.is_empty() {
                render_tool_calls(&tool_calls_to_json(tool_calls), out)?;
            }
            out.push_str("<|im_end|>\n");
        }
        Message::ExecResult { output, images, .. } | Message::ToolResult { output, images, .. } => {
            out.push_str("<|im_start|>tool\n");
            for _ in images {
                out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
            }
            out.push_str(output);
            out.push_str("\n<|im_end|>\n");
        }
    }
    Ok(())
}

fn append_generation_prompt(effort: ReasoningEffort, out: &mut String) {
    out.push_str("<|im_start|>assistant\n<think>");
    if effort == ReasoningEffort::Off {
        out.push_str("</think>");
    }
}

/// Renders Turn 1 directly from `rho_inference_server::protocol::Message` into
/// Qwen4's native token template (zero OpenAI JSON shim).
pub fn render_rho_full_prompt(
    messages: &[Message],
    mode: &TurnMode,
    effort: ReasoningEffort,
) -> Result<String, String> {
    let mut out = String::with_capacity(4096);
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(effort_str(effort));
    out.push('.');
    match mode {
        TurnMode::Code { .. } => {
            out.push_str("\n\n");
            out.push_str(QWEN4_EXEC_TOOLS_HEADER);
        }
        TurnMode::Tools { tools } if !tools.is_empty() => {
            let tool_jsons = tool_specs_to_json(tools)?;
            out.push_str("\n\n");
            render_tools(&tool_jsons, &mut out)?;
        }
        TurnMode::Tools { .. } | TurnMode::Text => {}
    }
    out.push_str("<|im_end|>\n");

    for msg in messages {
        render_message(msg, &mut out)?;
    }
    append_generation_prompt(effort, &mut out);
    Ok(out)
}

/// Renders ONLY the newly appended delta messages for Turn 2+ on an active
/// continuous stream (prepends `\n` after the prior assistant `<|im_end|>`).
pub fn render_rho_delta_prompt(
    delta_messages: &[Message],
    effort: ReasoningEffort,
) -> Result<String, String> {
    let mut out = String::with_capacity(1024);
    out.push('\n');
    for msg in delta_messages {
        render_message(msg, &mut out)?;
    }
    append_generation_prompt(effort, &mut out);
    Ok(out)
}

fn exec_tool_param_types() -> ToolParamTypes {
    let mut exec_params = HashMap::new();
    exec_params.insert("code".to_string(), "string".to_string());
    let mut map = HashMap::new();
    map.insert("exec".to_string(), exec_params);
    map
}

/// `rho_inference_server::InferenceBackend` wrapper around `qwen4-rs`'s `SharedServer`.
pub(crate) struct Qwen4Backend {
    shared: Arc<SharedServer>,
}

struct Qwen4Session {
    shared: Arc<SharedServer>,
    mode: TurnMode,
    reasoning_effort: ReasoningEffort,
    temperature: Option<f32>,
    max_tokens: Option<usize>,
    /// Exact token IDs of the entire conversation on this continuous stream
    /// ending at the prior assistant's `<|im_end|>` token (enabling zero-drift
    /// incremental tokenization and 100% KV/GDN prefix reuse across turns).
    exact_token_ids: Vec<u32>,
}

impl InferenceBackend for Qwen4Backend {
    fn new_session(&self) -> Box<dyn InferenceSession> {
        Box::new(Qwen4Session {
            shared: Arc::clone(&self.shared),
            mode: TurnMode::Code { force_exec: true },
            reasoning_effort: ReasoningEffort::High,
            temperature: None,
            max_tokens: None,
            exact_token_ids: Vec::new(),
        })
    }
}

impl InferenceSession for Qwen4Session {
    fn run_turn(
        &mut self,
        request: TurnRequest,
        cancelled: &AtomicBool,
        emitter: &TurnEmitter,
    ) -> Result<CompletedTurn, TurnError> {
        if request.messages.is_empty() {
            return Err(TurnError::fatal("messages must be non-empty"));
        }

        if let Some(m) = request.mode {
            self.mode = m;
        }
        if let Some(r) = request.reasoning_effort {
            self.reasoning_effort = r;
        }
        if let Some(t) = request.temperature {
            self.temperature = Some(t);
        }
        if let Some(mt) = request.max_tokens {
            self.max_tokens = Some(mt as usize);
        }

        let _dpm_guard = self.shared.dpm.as_ref().map(|d| d.begin_request());
        let t_req = Instant::now();
        let req_num = self.shared.req_counter.fetch_add(1, Ordering::Relaxed) + 1;
        let rid = format!("rho-{:x}{:04}", self.shared.created_ts, req_num);

        let temperature = self
            .temperature
            .unwrap_or(self.shared.cfg.default_temperature);
        let req_max_tokens = self
            .max_tokens
            .unwrap_or(self.shared.cfg.default_max_tokens);

        let mut sess = self
            .shared
            .session
            .lock()
            .map_err(|e| TurnError::retryable(format!("engine lock poisoned: {}", e)))?;

        if cancelled.load(Ordering::Relaxed) {
            eprintln!("[qwen4-rs rho] req=#{} cancelled before prefill", req_num);
            return Err(TurnError::fatal("cancelled"));
        }

        // Turn 1: render full prompt from typed Messages.
        // Turn 2+: incrementally tokenize ONLY the new delta messages onto `exact_token_ids`!
        let mut prompt_ids: Vec<u32> = if self.exact_token_ids.is_empty() {
            let full_prompt =
                render_rho_full_prompt(&request.messages, &self.mode, self.reasoning_effort)
                    .map_err(|e| TurnError::fatal(format!("render full prompt: {}", e)))?;
            sess.engine
                .tokenizer
                .encode(&full_prompt)
                .map_err(|e| TurnError::fatal(format!("tokenize full prompt: {}", e)))?
        } else {
            let delta_prompt = render_rho_delta_prompt(&request.messages, self.reasoning_effort)
                .map_err(|e| TurnError::fatal(format!("render delta prompt: {}", e)))?;
            let delta_ids = sess
                .engine
                .tokenizer
                .encode(&delta_prompt)
                .map_err(|e| TurnError::fatal(format!("tokenize delta prompt: {}", e)))?;
            let mut combined =
                Vec::with_capacity(self.exact_token_ids.len() + delta_ids.len());
            combined.extend_from_slice(&self.exact_token_ids);
            combined.extend_from_slice(&delta_ids);
            combined
        };

        let is_code_mode = matches!(self.mode, TurnMode::Code { .. });
        let is_tools_mode = matches!(self.mode, TurnMode::Tools { .. });
        let force_exec = matches!(self.mode, TurnMode::Code { force_exec: true });
        let start_in_think = self.reasoning_effort.thinking_enabled();
        let forced_exec_ids: Option<Vec<u32>> = if force_exec {
            Some(
                sess.engine
                    .tokenizer
                    .encode(QWEN4_FORCED_EXEC_PREFIX)
                    .map_err(|e| TurnError::fatal(format!("tokenize forced exec prefix: {}", e)))?,
            )
        } else {
            None
        };

        // When thinking is Off and `force_exec` is enabled, prefill the XML
        // `<tool_call><function=exec><parameter=code>\n` header directly in
        // Phase 1 so generation begins straight at token 0 of Python code.
        let prompt_has_forced_exec = force_exec && !start_in_think;
        if prompt_has_forced_exec {
            if let Some(ref fids) = forced_exec_ids {
                prompt_ids.extend_from_slice(fids);
            }
        }

        if prompt_ids.is_empty() {
            return Err(TurnError::fatal("rendered prompt tokenized to 0 tokens"));
        }
        if prompt_ids.len() >= self.shared.max_context {
            return Err(TurnError::fatal(format!(
                "prompt too long: {} tokens >= max_context {}",
                prompt_ids.len(),
                self.shared.max_context
            )));
        }

        let start_pos = longest_common_prefix(&sess.engine.cached_ids, &prompt_ids)
            .min(prompt_ids.len().saturating_sub(1));
        let avail = self.shared.max_context - prompt_ids.len();
        let max_tokens = req_max_tokens.min(avail).max(1);

        let tool_param_types = match &self.mode {
            TurnMode::Code { .. } => exec_tool_param_types(),
            TurnMode::Tools { tools } => {
                let tool_jsons = tool_specs_to_json(tools)
                    .map_err(|e| TurnError::fatal(format!("invalid tool schema: {}", e)))?;
                build_tool_param_types(&tool_jsons)
            }
            TurnMode::Text => HashMap::new(),
        };
        let mut parser = Qwen4StreamParser::new(
            start_in_think,
            format!("call_{}_", req_num),
            tool_param_types,
        );
        let mut utf8_dec = StreamUtf8Decoder::new();

        // Two-phase forced exec when thinking is enabled: Phase 1 stops at
        // `</think>`, then Phase 2 prefills ONLY the ~8-token XML header onto
        // the warm KV/GDN cache and decodes Python code at full DFlash-2 speed.
        let think_end_id: Option<u32> = if force_exec && start_in_think {
            sess.engine
                .tokenizer
                .special_token_id("</think>")
                .or_else(|| {
                    sess.engine
                        .tokenizer
                        .encode("</think>")
                        .ok()
                        .and_then(|v| (v.len() == 1).then_some(v[0]))
                })
        } else {
            None
        };

        // In `force_exec` mode `rho` executes a single `exec` cell per turn, so
        // stop generation as soon as Qwen4 closes `</tool_call>` (special token
        // 248059). Putting it directly in `GenerateConfig::stop_ids` lets the
        // engine rewind cleanly at `</tool_call>` so Turn 2+ keeps 100% KV/GDN
        // prefix reuse with zero wasted 2nd tool calls or trailing chatter.
        let tool_call_end_id: Option<u32> = if force_exec {
            sess.engine
                .tokenizer
                .special_token_id("</tool_call>")
                .or_else(|| {
                    sess.engine
                        .tokenizer
                        .encode("</tool_call>")
                        .ok()
                        .and_then(|v| (v.len() == 1).then_some(v[0]))
                })
        } else {
            None
        };

        let mut phase1_stop_ids = sess.stop_ids.clone();
        if let Some(tid) = think_end_id {
            if !phase1_stop_ids.contains(&tid) {
                phase1_stop_ids.push(tid);
            }
        }
        if prompt_has_forced_exec {
            if let Some(tid) = tool_call_end_id {
                if !phase1_stop_ids.contains(&tid) {
                    phase1_stop_ids.push(tid);
                }
            }
        }

        let gen_cfg = GenerateConfig {
            temperature,
            top_p: self.shared.cfg.default_top_p,
            top_k: self.shared.cfg.default_top_k,
            min_p: self.shared.cfg.default_min_p,
            seed: 0,
            max_moe_swaps_per_step: self.shared.cfg.max_moe_swaps_per_step,
            block_verification: self.shared.cfg.block_verification,
            stop_ids: phase1_stop_ids,
            dynamic_k_choices: self.shared.cfg.dynamic_k_choices.clone(),
            dynamic_k_thresholds: self.shared.cfg.dynamic_k_thresholds.clone(),
            dynamic_k_streak: self.shared.cfg.dynamic_k_streak,
            profile_verify: false,
            profile_draft: false,
            profile_prefill: false,
            tree_verify_modes: self.shared.cfg.tree_verify_modes.clone(),
            pld_enabled: self.shared.cfg.pld_enabled,
            pld_ngram: self.shared.cfg.pld_ngram,
            pld_min_ngram: self.shared.cfg.pld_min_ngram,
            pld_confirmed_3gram: self.shared.cfg.pld_confirmed_3gram,
            pld_k7_min_mlen: self.shared.cfg.pld_k7_min_mlen,
            adaptive_moe_swaps: self.shared.cfg.adaptive_moe_swaps,
        };

        let stop_ids_copy = sess.stop_ids.clone();
        let mut phase1_emitted: Vec<u32> = Vec::with_capacity(max_tokens.min(4096));
        let mut hit_stop_tok = false;
        let mut hit_think_end = false;
        let mut stream_broken = false;
        let mut call_started = false;
        let mut code_emitted_len: usize = 0;

        let flush_live_code = |parser: &Qwen4StreamParser,
                               call_started: &mut bool,
                               code_emitted_len: &mut usize,
                               stream_broken: &mut bool| {
            if *stream_broken {
                return;
            }
            if let Some((call_id, safe_code)) = parser.peek_live_exec_code() {
                if !*call_started {
                    *call_started = true;
                    if !emitter.emit(ServerFrame::CallStart { call_id }) {
                        *stream_broken = true;
                        return;
                    }
                }
                if safe_code.len() > *code_emitted_len {
                    let delta = safe_code[*code_emitted_len..].to_string();
                    *code_emitted_len = safe_code.len();
                    if !emitter.emit(ServerFrame::CodeDelta(delta)) {
                        *stream_broken = true;
                    }
                }
            }
        };

        if prompt_has_forced_exec {
            let _ = parser.feed(QWEN4_FORCED_EXEC_PREFIX);
            flush_live_code(
                &parser,
                &mut call_started,
                &mut code_emitted_len,
                &mut stream_broken,
            );
        }

        let gen_res = sess.engine.generate_tokens_streaming(
            &prompt_ids,
            start_pos,
            max_tokens,
            &gen_cfg,
            |chunk_ids: &[u32], tok: &Qwen4Tokenizer| -> bool {
                for &tid in chunk_ids {
                    phase1_emitted.push(tid);
                    if stop_ids_copy.contains(&tid) {
                        hit_stop_tok = true;
                        break;
                    }
                    let piece = utf8_dec.push_tokens(tok, &[tid]);
                    if !piece.is_empty() {
                        let deltas = parser.feed(&piece);
                        if is_code_mode && think_end_id.is_none() {
                            flush_live_code(
                                &parser,
                                &mut call_started,
                                &mut code_emitted_len,
                                &mut stream_broken,
                            );
                        } else if is_tools_mode {
                            for d in &deltas {
                                if let Some(text) = d.get_opt("content").and_then(|v| v.as_str().ok())
                                {
                                    if !text.is_empty()
                                        && !emitter.emit(ServerFrame::TextDelta(text.to_string()))
                                    {
                                        stream_broken = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if think_end_id == Some(tid) {
                        hit_think_end = true;
                        break;
                    }
                    if prompt_has_forced_exec && tool_call_end_id == Some(tid) {
                        hit_stop_tok = true;
                        break;
                    }
                    if stream_broken {
                        break;
                    }
                }
                if cancelled.load(Ordering::Relaxed) {
                    stream_broken = true;
                }
                !hit_stop_tok && !hit_think_end && !stream_broken
            },
        );

        let stats = match gen_res {
            Ok(st) => st,
            Err(e) => {
                eprintln!("[qwen4-rs rho ERROR] req=#{}: {}", req_num, e);
                return Err(TurnError::retryable(e));
            }
        };

        if stream_broken || cancelled.load(Ordering::Relaxed) {
            eprintln!(
                "[qwen4-rs rho] req=#{} cancelled mid-generation ({} tok)",
                req_num,
                phase1_emitted.len()
            );
            return Err(TurnError::fatal("cancelled"));
        }

        // Phase 2: right after `</think>`, prefill ONLY the forced XML `exec`
        // header onto the warm KV/GDN cache and decode the Python cell.
        let mut final_prefix_ids = prompt_ids;
        let mut final_tail_emitted = phase1_emitted;
        let mut total_gen_count = final_tail_emitted.len();
        let mut total_decode_ms = stats.decode_ms;
        let mut total_decode_toks = final_tail_emitted.len().saturating_sub(1);
        let mut total_rounds = stats.rounds;
        let mut forced_phase2_hit: Option<(usize, usize)> = None;

        if hit_think_end && !hit_stop_tok {
            if let Some(ref fids) = forced_exec_ids {
                let tail_p1 = utf8_dec.flush();
                if !tail_p1.is_empty() {
                    let _ = parser.feed(&tail_p1);
                }

                let mut phase2_prompt_ids =
                    Vec::with_capacity(final_prefix_ids.len() + final_tail_emitted.len() + fids.len());
                phase2_prompt_ids.extend_from_slice(&final_prefix_ids);
                phase2_prompt_ids.extend_from_slice(&final_tail_emitted);
                phase2_prompt_ids.extend_from_slice(fids);

                let rem_budget = max_tokens.saturating_sub(final_tail_emitted.len());
                if phase2_prompt_ids.len() < self.shared.max_context && rem_budget > 0 {
                    let start_pos2 = longest_common_prefix(&sess.engine.cached_ids, &phase2_prompt_ids)
                        .min(phase2_prompt_ids.len().saturating_sub(1));
                    let rem_max_tokens = rem_budget
                        .min(self.shared.max_context - phase2_prompt_ids.len())
                        .max(1);

                    let _ = parser.feed(QWEN4_FORCED_EXEC_PREFIX);
                    flush_live_code(
                        &parser,
                        &mut call_started,
                        &mut code_emitted_len,
                        &mut stream_broken,
                    );

                    let mut phase2_cfg = gen_cfg;
                    phase2_cfg.stop_ids = sess.stop_ids.clone();
                    if let Some(tid) = tool_call_end_id {
                        if !phase2_cfg.stop_ids.contains(&tid) {
                            phase2_cfg.stop_ids.push(tid);
                        }
                    }
                    let mut phase2_emitted: Vec<u32> = Vec::with_capacity(rem_max_tokens.min(4096));

                    let gen_res2 = sess.engine.generate_tokens_streaming(
                        &phase2_prompt_ids,
                        start_pos2,
                        rem_max_tokens,
                        &phase2_cfg,
                        |chunk_ids: &[u32], tok: &Qwen4Tokenizer| -> bool {
                            for &tid in chunk_ids {
                                phase2_emitted.push(tid);
                                if stop_ids_copy.contains(&tid) {
                                    hit_stop_tok = true;
                                    break;
                                }
                                let piece = utf8_dec.push_tokens(tok, &[tid]);
                                if !piece.is_empty() {
                                    let _ = parser.feed(&piece);
                                    flush_live_code(
                                        &parser,
                                        &mut call_started,
                                        &mut code_emitted_len,
                                        &mut stream_broken,
                                    );
                                }
                                if tool_call_end_id == Some(tid) {
                                    hit_stop_tok = true;
                                    break;
                                }
                                if stream_broken {
                                    break;
                                }
                            }
                            if cancelled.load(Ordering::Relaxed) {
                                stream_broken = true;
                            }
                            !hit_stop_tok && !stream_broken
                        },
                    );

                    let stats2 = match gen_res2 {
                        Ok(st) => st,
                        Err(e) => {
                            eprintln!("[qwen4-rs rho ERROR] req=#{} phase2: {}", req_num, e);
                            return Err(TurnError::retryable(e));
                        }
                    };

                    if stream_broken || cancelled.load(Ordering::Relaxed) {
                        eprintln!(
                            "[qwen4-rs rho] req=#{} cancelled mid-phase2 ({} tok)",
                            req_num,
                            total_gen_count + phase2_emitted.len()
                        );
                        return Err(TurnError::fatal("cancelled"));
                    }

                    forced_phase2_hit = Some((stats2.cached_prefix_tokens, stats2.prefill_tokens));
                    total_gen_count += fids.len() + phase2_emitted.len();
                    total_decode_ms += stats2.decode_ms;
                    total_decode_toks += phase2_emitted.len().saturating_sub(1);
                    total_rounds += stats2.rounds;
                    final_prefix_ids = phase2_prompt_ids;
                    final_tail_emitted = phase2_emitted;
                }
            }
        }

        let tail_utf8 = utf8_dec.flush();
        if !tail_utf8.is_empty() {
            let _ = parser.feed(&tail_utf8);
        }
        let _ = parser.finish();

        let mut calls: Vec<CodeCall> = Vec::new();
        let mut tool_calls: Vec<ToolCall> = Vec::new();
        for tc in &parser.calls {
            let Some(id) = tc.get_opt("id").and_then(|v| v.as_str().ok()) else {
                continue;
            };
            let Some(fn_obj) = tc.get_opt("function") else {
                continue;
            };
            let name = fn_obj
                .get_opt("name")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("");
            let args_str = fn_obj
                .get_opt("arguments")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("");
            if is_tools_mode {
                if !name.is_empty() {
                    tool_calls.push(ToolCall {
                        id: id.to_string(),
                        name: name.to_string(),
                        arguments_json: args_str.to_string(),
                    });
                }
            } else if name == "exec" {
                let code = json::parse(args_str)
                    .ok()
                    .and_then(|j| j.get_opt("code").and_then(|v| v.as_str().ok()).map(str::to_owned))
                    .unwrap_or_else(|| args_str.to_string());
                calls.push(CodeCall {
                    id: id.to_string(),
                    code,
                });
            }
        }

        // Flush any final tail bytes of the first `exec` call before Completed.
        if let Some(first) = calls.first() {
            if !call_started {
                let _ = emitter.emit(ServerFrame::CallStart {
                    call_id: first.id.clone(),
                });
            }
            if first.code.len() > code_emitted_len {
                let _ = emitter.emit(ServerFrame::CodeDelta(
                    first.code[code_emitted_len..].to_string(),
                ));
            }
        }

        let total_calls = calls.len() + tool_calls.len();
        let finish_reason = if !hit_stop_tok && total_gen_count >= max_tokens {
            FinishReason::Length
        } else if total_calls > 0 {
            FinishReason::ToolCalls
        } else {
            FinishReason::Stop
        };

        // Advance this session's exact token buffer so the next turn on this
        // bi-stream tokenizes ONLY the delta and gets 100% KV/GDN prefix reuse.
        let mut next_exact = Vec::with_capacity(final_prefix_ids.len() + final_tail_emitted.len() + 1);
        next_exact.extend_from_slice(&final_prefix_ids);
        next_exact.extend_from_slice(&final_tail_emitted);
        if next_exact.last().copied() != Some(sess.im_end_id) {
            next_exact.push(sess.im_end_id);
        }
        self.exact_token_ids = next_exact;
        // OpenAI PrevTurnState no longer matches the active KV buffer.
        sess.prev = None;

        let cached_toks = stats.cached_prefix_tokens;
        let avg_accept = if total_rounds > 0 {
            total_decode_toks as f64 / total_rounds as f64
        } else {
            stats.accept_per_round
        };
        let avg_tg = if total_decode_ms > 1e-6 {
            (total_decode_toks as f64) / (total_decode_ms / 1000.0)
        } else {
            stats.tok_per_s
        };
        let wall_s = t_req.elapsed().as_secs_f64();
        let forced_tag = match forced_phase2_hit {
            Some((h2, n2)) => format!(" forced_p2(hit={} new={})", h2, n2),
            None if prompt_has_forced_exec => " forced_p1".to_string(),
            None => String::new(),
        };
        eprintln!(
            "[qwen4-rs rho] req=#{} ({}) hit={} new={} PP={:.1} t/s{} | gen={} tok ({:.2} tok/rnd, TG={:.1} t/s) | finish={:?} ({} calls) wall={:.2}s",
            req_num,
            rid,
            cached_toks,
            stats.prefill_tokens,
            if stats.prefill_ms > 1e-6 {
                (stats.prefill_tokens as f64) / (stats.prefill_ms / 1000.0)
            } else {
                0.0
            },
            forced_tag,
            total_gen_count,
            avg_accept,
            avg_tg,
            finish_reason,
            total_calls,
            wall_s
        );

        let content = if parser.content.is_empty() {
            None
        } else {
            Some(parser.content)
        };
        let reasoning = if parser.thinking.is_empty() {
            None
        } else {
            Some(parser.thinking)
        };

        Ok(CompletedTurn {
            content,
            reasoning,
            calls,
            tool_calls,
            finish_reason,
            usage: TokenUsage {
                input_tokens: stats.prompt_tokens as u64,
                cached_tokens: cached_toks as u64,
                output_tokens: total_gen_count as u64,
            },
        })
    }
}

/// Spawns `rho-inference-server` hosting `qwen4-rs` over PQ `iroh`.
pub(crate) fn spawn_rho_server(
    state_dir: PathBuf,
    shared: Arc<SharedServer>,
) -> Result<ServerHandle, String> {
    let backend = Arc::new(Qwen4Backend { shared });
    let cfg = ServerConfig::new(state_dir).with_secret_table(NEON_SECRET_TABLE);
    rho_inference_server::spawn(backend, cfg).map_err(|e| format!("{e:#}"))
}

/// CLI handler for `--iroh-id`, `--iroh-pair`, `--iroh-approve`, `--iroh-revoke`,
/// `--iroh-clients`, delegating directly to `rho_inference_server::cli`.
pub fn cmd_iroh_ctl(cmd: &str, args: &[String]) -> Result<(), String> {
    let mut state_dir: Option<PathBuf> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 2usize;
    while i < args.len() {
        if args[i] == "--iroh-state" && i + 1 < args.len() {
            state_dir = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            positional.push(args[i].clone());
            i += 1;
        }
    }
    let state_dir = match state_dir {
        Some(d) => d,
        None => default_state_dir()?,
    };
    let req = match cmd {
        "--iroh-id" => CtlRequest::Endpoint,
        "--iroh-pair" => CtlRequest::MintPair,
        "--iroh-clients" => CtlRequest::Clients,
        "--iroh-approve" => {
            let code = positional
                .first()
                .ok_or_else(|| "usage: qwen4-rs --iroh-approve <CODE>".to_string())?
                .clone();
            CtlRequest::Approve { code }
        }
        "--iroh-revoke" => {
            let endpoint_id = positional
                .first()
                .ok_or_else(|| "usage: qwen4-rs --iroh-revoke <ENDPOINT_ID>".to_string())?
                .clone();
            CtlRequest::Revoke { endpoint_id }
        }
        other => return Err(format!("unknown iroh command `{}`", other)),
    };

    let resp = rho_inference_server::cli::ctl_request_local_blocking(&state_dir, &req)
        .map_err(|e| format!("{e:#}"))?;
    rho_inference_server::cli::print_ctl_response(&resp).map_err(|e| format!("{e:#}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_rho_qwen4_renderer_formats_code_and_delta_without_json_escaping() {
        let full = render_rho_full_prompt(
            &[
                Message::System("Be brief.".into()),
                Message::User {
                    text: "run 6*7".into(),
                    images: Vec::new(),
                },
            ],
            &TurnMode::Code { force_exec: true },
            ReasoningEffort::High,
        )
        .unwrap();
        assert!(full.starts_with("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools"));
        assert!(full.contains("<|im_start|>system\nBe brief.<|im_end|>\n"));
        assert!(full.contains("<|im_start|>user\nrun 6*7<|im_end|>\n"));
        assert!(full.ends_with("<|im_start|>assistant\n<think>"));

        let unforced = render_rho_full_prompt(
            &[Message::User {
                text: "hello".into(),
                images: Vec::new(),
            }],
            &TurnMode::Code { force_exec: false },
            ReasoningEffort::Low,
        )
        .unwrap();
        assert!(unforced.contains("# Tools"));
        assert!(unforced.ends_with("<|im_start|>assistant\n<think>"));

        let text_mode = render_rho_full_prompt(
            &[Message::User {
                text: "Say OK".into(),
                images: Vec::new(),
            }],
            &TurnMode::Text,
            ReasoningEffort::Off,
        )
        .unwrap();
        assert!(!text_mode.contains("# Tools"));
        assert!(text_mode.contains("Reasoning effort is set to off."));
        assert!(text_mode.ends_with("<|im_start|>assistant\n<think></think>"));

        let delta = render_rho_delta_prompt(
            &[Message::ExecResult {
                call_id: "call_1".into(),
                output: "42".into(),
                images: Vec::new(),
            }],
            ReasoningEffort::High,
        )
        .unwrap();
        assert_eq!(
            delta,
            "\n<|im_start|>tool\n42\n<|im_end|>\n<|im_start|>assistant\n<think>"
        );
    }

    #[test]
    fn native_rho_qwen4_tools_mode_renders_parallel_tools_and_parses_typed_args() {
        let tools = vec![
            ToolSpec {
                name: "read".into(),
                description: "Read a file.".into(),
                parameters_json: r#"{"type":"object","properties":{"path":{"type":"string"},"offset":{"type":"integer"},"limit":{"type":"integer"}},"required":["path"]}"#.into(),
            },
            ToolSpec {
                name: "edit".into(),
                description: "Edit a file.".into(),
                parameters_json: r#"{"type":"object","properties":{"path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"},"replace_all":{"type":"boolean"}},"required":["path","old_string","new_string"]}"#.into(),
            },
        ];
        let full = render_rho_full_prompt(
            &[
                Message::System("Lean system.".into()),
                Message::User {
                    text: "Read a.rs and b.rs".into(),
                    images: Vec::new(),
                },
                Message::Assistant {
                    content: None,
                    reasoning: Some("Read both in parallel.".into()),
                    calls: Vec::new(),
                    tool_calls: vec![
                        ToolCall {
                            id: "call_1_0".into(),
                            name: "read".into(),
                            arguments_json: r#"{"path":"a.rs","offset":10,"limit":50}"#.into(),
                        },
                        ToolCall {
                            id: "call_1_1".into(),
                            name: "read".into(),
                            arguments_json: r#"{"path":"b.rs"}"#.into(),
                        },
                    ],
                },
                Message::ToolResult {
                    call_id: "call_1_0".into(),
                    output: "10\tfn a()".into(),
                    images: Vec::new(),
                },
                Message::ToolResult {
                    call_id: "call_1_1".into(),
                    output: "1\tfn b()".into(),
                    images: Vec::new(),
                },
            ],
            &TurnMode::Tools { tools: tools.clone() },
            ReasoningEffort::High,
        )
        .unwrap();
        assert!(full.contains("# Tools\n\nYou may call one or more functions"));
        assert!(full.contains("\"name\": \"read\""));
        assert!(full.contains("\"name\": \"edit\""));
        assert!(full.contains("<tool_call>\n<function=read>\n<parameter=path>\na.rs\n</parameter>\n<parameter=offset>\n10\n</parameter>\n<parameter=limit>\n50\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=read>\n<parameter=path>\nb.rs\n</parameter>\n</function>\n</tool_call>"));
        assert!(full.contains("<|im_start|>tool\n10\tfn a()\n<|im_end|>\n<|im_start|>tool\n1\tfn b()\n<|im_end|>\n"));

        // Delta prompt with 2 parallel tool results preserves exact Qwen4 template.
        let delta = render_rho_delta_prompt(
            &[
                Message::ToolResult {
                    call_id: "call_1_0".into(),
                    output: "res0".into(),
                    images: Vec::new(),
                },
                Message::ToolResult {
                    call_id: "call_1_1".into(),
                    output: "res1".into(),
                    images: Vec::new(),
                },
            ],
            ReasoningEffort::High,
        )
        .unwrap();
        assert_eq!(
            delta,
            "\n<|im_start|>tool\nres0\n<|im_end|>\n<|im_start|>tool\nres1\n<|im_end|>\n<|im_start|>assistant\n<think>"
        );

        // Stream parser parses multiple parallel XML tool calls with typed coercion.
        let tool_jsons = tool_specs_to_json(&tools).unwrap();
        let param_types = build_tool_param_types(&tool_jsons);
        let mut parser = Qwen4StreamParser::new(true, "call_7_".into(), param_types);
        let _ = parser.feed(
            "Let's read and edit.</think>\
<tool_call>\n<function=read>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n<parameter=offset>\n25\n</parameter>\n</function>\n</tool_call>\
<tool_call>\n<function=edit>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n<parameter=old_string>\nfoo\n</parameter>\n<parameter=new_string>\nbar\n</parameter>\n<parameter=replace_all>\ntrue\n</parameter>\n</function>\n</tool_call>",
        );
        let _ = parser.finish();
        assert_eq!(parser.calls.len(), 2);
        let fn0 = parser.calls[0].get_opt("function").unwrap();
        assert_eq!(fn0.get_opt("name").unwrap().as_str().unwrap(), "read");
        let args0 = json::parse(fn0.get_opt("arguments").unwrap().as_str().unwrap()).unwrap();
        assert_eq!(args0.get_opt("path").unwrap().as_str().unwrap(), "src/lib.rs");
        assert_eq!(args0.get_opt("offset").unwrap().as_i64().unwrap(), 25);

        let fn1 = parser.calls[1].get_opt("function").unwrap();
        assert_eq!(fn1.get_opt("name").unwrap().as_str().unwrap(), "edit");
        let args1 = json::parse(fn1.get_opt("arguments").unwrap().as_str().unwrap()).unwrap();
        assert_eq!(args1.get_opt("replace_all").unwrap().as_bool().unwrap(), true);
    }

    #[test]
    fn forced_exec_prefix_opens_live_exec_call_and_parses_cleanly() {
        let mut parser = Qwen4StreamParser::new(true, "call_1_".into(), exec_tool_param_types());
        let _ = parser.feed("Need to run print(42).</think>");
        let _ = parser.feed(QWEN4_FORCED_EXEC_PREFIX);
        let live0 = parser.peek_live_exec_code().expect("CallStart ready right after forced prefix");
        assert_eq!(live0, ("call_1_0".to_string(), ""));
        let _ = parser.feed("print(42)\n</parameter>\n</function>\n</tool_call>");
        let _ = parser.finish();
        assert_eq!(parser.thinking, "Need to run print(42).");
        assert!(parser.content.is_empty());
        assert_eq!(parser.calls.len(), 1);
        let fn_obj = parser.calls[0].get_opt("function").unwrap();
        assert_eq!(fn_obj.get_opt("name").unwrap().as_str().unwrap(), "exec");
        let args_str = fn_obj.get_opt("arguments").unwrap().as_str().unwrap();
        let code = json::parse(args_str)
            .unwrap()
            .get_opt("code")
            .unwrap()
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(code, "print(42)");
    }
}
