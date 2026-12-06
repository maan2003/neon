//! Exact Qwen4 GGUF Chat Template Renderer, XML Tool-Call Decoder, and Incremental `<think>` / `<tool_call>` Stream Parser.
//!
//! 100% byte-for-byte faithful Rust port of `server.py` + Qwen4's GGUF `tokenizer.chat_template`
//! for `tau 0.3.0` and standard OpenAI `/v1/chat/completions` clients.

#![allow(dead_code)]

use crate::json::{self, Json};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Message Normalization & Canonical Semantic Signatures (Prefix Reuse)
// ---------------------------------------------------------------------------

/// Normalize OpenAI messages for Qwen4's GGUF chat template:
///   - Maps `"reasoning"` -> `"reasoning_content"` when missing
///   - Parses stringified `tool_calls[].function.arguments` JSON into a JSON Object
pub fn normalize_messages(messages: &[Json]) -> Vec<Json> {
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        let mut msg = m.clone();
        if let Json::Object(_) = &msg {
            if msg.get_opt("reasoning_content").is_none() {
                if let Some(r) = msg.remove_key("reasoning") {
                    msg.insert_or_replace("reasoning_content".to_string(), r);
                }
            }
            if let Some(Json::Array(tcs)) = msg.get_opt("tool_calls").cloned() {
                let mut new_tcs = Vec::with_capacity(tcs.len());
                for mut tc in tcs {
                    if let Some(Json::Object(_)) = tc.get_opt("function") {
                        if let Some(mut fn_obj) = tc.remove_key("function") {
                            if let Some(args_v) = fn_obj.get_opt("arguments").cloned() {
                                let norm_args = match args_v {
                                    Json::Str(s) => {
                                        let st = s.trim();
                                        if st.is_empty() {
                                            Json::Object(Vec::new())
                                        } else {
                                            match json::parse(st) {
                                                Ok(parsed @ Json::Object(_)) => parsed,
                                                Ok(parsed) => Json::obj(vec![("value", parsed)]),
                                                Err(_) => Json::obj(vec![("raw", Json::Str(s))]),
                                            }
                                        }
                                    }
                                    Json::Null => Json::Object(Vec::new()),
                                    other => other,
                                };
                                fn_obj.insert_or_replace("arguments".to_string(), norm_args);
                            }
                            tc.insert_or_replace("function".to_string(), fn_obj);
                        }
                    }
                    new_tcs.push(tc);
                }
                msg.insert_or_replace("tool_calls".to_string(), Json::Array(new_tcs));
            }
        }
        out.push(msg);
    }
    out
}

/// Semantic signature of a normalized message ignoring omitted `reasoning_content` on assistant turns.
/// Matches `server.py:_canonical_msg_signature` for robust multi-turn KV/GDN prefix reuse.
pub fn canonical_msg_signature(msg: &Json) -> String {
    let raw_role = msg.get_opt("role").and_then(|v| v.as_str().ok()).unwrap_or("");
    let role = if raw_role == "developer" { "system" } else { raw_role };
    let content = match msg.get_opt("content") {
        Some(Json::Null) | None => Json::Str(String::new()),
        Some(v) => v.clone(),
    };
    let mut entries = vec![
        ("role".to_string(), Json::Str(role.to_string())),
        ("content".to_string(), content),
    ];
    if role == "tool" {
        if let Some(cid) = msg.get_opt("tool_call_id") {
            if !cid.is_null() {
                let s = match cid {
                    Json::Str(s) => s.clone(),
                    other => other.to_json_compact(),
                };
                entries.push(("tool_call_id".to_string(), Json::Str(s)));
            }
        }
    }
    if let Some(Json::Array(tcs)) = msg.get_opt("tool_calls") {
        if !tcs.is_empty() {
            let mut sig_tcs = Vec::with_capacity(tcs.len());
            for tc in tcs {
                let fn_obj = tc.get_opt("function");
                let name = fn_obj
                    .and_then(|f| f.get_opt("name"))
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("");
                let args = fn_obj
                    .and_then(|f| f.get_opt("arguments"))
                    .cloned()
                    .unwrap_or(Json::Null);
                sig_tcs.push(Json::obj(vec![
                    ("name", Json::Str(name.to_string())),
                    ("arguments", args),
                ]));
            }
            entries.push(("tool_calls".to_string(), Json::Array(sig_tcs)));
        }
    }
    Json::Object(entries).to_json_sorted()
}

// ---------------------------------------------------------------------------
// Exact Qwen4 GGUF Chat Template Renderer
// ---------------------------------------------------------------------------

fn render_content(content: Option<&Json>, out: &mut String) -> Result<(), String> {
    let Some(c) = content else {
        return Ok(());
    };
    match c {
        Json::Null => Ok(()),
        Json::Str(s) => {
            out.push_str(s);
            Ok(())
        }
        Json::Array(items) => {
            for item in items {
                match item {
                    Json::Str(s) => out.push_str(s),
                    Json::Object(_) => {
                        let ty = item.get_opt("type").and_then(|v| v.as_str().ok()).unwrap_or("");
                        match ty {
                            "text" => {
                                if let Some(Json::Str(t)) = item.get_opt("text") {
                                    out.push_str(t);
                                }
                            }
                            "image" | "image_url" => out.push_str("<|vision_start|><|image_pad|><|vision_end|>"),
                            "video" | "video_url" => out.push_str("<|vision_start|><|video_pad|><|vision_end|>"),
                            "audio" | "audio_url" => out.push_str("<|audio_start|><|audio_pad|><|audio_end|>"),
                            other => return Err(format!("Unexpected content part type '{}'", other)),
                        }
                    }
                    _ => return Err("Unexpected non-string/object content part".to_string()),
                }
            }
            Ok(())
        }
        other => {
            out.push_str(&other.to_json_python());
            Ok(())
        }
    }
}

fn render_reasoning(reasoning: Option<&Json>) -> String {
    let Some(r) = reasoning else {
        return String::new();
    };
    match r {
        Json::Null => String::new(),
        Json::Str(s) => s.clone(),
        Json::Array(items) => {
            let mut out = String::new();
            for item in items {
                match item {
                    Json::Str(s) => out.push_str(s),
                    Json::Object(_) => {
                        let ty = item.get_opt("type");
                        let is_text = match ty {
                            None | Some(Json::Null) => true,
                            Some(Json::Str(s)) if s == "text" => true,
                            _ => false,
                        };
                        if is_text {
                            if let Some(Json::Str(t)) = item.get_opt("text") {
                                out.push_str(t);
                            }
                        } else {
                            out.push_str(&item.to_json_python());
                        }
                    }
                    other => out.push_str(&other.to_json_python()),
                }
            }
            out
        }
        other => other.to_json_python(),
    }
}

pub(crate) fn render_tools(tools: &[Json], out: &mut String) -> Result<(), String> {
    out.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for tool in tools {
        let Json::Object(_) = tool else {
            return Err("Unexpected tool spec: expected object".to_string());
        };
        let is_fn_wrapped = tool.get_opt("type").and_then(|v| v.as_str().ok()) == Some("function")
            && tool.get_opt("function").is_some();
        if is_fn_wrapped {
            out.push_str(&tool.to_json_python());
        } else if let Some(fn_val) = tool.get_opt("function") {
            let wrapped = Json::obj(vec![
                ("type", Json::Str("function".to_string())),
                ("function", fn_val.clone()),
            ]);
            out.push_str(&wrapped.to_json_python());
        } else {
            let wrapped = Json::obj(vec![
                ("type", Json::Str("function".to_string())),
                ("function", tool.clone()),
            ]);
            out.push_str(&wrapped.to_json_python());
        }
        out.push('\n');
    }
    out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    Ok(())
}

pub(crate) fn render_tool_calls(tool_calls: &[Json], out: &mut String) -> Result<(), String> {
    for tc in tool_calls {
        let (name, args) = if let Some(fn_obj @ Json::Object(_)) = tc.get_opt("function") {
            let nm = fn_obj.get_opt("name").and_then(|v| v.as_str().ok()).unwrap_or("");
            (nm, fn_obj.get_opt("arguments"))
        } else {
            let nm = tc.get_opt("name").and_then(|v| v.as_str().ok()).unwrap_or("");
            (nm, tc.get_opt("arguments"))
        };
        out.push_str("<tool_call>\n<function=");
        out.push_str(name);
        out.push_str(">\n");
        match args {
            Some(Json::Object(kvs)) => {
                for (k, v) in kvs {
                    out.push_str("<parameter=");
                    out.push_str(k);
                    out.push_str(">\n");
                    match v {
                        Json::Str(s) => out.push_str(s),
                        other => out.push_str(&other.to_json_python()),
                    }
                    out.push_str("\n</parameter>\n");
                }
            }
            None | Some(Json::Null) => {}
            Some(Json::Str(s)) if s.trim().is_empty() => {}
            _ => return Err("Unexpected tool_call argument type (expected object)".to_string()),
        }
        out.push_str("</function>\n</tool_call>");
    }
    Ok(())
}

fn reorder_tool_results(messages: &[Json]) -> Vec<Json> {
    let mut result: Vec<Json> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, Json)> = Vec::new();
    let mut unresolved = false;

    let flush_pending = |pending: &mut Vec<(Option<usize>, Json)>, unresolved: &mut bool, result: &mut Vec<Json>| {
        if !pending.is_empty() {
            if !*unresolved {
                pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
            }
            for (_, m) in pending.drain(..) {
                result.push(m);
            }
            *unresolved = false;
        }
    };

    for msg in messages {
        let role = msg.get_opt("role").and_then(|v| v.as_str().ok()).unwrap_or("");
        if role != "tool" {
            flush_pending(&mut pending, &mut unresolved, &mut result);
            if role == "assistant" {
                call_ids.clear();
                if let Some(Json::Array(tcs)) = msg.get_opt("tool_calls") {
                    for tc in tcs {
                        if let Some(idv) = tc.get_opt("id") {
                            if !idv.is_null() {
                                let s = match idv {
                                    Json::Str(s) => s.clone(),
                                    other => other.to_json_compact(),
                                };
                                call_ids.push(s);
                            }
                        }
                    }
                }
            }
            result.push(msg.clone());
        } else {
            match msg.get_opt("content") {
                Some(Json::Array(parts)) => {
                    for part in parts {
                        match part {
                            Json::Str(_) => {}
                            Json::Object(_) if part.get_opt("type").and_then(|v| v.as_str().ok()) == Some("text") => {}
                            _ => unresolved = true,
                        }
                    }
                }
                None | Some(Json::Null) | Some(Json::Str(_)) => {}
                _ => unresolved = true,
            }
            let cid_str = msg.get_opt("tool_call_id").and_then(|v| {
                if v.is_null() {
                    None
                } else if let Json::Str(s) = v {
                    Some(s.clone())
                } else {
                    Some(v.to_json_compact())
                }
            });
            let pos = cid_str
                .as_ref()
                .and_then(|cid| call_ids.iter().position(|c| c == cid));
            if pos.is_none() {
                unresolved = true;
            }
            pending.push((pos, msg.clone()));
        }
    }
    flush_pending(&mut pending, &mut unresolved, &mut result);
    result
}

/// Render Qwen4's exact GGUF chat template (byte-for-byte match with `server.py:compile_chat_template`).
pub fn render_qwen4_chat_template(
    norm_messages: &[Json],
    tools: &[Json],
    add_generation_prompt: bool,
    reasoning_effort: Option<&str>,
    enable_thinking: Option<bool>,
    preserve_thinking: Option<bool>,
) -> Result<String, String> {
    if let Some(re) = reasoning_effort {
        if !matches!(re, "xhigh" | "high" | "low" | "off") {
            return Err(format!("Unexpected reasoning effort '{}'", re));
        }
    }
    let effort = match enable_thinking {
        None => reasoning_effort.unwrap_or("high"),
        Some(true) => {
            if reasoning_effort == Some("off") {
                return Err("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off".to_string());
            }
            reasoning_effort.unwrap_or("high")
        }
        Some(false) => {
            if let Some(re) = reasoning_effort {
                if re != "off" {
                    return Err(format!("Conflicting thinking settings: enable_thinking=false with reasoning_effort={}", re));
                }
            }
            "off"
        }
    };
    let preserve = preserve_thinking.unwrap_or(true);

    let mut out = String::with_capacity(4096);
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(effort);
    out.push('.');
    if !tools.is_empty() {
        out.push_str("\n\n");
        render_tools(tools, &mut out)?;
    }
    out.push_str("<|im_end|>\n");

    let ordered = reorder_tool_results(norm_messages);
    let last_user: isize = if !preserve {
        ordered
            .iter()
            .enumerate()
            .filter_map(|(i, m)| {
                if m.get_opt("role").and_then(|v| v.as_str().ok()) == Some("user") {
                    Some(i as isize)
                } else {
                    None
                }
            })
            .last()
            .unwrap_or(-1)
    } else {
        -1
    };

    for (idx, msg) in ordered.iter().enumerate() {
        let raw_role = msg.get_opt("role").and_then(|v| v.as_str().ok()).unwrap_or("");
        let role = if raw_role == "developer" { "system" } else { raw_role };
        match role {
            "system" | "user" => {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                render_content(msg.get_opt("content"), &mut out)?;
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let reasoning_raw = if !preserve && (idx as isize) < last_user {
                    String::new()
                } else if let Some(rc) = msg.get_opt("reasoning_content") {
                    render_reasoning(Some(rc))
                } else if let Some(r) = msg.get_opt("reasoning") {
                    render_reasoning(Some(r))
                } else {
                    String::new()
                };
                let reasoning = reasoning_raw.trim();
                let mut content_buf = String::new();
                render_content(msg.get_opt("content"), &mut content_buf)?;
                let content = content_buf.trim();

                out.push_str("<|im_start|>assistant\n<think>");
                out.push_str(reasoning);
                out.push_str("</think>");
                out.push_str(content);
                if let Some(Json::Array(tcs)) = msg.get_opt("tool_calls") {
                    if !tcs.is_empty() {
                        render_tool_calls(tcs, &mut out)?;
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>tool\n");
                render_content(msg.get_opt("content"), &mut out)?;
                out.push_str("\n<|im_end|>\n");
            }
            other => return Err(format!("Unexpected message role '{}'", other)),
        }
    }

    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if effort == "off" {
            out.push_str("</think>");
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Qwen4 XML Tool Call Parser + Schema-Aware Type Coercion
// ---------------------------------------------------------------------------

pub type ToolParamTypes = HashMap<String, HashMap<String, String>>;

pub fn build_tool_param_types(tools: &[Json]) -> ToolParamTypes {
    let mut map = HashMap::new();
    for tool in tools {
        let fn_obj = match tool.get_opt("function") {
            Some(f @ Json::Object(_)) => f,
            _ => tool,
        };
        let Some(name) = fn_obj.get_opt("name").and_then(|v| v.as_str().ok()) else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let mut ptypes = HashMap::new();
        if let Some(Json::Object(props)) = fn_obj
            .get_opt("parameters")
            .and_then(|p| p.get_opt("properties"))
        {
            for (pname, pspec) in props {
                if let Some(tv) = pspec.get_opt("type") {
                    match tv {
                        Json::Str(t) => {
                            ptypes.insert(pname.clone(), t.clone());
                        }
                        Json::Array(arr) => {
                            let non_null: Vec<&str> = arr
                                .iter()
                                .filter_map(|x| x.as_str().ok())
                                .filter(|&s| s != "null")
                                .collect();
                            if non_null.len() == 1 {
                                ptypes.insert(pname.clone(), non_null[0].to_string());
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        map.insert(name.to_string(), ptypes);
    }
    map
}

/// Parse a single Qwen4 `<tool_call>...</tool_call>` inner body into `(fn_name, Json::Object(args))`.
/// Supports native XML `<function=...><parameter=...>...</parameter></function>` AND JSON fallback.
pub fn parse_qwen4_tool_call(body: &str, tool_param_types: &ToolParamTypes) -> Option<(String, Json)> {
    let text = body.trim();
    if text.is_empty() {
        return None;
    }

    // 1. Native Qwen4 XML `<function=NAME> ... </function>`
    if let Some(fstart) = text.find("<function=") {
        let after_eq = &text[fstart + "<function=".len()..];
        if let Some(gt) = after_eq.find('>') {
            let fn_name = after_eq[..gt].trim();
            if !fn_name.is_empty() && !fn_name.contains('\n') {
                let body_after = &after_eq[gt + 1..];
                let inner = match body_after.find("</function>") {
                    Some(end_i) => &body_after[..end_i],
                    None => body_after,
                };
                let ptypes = tool_param_types.get(fn_name);
                let mut args: Vec<(String, Json)> = Vec::new();
                let mut cur = inner;
                while let Some(pstart) = cur.find("<parameter=") {
                    let after_p = &cur[pstart + "<parameter=".len()..];
                    let Some(pgt) = after_p.find('>') else { break };
                    let pname = after_p[..pgt].trim();
                    let val_start = &after_p[pgt + 1..];
                    let Some(pend) = val_start.find("</parameter>") else { break };
                    let mut raw_val = &val_start[..pend];
                    if let Some(stripped) = raw_val.strip_prefix('\n') {
                        raw_val = stripped;
                    }
                    if let Some(stripped) = raw_val.strip_suffix('\n') {
                        raw_val = stripped;
                    }
                    let expected = ptypes.and_then(|m| m.get(pname)).map(|s| s.as_str());
                    let val_json = match expected {
                        Some("string") => Json::Str(raw_val.to_string()),
                        Some("integer" | "number" | "boolean" | "array" | "object") => {
                            json::parse(raw_val.trim()).unwrap_or_else(|_| Json::Str(raw_val.to_string()))
                        }
                        _ => Json::Str(raw_val.to_string()),
                    };
                    if let Some(ex) = args.iter_mut().find(|(k, _)| k == pname) {
                        ex.1 = val_json;
                    } else {
                        args.push((pname.to_string(), val_json));
                    }
                    cur = &val_start[pend + "</parameter>".len()..];
                }
                return Some((fn_name.to_string(), Json::Object(args)));
            }
        }
    }

    // 2. Fallback JSON `{"name": "...", "arguments": {...}}`
    if let Ok(obj @ Json::Object(_)) = json::parse(text) {
        if let Some(name) = obj.get_opt("name").and_then(|v| v.as_str().ok()) {
            let raw_args = obj
                .get_opt("arguments")
                .or_else(|| obj.get_opt("args"))
                .cloned()
                .unwrap_or_else(|| Json::Object(Vec::new()));
            let args = match raw_args {
                Json::Str(s) => {
                    let st = s.trim();
                    if st.is_empty() {
                        Json::Object(Vec::new())
                    } else {
                        match json::parse(st) {
                            Ok(o @ Json::Object(_)) => o,
                            Ok(v) => Json::obj(vec![("value", v)]),
                            Err(_) => Json::obj(vec![("raw", Json::Str(s))]),
                        }
                    }
                }
                o @ Json::Object(_) => o,
                other => Json::obj(vec![("value", other)]),
            };
            return Some((name.to_string(), args));
        }
    }

    None
}

// ---------------------------------------------------------------------------
// Incremental Streaming Parser (`<think>`, prose, `<tool_call>`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Think,
    Content,
    Tool,
}

fn partial_tag_suffix_len(text: &str, tags: &[&str]) -> usize {
    if text.is_empty() || !text.contains('<') {
        return 0;
    }
    let mut max_hold = 0usize;
    for &tag in tags {
        let upper = text.len().min(tag.len().saturating_sub(1));
        for n in (1..=upper).rev() {
            if tag.is_char_boundary(n) && text.ends_with(&tag[..n]) {
                if n > max_hold {
                    max_hold = n;
                }
                break;
            }
        }
    }
    max_hold
}

pub struct Qwen4StreamParser {
    state: ParserState,
    buf: String,
    tool_buf: String,
    suppress_leading_ws: bool,
    call_prefix: String,
    tool_param_types: ToolParamTypes,
    pub thinking: String,
    pub content: String,
    pub calls: Vec<Json>,
}

impl Qwen4StreamParser {
    pub fn new(start_in_think: bool, call_prefix: String, tool_param_types: ToolParamTypes) -> Self {
        Self {
            state: if start_in_think { ParserState::Think } else { ParserState::Content },
            buf: String::new(),
            tool_buf: String::new(),
            suppress_leading_ws: false,
            call_prefix,
            tool_param_types,
            thinking: String::new(),
            content: String::new(),
            calls: Vec::new(),
        }
    }

    pub fn feed(&mut self, piece: &str) -> Vec<Json> {
        if piece.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(piece);
        self.drain(false)
    }

    pub fn finish(&mut self) -> Vec<Json> {
        self.drain(true)
    }

    fn emit_content(&mut self, text: &str, deltas: &mut Vec<Json>) {
        if text.is_empty() {
            return;
        }
        let mut emit_s = text;
        if self.suppress_leading_ws {
            let stripped = text.trim_start_matches([' ', '\t', '\r', '\n']);
            if stripped.is_empty() {
                return;
            }
            self.suppress_leading_ws = false;
            emit_s = stripped;
        }
        self.content.push_str(emit_s);
        deltas.push(Json::obj(vec![("content", Json::Str(emit_s.to_string()))]));
    }

    fn drain(&mut self, final_flush: bool) -> Vec<Json> {
        const THINK_TAGS: &[&str] = &["</think>"];
        const CONTENT_TAGS: &[&str] = &["<tool_call>", "<think>"];
        const TOOL_TAGS: &[&str] = &["</tool_call>"];

        let mut deltas = Vec::new();
        while !self.buf.is_empty() {
            match self.state {
                ParserState::Think => {
                    if let Some(idx) = self.buf.find("</think>") {
                        let before = self.buf[..idx].to_string();
                        self.buf.drain(..idx + "</think>".len());
                        if !before.is_empty() {
                            self.thinking.push_str(&before);
                            deltas.push(Json::obj(vec![("reasoning_content", Json::Str(before))]));
                        }
                        self.state = ParserState::Content;
                        self.suppress_leading_ws = true;
                        continue;
                    }
                    let hold = if final_flush { 0 } else { partial_tag_suffix_len(&self.buf, THINK_TAGS) };
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let chunk = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        self.thinking.push_str(&chunk);
                        deltas.push(Json::obj(vec![("reasoning_content", Json::Str(chunk))]));
                    }
                    break;
                }
                ParserState::Content => {
                    let idx_tc = self.buf.find("<tool_call>");
                    let idx_th = self.buf.find("<think>");
                    let earliest = match (idx_tc, idx_th) {
                        (Some(a), Some(b)) => if a <= b { Some((a, "<tool_call>")) } else { Some((b, "<think>")) },
                        (Some(a), None) => Some((a, "<tool_call>")),
                        (None, Some(b)) => Some((b, "<think>")),
                        (None, None) => None,
                    };
                    if let Some((idx, tag)) = earliest {
                        let before = self.buf[..idx].to_string();
                        self.buf.drain(..idx + tag.len());
                        if !before.is_empty() {
                            self.emit_content(&before, &mut deltas);
                        }
                        if tag == "<tool_call>" {
                            self.state = ParserState::Tool;
                            self.tool_buf.clear();
                        } else {
                            self.state = ParserState::Think;
                        }
                        continue;
                    }
                    let hold = if final_flush { 0 } else { partial_tag_suffix_len(&self.buf, CONTENT_TAGS) };
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let chunk = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        self.emit_content(&chunk, &mut deltas);
                    }
                    break;
                }
                ParserState::Tool => {
                    if let Some(idx) = self.buf.find("</tool_call>") {
                        self.tool_buf.push_str(&self.buf[..idx]);
                        self.buf.drain(..idx + "</tool_call>".len());
                        if let Some((fn_name, args_obj)) = parse_qwen4_tool_call(&self.tool_buf, &self.tool_param_types) {
                            let ix = self.calls.len();
                            let call_id = format!("{}{}", self.call_prefix, ix);
                            let args_json = args_obj.to_json_python();
                            let call = Json::obj(vec![
                                ("id", Json::Str(call_id.clone())),
                                ("type", Json::Str("function".to_string())),
                                (
                                    "function",
                                    Json::obj(vec![
                                        ("name", Json::Str(fn_name.clone())),
                                        ("arguments", Json::Str(args_json.clone())),
                                    ]),
                                ),
                            ]);
                            let delta_call = Json::obj(vec![
                                ("index", Json::Int(ix as i64)),
                                ("id", Json::Str(call_id)),
                                ("type", Json::Str("function".to_string())),
                                (
                                    "function",
                                    Json::obj(vec![
                                        ("name", Json::Str(fn_name)),
                                        ("arguments", Json::Str(args_json)),
                                    ]),
                                ),
                            ]);
                            self.calls.push(call);
                            deltas.push(Json::obj(vec![("tool_calls", Json::Array(vec![delta_call]))]));
                        } else {
                            let raw_fb = format!("<tool_call>{}</tool_call>", self.tool_buf);
                            self.suppress_leading_ws = false;
                            self.emit_content(&raw_fb, &mut deltas);
                        }
                        self.tool_buf.clear();
                        self.state = ParserState::Content;
                        self.suppress_leading_ws = true;
                        continue;
                    }
                    if final_flush {
                        self.tool_buf.push_str(&self.buf);
                        self.buf.clear();
                        if !self.tool_buf.is_empty() {
                            let raw_fb = format!("<tool_call>{}", self.tool_buf);
                            self.tool_buf.clear();
                            self.suppress_leading_ws = false;
                            self.emit_content(&raw_fb, &mut deltas);
                        }
                        break;
                    }
                    let hold = partial_tag_suffix_len(&self.buf, TOOL_TAGS);
                    let take = self.buf.len() - hold;
                    if take > 0 {
                        self.tool_buf.push_str(&self.buf[..take]);
                        self.buf.drain(..take);
                    }
                    break;
                }
            }
        }
        deltas
    }

    /// While streaming the first `<tool_call><function=exec><parameter=code>...</parameter>`,
    /// returns `(call_id, safe_code_prefix)` so callers can stream raw Python code deltas live
    /// without waiting for `</tool_call>`.
    pub fn peek_live_exec_code(&self) -> Option<(String, &str)> {
        if self.state != ParserState::Tool || !self.calls.is_empty() {
            return None;
        }
        let fn_idx = self.tool_buf.find("<function=")?;
        let after_fn = &self.tool_buf[fn_idx + "<function=".len()..];
        let fn_gt = after_fn.find('>')?;
        if after_fn[..fn_gt].trim() != "exec" {
            return None;
        }
        let body = &after_fn[fn_gt + 1..];
        let p_idx = body.find("<parameter=code>")?;
        let mut after_p = &body[p_idx + "<parameter=code>".len()..];
        if after_p.is_empty() {
            return None; // Wait to see whether a leading '\n' follows `<parameter=code>`.
        }
        if let Some(stripped) = after_p.strip_prefix('\n') {
            after_p = stripped;
        }
        let safe = if let Some(end_idx) = after_p.find("</parameter>") {
            let mut slice = &after_p[..end_idx];
            if let Some(stripped) = slice.strip_suffix('\n') {
                slice = stripped;
            }
            slice
        } else {
            // Hold back any suffix that might start `</parameter>` or a trailing `\n` before it.
            let mut hold = partial_tag_suffix_len(after_p, &["</parameter>"]);
            let rem = &after_p[..after_p.len() - hold];
            if rem.ends_with('\n') {
                hold += 1;
            }
            &after_p[..after_p.len() - hold]
        };
        let call_id = format!("{}0", self.call_prefix);
        Some((call_id, safe))
    }

    pub fn assistant_message(&self) -> Json {
        let mut entries = vec![
            ("role".to_string(), Json::Str("assistant".to_string())),
            (
                "content".to_string(),
                if self.content.is_empty() { Json::Null } else { Json::Str(self.content.clone()) },
            ),
        ];
        if !self.thinking.is_empty() {
            entries.push(("reasoning_content".to_string(), Json::Str(self.thinking.clone())));
        }
        if !self.calls.is_empty() {
            entries.push(("tool_calls".to_string(), Json::Array(self.calls.clone())));
        }
        Json::Object(entries)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;

    #[test]
    fn test_stream_parser_think_prose_and_xml_tool_call() {
        let tools_json = json::parse(
            r#"[{"type":"function","function":{"name":"shell","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}}}}}]"#,
        )
        .unwrap();
        let ptypes = build_tool_param_types(tools_json.as_arr().unwrap());
        let mut p = Qwen4StreamParser::new(true, "call_test_".to_string(), ptypes);
        let full = "Let me check files.\n</think>\n\nSure!<tool_call>\n<function=shell>\n<parameter=command>\nls -la\n</parameter>\n<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>";
        // Feed 1 char at a time to stress-test partial tag boundary holding!
        let mut deltas = Vec::new();
        for ch in full.chars() {
            let mut s = String::new();
            s.push(ch);
            deltas.extend(p.feed(&s));
        }
        deltas.extend(p.finish());
        assert_eq!(p.thinking, "Let me check files.\n");
        assert_eq!(p.content, "Sure!");
        assert_eq!(p.calls.len(), 1);
        let fn_obj = p.calls[0].get("function").unwrap();
        assert_eq!(fn_obj.get("name").unwrap().as_str().unwrap(), "shell");
        let parsed_args = json::parse(fn_obj.get("arguments").unwrap().as_str().unwrap()).unwrap();
        assert_eq!(parsed_args.get("command").unwrap().as_str().unwrap(), "ls -la");
        assert_eq!(parsed_args.get("timeout").unwrap().as_i64().unwrap(), 30);
    }

    #[test]
    fn test_tau_trace_chat_template_and_tokenizer_exact_parity() {
        let trace_p = Path::new("/home/user/tau_trace_dflash.jsonl");
        let gguf_p = Path::new("/home/user/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf");
        if !trace_p.exists() || !gguf_p.exists() {
            return;
        }
        let tok = crate::tokenizer::Qwen4Tokenizer::from_gguf(gguf_p).unwrap();
        let raw_lines = fs::read_to_string(trace_p).unwrap();
        let lines: Vec<&str> = raw_lines.lines().collect();

        let all22_p = Path::new("/tmp/tau_all22_ref.json");
        if all22_p.exists() {
            let ref_arr = json::parse(&fs::read_to_string(all22_p).unwrap()).unwrap();
            let refs = ref_arr.as_arr().unwrap();
            let mut total_toks = 0usize;
            for item in refs {
                let idx = item.get("turn").unwrap().as_u64().unwrap() as usize;
                let expected = item.get("prompt").unwrap().as_str().unwrap();
                let exp_ids: Vec<u32> = item
                    .get("ids")
                    .unwrap()
                    .as_arr()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();

                let rec = json::parse(lines[idx]).unwrap();
                let body = rec.get_opt("body").unwrap_or(&rec);
                let msgs = normalize_messages(body.get("messages").unwrap().as_arr().unwrap());
                let tools = body.get_opt("tools").and_then(|t| t.as_arr().ok()).unwrap_or(&[]);
                let rendered = render_qwen4_chat_template(&msgs, tools, true, None, None, None).unwrap();

                if rendered != expected {
                    let diff_at = rendered
                        .bytes()
                        .zip(expected.bytes())
                        .position(|(a, b)| a != b)
                        .unwrap_or(rendered.len().min(expected.len()));
                    let mut lo = diff_at.saturating_sub(40);
                    while lo > 0 && (!rendered.is_char_boundary(lo) || !expected.is_char_boundary(lo)) { lo -= 1; }
                    let mut r_hi = (diff_at + 60).min(rendered.len());
                    while r_hi < rendered.len() && !rendered.is_char_boundary(r_hi) { r_hi += 1; }
                    let mut e_hi = (diff_at + 60).min(expected.len());
                    while e_hi < expected.len() && !expected.is_char_boundary(e_hi) { e_hi += 1; }
                    panic!(
                        "turn {} chat_template mismatch at byte {} (rust len={} vs py len={}):\n  rust={:?}\n  py  ={:?}",
                        idx, diff_at, rendered.len(), expected.len(),
                        &rendered[lo..r_hi], &expected[lo..e_hi]
                    );
                }

                let ids = tok.encode(&rendered).unwrap();
                if ids != exp_ids {
                    let diff_at = ids
                        .iter()
                        .zip(exp_ids.iter())
                        .position(|(a, b)| a != b)
                        .unwrap_or(ids.len().min(exp_ids.len()));
                    let lo = diff_at.saturating_sub(4);
                    let r_hi = (diff_at + 8).min(ids.len());
                    let e_hi = (diff_at + 8).min(exp_ids.len());
                    panic!(
                        "turn {} BPE token mismatch at idx {} (rust len={} vs py len={}):\n  rust={:?} ({:?})\n  py  ={:?} ({:?})",
                        idx, diff_at, ids.len(), exp_ids.len(),
                        &ids[lo..r_hi], tok.decode(&ids[lo..r_hi]),
                        &exp_ids[lo..e_hi], tok.decode(&exp_ids[lo..e_hi]),
                    );
                }
                total_toks += ids.len();
            }
            eprintln!(
                "[PARITY OK] ALL {} tau turns (up to {} chars / {} tokens, {} total tokens checked) match Python server.py 100.00% BYTE-FOR-BYTE & TOKEN-FOR-TOKEN!",
                refs.len(),
                refs.last().unwrap().get("prompt").unwrap().as_str().unwrap().len(),
                refs.last().unwrap().get("ids").unwrap().as_arr().unwrap().len(),
                total_toks
            );
            return;
        }

        // Fallback to turns 0..2 if /tmp/tau_all22_ref.json is absent
        for (idx, line) in lines.iter().take(2).enumerate() {
            let rec = json::parse(line).unwrap();
            let body = rec.get_opt("body").unwrap_or(&rec);
            let msgs = normalize_messages(body.get("messages").unwrap().as_arr().unwrap());
            let tools = body.get_opt("tools").and_then(|t| t.as_arr().ok()).unwrap_or(&[]);
            let rendered = render_qwen4_chat_template(&msgs, tools, true, None, None, None).unwrap();
            let golden_txt_p = format!("/tmp/tau_turn{}_prompt.txt", idx);
            if Path::new(&golden_txt_p).exists() {
                assert_eq!(rendered, fs::read_to_string(&golden_txt_p).unwrap());
            }
        }
    }
}
