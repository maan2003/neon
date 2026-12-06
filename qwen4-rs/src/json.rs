//! Minimal, zero-dependency, insertion-order-preserving JSON parser & serializer
//! for AOT manifests, Qwen4 chat templates (`<tools>`), and OpenAI `/v1/chat/completions`.

#![allow(dead_code)]

use std::fmt::Write as _;

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<Json>),
    /// Insertion-order preserving key-value pairs (matches Python dict order for `tojson`!).
    Object(Vec<(String, Json)>),
}

impl Json {
    pub fn obj(entries: Vec<(&str, Json)>) -> Self {
        Json::Object(entries.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }

    pub fn as_obj(&self) -> Result<&[(String, Json)], String> {
        match self {
            Json::Object(m) => Ok(m.as_slice()),
            _ => Err(format!("expected JSON object, got {:?}", self)),
        }
    }

    pub fn as_obj_mut(&mut self) -> Result<&mut Vec<(String, Json)>, String> {
        match self {
            Json::Object(m) => Ok(m),
            _ => Err(format!("expected JSON object, got {:?}", self)),
        }
    }

    pub fn as_arr(&self) -> Result<&[Json], String> {
        match self {
            Json::Array(a) => Ok(a),
            _ => Err(format!("expected JSON array, got {:?}", self)),
        }
    }

    pub fn as_str(&self) -> Result<&str, String> {
        match self {
            Json::Str(s) => Ok(s),
            _ => Err(format!("expected JSON string, got {:?}", self)),
        }
    }

    pub fn as_i64(&self) -> Result<i64, String> {
        match self {
            Json::Int(i) => Ok(*i),
            Json::Float(f) => Ok(*f as i64),
            _ => Err(format!("expected JSON int, got {:?}", self)),
        }
    }

    pub fn as_u64(&self) -> Result<u64, String> {
        match self {
            Json::Int(i) if *i >= 0 => Ok(*i as u64),
            Json::Float(f) if *f >= 0.0 => Ok(*f as u64),
            _ => Err(format!("expected JSON non-negative int, got {:?}", self)),
        }
    }

    pub fn as_f64(&self) -> Result<f64, String> {
        match self {
            Json::Float(f) => Ok(*f),
            Json::Int(i) => Ok(*i as f64),
            _ => Err(format!("expected JSON number, got {:?}", self)),
        }
    }

    pub fn as_bool(&self) -> Result<bool, String> {
        match self {
            Json::Bool(b) => Ok(*b),
            _ => Err(format!("expected JSON bool, got {:?}", self)),
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    pub fn get(&self, key: &str) -> Result<&Json, String> {
        self.get_opt(key)
            .ok_or_else(|| format!("missing required JSON field '{}'", key))
    }

    pub fn get_opt(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(m) => m.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn insert_or_replace(&mut self, key: String, val: Json) {
        if let Json::Object(m) = self {
            if let Some(entry) = m.iter_mut().find(|(k, _)| k == &key) {
                entry.1 = val;
            } else {
                m.push((key, val));
            }
        }
    }

    pub fn remove_key(&mut self, key: &str) -> Option<Json> {
        if let Json::Object(m) = self {
            if let Some(idx) = m.iter().position(|(k, _)| k == key) {
                return Some(m.remove(idx).1);
            }
        }
        None
    }

    /// Compact RFC 8259 JSON (no extra spaces).
    pub fn to_json_compact(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out, false, false);
        out
    }

    /// Python `json.dumps(x, ensure_ascii=False)` format (`", "` and `": "`, preserving key order!).
    pub fn to_json_python(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out, true, false);
        out
    }

    /// Deterministic sorted-key JSON (matches Python `json.dumps(x, sort_keys=True, ensure_ascii=False)`).
    pub fn to_json_sorted(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out, true, true);
        out
    }

    fn write_json(&self, out: &mut String, spaced: bool, sort_keys: bool) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(true) => out.push_str("true"),
            Json::Bool(false) => out.push_str("false"),
            Json::Int(i) => {
                let _ = write!(out, "{}", i);
            }
            Json::Float(f) => {
                if !f.is_finite() {
                    out.push_str("null");
                } else {
                    let s = format!("{}", f);
                    out.push_str(&s);
                    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                        out.push_str(".0");
                    }
                }
            }
            Json::Str(s) => write_json_str(out, s),
            Json::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push_str(if spaced { ", " } else { "," });
                    }
                    item.write_json(out, spaced, sort_keys);
                }
                out.push(']');
            }
            Json::Object(entries) => {
                out.push('{');
                if sort_keys {
                    let mut idxs: Vec<usize> = (0..entries.len()).collect();
                    idxs.sort_by(|&a, &b| entries[a].0.cmp(&entries[b].0));
                    for (pos, idx) in idxs.into_iter().enumerate() {
                        if pos > 0 {
                            out.push_str(if spaced { ", " } else { "," });
                        }
                        write_json_str(out, &entries[idx].0);
                        out.push_str(if spaced { ": " } else { ":" });
                        entries[idx].1.write_json(out, spaced, sort_keys);
                    }
                } else {
                    for (pos, (k, v)) in entries.iter().enumerate() {
                        if pos > 0 {
                            out.push_str(if spaced { ", " } else { "," });
                        }
                        write_json_str(out, k);
                        out.push_str(if spaced { ": " } else { ":" });
                        v.write_json(out, spaced, sort_keys);
                    }
                }
                out.push('}');
            }
        }
    }
}

pub fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str) -> Self {
        Self { src: s.as_bytes(), pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() {
            match self.src[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<Json, String> {
        let b = self.peek().ok_or_else(|| "unexpected EOF".to_string())?;
        match b {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(Json::Str),
            b't' => self.expect_bytes(b"true").map(|_| Json::Bool(true)),
            b'f' => self.expect_bytes(b"false").map(|_| Json::Bool(false)),
            b'n' => self.expect_bytes(b"null").map(|_| Json::Null),
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => Err(format!("unexpected byte '{}' at pos {}", b as char, self.pos)),
        }
    }

    fn expect_bytes(&mut self, lit: &[u8]) -> Result<(), String> {
        self.skip_ws();
        if self.src.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("expected {:?} at pos {}", std::str::from_utf8(lit).unwrap_or("?"), self.pos))
        }
    }

    fn parse_obj(&mut self) -> Result<Json, String> {
        self.pos += 1; // '{'
        let mut entries: Vec<(String, Json)> = Vec::new();
        let mut index: Option<std::collections::HashMap<String, usize>> = None;
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Json::Object(entries));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(format!("expected object key string at pos {}", self.pos));
            }
            let k = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at pos {}", self.pos));
            }
            self.pos += 1;
            let v = self.parse_val()?;
            if let Some(ref mut map) = index {
                if let Some(&idx) = map.get(&k) {
                    entries[idx].1 = v;
                } else {
                    let idx = entries.len();
                    map.insert(k.clone(), idx);
                    entries.push((k, v));
                }
            } else if let Some(existing) = entries.iter_mut().find(|(ek, _)| ek == &k) {
                existing.1 = v;
            } else {
                entries.push((k, v));
                if entries.len() == 32 {
                    let mut map = std::collections::HashMap::with_capacity(64);
                    for (idx, (ek, _)) in entries.iter().enumerate() {
                        map.insert(ek.clone(), idx);
                    }
                    index = Some(map);
                }
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                other => return Err(format!("expected ',' or '}}' at pos {}, got {:?}", self.pos, other)),
            }
        }
        Ok(Json::Object(entries))
    }

    fn parse_arr(&mut self) -> Result<Json, String> {
        self.pos += 1; // '['
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Json::Array(arr));
        }
        loop {
            arr.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                other => return Err(format!("expected ',' or ']' at pos {}, got {:?}", self.pos, other)),
            }
        }
        Ok(Json::Array(arr))
    }

    fn parse_u16_hex(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.src.len() {
            return Err("truncated \\u escape".to_string());
        }
        let hex = std::str::from_utf8(&self.src[self.pos..self.pos + 4])
            .map_err(|e| e.to_string())?;
        let cp = u16::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
        self.pos += 4;
        Ok(cp)
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.src.len() {
                    return Err("unterminated escape".to_string());
                }
                let esc = self.src[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let cp = self.parse_u16_hex()?;
                        if (0xD800..=0xDBFF).contains(&cp)
                            && self.pos + 6 <= self.src.len()
                            && self.src[self.pos] == b'\\'
                            && self.src[self.pos + 1] == b'u'
                        {
                            self.pos += 2;
                            let low = self.parse_u16_hex()?;
                            if (0xDC00..=0xDFFF).contains(&low) {
                                let full = 0x10000 + (((cp as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                if let Some(ch) = char::from_u32(full) {
                                    out.push(ch);
                                }
                            }
                        } else if let Some(ch) = char::from_u32(cp as u32) {
                            out.push(ch);
                        }
                    }
                    _ => return Err(format!("unknown escape \\{}", esc as char)),
                }
            } else {
                let start = self.pos - 1;
                while self.pos < self.src.len() && self.src[self.pos] != b'"' && self.src[self.pos] != b'\\' {
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.src[start..self.pos]).map_err(|e| e.to_string())?;
                out.push_str(s);
            }
        }
        Err("unterminated string".to_string())
    }

    fn parse_num(&mut self) -> Result<Json, String> {
        let start = self.pos;
        let mut is_float = false;
        if self.src.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.src.get(self.pos) == Some(&b'.') {
            is_float = true;
            self.pos += 1;
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if matches!(self.src.get(self.pos), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.src.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.src[start..self.pos]).map_err(|e| e.to_string())?;
        if is_float {
            let f: f64 = s.parse().map_err(|e| format!("bad float '{}': {}", s, e))?;
            Ok(Json::Float(f))
        } else if let Ok(i) = s.parse::<i64>() {
            Ok(Json::Int(i))
        } else {
            let f: f64 = s.parse().map_err(|e| format!("bad num '{}': {}", s, e))?;
            Ok(Json::Float(f))
        }
    }
}

pub fn parse(s: &str) -> Result<Json, String> {
    let mut p = Parser::new(s);
    let v = p.parse_val()?;
    if p.peek().is_some() {
        return Err(format!("trailing bytes at pos {}", p.pos));
    }
    Ok(v)
}
