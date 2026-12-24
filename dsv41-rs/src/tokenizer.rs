//! Zero-dependency pure-Rust DeepSeek-V4.1 ByteLevel BPE tokenizer (`tokenizer.json`).
//!
//! Supports:
//! - Loading `tokenizer.json` directly via `crate::json::parse` (`128,000` BPE vocab + `1,283` added tokens)
//! - Exact GPT-2 ByteLevel byte<->unicode mapping
//! - Fast O(1) decoding (`decode_ids`, `StreamDecoder` with safe multibyte UTF-8 buffering)
//! - Pre-tokenized BPE encoding matching DeepSeek-V4.1's `Sequence` pre-tokenizer
//!   (`\p{N}{1,3}`, CJK runs, punctuation/word/whitespace chunks, special tokens)
//! - DeepSeek-V4.1 chat template helper (`encode_chat`)

#![allow(dead_code)]

use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const BOS_TOKEN_ID: u32 = 0;
pub const EOS_TOKEN_ID: u32 = 1;
pub const PAD_TOKEN_ID: u32 = 2;
pub const USER_TOKEN_ID: u32 = 128803;
pub const ASSISTANT_TOKEN_ID: u32 = 128804;
pub const THINK_START_ID: u32 = 128821;
pub const THINK_END_ID: u32 = 128822;

/// Exact GPT-2 `bytes_to_unicode()` table: maps byte `0..=255` -> Unicode char.
fn build_byte_to_char() -> [char; 256] {
    let mut is_direct = [false; 256];
    for b in 33usize..=126 {
        is_direct[b] = true;
    }
    for b in 161usize..=172 {
        is_direct[b] = true;
    }
    for b in 174usize..=255 {
        is_direct[b] = true;
    }
    let mut table = ['\0'; 256];
    let mut extra: u32 = 256;
    for b in 0usize..256 {
        if is_direct[b] {
            table[b] = char::from_u32(b as u32).unwrap();
        } else {
            table[b] = char::from_u32(extra).unwrap();
            extra += 1;
        }
    }
    table
}

fn build_char_to_byte(b2c: &[char; 256]) -> HashMap<char, u8> {
    let mut m = HashMap::with_capacity(256);
    for (b, &ch) in b2c.iter().enumerate() {
        m.insert(ch, b as u8);
    }
    m
}

fn is_cjk(ch: char) -> bool {
    let u = ch as u32;
    (0x4E00..=0x9FA5).contains(&u)
        || (0x3040..=0x309F).contains(&u)
        || (0x30A0..=0x30FF).contains(&u)
}

fn is_punct_or_symbol(ch: char) -> bool {
    if ch.is_ascii_punctuation() {
        return true;
    }
    // Broad non-ASCII punctuation / symbol check (anything not alphanumeric, whitespace, or control)
    !ch.is_alphanumeric() && !ch.is_whitespace() && !ch.is_control()
}

fn is_letter(ch: char) -> bool {
    ch.is_alphabetic()
}

/// Split a non-special text segment following DeepSeek-V4.1's Sequence pre-tokenizer:
///   1) `\p{N}{1,3}` (digits in chunks of 1..=3)
///   2) `[一-龥\u3040-ゟ゠-ヿ]+` (CJK/Japanese runs)
///   3) `[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn pretokenize_plain(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    // Pass 1: isolate `\p{N}{1,3}`
    let mut pass1: Vec<(&str, bool)> = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut plain_start = 0;
    while i < text.len() {
        let ch = text[i..].chars().next().unwrap();
        let clen = ch.len_utf8();
        if ch.is_numeric() {
            if i > plain_start {
                pass1.push((&text[plain_start..i], false));
            }
            let d_start = i;
            let mut count = 0;
            while i < text.len() && count < 3 {
                let d = text[i..].chars().next().unwrap();
                if !d.is_numeric() {
                    break;
                }
                i += d.len_utf8();
                count += 1;
            }
            pass1.push((&text[d_start..i], true));
            plain_start = i;
        } else {
            i += clen;
        }
    }
    if plain_start < text.len() {
        pass1.push((&text[plain_start..], false));
    }
    let _ = bytes;

    // Pass 2: isolate CJK runs on non-isolated segments
    let mut pass2: Vec<(&str, bool)> = Vec::new();
    for (seg, isolated) in pass1 {
        if isolated {
            pass2.push((seg, true));
            continue;
        }
        let mut idx = 0;
        let mut pstart = 0;
        while idx < seg.len() {
            let ch = seg[idx..].chars().next().unwrap();
            let clen = ch.len_utf8();
            if is_cjk(ch) {
                if idx > pstart {
                    pass2.push((&seg[pstart..idx], false));
                }
                let cstart = idx;
                while idx < seg.len() {
                    let c2 = seg[idx..].chars().next().unwrap();
                    if !is_cjk(c2) {
                        break;
                    }
                    idx += c2.len_utf8();
                }
                pass2.push((&seg[cstart..idx], true));
                pstart = idx;
            } else {
                idx += clen;
            }
        }
        if pstart < seg.len() {
            pass2.push((&seg[pstart..], false));
        }
    }

    // Pass 3: DeepSeek word/punct/ws regex on non-isolated segments
    for (seg, isolated) in pass2 {
        if isolated {
            out.push(seg);
            continue;
        }
        let chars: Vec<(usize, char)> = seg.char_indices().collect();
        let n = chars.len();
        let mut p = 0;
        while p < n {
            let start_byte = chars[p].0;
            let ch = chars[p].1;

            // Alt 1: ASCII punctuation followed by 1+ ASCII letters (e.g. ".py", "'s", "/src")
            if ch.is_ascii_punctuation() && p + 1 < n && chars[p + 1].1.is_ascii_alphabetic() {
                let mut q = p + 1;
                while q < n && chars[q].1.is_ascii_alphabetic() {
                    q += 1;
                }
                let end_byte = if q < n { chars[q].0 } else { seg.len() };
                out.push(&seg[start_byte..end_byte]);
                p = q;
                continue;
            }

            // Alt 2: optional non-(CR/LF/letter/punct/symbol) prefix + 1+ letters
            let valid_word_prefix =
                ch != '\r' && ch != '\n' && !is_letter(ch) && !is_punct_or_symbol(ch);
            if is_letter(ch) {
                let mut q = p + 1;
                while q < n && is_letter(chars[q].1) {
                    q += 1;
                }
                let end_byte = if q < n { chars[q].0 } else { seg.len() };
                out.push(&seg[start_byte..end_byte]);
                p = q;
                continue;
            }
            if valid_word_prefix && p + 1 < n && is_letter(chars[p + 1].1) {
                let mut q = p + 2;
                while q < n && is_letter(chars[q].1) {
                    q += 1;
                }
                let end_byte = if q < n { chars[q].0 } else { seg.len() };
                out.push(&seg[start_byte..end_byte]);
                p = q;
                continue;
            }

            // Alt 3: optional ' ' + 1+ punct/symbol + 0+ CR/LF
            if is_punct_or_symbol(ch)
                || (ch == ' ' && p + 1 < n && is_punct_or_symbol(chars[p + 1].1))
            {
                let mut q = if ch == ' ' { p + 2 } else { p + 1 };
                while q < n && is_punct_or_symbol(chars[q].1) {
                    q += 1;
                }
                while q < n && matches!(chars[q].1, '\r' | '\n') {
                    q += 1;
                }
                let end_byte = if q < n { chars[q].0 } else { seg.len() };
                out.push(&seg[start_byte..end_byte]);
                p = q;
                continue;
            }

            // Alt 4/5/6: whitespace (\s*[\r\n]+ | \s+(?!\S) | \s+)
            if ch.is_whitespace() {
                let mut q = p;
                let mut last_nl: Option<usize> = None;
                while q < n && chars[q].1.is_whitespace() {
                    if matches!(chars[q].1, '\r' | '\n') {
                        last_nl = Some(q + 1);
                    }
                    q += 1;
                }
                let stop = if let Some(nl_end) = last_nl {
                    nl_end
                } else if q < n && q > p + 1 {
                    // \s+(?!\S): leave the final whitespace char to attach to the next word/punct
                    q - 1
                } else {
                    q
                };
                let end_byte = if stop < n { chars[stop].0 } else { seg.len() };
                out.push(&seg[start_byte..end_byte]);
                p = stop;
                continue;
            }

            // Fallback: single char
            let end_byte = if p + 1 < n { chars[p + 1].0 } else { seg.len() };
            out.push(&seg[start_byte..end_byte]);
            p += 1;
        }
    }

    out
}

pub struct Dsv41Tokenizer {
    vocab_size: usize,
    id_to_bytes: Vec<Vec<u8>>,
    id_to_special: Vec<Option<String>>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>, // sorted longest-first for greedy matching
    byte_to_char: [char; 256],
}

impl Dsv41Tokenizer {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed to read tokenizer '{}': {}", path.display(), e))?;
        let root = crate::json::parse(&raw)
            .map_err(|e| format!("failed to parse tokenizer JSON '{}': {}", path.display(), e))?;

        let b2c = build_byte_to_char();
        let c2b = build_char_to_byte(&b2c);

        let model = root.get("model")?;
        let vocab_obj = model.get("vocab")?.as_obj()?;
        let merges_arr = model.get("merges")?.as_arr()?;
        let added_arr = root
            .get_opt("added_tokens")
            .and_then(|v| v.as_arr().ok())
            .unwrap_or(&[]);

        let mut max_id: usize = 0;
        for (_, v) in vocab_obj {
            max_id = max_id.max(v.as_u64()? as usize);
        }
        for item in added_arr {
            max_id = max_id.max(item.get("id")?.as_u64()? as usize);
        }
        let vocab_size = max_id + 1;

        let mut id_to_bytes = vec![Vec::new(); vocab_size];
        let mut id_to_special: Vec<Option<String>> = vec![None; vocab_size];
        let mut token_to_id = HashMap::with_capacity(vocab_obj.len() + added_arr.len());

        for (tok_str, id_json) in vocab_obj {
            let id = id_json.as_u64()? as usize;
            token_to_id.insert(tok_str.clone(), id as u32);
            let mut decoded = Vec::with_capacity(tok_str.len());
            let mut all_mapped = true;
            for ch in tok_str.chars() {
                if let Some(&b) = c2b.get(&ch) {
                    decoded.push(b);
                } else {
                    all_mapped = false;
                    break;
                }
            }
            if all_mapped {
                id_to_bytes[id] = decoded;
            } else {
                id_to_bytes[id] = tok_str.as_bytes().to_vec();
            }
        }

        let mut special_tokens: Vec<(String, u32)> = Vec::with_capacity(added_arr.len());
        for item in added_arr {
            let id = item.get("id")?.as_u64()? as usize;
            let content = item.get("content")?.as_str()?.to_string();
            let is_special = item
                .get_opt("special")
                .and_then(|v| v.as_bool().ok())
                .unwrap_or(true);
            id_to_bytes[id] = content.as_bytes().to_vec();
            if is_special {
                id_to_special[id] = Some(content.clone());
            }
            token_to_id.insert(content.clone(), id as u32);
            special_tokens.push((content, id as u32));
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::with_capacity(merges_arr.len());
        for (rank, m) in merges_arr.iter().enumerate() {
            let s = m.as_str()?;
            if let Some((a, b)) = s.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        Ok(Self {
            vocab_size,
            id_to_bytes,
            id_to_special,
            token_to_id,
            merges,
            special_tokens,
            byte_to_char: b2c,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.id_to_special
            .get(id as usize)
            .and_then(|o| o.as_ref())
            .is_some()
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.id_to_bytes
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if skip_special && self.is_special(id) {
                continue;
            }
            bytes.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn bpe_piece(&self, piece_bytes: &[u8], out: &mut Vec<u32>) {
        if piece_bytes.is_empty() {
            return;
        }
        // Fast path: whole piece already in vocab
        let mut full = String::with_capacity(piece_bytes.len() * 2);
        for &b in piece_bytes {
            full.push(self.byte_to_char[b as usize]);
        }
        if let Some(&id) = self.token_to_id.get(&full) {
            out.push(id);
            return;
        }

        let mut word: Vec<String> = piece_bytes
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();

        while word.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..word.len() - 1 {
                if let Some(&rank) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(i) = best_idx else {
                break;
            };
            let first = word[i].clone();
            let second = word[i + 1].clone();
            let mut merged = String::with_capacity(first.len() + second.len());
            merged.push_str(&first);
            merged.push_str(&second);

            let mut next_word = Vec::with_capacity(word.len());
            let mut k = 0;
            while k < word.len() {
                if k + 1 < word.len() && word[k] == first && word[k + 1] == second {
                    next_word.push(merged.clone());
                    k += 2;
                } else {
                    next_word.push(word[k].clone());
                    k += 1;
                }
            }
            word = next_word;
        }

        for sym in word {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            }
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for piece in pretokenize_plain(text) {
            self.bpe_piece(piece.as_bytes(), out);
        }
    }

    /// Encode text recognizing any embedded added/special tokens (`<｜User｜>`, `<think>`, etc.).
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if add_bos {
            out.push(BOS_TOKEN_ID);
        }
        // Only scan for special tokens if text contains `<` or `｜` (fast path for normal prose)
        if !text.contains('<') && !text.contains('｜') {
            self.encode_plain(text, &mut out);
            return out;
        }
        let mut pos = 0;
        let mut plain_start = 0;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut matched: Option<(usize, u32)> = None;
            if rest.starts_with('<') || rest.starts_with('｜') {
                for (tok, id) in &self.special_tokens {
                    if rest.starts_with(tok.as_str()) {
                        matched = Some((tok.len(), *id));
                        break;
                    }
                }
            }
            if let Some((mlen, tid)) = matched {
                if pos > plain_start {
                    self.encode_plain(&text[plain_start..pos], &mut out);
                }
                out.push(tid);
                pos += mlen;
                plain_start = pos;
            } else {
                let ch = rest.chars().next().unwrap();
                pos += ch.len_utf8();
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], &mut out);
        }
        out
    }

    /// DeepSeek-V4.1 single-turn chat prompt encoding:
    /// `<｜begin▁of▁sentence｜>[system\n\n]<｜User｜>{user}<｜Assistant｜><think>\n` (thinking=true)
    /// or `<｜begin▁of▁sentence｜>[system\n\n]<｜User｜>{user}<｜Assistant｜></think>` (thinking=false).
    pub fn encode_chat(&self, user: &str, system: Option<&str>, thinking: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(user.len() / 3 + 16);
        out.push(BOS_TOKEN_ID);
        if let Some(sys) = system {
            if !sys.is_empty() {
                self.encode_plain(sys, &mut out);
                self.encode_plain("\n\n", &mut out);
            }
        }
        out.push(USER_TOKEN_ID);
        self.encode_plain(user, &mut out);
        out.push(ASSISTANT_TOKEN_ID);
        if thinking {
            out.push(THINK_START_ID);
            self.encode_plain("\n", &mut out);
        } else {
            out.push(THINK_END_ID);
        }
        out
    }
}

/// Incremental streaming UTF-8 decoder that buffers split multibyte characters across tokens.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self { pending: Vec::new() }
    }

    pub fn push_token(&mut self, tok: &Dsv41Tokenizer, id: u32, skip_special: bool) -> String {
        if skip_special && tok.is_special(id) {
            return String::new();
        }
        self.pending.extend_from_slice(tok.token_bytes(id));
        self.drain_valid_utf8()
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }

    fn drain_valid_utf8(&mut self) -> String {
        let mut out = String::new();
        while !self.pending.is_empty() {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        out.push_str(
                            std::str::from_utf8(&self.pending[..valid_up_to]).unwrap_or(""),
                        );
                        self.pending.drain(..valid_up_to);
                    }
                    match e.error_len() {
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..bad_len);
                        }
                        None => {
                            // Incomplete trailing multibyte UTF-8 sequence — wait for next token
                            break;
                        }
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_real_dsv41_tokenizer_and_roundtrip() {
        let p = Path::new("/home/maan2003/src/neon/dsv41-tg/ref/tokenizer.json");
        if !p.is_file() {
            return;
        }
        let tok = Dsv41Tokenizer::from_file(p).expect("load tokenizer.json");
        assert_eq!(tok.vocab_size(), 129280);
        assert!(tok.is_special(BOS_TOKEN_ID));
        assert!(tok.is_special(EOS_TOKEN_ID));
        assert_eq!(tok.decode(&[USER_TOKEN_ID], false), "<｜User｜>");
        assert_eq!(tok.decode(&[ASSISTANT_TOKEN_ID], false), "<｜Assistant｜>");
        assert_eq!(tok.decode(&[THINK_START_ID], false), "<think>");
        assert_eq!(tok.decode(&[THINK_END_ID], false), "</think>");

        let sample = "Hello, DeepSeek-V4.1! 123456 fn main() { println!(\"hi\"); }\n";
        let ids = tok.encode(sample, true);
        assert_eq!(ids[0], BOS_TOKEN_ID);
        let dec = tok.decode(&ids, true);
        assert_eq!(dec, sample);

        let chat_ids = tok.encode_chat("What is 2+2?", None, true);
        assert_eq!(chat_ids[0], BOS_TOKEN_ID);
        assert_eq!(chat_ids[1], USER_TOKEN_ID);
        assert!(chat_ids.contains(&ASSISTANT_TOKEN_ID));
        assert!(chat_ids.contains(&THINK_START_ID));

        let mut sd = StreamDecoder::new();
        let mut streamed = String::new();
        for &id in &ids {
            streamed.push_str(&sd.push_token(&tok, id, true));
        }
        streamed.push_str(&sd.flush());
        assert_eq!(streamed, sample);
    }
}
