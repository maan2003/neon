//! Zero-dependency Qwen4 GGUF BPE Tokenizer (`tokenizer.ggml.tokens` + `merges` + `token_type`).
//!
//! Reads the 248,320-token vocabulary and 247,587 BPE merges directly from GGUF shard 0,
//! implements GPT-2 byte-level encoding, longest-first special token splitting, Qwen4/Qwen2
//! pre-tokenization, and lossless `encode()` / `decode()` matching `tinygrad.llm.tokenizer.SimpleTokenizer`.

#![allow(dead_code)]

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

pub struct Qwen4Tokenizer {
    /// Normal token bytes -> token ID (also serves as BPE merge priority, matching SimpleTokenizer)
    pub normal_tokens: HashMap<Vec<u8>, u32>,
    /// Explicit BPE merge rank `(left_bytes, right_bytes) -> rank` from `tokenizer.ggml.merges`
    pub merge_ranks: HashMap<(Vec<u8>, Vec<u8>), u32>,
    /// Special tokens `(text, id)` sorted by descending byte length for greedy longest-match
    pub special_tokens: Vec<(String, u32)>,
    /// Reverse lookup `token_id -> raw UTF-8/byte sequence`
    pub id_to_bytes: Vec<Vec<u8>>,
    pub eos_id: u32,
    pub bos_id: Option<u32>,
    pub pad_id: Option<u32>,
    pub vocab_size: usize,
}

fn build_gpt2_byte_decoder() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in 33u8..=126 {
        bs.push(b);
    }
    for b in 161u8..=172 {
        bs.push(b);
    }
    for b in 174u8..=255 {
        bs.push(b);
    }
    let mut map = HashMap::with_capacity(256);
    let mut in_bs = [false; 256];
    for &b in &bs {
        in_bs[b as usize] = true;
        map.insert(char::from(b), b);
    }
    let mut n = 0u32;
    for b in 0u16..=255 {
        if !in_bs[b as usize] {
            map.insert(char::from_u32(256 + n).unwrap(), b as u8);
            n += 1;
        }
    }
    map
}

fn gpt2_str_to_bytes(s: &str, dec: &HashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        if let Some(&b) = dec.get(&ch) {
            out.push(b);
        } else {
            let mut tmp = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
        }
    }
    out
}

fn rd_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn rd_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}

fn rd_string<R: Read>(r: &mut R) -> Result<String, String> {
    let len = rd_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_string<R: Read + Seek>(r: &mut BufReader<R>) -> Result<(), String> {
    let len = rd_u64(r)? as i64;
    r.seek_relative(len).map_err(|e| e.to_string())?;
    Ok(())
}

fn fixed_sz(vtype: u32) -> Option<i64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn skip_gguf_val<R: Read + Seek>(r: &mut BufReader<R>, vtype: u32) -> Result<(), String> {
    if let Some(sz) = fixed_sz(vtype) {
        return r.seek_relative(sz).map_err(|e| e.to_string());
    }
    match vtype {
        8 => skip_string(r),
        9 => {
            let et = rd_u32(r)?;
            let cnt = rd_u64(r)?;
            if let Some(sz) = fixed_sz(et) {
                r.seek_relative((cnt as i64) * sz).map_err(|e| e.to_string())
            } else if et == 8 {
                for _ in 0..cnt {
                    skip_string(r)?;
                }
                Ok(())
            } else {
                for _ in 0..cnt {
                    skip_gguf_val(r, et)?;
                }
                Ok(())
            }
        }
        other => Err(format!("unknown GGUF KV type {}", other)),
    }
}

fn rd_u32_scalar<R: Read + Seek>(r: &mut BufReader<R>, vtype: u32) -> Result<u32, String> {
    match vtype {
        4 | 5 => rd_u32(r),
        10 | 11 => Ok(rd_u64(r)? as u32),
        _ => {
            skip_gguf_val(r, vtype)?;
            Ok(0)
        }
    }
}

impl Qwen4Tokenizer {
    /// Load full BPE vocabulary, merges, and special tokens directly from GGUF shard 0.
    pub fn from_gguf(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {:?}: {}", path, e))?;
        let mut r = BufReader::with_capacity(512 * 1024, f);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != b"GGUF" {
            return Err("not a GGUF file".to_string());
        }
        let _ver = rd_u32(&mut r)?;
        let _tensor_count = rd_u64(&mut r)?;
        let kv_count = rd_u64(&mut r)?;

        let mut tokens: Vec<String> = Vec::new();
        let mut token_types: Vec<u32> = Vec::new();
        let mut merges_raw: Vec<String> = Vec::new();
        let mut eos_id: u32 = 248046;
        let mut bos_id: Option<u32> = None;
        let mut pad_id: Option<u32> = None;

        for _ in 0..kv_count {
            let key = rd_string(&mut r)?;
            let vtype = rd_u32(&mut r)?;
            match key.as_str() {
                "tokenizer.ggml.tokens" if vtype == 9 => {
                    let et = rd_u32(&mut r)?;
                    if et != 8 {
                        return Err(format!("expected string array for tokens, got {}", et));
                    }
                    let cnt = rd_u64(&mut r)? as usize;
                    tokens.reserve(cnt);
                    for _ in 0..cnt {
                        tokens.push(rd_string(&mut r)?);
                    }
                }
                "tokenizer.ggml.token_type" if vtype == 9 => {
                    let et = rd_u32(&mut r)?;
                    let cnt = rd_u64(&mut r)? as usize;
                    token_types.reserve(cnt);
                    for _ in 0..cnt {
                        token_types.push(rd_u32_scalar(&mut r, et)?);
                    }
                }
                "tokenizer.ggml.merges" if vtype == 9 => {
                    let et = rd_u32(&mut r)?;
                    if et != 8 {
                        return Err(format!("expected string array for merges, got {}", et));
                    }
                    let cnt = rd_u64(&mut r)? as usize;
                    merges_raw.reserve(cnt);
                    for _ in 0..cnt {
                        merges_raw.push(rd_string(&mut r)?);
                    }
                }
                "tokenizer.ggml.eos_token_id" => eos_id = rd_u32_scalar(&mut r, vtype)?,
                "tokenizer.ggml.bos_token_id" => bos_id = Some(rd_u32_scalar(&mut r, vtype)?),
                "tokenizer.ggml.padding_token_id" => pad_id = Some(rd_u32_scalar(&mut r, vtype)?),
                _ => skip_gguf_val(&mut r, vtype)?,
            }
        }

        if tokens.is_empty() {
            return Err("GGUF missing tokenizer.ggml.tokens".to_string());
        }

        let byte_dec = build_gpt2_byte_decoder();
        let vocab_size = tokens.len();
        let mut normal_tokens = HashMap::with_capacity(vocab_size);
        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        let mut id_to_bytes: Vec<Vec<u8>> = Vec::with_capacity(vocab_size);

        for (idx, tok) in tokens.into_iter().enumerate() {
            let tid = idx as u32;
            let tt = token_types.get(idx).copied().unwrap_or(1);
            if matches!(tt, 2 | 3 | 4) {
                id_to_bytes.push(tok.as_bytes().to_vec());
                special_tokens.push((tok, tid));
            } else {
                let raw = gpt2_str_to_bytes(&tok, &byte_dec);
                id_to_bytes.push(raw.clone());
                normal_tokens.entry(raw).or_insert(tid);
            }
        }

        // Longest special tokens first so `<|im_start|>` matches before any shorter prefix
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut merge_ranks = HashMap::with_capacity(merges_raw.len());
        for (rank, line) in merges_raw.into_iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                let ab = gpt2_str_to_bytes(a, &byte_dec);
                let bb = gpt2_str_to_bytes(b, &byte_dec);
                merge_ranks.insert((ab, bb), rank as u32);
            }
        }

        Ok(Self {
            normal_tokens,
            merge_ranks,
            special_tokens,
            id_to_bytes,
            eos_id,
            bos_id,
            pad_id,
            vocab_size,
        })
    }

    /// Auto-dispatch tokenizer loading: directory -> HuggingFace (`vocab.json` + `merges.txt` +
    /// `tokenizer.json` / `tokenizer_config.json`), file -> GGUF shard 0.
    pub fn from_path(path: &Path) -> Result<Self, String> {
        if path.is_dir() {
            Self::from_hf_dir(path)
        } else {
            Self::from_gguf(path)
        }
    }

    /// Load full Qwen4 BPE vocabulary, merges, and special tokens directly from a HuggingFace
    /// model directory (`vocab.json` + `merges.txt` + `tokenizer.json` / `tokenizer_config.json`)
    /// with ZERO external dependencies!
    pub fn from_hf_dir(model_dir: &Path) -> Result<Self, String> {
        let vocab_path = model_dir.join("vocab.json");
        let merges_path = model_dir.join("merges.txt");
        let tok_json_path = model_dir.join("tokenizer.json");
        let tok_cfg_path = model_dir.join("tokenizer_config.json");

        let byte_dec = build_gpt2_byte_decoder();
        let mut vocab_entries: Vec<(String, u32)> = Vec::new();
        let mut merges_raw: Vec<String> = Vec::new();
        let mut added_specials: Vec<(String, u32)> = Vec::new();

        if vocab_path.is_file() {
            let txt = std::fs::read_to_string(&vocab_path)
                .map_err(|e| format!("read {:?}: {}", vocab_path, e))?;
            let root = crate::json::parse(&txt)?;
            let obj = root.as_obj()?;
            vocab_entries.reserve(obj.len());
            for (k, v) in obj {
                let id = v.as_u64()? as u32;
                vocab_entries.push((k.clone(), id));
            }
        }

        if merges_path.is_file() {
            let txt = std::fs::read_to_string(&merges_path)
                .map_err(|e| format!("read {:?}: {}", merges_path, e))?;
            for line in txt.lines() {
                let l = line.trim_end_matches('\r');
                if l.is_empty() || l.starts_with("#version:") {
                    continue;
                }
                merges_raw.push(l.to_string());
            }
        }

        // Extract `added_tokens` (and fallback vocab/merges if vocab.json/merges.txt absent) from tokenizer.json
        if tok_json_path.is_file() {
            let txt = std::fs::read_to_string(&tok_json_path)
                .map_err(|e| format!("read {:?}: {}", tok_json_path, e))?;
            // Fast path: when vocab.json & merges.txt already loaded, parse ONLY the `added_tokens` array!
            let need_full_tok_json = vocab_entries.is_empty() || merges_raw.is_empty();
            let mut parsed_added = false;
            if !need_full_tok_json {
                if let Some(pos) = txt.find("\"added_tokens\"") {
                    if let Some(rel_br) = txt[pos..].find('[') {
                        let start = pos + rel_br;
                        let bytes = txt.as_bytes();
                        let mut depth = 0usize;
                        let mut in_str = false;
                        let mut esc = false;
                        let mut end = None;
                        for i in start..bytes.len() {
                            let b = bytes[i];
                            if in_str {
                                if esc {
                                    esc = false;
                                } else if b == b'\\' {
                                    esc = true;
                                } else if b == b'"' {
                                    in_str = false;
                                }
                            } else {
                                match b {
                                    b'"' => in_str = true,
                                    b'[' => depth += 1,
                                    b']' => {
                                        depth -= 1;
                                        if depth == 0 {
                                            end = Some(i + 1);
                                            break;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        if let Some(e) = end {
                            if let Ok(arr_val) = crate::json::parse(&txt[start..e]) {
                                if let Ok(arr) = arr_val.as_arr() {
                                    for item in arr {
                                        if let (Ok(id), Ok(content)) = (
                                            item.get("id").and_then(|v| v.as_u64()),
                                            item.get("content").and_then(|v| v.as_str()),
                                        ) {
                                            added_specials.push((content.to_string(), id as u32));
                                        }
                                    }
                                    parsed_added = true;
                                }
                            }
                        }
                    }
                }
            }
            if need_full_tok_json || !parsed_added {
                let root = crate::json::parse(&txt)?;
                if !parsed_added {
                    if let Some(arr_v) = root.get_opt("added_tokens") {
                        for item in arr_v.as_arr()? {
                            let id = item.get("id")?.as_u64()? as u32;
                            let content = item.get("content")?.as_str()?.to_string();
                            added_specials.push((content, id));
                        }
                    }
                }
                if vocab_entries.is_empty() {
                    if let Some(m) = root.get_opt("model") {
                        if let Some(v) = m.get_opt("vocab") {
                            for (k, val) in v.as_obj()? {
                                vocab_entries.push((k.clone(), val.as_u64()? as u32));
                            }
                        }
                    }
                }
                if merges_raw.is_empty() {
                    if let Some(m) = root.get_opt("model") {
                        if let Some(mg) = m.get_opt("merges") {
                            for item in mg.as_arr()? {
                                if let Ok(s) = item.as_str() {
                                    merges_raw.push(s.to_string());
                                } else if let Ok(pair) = item.as_arr() {
                                    if pair.len() == 2 {
                                        merges_raw.push(format!("{} {}", pair[0].as_str()?, pair[1].as_str()?));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if vocab_entries.is_empty() {
            return Err(format!("HF model dir {:?} missing vocab.json / tokenizer.json vocab", model_dir));
        }

        let max_vocab_id = vocab_entries.iter().map(|(_, id)| *id).max().unwrap_or(0);
        let max_added_id = added_specials.iter().map(|(_, id)| *id).max().unwrap_or(0);
        let mut vocab_size = (max_vocab_id.max(max_added_id) as usize) + 1;

        // Also check config.json vocab_size (e.g. 248320 padded above max_added_id=248076)
        let cfg_path = model_dir.join("config.json");
        if cfg_path.is_file() {
            if let Ok(ct) = std::fs::read_to_string(&cfg_path) {
                if let Ok(cj) = crate::json::parse(&ct) {
                    let tc = cj.get_opt("text_config").unwrap_or(&cj);
                    if let Some(vs) = tc.get_opt("vocab_size").and_then(|v| v.as_u64().ok()) {
                        vocab_size = vocab_size.max(vs as usize);
                    }
                }
            }
        }

        let mut id_to_bytes: Vec<Vec<u8>> = vec![Vec::new(); vocab_size];
        let mut normal_tokens: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vocab_entries.len());
        let mut special_tokens: Vec<(String, u32)> = Vec::with_capacity(added_specials.len());
        let mut special_ids: std::collections::HashSet<u32> = std::collections::HashSet::with_capacity(added_specials.len());

        for (content, tid) in added_specials {
            special_ids.insert(tid);
            if (tid as usize) < id_to_bytes.len() {
                id_to_bytes[tid as usize] = content.as_bytes().to_vec();
            }
            special_tokens.push((content, tid));
        }

        for (tok, tid) in vocab_entries {
            if special_ids.contains(&tid) {
                continue;
            }
            let raw = gpt2_str_to_bytes(&tok, &byte_dec);
            if (tid as usize) < id_to_bytes.len() {
                id_to_bytes[tid as usize] = raw.clone();
            }
            normal_tokens.entry(raw).or_insert(tid);
        }

        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut merge_ranks = HashMap::with_capacity(merges_raw.len());
        for (rank, line) in merges_raw.into_iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                let ab = gpt2_str_to_bytes(a, &byte_dec);
                let bb = gpt2_str_to_bytes(b, &byte_dec);
                merge_ranks.insert((ab, bb), rank as u32);
            }
        }

        // Resolve eos / bos / pad token IDs from tokenizer_config.json (fallback to <|im_end|> / <|endoftext|>)
        let lookup_tok_str = |s: &str| -> Option<u32> {
            if let Some((_, id)) = special_tokens.iter().find(|(t, _)| t == s) {
                return Some(*id);
            }
            normal_tokens.get(s.as_bytes()).copied()
        };
        let extract_cfg_tok = |root: &crate::json::Json, key: &str| -> Option<String> {
            let v = root.get_opt(key)?;
            if let Ok(s) = v.as_str() {
                return Some(s.to_string());
            }
            v.get_opt("content").and_then(|c| c.as_str().ok()).map(|s| s.to_string())
        };

        let mut eos_id = lookup_tok_str("<|im_end|>").unwrap_or(248046);
        let mut bos_id: Option<u32> = None;
        let mut pad_id: Option<u32> = lookup_tok_str("<|endoftext|>");

        if tok_cfg_path.is_file() {
            if let Ok(ct) = std::fs::read_to_string(&tok_cfg_path) {
                if let Ok(cj) = crate::json::parse(&ct) {
                    if let Some(s) = extract_cfg_tok(&cj, "eos_token") {
                        if let Some(id) = lookup_tok_str(&s) {
                            eos_id = id;
                        }
                    }
                    if let Some(s) = extract_cfg_tok(&cj, "bos_token") {
                        if let Some(id) = lookup_tok_str(&s) {
                            bos_id = Some(id);
                        }
                    }
                    if let Some(s) = extract_cfg_tok(&cj, "pad_token") {
                        if let Some(id) = lookup_tok_str(&s) {
                            pad_id = Some(id);
                        }
                    }
                }
            }
        }

        Ok(Self {
            normal_tokens,
            merge_ranks,
            special_tokens,
            id_to_bytes,
            eos_id,
            bos_id,
            pad_id,
            vocab_size,
        })
    }

    pub fn special_id(&self, tok: &str) -> Option<u32> {
        self.special_tokens
            .iter()
            .find(|(s, _)| s == tok)
            .map(|(_, id)| *id)
    }

    /// Qwen4/Qwen2 pre-tokenizer matching `SimpleTokenizer._split_to_word`:
    ///   contractions: `(?i:'s|'t|'re|'ve|'m|'ll|'d)`
    ///   words:        `[^\r\n\p{N}\p{L}]?[\p{L}\p{M}]+`
    ///   numbers:      `\p{N}{1,3}`
    ///   punct:        ` ?[^\s\p{N}\p{L}]+[\r\n]*`
    ///   whitespace:   `\s*[\r\n]+|\s+(?!\S)|\s+`
    fn pre_tokenize<'a>(text: &'a str) -> Vec<&'a str> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut i = 0usize;

        const MARK_RANGES: &[(u32, u32)] = &[(0x300, 0x36F), (0x483, 0x489), (0x591, 0x5BD), (0x5BF, 0x5BF), (0x5C1, 0x5C2), (0x5C4, 0x5C5), (0x5C7, 0x5C7), (0x610, 0x61A), (0x64B, 0x65F), (0x670, 0x670), (0x6D6, 0x6DC), (0x6DF, 0x6E4), (0x6E7, 0x6E8), (0x6EA, 0x6ED), (0x711, 0x711), (0x730, 0x74A), (0x7A6, 0x7B0), (0x7EB, 0x7F3), (0x7FD, 0x7FD), (0x816, 0x819), (0x81B, 0x823), (0x825, 0x827), (0x829, 0x82D), (0x859, 0x85B), (0x897, 0x89F), (0x8CA, 0x8E1), (0x8E3, 0x903), (0x93A, 0x93C), (0x93E, 0x94F), (0x951, 0x957), (0x962, 0x963), (0x981, 0x983), (0x9BC, 0x9BC), (0x9BE, 0x9C4), (0x9C7, 0x9C8), (0x9CB, 0x9CD), (0x9D7, 0x9D7), (0x9E2, 0x9E3), (0x9FE, 0x9FE), (0xA01, 0xA03), (0xA3C, 0xA3C), (0xA3E, 0xA42), (0xA47, 0xA48), (0xA4B, 0xA4D), (0xA51, 0xA51), (0xA70, 0xA71), (0xA75, 0xA75), (0xA81, 0xA83), (0xABC, 0xABC), (0xABE, 0xAC5), (0xAC7, 0xAC9), (0xACB, 0xACD), (0xAE2, 0xAE3), (0xAFA, 0xAFF), (0xB01, 0xB03), (0xB3C, 0xB3C), (0xB3E, 0xB44), (0xB47, 0xB48), (0xB4B, 0xB4D), (0xB55, 0xB57), (0xB62, 0xB63), (0xB82, 0xB82), (0xBBE, 0xBC2), (0xBC6, 0xBC8), (0xBCA, 0xBCD), (0xBD7, 0xBD7), (0xC00, 0xC04), (0xC3C, 0xC3C), (0xC3E, 0xC44), (0xC46, 0xC48), (0xC4A, 0xC4D), (0xC55, 0xC56), (0xC62, 0xC63), (0xC81, 0xC83), (0xCBC, 0xCBC), (0xCBE, 0xCC4), (0xCC6, 0xCC8), (0xCCA, 0xCCD), (0xCD5, 0xCD6), (0xCE2, 0xCE3), (0xCF3, 0xCF3), (0xD00, 0xD03), (0xD3B, 0xD3C), (0xD3E, 0xD44), (0xD46, 0xD48), (0xD4A, 0xD4D), (0xD57, 0xD57), (0xD62, 0xD63), (0xD81, 0xD83), (0xDCA, 0xDCA), (0xDCF, 0xDD4), (0xDD6, 0xDD6), (0xDD8, 0xDDF), (0xDF2, 0xDF3), (0xE31, 0xE31), (0xE34, 0xE3A), (0xE47, 0xE4E), (0xEB1, 0xEB1), (0xEB4, 0xEBC), (0xEC8, 0xECE), (0xF18, 0xF19), (0xF35, 0xF35), (0xF37, 0xF37), (0xF39, 0xF39), (0xF3E, 0xF3F), (0xF71, 0xF84), (0xF86, 0xF87), (0xF8D, 0xF97), (0xF99, 0xFBC), (0xFC6, 0xFC6), (0x102B, 0x103E), (0x1056, 0x1059), (0x105E, 0x1060), (0x1062, 0x1064), (0x1067, 0x106D), (0x1071, 0x1074), (0x1082, 0x108D), (0x108F, 0x108F), (0x109A, 0x109D), (0x135D, 0x135F), (0x1712, 0x1715), (0x1732, 0x1734), (0x1752, 0x1753), (0x1772, 0x1773), (0x17B4, 0x17D3), (0x17DD, 0x17DD), (0x180B, 0x180D), (0x180F, 0x180F), (0x1885, 0x1886), (0x18A9, 0x18A9), (0x1920, 0x192B), (0x1930, 0x193B), (0x1A17, 0x1A1B), (0x1A55, 0x1A5E), (0x1A60, 0x1A7C), (0x1A7F, 0x1A7F), (0x1AB0, 0x1ACE), (0x1B00, 0x1B04), (0x1B34, 0x1B44), (0x1B6B, 0x1B73), (0x1B80, 0x1B82), (0x1BA1, 0x1BAD), (0x1BE6, 0x1BF3), (0x1C24, 0x1C37), (0x1CD0, 0x1CD2), (0x1CD4, 0x1CE8), (0x1CED, 0x1CED), (0x1CF4, 0x1CF4), (0x1CF7, 0x1CF9), (0x1DC0, 0x1DFF), (0x20D0, 0x20F0), (0x2CEF, 0x2CF1), (0x2D7F, 0x2D7F), (0x2DE0, 0x2DFF), (0x302A, 0x302F), (0x3099, 0x309A), (0xA66F, 0xA672), (0xA674, 0xA67D), (0xA69E, 0xA69F), (0xA6F0, 0xA6F1), (0xA802, 0xA802), (0xA806, 0xA806), (0xA80B, 0xA80B), (0xA823, 0xA827), (0xA82C, 0xA82C), (0xA880, 0xA881), (0xA8B4, 0xA8C5), (0xA8E0, 0xA8F1), (0xA8FF, 0xA8FF), (0xA926, 0xA92D), (0xA947, 0xA953), (0xA980, 0xA983), (0xA9B3, 0xA9C0), (0xA9E5, 0xA9E5), (0xAA29, 0xAA36), (0xAA43, 0xAA43), (0xAA4C, 0xAA4D), (0xAA7B, 0xAA7D), (0xAAB0, 0xAAB0), (0xAAB2, 0xAAB4), (0xAAB7, 0xAAB8), (0xAABE, 0xAABF), (0xAAC1, 0xAAC1), (0xAAEB, 0xAAEF), (0xAAF5, 0xAAF6), (0xABE3, 0xABEA), (0xABEC, 0xABED), (0xFB1E, 0xFB1E), (0xFE00, 0xFE0F), (0xFE20, 0xFE2F), (0x101FD, 0x101FD), (0x102E0, 0x102E0), (0x10376, 0x1037A), (0x10A01, 0x10A03), (0x10A05, 0x10A06), (0x10A0C, 0x10A0F), (0x10A38, 0x10A3A), (0x10A3F, 0x10A3F), (0x10AE5, 0x10AE6), (0x10D24, 0x10D27), (0x10D69, 0x10D6D), (0x10EAB, 0x10EAC), (0x10EFC, 0x10EFF), (0x10F46, 0x10F50), (0x10F82, 0x10F85), (0x11000, 0x11002), (0x11038, 0x11046), (0x11070, 0x11070), (0x11073, 0x11074), (0x1107F, 0x11082), (0x110B0, 0x110BA), (0x110C2, 0x110C2), (0x11100, 0x11102), (0x11127, 0x11134), (0x11145, 0x11146), (0x11173, 0x11173), (0x11180, 0x11182), (0x111B3, 0x111C0), (0x111C9, 0x111CC), (0x111CE, 0x111CF), (0x1122C, 0x11237), (0x1123E, 0x1123E), (0x11241, 0x11241), (0x112DF, 0x112EA), (0x11300, 0x11303), (0x1133B, 0x1133C), (0x1133E, 0x11344), (0x11347, 0x11348), (0x1134B, 0x1134D), (0x11357, 0x11357), (0x11362, 0x11363), (0x11366, 0x1136C), (0x11370, 0x11374), (0x113B8, 0x113C0), (0x113C2, 0x113C2), (0x113C5, 0x113C5), (0x113C7, 0x113CA), (0x113CC, 0x113D0), (0x113D2, 0x113D2), (0x113E1, 0x113E2), (0x11435, 0x11446), (0x1145E, 0x1145E), (0x114B0, 0x114C3), (0x115AF, 0x115B5), (0x115B8, 0x115C0), (0x115DC, 0x115DD), (0x11630, 0x11640), (0x116AB, 0x116B7), (0x1171D, 0x1172B), (0x1182C, 0x1183A), (0x11930, 0x11935), (0x11937, 0x11938), (0x1193B, 0x1193E), (0x11940, 0x11940), (0x11942, 0x11943), (0x119D1, 0x119D7), (0x119DA, 0x119E0), (0x119E4, 0x119E4), (0x11A01, 0x11A0A), (0x11A33, 0x11A39), (0x11A3B, 0x11A3E), (0x11A47, 0x11A47), (0x11A51, 0x11A5B), (0x11A8A, 0x11A99), (0x11C2F, 0x11C36), (0x11C38, 0x11C3F), (0x11C92, 0x11CA7), (0x11CA9, 0x11CB6), (0x11D31, 0x11D36), (0x11D3A, 0x11D3A), (0x11D3C, 0x11D3D), (0x11D3F, 0x11D45), (0x11D47, 0x11D47), (0x11D8A, 0x11D8E), (0x11D90, 0x11D91), (0x11D93, 0x11D97), (0x11EF3, 0x11EF6), (0x11F00, 0x11F01), (0x11F03, 0x11F03), (0x11F34, 0x11F3A), (0x11F3E, 0x11F42), (0x11F5A, 0x11F5A), (0x13440, 0x13440), (0x13447, 0x13455), (0x1611E, 0x1612F), (0x16AF0, 0x16AF4), (0x16B30, 0x16B36), (0x16F4F, 0x16F4F), (0x16F51, 0x16F87), (0x16F8F, 0x16F92), (0x16FE4, 0x16FE4), (0x16FF0, 0x16FF1), (0x1BC9D, 0x1BC9E), (0x1CF00, 0x1CF2D), (0x1CF30, 0x1CF46), (0x1D165, 0x1D169), (0x1D16D, 0x1D172), (0x1D17B, 0x1D182), (0x1D185, 0x1D18B), (0x1D1AA, 0x1D1AD), (0x1D242, 0x1D244), (0x1DA00, 0x1DA36), (0x1DA3B, 0x1DA6C), (0x1DA75, 0x1DA75), (0x1DA84, 0x1DA84), (0x1DA9B, 0x1DA9F), (0x1DAA1, 0x1DAAF), (0x1E000, 0x1E006), (0x1E008, 0x1E018), (0x1E01B, 0x1E021), (0x1E023, 0x1E024), (0x1E026, 0x1E02A), (0x1E08F, 0x1E08F), (0x1E130, 0x1E136), (0x1E2AE, 0x1E2AE), (0x1E2EC, 0x1E2EF), (0x1E4EC, 0x1E4EF), (0x1E5EE, 0x1E5EF), (0x1E8D0, 0x1E8D6), (0x1E944, 0x1E94A), (0xE0100, 0xE01EF)];
        #[inline]
        fn is_mark(c: char) -> bool {
            let cp = c as u32;
            if cp < 0x0300 {
                return false;
            }
            MARK_RANGES
                .binary_search_by(|&(lo, hi)| {
                    if cp < lo {
                        std::cmp::Ordering::Greater
                    } else if cp > hi {
                        std::cmp::Ordering::Less
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .is_ok()
        }
        #[inline]
        fn is_letter(c: char) -> bool {
            c.is_alphabetic()
        }
        #[inline]
        fn is_letter_or_mark(c: char) -> bool {
            c.is_alphabetic() || is_mark(c)
        }
        #[inline]
        fn is_digit(c: char) -> bool {
            c.is_numeric()
        }
        #[inline]
        fn is_ws(c: char) -> bool {
            c.is_whitespace()
        }
        #[inline]
        fn match_contraction(s: &str) -> Option<usize> {
            if !s.starts_with('\'') {
                return None;
            }
            let rest = &s[1..];
            for pat in ["re", "ve", "ll", "s", "t", "m", "d"] {
                if rest.len() >= pat.len() && rest.as_bytes()[..pat.len()].eq_ignore_ascii_case(pat.as_bytes()) {
                    return Some(1 + pat.len());
                }
            }
            None
        }

        while i < n {
            let rem = &text[i..];

            // 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
            if let Some(clen) = match_contraction(rem) {
                out.push(&text[i..i + clen]);
                i += clen;
                continue;
            }

            let mut it = rem.char_indices();
            let (_, c0) = it.next().unwrap();
            let c0_len = c0.len_utf8();

            // 2. Word: optional single non-\r\n/non-letter/non-digit prefix followed by [\p{L}\p{M}]+
            if is_letter_or_mark(c0) {
                let mut end = c0_len;
                for (off, ch) in it {
                    if is_letter_or_mark(ch) {
                        end = off + ch.len_utf8();
                    } else {
                        break;
                    }
                }
                out.push(&text[i..i + end]);
                i += end;
                continue;
            }
            if c0 != '\r' && c0 != '\n' && !is_digit(c0) {
                if let Some((_, c1)) = rem[c0_len..].chars().next().map(|c| (c0_len, c)) {
                    if is_letter_or_mark(c1) {
                        let mut end = c0_len;
                        for (off, ch) in rem[c0_len..].char_indices() {
                            if is_letter_or_mark(ch) {
                                end = c0_len + off + ch.len_utf8();
                            } else {
                                break;
                            }
                        }
                        out.push(&text[i..i + end]);
                        i += end;
                        continue;
                    }
                }
            }

            // 3. Numbers: 1..=3 digits
            if is_digit(c0) {
                let mut end = c0_len;
                let mut count = 1usize;
                for (off, ch) in it {
                    if is_digit(ch) && count < 3 {
                        end = off + ch.len_utf8();
                        count += 1;
                    } else {
                        break;
                    }
                }
                out.push(&text[i..i + end]);
                i += end;
                continue;
            }

            // 4. Punctuation/symbol: optional single ' ' + 1+ non-ws/non-letter/non-digit + trailing \r\n*
            let starts_punct = !is_ws(c0) && !is_letter(c0) && !is_digit(c0);
            let space_then_punct = c0 == ' '
                && rem[1..]
                    .chars()
                    .next()
                    .map(|c| !is_ws(c) && !is_letter(c) && !is_digit(c))
                    .unwrap_or(false);
            if starts_punct || space_then_punct {
                let start_off = if space_then_punct { 1 } else { 0 };
                let mut end = start_off;
                for (off, ch) in rem[start_off..].char_indices() {
                    if !is_ws(ch) && !is_letter(ch) && !is_digit(ch) {
                        end = start_off + off + ch.len_utf8();
                    } else {
                        break;
                    }
                }
                for (off, ch) in rem[end..].char_indices() {
                    if ch == '\r' || ch == '\n' {
                        end += ch.len_utf8();
                        let _ = off;
                    } else {
                        break;
                    }
                }
                out.push(&text[i..i + end]);
                i += end;
                continue;
            }

            // 5. Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
            if is_ws(c0) {
                let mut ws_end = c0_len;
                let mut last_nl_end: Option<usize> = if c0 == '\r' || c0 == '\n' {
                    Some(c0_len)
                } else {
                    None
                };
                for (off, ch) in it {
                    if is_ws(ch) {
                        ws_end = off + ch.len_utf8();
                        if ch == '\r' || ch == '\n' {
                            last_nl_end = Some(ws_end);
                        }
                    } else {
                        break;
                    }
                }
                if let Some(nl_end) = last_nl_end {
                    out.push(&text[i..i + nl_end]);
                    i += nl_end;
                } else if i + ws_end < n && ws_end > c0_len {
                    // \s+(?!\S): leave the final whitespace char to attach to the next word/punct!
                    let prev_end = rem[..ws_end]
                        .char_indices()
                        .last()
                        .map(|(off, _)| off)
                        .unwrap_or(ws_end);
                    let take = if prev_end > 0 { prev_end } else { ws_end };
                    out.push(&text[i..i + take]);
                    i += take;
                } else {
                    out.push(&text[i..i + ws_end]);
                    i += ws_end;
                }
                continue;
            }

            // Fallback single char
            out.push(&text[i..i + c0_len]);
            i += c0_len;
        }
        out
    }

    fn encode_word(&self, word: &[u8]) -> Result<Vec<u32>, String> {
        if word.is_empty() {
            return Ok(Vec::new());
        }
        let mut parts: Vec<Vec<u8>> = word.iter().map(|&b| vec![b]).collect();
        let use_merges = !self.merge_ranks.is_empty();

        while parts.len() > 1 {
            let mut best_rank = u32::MAX;
            let mut best_idx: Option<usize> = None;
            for j in 0..parts.len() - 1 {
                let rank = if use_merges {
                    self.merge_ranks
                        .get(&(parts[j].clone(), parts[j + 1].clone()))
                        .copied()
                        .unwrap_or(u32::MAX)
                } else {
                    let mut merged = Vec::with_capacity(parts[j].len() + parts[j + 1].len());
                    merged.extend_from_slice(&parts[j]);
                    merged.extend_from_slice(&parts[j + 1]);
                    self.normal_tokens.get(&merged).copied().unwrap_or(u32::MAX)
                };
                if rank < best_rank {
                    best_rank = rank;
                    best_idx = Some(j);
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let right = parts.remove(idx + 1);
            parts[idx].extend_from_slice(&right);
        }

        let mut ids = Vec::with_capacity(parts.len());
        for p in parts {
            let tid = self
                .normal_tokens
                .get(&p)
                .copied()
                .ok_or_else(|| format!("BPE token piece {:?} not in vocab", p))?;
            ids.push(tid);
        }
        Ok(ids)
    }

    /// Encode text with greedy longest-first special token recognition + Qwen4 BPE.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        let mut plain_start = 0usize;

        while pos < text.len() {
            let rest = &text[pos..];
            let mut matched_special: Option<(usize, u32)> = None;
            if rest.starts_with('<') {
                for (st, tid) in &self.special_tokens {
                    if rest.starts_with(st.as_str()) {
                        matched_special = Some((st.len(), *tid));
                        break;
                    }
                }
            }
            if let Some((slen, tid)) = matched_special {
                if plain_start < pos {
                    for w in Self::pre_tokenize(&text[plain_start..pos]) {
                        out.extend(self.encode_word(w.as_bytes())?);
                    }
                }
                out.push(tid);
                pos += slen;
                plain_start = pos;
            } else {
                let ch = rest.chars().next().unwrap();
                pos += ch.len_utf8();
            }
        }
        if plain_start < text.len() {
            for w in Self::pre_tokenize(&text[plain_start..]) {
                out.extend(self.encode_word(w.as_bytes())?);
            }
        }
        Ok(out)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut buf = Vec::new();
        for &id in ids {
            if let Some(b) = self.id_to_bytes.get(id as usize) {
                buf.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    pub fn special_token_id(&self, text: &str) -> Option<u32> {
        self.special_tokens
            .iter()
            .find(|(s, _)| s == text)
            .map(|(_, id)| *id)
    }

    pub fn im_end_id(&self) -> u32 {
        self.special_token_id("<|im_end|>").unwrap_or(self.eos_id)
    }

    /// Chat-mode stop token IDs: ONLY `<|im_end|>` (`248046`) when present in vocab
    /// (never terminate mid-thought if the model quotes literal `<|endoftext|>` `248044`!).
    pub fn chat_stop_token_ids(&self) -> Vec<u32> {
        if let Some(id) = self.special_token_id("<|im_end|>") {
            vec![id]
        } else {
            vec![self.eos_id]
        }
    }

    pub fn stop_token_ids(&self) -> Vec<u32> {
        self.chat_stop_token_ids()
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.id_to_bytes
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn format_chat_prompt(&self, user_prompt: &str) -> String {
        format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n",
            user_prompt
        )
    }
}

/// Incremental UTF-8 decoder for streamed BPE token outputs.
///
/// Multi-byte UTF-8 sequences (emoji, CJK, box-drawing, em-dash, etc.) can be split
/// across adjacent BPE tokens. `StreamUtf8Decoder` buffers trailing incomplete UTF-8
/// byte prefixes until subsequent tokens complete them, avoiding spurious `U+FFFD`
/// replacement characters mid-stream.
#[derive(Debug, Default, Clone)]
pub struct StreamUtf8Decoder {
    pending: Vec<u8>,
}

impl StreamUtf8Decoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    /// Append raw bytes for one or more tokens and emit all complete UTF-8 prefixes.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() && self.pending.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        self.drain_complete()
    }

    /// Decode a slice of token IDs incrementally.
    pub fn push_tokens(&mut self, tok: &Qwen4Tokenizer, ids: &[u32]) -> String {
        for &id in ids {
            self.pending.extend_from_slice(tok.token_bytes(id));
        }
        self.drain_complete()
    }

    fn drain_complete(&mut self) -> String {
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        out.push_str(
                            std::str::from_utf8(&self.pending[..valid]).unwrap_or_default(),
                        );
                        self.pending.drain(..valid);
                    }
                    match e.error_len() {
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..bad_len);
                        }
                        None => {
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    /// Flush any remaining incomplete bytes at end-of-stream as `U+FFFD`.
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}


#[cfg(test)]
mod hf_dir_tests {
    use super::*;

    #[test]
    fn test_tokenizer_from_hf_dir_matches_gguf_exact() {
        let hf_dir = Path::new("/home/user/models/qwen4-35b-exl3-3.65bpw");
        let gguf_p = Path::new("/home/user/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf");
        if !hf_dir.join("vocab.json").is_file() || !gguf_p.is_file() {
            return;
        }
        let t0 = std::time::Instant::now();
        let tok_hf = Qwen4Tokenizer::from_hf_dir(hf_dir).unwrap();
        let hf_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let tok_gguf = Qwen4Tokenizer::from_gguf(gguf_p).unwrap();

        assert_eq!(tok_hf.eos_id, tok_gguf.eos_id, "eos_id mismatch");
        assert_eq!(tok_hf.special_id("<|im_start|>"), tok_gguf.special_id("<|im_start|>"));
        assert_eq!(tok_hf.special_id("<|im_end|>"), tok_gguf.special_id("<|im_end|>"));
        assert_eq!(tok_hf.special_id("<|endoftext|>"), tok_gguf.special_id("<|endoftext|>"));

        let samples = [
            "Hello, world! This is Qwen4-35B-A3B EXL3.",
            "<|im_start|>system\nYou are a helpful coding assistant.<|im_end|>\n<|im_start|>user\nWrite a fast Rust quicksort:<|im_end|>\n<|im_start|>assistant\n<think>\nLet's implement in-place quicksort in Rust.\n</think>\n```rust\nfn qsort(a: &mut [i32]) {\n    if a.len() <= 1 { return; }\n}\n```<|im_end|>",
            "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)\n# 1234567890 -> 3.14159265",
            "日本語テスト & emojis 🚀🔥 — don't, won't, isn't, they're, we've!",
        ];
        for s in samples {
            let ids_hf = tok_hf.encode(s).unwrap();
            let ids_gg = tok_gguf.encode(s).unwrap();
            assert_eq!(ids_hf, ids_gg, "token ID mismatch on sample: {:?}", s);
            assert_eq!(tok_hf.decode(&ids_hf), s, "roundtrip decode mismatch on sample: {:?}", s);
        }
        eprintln!(
            "[tokenizer hf_dir PASS] loaded vocab={} merges={} specials={} in {:.1} ms — 100% IDENTICAL to GGUF on {} coding/chat/unicode prompts!",
            tok_hf.vocab_size, tok_hf.merge_ranks.len(), tok_hf.special_tokens.len(), hf_ms, samples.len()
        );
    }
}
