//! Zero-Python Rust `/dev/kfd` DFlash-2 (B-Line DBlaze-V2) Speculative Drafter Runtime.
//!
//! Loads `<bundle_dir>/drafter/drafter.json` onto an existing `KfdRuntime` + `SharedGraphMemory`
//! + `SafetensorsStore` + `ParallelSafetensorsLoader`:
//!   - Deduplicates target `embed_tokens` (and full `lm_head` if no shortlist) via `SharedGraphMemory`
//!   - Zero-copy binds target `taps_io_t{T}` VRAM buffers directly as inputs to `commit_ctx_t{T}` & `commit_tree_t{T}`
//!   - Runs single-pass GPU `draft_tree_t8` (Q5_K v3 + eff_bsz=8 + 64K shortlist + 1-WG Heavy-Light DFS selector)
//!     and decodes the packed u32 output into `DDTree` via `tree::unpack_ddtree_packed`

#![allow(dead_code)]

use crate::json::{self, Json};
use crate::kfd::{is_host_device, wc_sfence, AllocKind, KfdBuffer, KfdRuntime};
use crate::manifest::{Manifest, SharedSlotSpec};
use crate::runner::{measure_manifest_vram_scratch, AotGraphRunner, SharedGraphMemory};
use crate::safetensors::{ParallelSafetensorsLoader, SafetensorsStore};
use crate::tree::{unpack_ddtree_packed, DDTree};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

const DRAFTER_GPU_TIMEOUT: Duration = Duration::from_secs(10);
const KV_POS_INVALID: i32 = -1_000_000;

#[derive(Debug, Clone)]
pub struct DrafterSlotNames {
    pub anchor: String,
    pub temp: String,
    pub u: String,
    pub packed_out: String,
    pub commit_sp: String,
    pub commit_nc: String,
    pub commit_meta: String,
    pub kv_pos: String,
    pub kv_k_prefix: String,
    pub kv_v_prefix: String,
    pub taps_in_prefix: String,
}

#[derive(Debug, Clone)]
pub struct DrafterManifest {
    pub name: String,
    pub device: String,
    pub weight_dtype: String,
    pub codebooks_device: String,
    pub vocab_shortlist: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub block_size: usize,
    pub eff_bsz: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub sliding_window: usize,
    pub kv_window: usize,
    pub mask_token_id: i32,
    pub target_layer_ids: Vec<usize>,
    pub pos_var_name: String,
    pub tree_size: usize,
    pub eff_k: usize,
    pub max_branch: usize,
    pub greedy_tree: bool,
    pub packed_i32_len: usize,
    pub draft_tree_dir: String,
    pub commit_ctx_dirs: HashMap<usize, String>,
    pub commit_tree_dirs: HashMap<usize, String>,
    pub commit_fused: bool,
    pub slots: DrafterSlotNames,
    pub shared_slots: Vec<SharedSlotSpec>,
}

impl DrafterManifest {
    pub fn load(path: &Path) -> Result<Self, String> {
        let txt = fs::read_to_string(path).map_err(|e| format!("read {:?}: {}", path, e))?;
        let root = json::parse(&txt)?;

        let get_str = |obj: &Json, k: &str, def: &str| -> String {
            obj.get_opt(k)
                .and_then(|v| v.as_str().ok())
                .unwrap_or(def)
                .to_string()
        };
        let get_usize = |obj: &Json, k: &str, def: usize| -> usize {
            obj.get_opt(k)
                .and_then(|v| v.as_u64().ok())
                .map(|x| x as usize)
                .unwrap_or(def)
        };

        let target_layer_ids = match root.get_opt("target_layer_ids") {
            Some(arr) => arr
                .as_arr()?
                .iter()
                .map(|v| v.as_u64().map(|x| x as usize))
                .collect::<Result<Vec<_>, _>>()?,
            None => vec![4, 12, 20, 28, 36],
        };

        let mut commit_ctx_dirs = HashMap::new();
        if let Some(obj) = root.get_opt("commit_ctx_dirs") {
            for (k, v) in obj.as_obj()? {
                let t: usize = k
                    .parse()
                    .map_err(|e| format!("invalid commit_ctx_dirs key '{}': {}", k, e))?;
                commit_ctx_dirs.insert(t, v.as_str()?.to_string());
            }
        }

        let mut commit_tree_dirs = HashMap::new();
        if let Some(obj) = root.get_opt("commit_tree_dirs") {
            for (k, v) in obj.as_obj()? {
                let t: usize = k
                    .parse()
                    .map_err(|e| format!("invalid commit_tree_dirs key '{}': {}", k, e))?;
                commit_tree_dirs.insert(t, v.as_str()?.to_string());
            }
        }

        let sl_obj = root.get("slots")?;
        let tree_size = get_usize(&root, "tree_size", 8);
        let eff_k = get_usize(&root, "eff_k", tree_size.saturating_sub(1));
        let selector_top_k = get_usize(&root, "selector_top_k", 16);
        let default_u = format!("df_u_{}", tree_size.saturating_sub(1));
        let default_packed = format!("df_packed_out_t{}", tree_size);

        let slots = DrafterSlotNames {
            anchor: get_str(sl_obj, "anchor", "df_anchor"),
            temp: get_str(sl_obj, "temp", "df_temp"),
            u: get_str(sl_obj, "u", &default_u),
            packed_out: get_str(sl_obj, "packed_out", &default_packed),
            commit_sp: get_str(sl_obj, "commit_sp", "df_commit_sp"),
            commit_nc: get_str(sl_obj, "commit_nc", "df_commit_nc"),
            commit_meta: get_str(sl_obj, "commit_meta", "df_commit_meta"),
            kv_pos: get_str(sl_obj, "kv_pos", "df_kv_pos"),
            kv_k_prefix: get_str(sl_obj, "kv_k_prefix", "df_kv_k_"),
            kv_v_prefix: get_str(sl_obj, "kv_v_prefix", "df_kv_v_"),
            taps_in_prefix: get_str(sl_obj, "taps_in_prefix", "taps_io_t"),
        };

        let mut shared_slots = Vec::new();
        for s in root.get("shared_slots")?.as_arr()? {
            shared_slots.push(SharedSlotSpec {
                name: s.get("name")?.as_str()?.to_string(),
                kind: s.get("kind")?.as_str()?.to_string(),
                device: s.get("device")?.as_str()?.to_string(),
                size_bytes: s.get("size_bytes")?.as_u64()? as usize,
                host: s.get_opt("host").and_then(|v| v.as_bool().ok()).unwrap_or(false),
                uncached: s.get_opt("uncached").and_then(|v| v.as_bool().ok()).unwrap_or(false),
                cpu_access: s.get_opt("cpu_access").and_then(|v| v.as_bool().ok()).unwrap_or(true),
            });
        }

        let sliding_window = get_usize(&root, "sliding_window", 2048);
        let packed_default = DDTree::packed_i32_len(tree_size, eff_k, selector_top_k);

        Ok(Self {
            name: get_str(&root, "name", "nemochonk_dflash2_drafter"),
            device: get_str(&root, "device", "AMD:0"),
            weight_dtype: get_str(&root, "weight_dtype", "q5"),
            codebooks_device: get_str(&root, "codebooks_device", "host"),
            vocab_shortlist: get_usize(&root, "vocab_shortlist", 65536),
            hidden_size: get_usize(&root, "hidden_size", 3072),
            intermediate_size: get_usize(&root, "intermediate_size", 8192),
            n_layers: get_usize(&root, "n_layers", 5),
            num_attention_heads: get_usize(&root, "num_attention_heads", 24),
            num_key_value_heads: get_usize(&root, "num_key_value_heads", 8),
            head_dim: get_usize(&root, "head_dim", 128),
            vocab_size: get_usize(&root, "vocab_size", 262144),
            block_size: get_usize(&root, "block_size", 16),
            eff_bsz: get_usize(&root, "eff_bsz", 8),
            selector_rank: get_usize(&root, "selector_rank", 256),
            selector_top_k,
            sliding_window,
            kv_window: get_usize(&root, "kv_window", sliding_window),
            mask_token_id: root
                .get_opt("mask_token_id")
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(999) as i32,
            target_layer_ids,
            pos_var_name: get_str(&root, "pos_var_name", "nc_dflash_pos"),
            tree_size,
            eff_k,
            max_branch: get_usize(&root, "max_branch", 4),
            greedy_tree: root
                .get_opt("greedy_tree")
                .and_then(|v| v.as_bool().ok())
                .unwrap_or(true),
            packed_i32_len: get_usize(&root, "packed_i32_len", packed_default),
            draft_tree_dir: root.get("draft_tree_dir")?.as_str()?.to_string(),
            commit_ctx_dirs,
            commit_tree_dirs,
            commit_fused: root
                .get_opt("commit_fused")
                .and_then(|v| v.as_bool().ok())
                .unwrap_or(true),
            slots,
            shared_slots,
        })
    }
}

fn write_f32_slice(buf: &mut KfdBuffer, vals: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    buf.write_bytes(0, &bytes)
}

fn write_u32_slice(buf: &mut KfdBuffer, vals: &[u32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    buf.write_bytes(0, &bytes)
}

fn read_u32_vec(buf: &KfdBuffer, count: usize) -> Result<Vec<u32>, String> {
    let s = buf.slice()?;
    if count * 4 > s.len() {
        return Err(format!(
            "read_u32_vec out of bounds: {}*4 > {}",
            count,
            s.len()
        ));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(u32::from_le_bytes([
            s[i * 4],
            s[i * 4 + 1],
            s[i * 4 + 2],
            s[i * 4 + 3],
        ]));
    }
    Ok(out)
}

/// Pack an accepted DDTree node path (`len <= 8`, each slot `< 16`) into `[win_len, packed_nibbles]`.
pub fn pack_commit_tree_meta(accepted_path: &[usize]) -> Result<[u32; 2], String> {
    if accepted_path.is_empty() {
        return Err("accepted_path must be non-empty".to_string());
    }
    if accepted_path.len() > 8 {
        return Err(format!(
            "accepted_path len {} exceeds 8-nibble commit_meta limit",
            accepted_path.len()
        ));
    }
    let mut packed = 0u32;
    for (i, &slot) in accepted_path.iter().enumerate() {
        if slot >= 16 {
            return Err(format!("accepted_path[{}]={} exceeds 4-bit nibble max 15", i, slot));
        }
        packed |= ((slot as u32) & 0xF) << (4 * i);
    }
    Ok([accepted_path.len() as u32, packed])
}

/// Zero-Python `/dev/kfd` DFlash-2 (DBlaze-V2) speculative drafter.
pub struct DFlash2Drafter {
    pub manifest: DrafterManifest,
    pub slots: HashMap<String, KfdBuffer>,
    pub slot_vas: HashMap<String, u64>,
    pub draft_tree: AotGraphRunner,
    pub commit_ctx: HashMap<usize, AotGraphRunner>,
    pub commit_tree: HashMap<usize, AotGraphRunner>,
    pub ctx_len: usize,
}

impl DFlash2Drafter {
    /// Load `<drafter_dir>/drafter.json` (or `<bundle_dir>/drafter/drafter.json`) onto an existing
    /// `KfdRuntime`, `SharedGraphMemory`, and target `slot_vas` map (`taps_io_t{T}` shared zero-copy!).
    pub fn load(
        drafter_dir: &Path,
        rt: &mut KfdRuntime,
        pool: &mut SharedGraphMemory,
        st_store: Option<&SafetensorsStore>,
        st_loader: Option<&ParallelSafetensorsLoader>,
        target_slots: &HashMap<String, u64>,
    ) -> Result<Self, String> {
        let root_dir: PathBuf = if drafter_dir.join("drafter.json").is_file() {
            drafter_dir.to_path_buf()
        } else if drafter_dir.join("drafter").join("drafter.json").is_file() {
            drafter_dir.join("drafter")
        } else {
            return Err(format!(
                "drafter.json not found in {:?} or {:?}",
                drafter_dir,
                drafter_dir.join("drafter")
            ));
        };

        let manifest = DrafterManifest::load(&root_dir.join("drafter.json"))?;
        let default_dev_idx = rt.device_index(&manifest.device).unwrap_or(0);
        if manifest.vocab_shortlist > 0 && manifest.vocab_shortlist < manifest.vocab_size {
            pool.successor_shortlist_cap = Some(manifest.vocab_shortlist * manifest.selector_rank * 2);
        }

        // 1. Build slot VA map: reuse target slots (e.g. `taps_io_t{T}`) zero-copy, allocate drafter-only slots!
        let mut slot_vas = target_slots.clone();
        let mut slots: HashMap<String, KfdBuffer> = HashMap::new();

        for spec in &manifest.shared_slots {
            if slot_vas.contains_key(&spec.name) {
                continue;
            }
            let dev_idx = rt.device_index(&spec.device).unwrap_or(default_dev_idx);
            let is_host = spec.host || is_host_device(&spec.device);
            let need_rebar = !is_host
                && (spec.cpu_access
                    || spec.name.starts_with(&manifest.slots.kv_k_prefix)
                    || spec.name.starts_with(&manifest.slots.kv_v_prefix)
                    || spec.name == manifest.slots.kv_pos
                    || spec.name == manifest.slots.packed_out
                    || spec.name.starts_with(&manifest.slots.taps_in_prefix));

            let kind = if is_host && spec.uncached {
                AllocKind::HostUncachedGtt
            } else if is_host {
                AllocKind::HostUserptrCoherent
            } else if need_rebar {
                AllocKind::VramRebar
            } else {
                AllocKind::VramDeviceOnly
            };

            let mut kbuf = match rt.devices[dev_idx].alloc(spec.size_bytes.max(4), kind) {
                Ok(b) => b,
                Err(_) if matches!(kind, AllocKind::HostUserptrCoherent | AllocKind::HostUserptr) => {
                    rt.devices[dev_idx].alloc(spec.size_bytes.max(4), AllocKind::HostUncachedGtt)?
                }
                Err(e) => return Err(e),
            };
            if kbuf.cpu_ptr.is_some() {
                kbuf.slice_mut()?.fill(0);
            }
            slot_vas.insert(spec.name.clone(), kbuf.va);
            slots.insert(spec.name.clone(), kbuf);
        }

        // 2. Pre-measure max VRAM scratch across all drafter subgraphs
        let mut max_scratch: HashMap<usize, usize> = HashMap::new();
        let mut scan_rel = |rel: &str| -> Result<(), String> {
            let m = Manifest::load(&root_dir.join(rel).join("manifest.json"))?;
            for (di, sz) in measure_manifest_vram_scratch(&m) {
                let e = max_scratch.entry(di).or_insert(0);
                *e = (*e).max(sz);
            }
            Ok(())
        };
        scan_rel(&manifest.draft_tree_dir)?;
        for rel in manifest.commit_ctx_dirs.values() {
            scan_rel(rel)?;
        }
        for rel in manifest.commit_tree_dirs.values() {
            scan_rel(rel)?;
        }
        for (di, sz) in max_scratch {
            pool.ensure_scratch_arena(rt, di, sz)?;
        }

        // 3. Load all drafter subgraphs sharing `pool` (weights, codebooks, .hsaco, scratch arena)
        let draft_tree = AotGraphRunner::load_with_pool(
            rt,
            &root_dir.join(&manifest.draft_tree_dir),
            st_store,
            st_loader,
            Some(&slot_vas),
            Some(pool),
        )?;

        let mut commit_ctx = HashMap::with_capacity(manifest.commit_ctx_dirs.len());
        let mut ctx_keys: Vec<usize> = manifest.commit_ctx_dirs.keys().copied().collect();
        ctx_keys.sort_unstable();
        for t_sz in ctx_keys {
            let rel = &manifest.commit_ctx_dirs[&t_sz];
            let g = AotGraphRunner::load_with_pool(
                rt,
                &root_dir.join(rel),
                st_store,
                st_loader,
                Some(&slot_vas),
                Some(pool),
            )?;
            commit_ctx.insert(t_sz, g);
        }

        let mut commit_tree = HashMap::with_capacity(manifest.commit_tree_dirs.len());
        let mut tree_keys: Vec<usize> = manifest.commit_tree_dirs.keys().copied().collect();
        tree_keys.sort_unstable();
        for t_sz in tree_keys {
            let rel = &manifest.commit_tree_dirs[&t_sz];
            let g = AotGraphRunner::load_with_pool(
                rt,
                &root_dir.join(rel),
                st_store,
                st_loader,
                Some(&slot_vas),
                Some(pool),
            )?;
            commit_tree.insert(t_sz, g);
        }

        let mut drafter = Self {
            manifest,
            slots,
            slot_vas,
            draft_tree,
            commit_ctx,
            commit_tree,
            ctx_len: 0,
        };
        drafter.reset()?;
        Ok(drafter)
    }

    /// Clear drafter sliding-window ring KV cache (`cache_k`/`cache_v` zeroed, `cache_pos` filled with `-1_000_000`).
    pub fn reset(&mut self) -> Result<(), String> {
        self.ctx_len = 0;
        let k_pref = self.manifest.slots.kv_k_prefix.clone();
        let v_pref = self.manifest.slots.kv_v_prefix.clone();
        let pos_name = self.manifest.slots.kv_pos.clone();
        let kv_win = self.manifest.kv_window;

        for (name, buf) in &mut self.slots {
            if name.starts_with(&k_pref) || name.starts_with(&v_pref) {
                if let Ok(s) = buf.slice_mut() {
                    s.fill(0);
                }
            }
        }
        if let Some(pos_buf) = self.slots.get_mut(&pos_name) {
            let sentinel = vec![KV_POS_INVALID; kv_win];
            pos_buf.write_i32_slice(&sentinel)?;
        }
        wc_sfence();
        Ok(())
    }

    /// Optional helper for standalone callers to populate a drafter-owned `taps_io_t{T}` buffer from host bytes.
    pub fn write_taps_bytes(&mut self, tree_t: usize, raw_fp16_bytes: &[u8]) -> Result<(), String> {
        let sname = format!("{}{}", self.manifest.slots.taps_in_prefix, tree_t);
        let buf = self
            .slots
            .get_mut(&sname)
            .ok_or_else(|| format!("taps slot '{}' is externally owned or missing", sname))?;
        buf.write_bytes(0, raw_fp16_bytes)?;
        wc_sfence();
        Ok(())
    }

    /// Prefill/append a contiguous chunk of `t_len` target hidden taps already residing in `taps_io_t{t_len}`
    /// (zero-copy directly from target `taps_cat`!) at ring positions `[base_pos .. base_pos + t_len)`.
    ///
    /// If `raw_taps_opt` is `Some(bytes)`, copies those FP16 bytes into `taps_io_t{t_len}` first
    /// (or decomposes across available `commit_ctx` sizes if `t_len` has no exact graph).
    pub fn prefill_context(
        &mut self,
        rt: &mut KfdRuntime,
        raw_taps_opt: Option<&[u8]>,
        base_pos: usize,
        t_len: usize,
    ) -> Result<(), String> {
        if t_len == 0 {
            return Ok(());
        }
        if let Some(raw_bytes) = raw_taps_opt {
            let row_bytes = self.manifest.target_layer_ids.len() * self.manifest.hidden_size * 2;
            if raw_bytes.len() < t_len * row_bytes {
                return Err(format!(
                    "prefill_context: raw_taps len {} < {} * {}",
                    raw_bytes.len(),
                    t_len,
                    row_bytes
                ));
            }
            let mut avail: Vec<usize> = self.commit_ctx.keys().copied().collect();
            avail.sort_unstable_by(|a, b| b.cmp(a));
            let mut done = 0usize;
            while done < t_len {
                let rem = t_len - done;
                let chunk = avail
                    .iter()
                    .copied()
                    .find(|&sz| sz <= rem)
                    .or_else(|| avail.last().copied())
                    .ok_or_else(|| "no commit_ctx graphs loaded in drafter".to_string())?;
                let take = rem.min(chunk);
                let src = &raw_bytes[done * row_bytes..(done + take) * row_bytes];
                let sname = format!("{}{}", self.manifest.slots.taps_in_prefix, chunk);
                let buf = self
                    .slots
                    .get_mut(&sname)
                    .ok_or_else(|| format!("missing drafter-owned taps slot '{}'", sname))?;
                buf.write_bytes(0, src)?;
                wc_sfence();
                self.run_commit_linear(rt, chunk, base_pos + done, take)?;
                done += take;
            }
            return Ok(());
        }

        // Zero-copy fast path: taps are already in shared target `taps_io_t{t_len}`!
        self.run_commit_linear(rt, t_len, base_pos, t_len)
    }

    fn run_commit_linear_ex(
        &mut self,
        rt: &mut KfdRuntime,
        graph_t: usize,
        base_pos: usize,
        n_commit: usize,
        async_exec: bool,
    ) -> Result<(), String> {
        if n_commit == 0 {
            return Ok(());
        }
        if n_commit > graph_t {
            return Err(format!(
                "commit_context: n_commit={} exceeds graph_t={}",
                n_commit, graph_t
            ));
        }
        if let Some(sp_buf) = self.slots.get_mut(&self.manifest.slots.commit_sp) {
            sp_buf.write_i32_slice(&[base_pos as i32])?;
        }
        if let Some(nc_buf) = self.slots.get_mut(&self.manifest.slots.commit_nc) {
            nc_buf.write_i32_slice(&[n_commit as i32])?;
        }
        wc_sfence();

        let mut vars = HashMap::with_capacity(2);
        vars.insert(self.manifest.pos_var_name.clone(), base_pos as i64);
        vars.insert(format!("nc_df_ncommit_{}", graph_t), n_commit as i64);

        let g = self
            .commit_ctx
            .get_mut(&graph_t)
            .ok_or_else(|| format!("missing drafter commit_ctx_t{} graph", graph_t))?;
        if async_exec {
            g.execute_async(rt, &vars)?;
        } else {
            g.execute(rt, &vars, DRAFTER_GPU_TIMEOUT)?;
        }
        self.ctx_len = base_pos + n_commit;
        Ok(())
    }

    fn run_commit_linear(
        &mut self,
        rt: &mut KfdRuntime,
        graph_t: usize,
        base_pos: usize,
        n_commit: usize,
    ) -> Result<(), String> {
        self.run_commit_linear_ex(rt, graph_t, base_pos, n_commit, false)
    }

    /// Commit verified target hidden taps from `taps_io_t{tree_t}` along `accepted_path`
    /// (arbitrary DDTree path or linear prefix) at ring position `base_pos`.
    pub fn commit_context(
        &mut self,
        rt: &mut KfdRuntime,
        tree_t: usize,
        base_pos: usize,
        accepted_path: &[usize],
    ) -> Result<(), String> {
        self.commit_context_ex(rt, tree_t, base_pos, accepted_path, false)
    }

    pub fn commit_context_async(
        &mut self,
        rt: &mut KfdRuntime,
        tree_t: usize,
        base_pos: usize,
        accepted_path: &[usize],
    ) -> Result<(), String> {
        self.commit_context_ex(rt, tree_t, base_pos, accepted_path, true)
    }

    fn commit_context_ex(
        &mut self,
        rt: &mut KfdRuntime,
        tree_t: usize,
        base_pos: usize,
        accepted_path: &[usize],
        async_exec: bool,
    ) -> Result<(), String> {
        let n_commit = accepted_path.len();
        if n_commit == 0 {
            return Ok(());
        }
        let is_linear = accepted_path.iter().enumerate().all(|(i, &slot)| slot == i);
        if is_linear && self.commit_ctx.contains_key(&tree_t) {
            return self.run_commit_linear_ex(rt, tree_t, base_pos, n_commit, async_exec);
        }

        // `commit_tree_t{T}` packs up to 8 4-bit node indices into `commit_meta[1]`.
        // For `T=16` trees that accept 9..=16 tokens in a single step, chunk into slices of <= 8
        // and advance `base_pos` by each chunk's length (100% bit-exact, zero extra cost for len <= 8!).
        let cm_name = self.manifest.slots.commit_meta.clone();
        let sp_name = self.manifest.slots.commit_sp.clone();
        let pos_var = self.manifest.pos_var_name.clone();
        let n_chunks = (n_commit + 7) / 8;
        let mut cur_pos = base_pos;
        for (ci, chunk) in accepted_path.chunks(8).enumerate() {
            let meta = pack_commit_tree_meta(chunk)?;
            if let Some(sp_buf) = self.slots.get_mut(&sp_name) {
                sp_buf.write_i32_slice(&[cur_pos as i32])?;
            }
            let cm_buf = self
                .slots
                .get_mut(&cm_name)
                .ok_or_else(|| format!("missing drafter slot '{}'", cm_name))?;
            write_u32_slice(cm_buf, &meta)?;
            wc_sfence();

            let mut vars = HashMap::with_capacity(1);
            vars.insert(pos_var.clone(), cur_pos as i64);

            let g = self
                .commit_tree
                .get_mut(&tree_t)
                .ok_or_else(|| format!("missing drafter commit_tree_t{} graph", tree_t))?;
            let is_last = ci + 1 == n_chunks;
            if async_exec && is_last {
                g.execute_async(rt, &vars)?;
            } else {
                g.execute(rt, &vars, DRAFTER_GPU_TIMEOUT)?;
            }
            cur_pos += chunk.len();
        }
        self.ctx_len = base_pos + n_commit;
        Ok(())
    }

    /// Run single-pass GPU DFlash-2 DDTree drafting (`greedy` selector) at `pos` for `anchor_tok`.
    pub fn draft_tree_greedy(
        &mut self,
        rt: &mut KfdRuntime,
        anchor_tok: i32,
        pos: usize,
        greedy_tree_temp: f32,
    ) -> Result<DDTree, String> {
        let u_len = self.manifest.tree_size.saturating_sub(1);
        let u_half = vec![0.5f32; u_len];
        self.draft_tree_with_u(rt, anchor_tok, pos, greedy_tree_temp, &u_half)
    }

    /// Run single-pass GPU DFlash-2 DDTree drafting with explicit uniform vector `u_tree`.
    pub fn draft_tree_with_u(
        &mut self,
        rt: &mut KfdRuntime,
        anchor_tok: i32,
        pos: usize,
        temp: f32,
        u_tree: &[f32],
    ) -> Result<DDTree, String> {
        let u_len = self.manifest.tree_size.saturating_sub(1);
        if u_tree.len() < u_len {
            return Err(format!(
                "draft_tree_with_u: u_tree len {} < required {}",
                u_tree.len(),
                u_len
            ));
        }

        let anc_name = self.manifest.slots.anchor.clone();
        self.slots
            .get_mut(&anc_name)
            .ok_or_else(|| format!("missing drafter slot '{}'", anc_name))?
            .write_i32_slice(&[anchor_tok])?;

        let tmp_name = self.manifest.slots.temp.clone();
        let eff_temp = temp.max(1e-5);
        write_f32_slice(
            self.slots
                .get_mut(&tmp_name)
                .ok_or_else(|| format!("missing drafter slot '{}'", tmp_name))?,
            &[eff_temp],
        )?;

        let u_name = self.manifest.slots.u.clone();
        write_f32_slice(
            self.slots
                .get_mut(&u_name)
                .ok_or_else(|| format!("missing drafter slot '{}'", u_name))?,
            &u_tree[..u_len],
        )?;
        wc_sfence();

        let mut vars = HashMap::with_capacity(1);
        vars.insert(self.manifest.pos_var_name.clone(), pos as i64);
        self.draft_tree.execute(rt, &vars, DRAFTER_GPU_TIMEOUT)?;

        let out_name = self.manifest.slots.packed_out.clone();
        let out_buf = self
            .slots
            .get(&out_name)
            .ok_or_else(|| format!("missing drafter slot '{}'", out_name))?;
        let packed = read_u32_vec(out_buf, self.manifest.packed_i32_len)?;
        unpack_ddtree_packed(
            &packed,
            self.manifest.tree_size,
            self.manifest.eff_k,
            self.manifest.selector_top_k,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_pack_commit_tree_meta() {
        let m = pack_commit_tree_meta(&[0, 2, 5, 7]).unwrap();
        assert_eq!(m[0], 4);
        assert_eq!(m[1], 0u32 | (2u32 << 4) | (5u32 << 8) | (7u32 << 12));
        assert!(pack_commit_tree_meta(&[]).is_err());
        assert!(pack_commit_tree_meta(&[0, 16]).is_err());
        assert!(pack_commit_tree_meta(&[0, 1, 2, 3, 4, 5, 6, 7, 8]).is_err());
    }

    #[test]
    fn test_drafter_manifest_parse_roundtrip() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("nemochonk_df_mf_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("drafter.json");
        let sample = r#"{
          "format_version": 1,
          "name": "nemochonk_dflash2_drafter",
          "device": "AMD:0",
          "weight_dtype": "q5",
          "codebooks_device": "host",
          "vocab_shortlist": 65536,
          "hidden_size": 3072,
          "n_layers": 5,
          "block_size": 16,
          "eff_bsz": 8,
          "selector_top_k": 16,
          "sliding_window": 2048,
          "kv_window": 2048,
          "mask_token_id": 999,
          "target_layer_ids": [4, 12, 20, 28, 36],
          "pos_var_name": "nc_dflash_pos",
          "tree_size": 8,
          "eff_k": 7,
          "max_branch": 4,
          "greedy_tree": true,
          "packed_i32_len": 280,
          "draft_tree_dir": "draft_tree_t8",
          "commit_ctx_dirs": {"1": "commit_ctx_t1", "4": "commit_ctx_t4", "8": "commit_ctx_t8"},
          "commit_tree_dirs": {"4": "commit_tree_t4", "8": "commit_tree_t8"},
          "commit_fused": true,
          "slots": {
            "anchor": "df_anchor",
            "temp": "df_temp",
            "u": "df_u_7",
            "packed_out": "df_packed_out_t8",
            "commit_sp": "df_commit_sp",
            "commit_nc": "df_commit_nc",
            "commit_meta": "df_commit_meta",
            "kv_pos": "df_kv_pos",
            "kv_k_prefix": "df_kv_k_",
            "kv_v_prefix": "df_kv_v_",
            "taps_in_prefix": "taps_io_t"
          },
          "shared_slots": [
            {"name": "df_anchor", "kind": "df_anchor", "device": "AMD:0", "size_bytes": 4, "host": true, "uncached": true, "cpu_access": true},
            {"name": "df_kv_pos", "kind": "df_kv_pos", "device": "AMD:0", "size_bytes": 8192, "host": false, "uncached": false, "cpu_access": true}
          ]
        }"#;
        fs::write(&p, sample).unwrap();
        let mf = DrafterManifest::load(&p).unwrap();
        assert_eq!(mf.tree_size, 8);
        assert_eq!(mf.eff_k, 7);
        assert_eq!(mf.eff_bsz, 8);
        assert_eq!(mf.packed_i32_len, 280);
        assert_eq!(mf.vocab_shortlist, 65536);
        assert_eq!(mf.mask_token_id, 999);
        assert_eq!(mf.commit_ctx_dirs.get(&8).map(String::as_str), Some("commit_ctx_t8"));
        assert_eq!(mf.commit_tree_dirs.get(&8).map(String::as_str), Some("commit_tree_t8"));
        assert_eq!(mf.shared_slots.len(), 2);
        let _ = fs::remove_dir_all(&dir);
    }
}
