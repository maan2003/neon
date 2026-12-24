//! Optional per-verify-step host timeline for drawing where a decode step's time goes.
//!
//! Off unless `DSV41_TIMELINE=<path>` is set; then every speculative decode step appends one
//! JSON line to `<path>` listing host-side segments (what the CPU was doing or waiting on), in
//! milliseconds from the start of the step. GPU work is asynchronous, so a segment shows when
//! the host submitted or blocked on that work, not exact device execution times.

use std::cell::RefCell;
use std::fs::OpenOptions;
use std::io::Write;
use std::sync::OnceLock;
use std::time::Instant;

struct Seg {
    lane: &'static str,
    label: &'static str,
    layer: i32,
    t0: f64,
    t1: f64,
}

struct Rec {
    origin: Instant,
    segs: Vec<Seg>,
}

thread_local! {
    static REC: RefCell<Option<Rec>> = const { RefCell::new(None) };
}

fn path() -> Option<&'static str> {
    static P: OnceLock<Option<String>> = OnceLock::new();
    P.get_or_init(|| std::env::var("DSV41_TIMELINE").ok().filter(|s| !s.is_empty()))
        .as_deref()
}

#[inline]
pub fn enabled() -> bool {
    path().is_some()
}

/// Start recording a new step (drops any unfinished previous step).
pub fn begin_step() {
    if !enabled() {
        return;
    }
    REC.with(|r| {
        *r.borrow_mut() = Some(Rec { origin: Instant::now(), segs: Vec::with_capacity(512) });
    });
}

/// Record a segment `[t0, t1)` on `lane`; ignored when no step is being recorded.
pub fn seg(lane: &'static str, label: &'static str, layer: i32, t0: Instant, t1: Instant) {
    if !enabled() {
        return;
    }
    REC.with(|r| {
        if let Some(rec) = r.borrow_mut().as_mut() {
            let a = t0.saturating_duration_since(rec.origin).as_secs_f64() * 1e3;
            let b = t1.saturating_duration_since(rec.origin).as_secs_f64() * 1e3;
            rec.segs.push(Seg { lane, label, layer, t0: a, t1: b });
        }
    });
}

/// Record a segment from `t0` until now.
#[inline]
pub fn seg_now(lane: &'static str, label: &'static str, layer: i32, t0: Instant) {
    if enabled() {
        seg(lane, label, layer, t0, Instant::now());
    }
}

/// Finish the current step and append it as one JSON line.
pub fn end_step(n_tok: usize, n_accept: usize, pos: usize, used_sam: bool) {
    let Some(p) = path() else { return };
    let Some(rec) = REC.with(|r| r.borrow_mut().take()) else { return };
    let total = rec.origin.elapsed().as_secs_f64() * 1e3;
    let mut s = String::with_capacity(64 + rec.segs.len() * 64);
    s.push_str(&format!(
        "{{\"pos\":{},\"t\":{},\"acc\":{},\"sam\":{},\"total_ms\":{:.3},\"segs\":[",
        pos, n_tok, n_accept, used_sam, total
    ));
    for (i, g) in rec.segs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "[\"{}\",\"{}\",{},{:.3},{:.3}]",
            g.lane, g.label, g.layer, g.t0, g.t1
        ));
    }
    s.push_str("]}\n");
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(p) {
        let _ = f.write_all(s.as_bytes());
    }
}
