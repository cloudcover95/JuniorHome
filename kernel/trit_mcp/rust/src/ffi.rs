// SPDX-License-Identifier: MIT
// Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
// Safe zero-copy Rust FFI bindings over libjunior_trit_mcp (C11 + ARM64 NEON / SWAR)
// plus pure-Rust 64-bit Adjacent-Bit-Swap SWAR64 I2_S engine (zero external crates).

pub const TRIT_EMBED_DIM: usize = 256;
pub const TRIT_PACKED_BYTES: usize = TRIT_EMBED_DIM / 4;
const EVEN_MASK64: u64 = 0x5555_5555_5555_5555;

extern "C" {
    fn junior_trit_selftest() -> i32;
    fn junior_trit_encoder_init(optional_weights_path: *const i8) -> i32;
    fn junior_i2s_dot_neon(a: *const u8, b: *const u8, n_bytes: usize) -> i32;
    fn junior_i2s_gemv(
        w_packed: *const u8,
        x_packed: *const u8,
        rows: usize,
        cols_bytes: usize,
        out_y: *mut i32,
    );
    fn junior_i2s_rank_batch(
        query_sig: *const u8,
        query_active: i32,
        candidate_sigs: *const u8,
        candidate_actives: *const i32,
        n_candidates: usize,
        sig_bytes: usize,
        out_scores: *mut f32,
    );
    fn junior_trit_embed_text(
        path_hint: *const i8,
        symbol_hint: *const i8,
        text: *const i8,
        text_len: usize,
        out_sig: *mut u8,
    ) -> i32;
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct TritSignature {
    pub bytes: [u8; TRIT_PACKED_BYTES],
    pub active: i32,
}

/// Pre-sanitized and adjacent-bit-swapped 256-trit query for register-resident pure-Rust SWAR64 scans.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct PreparedQuerySwar64 {
    pub q_clean: [u64; 8],
    pub q_swap: [u64; 8],
    pub active: i32,
}

impl PreparedQuerySwar64 {
    pub fn from_sig(sig: &TritSignature) -> Self {
        let mut q_clean = [0u64; 8];
        let mut q_swap = [0u64; 8];
        for w in 0..8 {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&sig.bytes[w * 8..(w + 1) * 8]);
            let raw = u64::from_le_bytes(buf);
            let m = (raw & (raw >> 1)) & EVEN_MASK64;
            let clean = raw ^ (m | (m << 1));
            let swp = ((clean & EVEN_MASK64) << 1) | ((clean >> 1) & EVEN_MASK64);
            q_clean[w] = clean;
            q_swap[w] = swp;
        }
        Self {
            q_clean,
            q_swap,
            active: sig.active,
        }
    }

    #[inline(always)]
    pub fn dot_candidate(&self, cand_bytes: &[u8]) -> i32 {
        debug_assert_eq!(cand_bytes.len(), TRIT_PACKED_BYTES);
        let mut acc: i32 = 0;
        for w in 0..8 {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&cand_bytes[w * 8..(w + 1) * 8]);
            let cw = u64::from_le_bytes(buf);
            let pos = (cw & self.q_clean[w]).count_ones() as i32;
            let neg = (cw & self.q_swap[w]).count_ones() as i32;
            acc += pos - neg;
        }
        acc
    }
}

pub fn init_and_selftest() -> Result<(), i32> {
    let rc = unsafe {
        junior_trit_encoder_init(std::ptr::null());
        junior_trit_selftest()
    };
    if rc != 0 {
        return Err(rc);
    }
    // Verify bit-exact parity between pure-Rust Adjacent-Bit-Swap SWAR64 and C11/NEON FFI
    let qa = embed_slice("zero multiply ternary i2s knockback elevator camera");
    let cb = embed_slice("simTickTrit executes zero multiplies with scale_knockback false");
    let prep = PreparedQuerySwar64::from_sig(&qa);
    let dot_rs = prep.dot_candidate(&cb.bytes);
    let dot_c = dot_i2s(&qa, &cb);
    if dot_rs != dot_c {
        return Err(99);
    }
    Ok(())
}

pub fn embed_slice(text: &str) -> TritSignature {
    let mut sig = [0u8; TRIT_PACKED_BYTES];
    let active = unsafe {
        junior_trit_embed_text(
            std::ptr::null(),
            std::ptr::null(),
            text.as_ptr() as *const i8,
            text.len(),
            sig.as_mut_ptr(),
        )
    };
    TritSignature { bytes: sig, active }
}

pub fn dot_i2s(a: &TritSignature, b: &TritSignature) -> i32 {
    unsafe { junior_i2s_dot_neon(a.bytes.as_ptr(), b.bytes.as_ptr(), TRIT_PACKED_BYTES) }
}

pub fn gemv_arena_ffi(query: &TritSignature, arena_sigs: &[u8], out_dots: &mut [i32]) {
    let rows = out_dots.len();
    assert_eq!(arena_sigs.len(), rows * TRIT_PACKED_BYTES);
    unsafe {
        junior_i2s_gemv(
            arena_sigs.as_ptr(),
            query.bytes.as_ptr(),
            rows,
            TRIT_PACKED_BYTES,
            out_dots.as_mut_ptr(),
        );
    }
}

pub fn gemv_arena_rust_swar64(prep: &PreparedQuerySwar64, arena_sigs: &[u8], out_dots: &mut [i32]) {
    let rows = out_dots.len();
    assert_eq!(arena_sigs.len(), rows * TRIT_PACKED_BYTES);
    for (r, out) in out_dots.iter_mut().enumerate() {
        let start = r * TRIT_PACKED_BYTES;
        *out = prep.dot_candidate(&arena_sigs[start..start + TRIT_PACKED_BYTES]);
    }
}

/// High-throughput n >= 1e5 contiguous arena batch ranker (zero per-item heap allocation).
pub fn rank_arena(query: &TritSignature, arena_sigs: &[u8], arena_actives: &[i32], out_scores: &mut [f32]) {
    let n = arena_actives.len();
    assert_eq!(arena_sigs.len(), n * TRIT_PACKED_BYTES);
    assert_eq!(out_scores.len(), n);
    unsafe {
        junior_i2s_rank_batch(
            query.bytes.as_ptr(),
            query.active,
            arena_sigs.as_ptr(),
            arena_actives.as_ptr(),
            n,
            TRIT_PACKED_BYTES,
            out_scores.as_mut_ptr(),
        );
    }
}
