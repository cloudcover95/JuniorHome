// SPDX-License-Identifier: MIT
// Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
// Protocol: goldend-osai-omega/1
//
// Zero-crate concurrent trit packer.
// Uses std::thread + channels so packing of large batches can run off the main path.
// No tokio, no external crates.

use std::sync::mpsc;
use std::thread;

/// Pack a slice of trits {-1,0,1} into I2_S bytes (4 trits per byte).
pub fn pack_trits(trits: &[i8]) -> Vec<u8> {
    let n_bytes = trits.len() / 4;
    let mut out = vec![0u8; n_bytes];
    for i in 0..n_bytes {
        let mut acc = 0u8;
        for k in 0..4 {
            let t = trits[i * 4 + k];
            let code = if t > 0 { 1 } else if t < 0 { 2 } else { 0 };
            acc |= code << (k * 2);
        }
        out[i] = acc;
    }
    out
}

/// Concurrent pack: split work across threads, collect results.
pub fn pack_trits_concurrent(trits: &[i8], threads: usize) -> Vec<u8> {
    if threads <= 1 || trits.len() < 64 {
        return pack_trits(trits);
    }
    let chunk = (trits.len() / 4 / threads) * 4;
    if chunk == 0 {
        return pack_trits(trits);
    }
    let (tx, rx) = mpsc::channel();
    let mut handles = vec![];
    for t in 0..threads {
        let start = t * chunk;
        let end = if t == threads - 1 { trits.len() } else { start + chunk };
        if start >= end {
            continue;
        }
        let slice = trits[start..end].to_vec();
        let tx = tx.clone();
        handles.push(thread::spawn(move || {
            let packed = pack_trits(&slice);
            let _ = tx.send((t, packed));
        }));
    }
    drop(tx);
    let mut parts: Vec<(usize, Vec<u8>)> = rx.iter().collect();
    for h in handles {
        let _ = h.join();
    }
    parts.sort_by_key(|p| p.0);
    parts.into_iter().flat_map(|p| p.1).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip_small() {
        let trits = vec![1i8, -1, 0, 1, 0, 0, -1, 1];
        let packed = pack_trits(&trits);
        assert_eq!(packed.len(), 2);
        let concurrent = pack_trits_concurrent(&trits, 2);
        assert_eq!(packed, concurrent);
    }
}
