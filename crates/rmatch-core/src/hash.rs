//! Fast non-cryptographic hashing for internal tables, blocking keys, and section checksums.
//!
//! Includes `FxHash` (`FastMap`/`FastSet`), 64-bit FNV-1a, splitmix64/Murmur-style mixing for
//! `MinHash` shingles, and hardware-accelerated CRC32C (SSE4.2 on `x86_64`, slice-by-8 Castagnoli
//! fallback elsewhere).

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// Fast multiply-XOR hasher for internal integer-keyed maps.
#[derive(Debug, Default)]
pub struct FxHasher {
    state: u64,
}

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

impl FxHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.state = (self.state.rotate_left(5) ^ word).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state ^ (self.state >> 32)
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while let Some((chunk, rest)) = bytes.split_first_chunk::<8>() {
            self.add(u64::from_ne_bytes(*chunk));
            bytes = rest;
        }
        if let Some((chunk, rest)) = bytes.split_first_chunk::<4>() {
            self.add(u64::from(u32::from_ne_bytes(*chunk)));
            bytes = rest;
        }
        for &b in bytes {
            self.add(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
}

pub type FastHasher = BuildHasherDefault<FxHasher>;
pub type FastMap<K, V> = HashMap<K, V, FastHasher>;
pub type FastSet<K> = HashSet<K, FastHasher>;

/// Initial FNV-1a-64 offset basis.
pub const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// Update a running 64-bit FNV-1a state with `bytes`.
#[must_use]
#[inline]
pub fn fnv1a_64_update(mut state: u64, bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x0100_0000_01b3;
    for &b in bytes {
        state ^= u64::from(b);
        state = state.wrapping_mul(PRIME);
    }
    state
}

/// 64-bit FNV-1a hash (stable across platforms and matches `RGRAPH01` key hashing).
#[must_use]
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_64_update(FNV1A_64_OFFSET, bytes)
}

/// `SplitMix64` bijective avalanche mixer (used for `MinHash` permutations and deterministic PRNG).
#[must_use]
#[inline]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Reversed Castagnoli CRC32C polynomial (`0x1EDC6F41` bit-reversed).
const CRC32C_POLY: u32 = 0x82f6_3b78;

/// Precomputed slice-by-8 lookup tables for software CRC32C.
const CRC32C_TABLES: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0u32;
    while i < 256 {
        let mut crc = i;
        let mut bit = 0;
        while bit < 8 {
            crc = if (crc & 1) != 0 { (crc >> 1) ^ CRC32C_POLY } else { crc >> 1 };
            bit += 1;
        }
        t[0][i as usize] = crc;
        i += 1;
    }
    let mut k = 1usize;
    while k < 8 {
        let mut j = 0usize;
        while j < 256 {
            let prev = t[k - 1][j];
            t[k][j] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            j += 1;
        }
        k += 1;
    }
    t
};

/// Pure-Rust slice-by-8 CRC32C (Castagnoli) streaming update.
#[must_use]
pub fn crc32c_software_update(initial_crc: u32, bytes: &[u8]) -> u32 {
    let mut crc = !initial_crc;
    let (chunks, remainder) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let lo = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ crc;
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = CRC32C_TABLES[7][(lo & 0xff) as usize]
            ^ CRC32C_TABLES[6][((lo >> 8) & 0xff) as usize]
            ^ CRC32C_TABLES[5][((lo >> 16) & 0xff) as usize]
            ^ CRC32C_TABLES[4][(lo >> 24) as usize]
            ^ CRC32C_TABLES[3][(hi & 0xff) as usize]
            ^ CRC32C_TABLES[2][((hi >> 8) & 0xff) as usize]
            ^ CRC32C_TABLES[1][((hi >> 16) & 0xff) as usize]
            ^ CRC32C_TABLES[0][(hi >> 24) as usize];
    }
    for &b in remainder {
        crc = (crc >> 8) ^ CRC32C_TABLES[0][((crc ^ u32::from(b)) & 0xff) as usize];
    }
    !crc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
fn crc32c_sse42_update(initial_crc: u32, bytes: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u64};

    let mut crc = u64::from(!initial_crc);
    let (chunks, remainder) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let word = u64::from_le_bytes(*chunk);
        crc = _mm_crc32_u64(crc, word);
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "SSE4.2 CRC32C accumulator uses only the low 32 bits of the u64 register"
    )]
    let mut crc32 = crc as u32;
    for &b in remainder {
        crc32 = _mm_crc32_u8(crc32, b);
    }
    !crc32
}

/// Hardware-accelerated CRC32C (Castagnoli) streaming update.
#[must_use]
#[inline]
pub fn crc32c_update(initial_crc: u32, bytes: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 support was checked dynamically above.
            return unsafe { crc32c_sse42_update(initial_crc, bytes) };
        }
    }
    crc32c_software_update(initial_crc, bytes)
}

/// Hardware-accelerated CRC32C (Castagnoli) checksum.
#[must_use]
#[inline]
pub fn crc32c(bytes: &[u8]) -> u32 {
    crc32c_update(0, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32c_matches_rfc3720_test_vector() {
        let msg = b"123456789";
        assert_eq!(crc32c_software_update(0, msg), 0xe306_9283);
        assert_eq!(crc32c(msg), 0xe306_9283);
        let split = crc32c_update(crc32c_update(0, &msg[..4]), &msg[4..]);
        assert_eq!(split, 0xe306_9283);
    }

    #[test]
    fn fnv1a_known_values() {
        assert_eq!(fnv1a_64(b""), FNV1A_64_OFFSET);
        assert_ne!(fnv1a_64(b"alice"), fnv1a_64(b"bob"));
    }
}
