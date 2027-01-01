//! Privacy-Preserving Record Linkage (PPRL) normalizer, blinded HMAC-SHA256 tokens,
//! and salted character q-gram Bloom filters with Dice similarity.
//!
//! Security & privacy invariants:
//! - `#![forbid(unsafe_code)]`, zero panics on arbitrary UTF-8 (including KZ/RU Cyrillic,
//!   combining diacritics, and multi-byte characters).
//! - Versioned secret keys (`key_id` + [`PprlKey`]) implement [`ZeroizeOnDrop`], redact
//!   secrets in [`fmt::Debug`], and intentionally omit `Serialize` / `Deserialize` to prevent
//!   accidental secret export.
//! - Domain-separated HMAC-SHA256 tokens bind `(version, key_id, field, normalized_value)` so
//!   identical values in different fields or under different key rotations produce unlinkable
//!   digests; empty normalized values yield `None` (never hashed).
//! - Salted q-gram Bloom filters validate all bit parameters (`m_bits`, `k_hashes`, `q_gram_len`)
//!   against overflow and `DoS` bounds, use `u128` Kirsch-Mitzenmacher double-hashing, and slice
//!   strictly on Unicode `char` boundaries.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use hmac::{Hmac, KeyInit, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use zeroize::{Zeroize, ZeroizeOnDrop};

use crate::normalize::{NormalizeMode, normalize_value_cow};

type HmacSha256 = Hmac<Sha256>;

/// Minimum accepted PPRL secret key length in bytes (128 bits).
pub const MIN_PPRL_KEY_BYTES: usize = 16;
/// Maximum accepted PPRL secret key length in bytes.
pub const MAX_PPRL_KEY_BYTES: usize = 4_096;
/// Maximum length of a versioned `key_id`.
pub const MAX_KEY_ID_LEN: usize = 64;

/// Minimum allowed Bloom filter bit-vector length (`m_bits`).
pub const MIN_BLOOM_BITS: u32 = 64;
/// Maximum allowed Bloom filter bit-vector length (`m_bits`).
pub const MAX_BLOOM_BITS: u32 = 65_536;
/// Minimum allowed hash function count (`k_hashes`).
pub const MIN_BLOOM_HASHES: u32 = 1;
/// Maximum allowed hash function count (`k_hashes`).
pub const MAX_BLOOM_HASHES: u32 = 64;
/// Minimum allowed character q-gram width.
pub const MIN_Q_GRAM_LEN: u8 = 1;
/// Maximum allowed character q-gram width.
pub const MAX_Q_GRAM_LEN: u8 = 8;
/// Default maximum characters inspected per normalized field before safe char-boundary truncation.
pub const DEFAULT_MAX_INPUT_CHARS: usize = 4_096;
/// Hard ceiling for `BloomConfig::max_input_chars`.
pub const MAX_INPUT_CHARS_LIMIT: usize = 65_536;

/// Token prefix for v1 deterministic HMAC-SHA256 blinded tokens (`pprl1:<key_id>:<64-hex>`).
pub const PPRL_HMAC_PREFIX: &str = "pprl1";
/// Token prefix for v1 salted q-gram Bloom filters (`pprlbf1:<key_id>:<m>:<k>:<q>:<hex>`).
pub const PPRL_BLOOM_PREFIX: &str = "pprlbf1";

const HMAC_DOMAIN_V1: &[u8] = b"rmatch:pprl:hmac:v1\0";
const BLOOM_DOMAIN_V1: &[u8] = b"rmatch:pprl:bf:v1\0";

/// Error returned by PPRL key construction, Bloom filter configuration, comparison, or token decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PprlError {
    /// `key_id` is empty, longer than [`MAX_KEY_ID_LEN`], or contains disallowed characters.
    InvalidKeyId(String),
    /// Key material is shorter than [`MIN_PPRL_KEY_BYTES`], exceeds [`MAX_PPRL_KEY_BYTES`], or is all zeros.
    WeakKey { min_bytes: usize, actual_bytes: usize },
    /// Bloom filter parameter (`m_bits`, `k_hashes`, `q_gram_len`, or `max_input_chars`) is out of range.
    InvalidBloomParams(String),
    /// Attempted to compare Bloom filters produced with incompatible `key_id` or `(m, k, q)` parameters.
    IncompatibleBloomFilters { reason: String },
    /// Encoded PPRL token string is malformed or has an unsupported version/length.
    InvalidTokenFormat(String),
}

impl fmt::Display for PprlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidKeyId(msg) => write!(f, "invalid PPRL key_id: {msg}"),
            Self::WeakKey { min_bytes, actual_bytes } => {
                write!(
                    f,
                    "weak PPRL key (got {actual_bytes} bytes; require {min_bytes}..={MAX_PPRL_KEY_BYTES} non-zero bytes)"
                )
            }
            Self::InvalidBloomParams(msg) => write!(f, "invalid PPRL Bloom parameters: {msg}"),
            Self::IncompatibleBloomFilters { reason } => write!(f, "incompatible PPRL Bloom filters: {reason}"),
            Self::InvalidTokenFormat(msg) => write!(f, "invalid PPRL token format: {msg}"),
        }
    }
}

impl std::error::Error for PprlError {}

/// Validate a PPRL `key_id` (`^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`).
///
/// Restricting `key_id` to URL/token-safe ASCII prevents delimiter injection in versioned tokens
/// (`pprl1:<key_id>:<hex>`).
#[must_use]
pub fn is_valid_key_id(key_id: &str) -> bool {
    let bytes = key_id.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_KEY_ID_LEN {
        return false;
    }
    if !bytes[0].is_ascii_alphanumeric() {
        return false;
    }
    bytes[1..].iter().all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Versioned PPRL secret key wrapper with automatic [`ZeroizeOnDrop`] and redacted [`fmt::Debug`].
///
/// Intentionally does not implement `Serialize`, `Deserialize`, or `Display` so raw key bytes
/// cannot accidentally leak into JSON responses, TOML configs, or logs.
pub struct PprlKey {
    key_id: String,
    secret: Vec<u8>,
}

impl PprlKey {
    /// Create a validated versioned PPRL key.
    ///
    /// # Errors
    ///
    /// Returns [`PprlError::InvalidKeyId`] if `key_id` does not match `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`,
    /// or [`PprlError::WeakKey`] if `secret` is shorter than [`MIN_PPRL_KEY_BYTES`], longer than
    /// [`MAX_PPRL_KEY_BYTES`], or consists exclusively of zero bytes. Any rejected secret buffer is
    /// zeroized before returning.
    pub fn new(key_id: impl Into<String>, secret: impl Into<Vec<u8>>) -> Result<Self, PprlError> {
        let key_id = key_id.into();
        let mut secret = secret.into();
        if !is_valid_key_id(&key_id) {
            secret.zeroize();
            return Err(PprlError::InvalidKeyId("must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$".to_string()));
        }
        let actual_bytes = secret.len();
        if !(MIN_PPRL_KEY_BYTES..=MAX_PPRL_KEY_BYTES).contains(&actual_bytes) || secret.iter().all(|&b| b == 0) {
            secret.zeroize();
            return Err(PprlError::WeakKey { min_bytes: MIN_PPRL_KEY_BYTES, actual_bytes });
        }
        Ok(Self { key_id, secret })
    }

    /// Create a validated versioned PPRL key from an even-length hexadecimal string.
    ///
    /// # Errors
    ///
    /// Returns [`PprlError::InvalidTokenFormat`] if `hex_secret` is not valid hexadecimal, or
    /// [`PprlError::InvalidKeyId`] / [`PprlError::WeakKey`] if key validation fails.
    pub fn from_hex(key_id: impl Into<String>, hex_secret: &str) -> Result<Self, PprlError> {
        let trimmed = hex_secret.trim();
        let max_hex_len = MAX_PPRL_KEY_BYTES.saturating_mul(2);
        if trimmed.len() > max_hex_len {
            return Err(PprlError::WeakKey { min_bytes: MIN_PPRL_KEY_BYTES, actual_bytes: trimmed.len() / 2 });
        }
        let bytes = hex_decode(trimmed)?;
        Self::new(key_id, bytes)
    }

    /// Return the version identifier bound into every token produced by this key.
    #[must_use]
    pub fn key_id(&self) -> &str {
        &self.key_id
    }

    /// Return the secret key length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.secret.len()
    }

    /// Always `false` for constructed [`PprlKey`] instances (minimum length is [`MIN_PPRL_KEY_BYTES`]).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.secret.is_empty()
    }

    fn hmac_sha256_chunks(&self, chunks: &[&[u8]]) -> [u8; 32] {
        // HMAC-SHA256 accepts arbitrary key sizes; this fallback never panics.
        let Ok(mut mac) = HmacSha256::new_from_slice(&self.secret) else {
            return [0u8; 32];
        };
        for chunk in chunks {
            mac.update(chunk);
        }
        let result = mac.finalize().into_bytes();
        let mut out = [0u8; 32];
        out.copy_from_slice(result.as_slice());
        out
    }
}

impl Drop for PprlKey {
    fn drop(&mut self) {
        self.secret.zeroize();
    }
}

impl ZeroizeOnDrop for PprlKey {}

impl fmt::Debug for PprlKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PprlKey")
            .field("key_id", &self.key_id)
            .field("secret", &"[redacted]")
            .field("len", &self.secret.len())
            .finish()
    }
}

#[derive(Deserialize)]
struct RawPprlHmacToken {
    version: u8,
    key_id: String,
    digest: [u8; 32],
}

impl TryFrom<RawPprlHmacToken> for PprlHmacToken {
    type Error = PprlError;

    fn try_from(raw: RawPprlHmacToken) -> Result<Self, Self::Error> {
        if raw.version != 1 {
            return Err(PprlError::InvalidTokenFormat(format!("unsupported PPRL token version {}", raw.version)));
        }
        if !is_valid_key_id(&raw.key_id) {
            return Err(PprlError::InvalidKeyId(format!("invalid key_id '{}' in deserialized token", raw.key_id)));
        }
        Ok(Self { version: raw.version, key_id: raw.key_id, digest: raw.digest })
    }
}

/// Deterministic versioned HMAC-SHA256 blinded token for exact privacy-preserving matching.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "RawPprlHmacToken")]
pub struct PprlHmacToken {
    /// Format version (`1`).
    pub version: u8,
    /// Key version identifier bound into the HMAC domain separator.
    pub key_id: String,
    /// 256-bit HMAC-SHA256 digest.
    pub digest: [u8; 32],
}

impl PprlHmacToken {
    /// Encode as `"pprl1:<key_id>:<64-lowercase-hex>"`.
    #[must_use]
    pub fn to_prefixed_hex(&self) -> String {
        format!("{PPRL_HMAC_PREFIX}:{}:{}", self.key_id, hex_encode(&self.digest))
    }

    /// Decode a `"pprl1:<key_id>:<64-hex>"` blinded token string.
    ///
    /// # Errors
    ///
    /// Returns [`PprlError::InvalidTokenFormat`] or [`PprlError::InvalidKeyId`] if the token
    /// prefix, key ID, or hex digest is invalid.
    pub fn from_prefixed_hex(encoded: &str) -> Result<Self, PprlError> {
        let mut parts = encoded.trim().split(':');
        let prefix = parts.next().ok_or_else(|| PprlError::InvalidTokenFormat("empty token".to_string()))?;
        if prefix != PPRL_HMAC_PREFIX {
            return Err(PprlError::InvalidTokenFormat(format!("expected prefix '{PPRL_HMAC_PREFIX}', got '{prefix}'")));
        }
        let key_id = parts.next().ok_or_else(|| PprlError::InvalidTokenFormat("missing key_id".to_string()))?;
        if !is_valid_key_id(key_id) {
            return Err(PprlError::InvalidKeyId(format!("invalid key_id '{key_id}' in token")));
        }
        let hex_digest = parts.next().ok_or_else(|| PprlError::InvalidTokenFormat("missing hex digest".to_string()))?;
        if parts.next().is_some() {
            return Err(PprlError::InvalidTokenFormat("unexpected trailing ':' segment".to_string()));
        }
        if hex_digest.len() != 64 {
            return Err(PprlError::InvalidTokenFormat(format!(
                "expected 64 hex chars (32-byte digest), got {} chars",
                hex_digest.len()
            )));
        }
        let raw = hex_decode(hex_digest)?;
        if raw.len() != 32 {
            return Err(PprlError::InvalidTokenFormat(format!(
                "expected 32-byte digest (64 hex chars), got {} bytes",
                raw.len()
            )));
        }
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&raw);
        Ok(Self { version: 1, key_id: key_id.to_string(), digest })
    }

    /// Constant-time comparison of two blinded HMAC tokens (requires matching `version` and `key_id`).
    #[must_use]
    pub fn constant_time_eq(&self, other: &Self) -> bool {
        if self.version != other.version || self.key_id != other.key_id {
            return false;
        }
        let mut diff = 0u8;
        for (a, b) in self.digest.iter().zip(other.digest.iter()) {
            diff |= std::hint::black_box(a ^ b);
        }
        std::hint::black_box(diff) == 0
    }
}

/// Compute a deterministic, domain-separated HMAC-SHA256 blinded token after applying `mode`.
///
/// Returns `None` when the normalized value is empty so blank/missing PII attributes are never
/// hashed into a colliding sentinel token.
#[must_use]
pub fn pprl_hmac_token(key: &PprlKey, field: &str, value: &str, mode: NormalizeMode) -> Option<PprlHmacToken> {
    let norm = normalize_value_cow(value, mode);
    if norm.is_empty() {
        return None;
    }
    let field_bytes = field.as_bytes();
    let field_len_be = u32::try_from(field_bytes.len()).unwrap_or(u32::MAX).to_be_bytes();
    let digest = key.hmac_sha256_chunks(&[
        HMAC_DOMAIN_V1,
        key.key_id().as_bytes(),
        b"\0",
        &field_len_be,
        field_bytes,
        b"\0",
        norm.as_bytes(),
    ]);
    Some(PprlHmacToken { version: 1, key_id: key.key_id().to_string(), digest })
}

/// Convenience helper returning the versioned string `"pprl1:<key_id>:<64-hex>"`, or `None` if empty.
#[must_use]
pub fn pprl_blind_value(key: &PprlKey, field: &str, value: &str, mode: NormalizeMode) -> Option<String> {
    pprl_hmac_token(key, field, value, mode).map(|t| t.to_prefixed_hex())
}

/// Configuration for salted character q-gram Bloom filters (Schnell et al. PPRL).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BloomConfig {
    /// Total bit-vector length (`m`), constrained to `[64, 65_536]`.
    pub m_bits: u32,
    /// Number of keyed hash probes per q-gram (`k`), constrained to `[1, 64]`.
    pub k_hashes: u32,
    /// Character q-gram length (`q`), constrained to `[1, 8]`.
    pub q_gram_len: u8,
    /// Pad normalized text with boundary markers before extracting character q-grams.
    pub pad_boundaries: bool,
    /// Maximum Unicode scalar values (`char`s) read per field (safely bounded on char boundaries).
    pub max_input_chars: usize,
}

impl Default for BloomConfig {
    fn default() -> Self {
        Self {
            m_bits: 1_024,
            k_hashes: 15,
            q_gram_len: 2,
            pad_boundaries: true,
            max_input_chars: DEFAULT_MAX_INPUT_CHARS,
        }
    }
}

impl BloomConfig {
    /// Construct and validate a [`BloomConfig`] with custom `(m_bits, k_hashes, q_gram_len)`.
    ///
    /// # Errors
    ///
    /// Returns [`PprlError::InvalidBloomParams`] if any parameter is outside safe bounds.
    pub fn try_new(m_bits: u32, k_hashes: u32, q_gram_len: u8) -> Result<Self, PprlError> {
        let cfg = Self { m_bits, k_hashes, q_gram_len, ..Self::default() };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate all Bloom filter bit parameters against overflow and `DoS` ceilings.
    ///
    /// # Errors
    ///
    /// Returns [`PprlError::InvalidBloomParams`] when any parameter violates its safe range.
    pub fn validate(&self) -> Result<(), PprlError> {
        if !(MIN_BLOOM_BITS..=MAX_BLOOM_BITS).contains(&self.m_bits) {
            return Err(PprlError::InvalidBloomParams(format!(
                "m_bits={} out of allowed range {MIN_BLOOM_BITS}..={MAX_BLOOM_BITS}",
                self.m_bits
            )));
        }
        if !(MIN_BLOOM_HASHES..=MAX_BLOOM_HASHES).contains(&self.k_hashes) {
            return Err(PprlError::InvalidBloomParams(format!(
                "k_hashes={} out of allowed range {MIN_BLOOM_HASHES}..={MAX_BLOOM_HASHES}",
                self.k_hashes
            )));
        }
        if !(MIN_Q_GRAM_LEN..=MAX_Q_GRAM_LEN).contains(&self.q_gram_len) {
            return Err(PprlError::InvalidBloomParams(format!(
                "q_gram_len={} out of allowed range {MIN_Q_GRAM_LEN}..={MAX_Q_GRAM_LEN}",
                self.q_gram_len
            )));
        }
        if self.max_input_chars == 0 || self.max_input_chars > MAX_INPUT_CHARS_LIMIT {
            return Err(PprlError::InvalidBloomParams(format!(
                "max_input_chars={} out of allowed range 1..={MAX_INPUT_CHARS_LIMIT}",
                self.max_input_chars
            )));
        }
        Ok(())
    }

    fn word_count(self) -> usize {
        (self.m_bits as usize).div_ceil(64)
    }

    fn byte_count(self) -> usize {
        (self.m_bits as usize).div_ceil(8)
    }
}

#[derive(Deserialize)]
struct RawBloomFilter {
    key_id: String,
    m_bits: u32,
    k_hashes: u32,
    q_gram_len: u8,
    words: Vec<u64>,
}

impl TryFrom<RawBloomFilter> for BloomFilter {
    type Error = PprlError;

    fn try_from(raw: RawBloomFilter) -> Result<Self, Self::Error> {
        if !is_valid_key_id(&raw.key_id) {
            return Err(PprlError::InvalidKeyId(format!("invalid key_id '{}' in Bloom filter", raw.key_id)));
        }
        let cfg = BloomConfig::try_new(raw.m_bits, raw.k_hashes, raw.q_gram_len)?;
        if raw.words.len() != cfg.word_count() {
            return Err(PprlError::InvalidTokenFormat(format!(
                "expected {} u64 words for m_bits={}, got {}",
                cfg.word_count(),
                raw.m_bits,
                raw.words.len()
            )));
        }
        let rem_bits = raw.m_bits % 64;
        if rem_bits != 0 {
            let valid_mask = (1u64 << rem_bits) - 1;
            if raw.words.last().is_some_and(|&w| (w & !valid_mask) != 0) {
                return Err(PprlError::InvalidTokenFormat("non-zero trailing padding bits beyond m_bits".to_string()));
            }
        }
        Ok(Self {
            key_id: raw.key_id,
            m_bits: raw.m_bits,
            k_hashes: raw.k_hashes,
            q_gram_len: raw.q_gram_len,
            words: raw.words,
        })
    }
}

/// Salted character q-gram Bloom filter supporting privacy-preserving Dice & Jaccard similarity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawBloomFilter")]
pub struct BloomFilter {
    key_id: String,
    m_bits: u32,
    k_hashes: u32,
    q_gram_len: u8,
    words: Vec<u64>,
}

impl BloomFilter {
    /// Encode a single normalized field value into a salted character q-gram [`BloomFilter`].
    ///
    /// Returns `Ok(None)` when the normalized value is empty.
    ///
    /// # Errors
    ///
    /// Returns [`PprlError::InvalidBloomParams`] if `cfg` fails validation.
    pub fn encode(
        key: &PprlKey,
        cfg: &BloomConfig,
        field: &str,
        value: &str,
        mode: NormalizeMode,
    ) -> Result<Option<Self>, PprlError> {
        Self::encode_fields(key, cfg, &[(field, value, mode)])
    }

    /// Encode one or more `(field, value, mode)` tuples into a composite Cryptographic Long-Term
    /// Key (CLK) [`BloomFilter`] with per-field HMAC-SHA256 salting.
    ///
    /// Returns `Ok(None)` if every provided field normalizes to empty.
    ///
    /// # Errors
    ///
    /// Returns [`PprlError::InvalidBloomParams`] if `cfg` fails validation.
    pub fn encode_fields(
        key: &PprlKey,
        cfg: &BloomConfig,
        fields: &[(&str, &str, NormalizeMode)],
    ) -> Result<Option<Self>, PprlError> {
        cfg.validate()?;
        let mut words = vec![0u64; cfg.word_count()];
        let mut inserted_any = false;
        let q = usize::from(cfg.q_gram_len);
        let m_u128 = u128::from(cfg.m_bits);

        let mut chars_buf: Vec<char> = Vec::new();
        let mut qgram_utf8 = String::with_capacity(q.saturating_mul(4));

        for &(field, raw_value, mode) in fields {
            let norm = normalize_value_cow(raw_value, mode);
            if norm.is_empty() {
                continue;
            }
            inserted_any = true;
            chars_buf.clear();
            if cfg.pad_boundaries {
                chars_buf.push('\u{0002}');
            }
            chars_buf.extend(norm.chars().take(cfg.max_input_chars));
            if cfg.pad_boundaries {
                chars_buf.push('\u{0003}');
            }

            let field_bytes = field.as_bytes();
            let field_len_be = u32::try_from(field_bytes.len()).unwrap_or(u32::MAX).to_be_bytes();

            if chars_buf.len() < q {
                qgram_utf8.clear();
                for &ch in &chars_buf {
                    qgram_utf8.push(ch);
                }
                insert_qgram(key, field_len_be, field_bytes, qgram_utf8.as_bytes(), cfg.k_hashes, m_u128, &mut words);
            } else {
                for window in chars_buf.windows(q) {
                    qgram_utf8.clear();
                    for &ch in window {
                        qgram_utf8.push(ch);
                    }
                    insert_qgram(
                        key,
                        field_len_be,
                        field_bytes,
                        qgram_utf8.as_bytes(),
                        cfg.k_hashes,
                        m_u128,
                        &mut words,
                    );
                }
            }
        }

        if !inserted_any {
            return Ok(None);
        }

        Ok(Some(Self {
            key_id: key.key_id().to_string(),
            m_bits: cfg.m_bits,
            k_hashes: cfg.k_hashes,
            q_gram_len: cfg.q_gram_len,
            words,
        }))
    }

    /// Return the versioned `key_id` used to build this Bloom filter.
    #[must_use]
    pub fn key_id(&self) -> &str {
        &self.key_id
    }

    /// Return the bit-vector length `m`.
    #[must_use]
    pub const fn m_bits(&self) -> u32 {
        self.m_bits
    }

    /// Return the hash count `k`.
    #[must_use]
    pub const fn k_hashes(&self) -> u32 {
        self.k_hashes
    }

    /// Return the character q-gram width `q`.
    #[must_use]
    pub const fn q_gram_len(&self) -> u8 {
        self.q_gram_len
    }

    /// Return the number of set (`1`) bits in the Bloom filter.
    #[must_use]
    pub fn popcount(&self) -> u64 {
        self.words.iter().map(|&w| u64::from(w.count_ones())).sum()
    }

    /// Return the fraction of set bits (`popcount / m_bits`) in `[0.0, 1.0]`.
    #[must_use]
    #[expect(clippy::cast_precision_loss, reason = "popcount <= 65_536 fits exactly in f64")]
    pub fn fill_ratio(&self) -> f64 {
        self.popcount() as f64 / f64::from(self.m_bits)
    }

    /// Compute the Sørensen–Dice coefficient `2 * |A ∩ B| / (|A| + |B|)` in `[0.0, 1.0]`.
    ///
    /// Returns `Ok(0.0)` if both filters have zero set bits (never `NaN`).
    ///
    /// # Errors
    ///
    /// Returns [`PprlError::IncompatibleBloomFilters`] if `key_id`, `m_bits`, `k_hashes`,
    /// `q_gram_len`, or internal word counts differ.
    #[expect(clippy::cast_precision_loss, reason = "bit counts <= 65_536 fit exactly in f64")]
    pub fn dice_similarity(&self, other: &Self) -> Result<f64, PprlError> {
        self.check_compatible(other)?;
        let a = self.popcount();
        let b = other.popcount();
        let denom = a.saturating_add(b);
        if denom == 0 {
            return Ok(0.0);
        }
        let common: u64 = self.words.iter().zip(&other.words).map(|(&wa, &wb)| u64::from((wa & wb).count_ones())).sum();
        Ok((2.0 * common as f64) / denom as f64)
    }

    /// Compute the Jaccard similarity `|A ∩ B| / |A ∪ B|` in `[0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`PprlError::IncompatibleBloomFilters`] if filter metadata differs.
    #[expect(clippy::cast_precision_loss, reason = "bit counts <= 65_536 fit exactly in f64")]
    pub fn jaccard_similarity(&self, other: &Self) -> Result<f64, PprlError> {
        self.check_compatible(other)?;
        let mut inter = 0u64;
        let mut uni = 0u64;
        for (&wa, &wb) in self.words.iter().zip(&other.words) {
            inter = inter.saturating_add(u64::from((wa & wb).count_ones()));
            uni = uni.saturating_add(u64::from((wa | wb).count_ones()));
        }
        if uni == 0 {
            return Ok(0.0);
        }
        Ok(inter as f64 / uni as f64)
    }

    /// Encode this Bloom filter into a portable string token:
    /// `"pprlbf1:<key_id>:<m_bits>:<k_hashes>:<q_gram_len>:<hex_bytes>"`.
    #[must_use]
    pub fn to_hex_token(&self) -> String {
        let byte_len = (self.m_bits as usize).div_ceil(8);
        let mut raw = Vec::with_capacity(byte_len);
        for &word in &self.words {
            raw.extend_from_slice(&word.to_le_bytes());
        }
        raw.truncate(byte_len);
        format!(
            "{PPRL_BLOOM_PREFIX}:{}:{}:{}:{}:{}",
            self.key_id,
            self.m_bits,
            self.k_hashes,
            self.q_gram_len,
            hex_encode(&raw)
        )
    }

    /// Decode a portable `"pprlbf1:<key_id>:<m_bits>:<k_hashes>:<q_gram_len>:<hex_bytes>"` token.
    ///
    /// Rejects out-of-range parameters, truncated/oversized payloads, or non-zero padding bits
    /// beyond `m_bits`.
    ///
    /// # Errors
    ///
    /// Returns [`PprlError`] if the token format, `key_id`, Bloom parameters, or byte payload is invalid.
    pub fn from_hex_token(encoded: &str) -> Result<Self, PprlError> {
        let mut parts = encoded.trim().split(':');
        let prefix = parts.next().ok_or_else(|| PprlError::InvalidTokenFormat("empty Bloom token".to_string()))?;
        if prefix != PPRL_BLOOM_PREFIX {
            return Err(PprlError::InvalidTokenFormat(format!(
                "expected prefix '{PPRL_BLOOM_PREFIX}', got '{prefix}'"
            )));
        }
        let key_id = parts.next().ok_or_else(|| PprlError::InvalidTokenFormat("missing key_id".to_string()))?;
        if !is_valid_key_id(key_id) {
            return Err(PprlError::InvalidKeyId(format!("invalid key_id '{key_id}' in Bloom token")));
        }
        let m_str = parts.next().ok_or_else(|| PprlError::InvalidTokenFormat("missing m_bits".to_string()))?;
        let k_str = parts.next().ok_or_else(|| PprlError::InvalidTokenFormat("missing k_hashes".to_string()))?;
        let q_str = parts.next().ok_or_else(|| PprlError::InvalidTokenFormat("missing q_gram_len".to_string()))?;
        let hex_bits = parts.next().ok_or_else(|| PprlError::InvalidTokenFormat("missing bit payload".to_string()))?;
        if parts.next().is_some() {
            return Err(PprlError::InvalidTokenFormat("unexpected trailing ':' segment".to_string()));
        }

        let m_bits: u32 =
            m_str.parse().map_err(|_| PprlError::InvalidBloomParams(format!("invalid m_bits '{m_str}'")))?;
        let k_hashes: u32 =
            k_str.parse().map_err(|_| PprlError::InvalidBloomParams(format!("invalid k_hashes '{k_str}'")))?;
        let q_gram_len: u8 =
            q_str.parse().map_err(|_| PprlError::InvalidBloomParams(format!("invalid q_gram_len '{q_str}'")))?;
        let cfg = BloomConfig::try_new(m_bits, k_hashes, q_gram_len)?;

        let expected_bytes = cfg.byte_count();
        let expected_hex_len = expected_bytes.saturating_mul(2);
        if hex_bits.len() != expected_hex_len {
            return Err(PprlError::InvalidTokenFormat(format!(
                "expected {expected_hex_len} hex chars ({expected_bytes} bytes) for m_bits={m_bits}, got {} chars",
                hex_bits.len()
            )));
        }
        let raw = hex_decode(hex_bits)?;
        if raw.len() != expected_bytes {
            return Err(PprlError::InvalidTokenFormat(format!(
                "expected {expected_bytes} Bloom payload bytes for m_bits={m_bits}, got {}",
                raw.len()
            )));
        }

        let rem_bits = (m_bits % 8) as u8;
        if rem_bits != 0 {
            let valid_mask = (1u8 << rem_bits) - 1;
            if raw.last().is_some_and(|&b| (b & !valid_mask) != 0) {
                return Err(PprlError::InvalidTokenFormat("non-zero trailing padding bits beyond m_bits".to_string()));
            }
        }

        let mut words = vec![0u64; cfg.word_count()];
        for (wi, chunk) in raw.chunks(8).enumerate() {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            words[wi] = u64::from_le_bytes(buf);
        }

        Ok(Self { key_id: key_id.to_string(), m_bits, k_hashes, q_gram_len, words })
    }

    fn check_compatible(&self, other: &Self) -> Result<(), PprlError> {
        if self.key_id != other.key_id {
            return Err(PprlError::IncompatibleBloomFilters {
                reason: format!("key_id mismatch ('{}' vs '{}')", self.key_id, other.key_id),
            });
        }
        if self.m_bits != other.m_bits || self.k_hashes != other.k_hashes || self.q_gram_len != other.q_gram_len {
            return Err(PprlError::IncompatibleBloomFilters {
                reason: format!(
                    "parameter mismatch (m={},k={},q={} vs m={},k={},q={})",
                    self.m_bits, self.k_hashes, self.q_gram_len, other.m_bits, other.k_hashes, other.q_gram_len
                ),
            });
        }
        if self.words.len() != other.words.len() {
            return Err(PprlError::IncompatibleBloomFilters { reason: "word vector length mismatch".to_string() });
        }
        Ok(())
    }
}

fn insert_qgram(
    key: &PprlKey,
    field_len_be: [u8; 4],
    field_bytes: &[u8],
    qgram_bytes: &[u8],
    k_hashes: u32,
    m_u128: u128,
    words: &mut [u64],
) {
    let mac = key.hmac_sha256_chunks(&[
        BLOOM_DOMAIN_V1,
        key.key_id().as_bytes(),
        b"\0",
        &field_len_be,
        field_bytes,
        b"\0",
        qgram_bytes,
    ]);
    let h1 = u64::from_le_bytes([mac[0], mac[1], mac[2], mac[3], mac[4], mac[5], mac[6], mac[7]]);
    let h2 = u64::from_le_bytes([mac[8], mac[9], mac[10], mac[11], mac[12], mac[13], mac[14], mac[15]]) | 1;
    let h1_128 = u128::from(h1);
    let h2_128 = u128::from(h2);
    for i in 0..k_hashes {
        let probe = (h1_128 + u128::from(i) * h2_128) % m_u128;
        if let Ok(bit_idx) = usize::try_from(probe) {
            let word_idx = bit_idx >> 6;
            if let Some(word) = words.get_mut(word_idx) {
                *word |= 1u64 << (bit_idx & 63);
            }
        }
    }
}

/// Reusable PPRL normalizer holding a versioned [`PprlKey`] and validated [`BloomConfig`].
#[derive(Debug)]
pub struct PprlNormalizer {
    key: PprlKey,
    bloom_config: BloomConfig,
}

impl PprlNormalizer {
    /// Construct a [`PprlNormalizer`] after validating `bloom_config`.
    ///
    /// # Errors
    ///
    /// Returns [`PprlError::InvalidBloomParams`] if `bloom_config` is invalid.
    pub fn new(key: PprlKey, bloom_config: BloomConfig) -> Result<Self, PprlError> {
        bloom_config.validate()?;
        Ok(Self { key, bloom_config })
    }

    /// Return the active versioned `key_id`.
    #[must_use]
    pub fn key_id(&self) -> &str {
        self.key.key_id()
    }

    /// Return the validated [`BloomConfig`].
    #[must_use]
    pub const fn bloom_config(&self) -> &BloomConfig {
        &self.bloom_config
    }

    /// Produce a deterministic normalized HMAC-SHA256 blinded token for `(field, value)`.
    #[must_use]
    pub fn blind_token(&self, field: &str, value: &str, mode: NormalizeMode) -> Option<PprlHmacToken> {
        pprl_hmac_token(&self.key, field, value, mode)
    }

    /// Produce a salted character q-gram [`BloomFilter`] for `(field, value)`.
    ///
    /// Returns `None` if the normalized value is empty.
    #[must_use]
    pub fn blind_bloom(&self, field: &str, value: &str, mode: NormalizeMode) -> Option<BloomFilter> {
        BloomFilter::encode(&self.key, &self.bloom_config, field, value, mode).ok().flatten()
    }

    /// Produce a composite multi-field CLK [`BloomFilter`] across `fields`.
    #[must_use]
    pub fn blind_composite_bloom(&self, fields: &[(&str, &str, NormalizeMode)]) -> Option<BloomFilter> {
        BloomFilter::encode_fields(&self.key, &self.bloom_config, fields).ok().flatten()
    }

    /// Blind every configured `(field, NormalizeMode)` present in `record` into deterministic
    /// `"pprl1:<key_id>:<hex>"` strings without retaining raw PII.
    #[must_use]
    pub fn blind_record(
        &self,
        record: &HashMap<String, String>,
        field_modes: &[(&str, NormalizeMode)],
    ) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        for &(field, mode) in field_modes {
            if let Some(raw) = record.get(field)
                && let Some(tok) = self.blind_token(field, raw, mode)
            {
                out.insert(field.to_string(), tok.to_prefixed_hex());
            }
        }
        out
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0f)] as char);
    }
    out
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn hex_decode(raw: &str) -> Result<Vec<u8>, PprlError> {
    let bytes = raw.as_bytes();
    if bytes.is_empty() || !bytes.len().is_multiple_of(2) {
        return Err(PprlError::InvalidTokenFormat("hex payload must have non-zero even length".to_string()));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for &[hi_b, lo_b] in bytes.as_chunks::<2>().0 {
        let (Some(hi), Some(lo)) = (hex_nibble(hi_b), hex_nibble(lo_b)) else {
            out.zeroize();
            return Err(PprlError::InvalidTokenFormat("non-hex character in payload".to_string()));
        };
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_key(id: &str) -> PprlKey {
        let secret = b"0123456789abcdef0123456789abcdef".to_vec();
        PprlKey::new(id, secret).expect("valid test key")
    }

    #[test]
    fn key_validation_debug_redaction_and_zeroize_on_drop() {
        fn assert_zeroize_on_drop<T: ZeroizeOnDrop>() {}
        assert_zeroize_on_drop::<PprlKey>();

        // Reject invalid key_id (path traversal, colons, empty, >64 chars)
        for bad_id in ["", "-leading", ".dot", "key:colon", "../escape", "key with space", &"a".repeat(65)] {
            assert!(matches!(PprlKey::new(bad_id, vec![1u8; 32]), Err(PprlError::InvalidKeyId(_))));
        }
        // Reject short and all-zero keys
        assert!(matches!(PprlKey::new("k1", vec![1u8; 15]), Err(PprlError::WeakKey { .. })));
        assert!(matches!(PprlKey::new("k1", vec![0u8; 32]), Err(PprlError::WeakKey { .. })));
        assert!(matches!(PprlKey::new("k1", vec![1u8; MAX_PPRL_KEY_BYTES + 1]), Err(PprlError::WeakKey { .. })));

        // Debug must redact raw secret bytes completely
        let secret_marker = b"SUPER_SECRET_PPRL_KEY_MATERIAL_99".to_vec();
        let key = PprlKey::new("org-2026-v1", secret_marker).expect("valid key");
        let dbg = format!("{key:?}");
        assert!(dbg.contains("org-2026-v1"));
        assert!(dbg.contains("[redacted]"));
        assert!(!dbg.contains("SUPER_SECRET"));
        assert!(!dbg.contains("MATERIAL"));
    }

    #[test]
    fn hmac_token_is_deterministic_cross_script_domain_separated_and_non_leaking() {
        let k1 = test_key("k-2026-01");
        let k2 = test_key("k-2026-02");

        // Kazakh Cyrillic and Latin transliteration normalize identically -> identical blinded token!
        let t_kz = pprl_hmac_token(&k1, "name", "Нұрлан Ахметов", NormalizeMode::KzRuLat).expect("non-empty");
        let t_lat = pprl_hmac_token(&k1, "name", "Nurlan Akhmetov", NormalizeMode::KzRuLat).expect("non-empty");
        assert!(t_kz.constant_time_eq(&t_lat));
        assert_eq!(t_kz.to_prefixed_hex(), t_lat.to_prefixed_hex());

        // Encoded token does NOT leak raw PII and round-trips cleanly
        let encoded = t_kz.to_prefixed_hex();
        assert!(encoded.starts_with("pprl1:k-2026-01:"));
        assert!(!encoded.to_ascii_lowercase().contains("nurlan"));
        assert!(!encoded.contains("Нұрлан"));
        let decoded = PprlHmacToken::from_prefixed_hex(&encoded).expect("round-trip");
        assert!(decoded.constant_time_eq(&t_kz));

        // Domain separation: same value in different field or different key_id -> distinct digest
        let t_other_field =
            pprl_hmac_token(&k1, "alias", "Nurlan Akhmetov", NormalizeMode::KzRuLat).expect("non-empty");
        assert!(!t_kz.constant_time_eq(&t_other_field));
        assert_ne!(t_kz.digest, t_other_field.digest);

        let t_other_key = pprl_hmac_token(&k2, "name", "Nurlan Akhmetov", NormalizeMode::KzRuLat).expect("non-empty");
        assert!(!t_kz.constant_time_eq(&t_other_key));
        assert_ne!(t_kz.digest, t_other_key.digest);

        // Empty / whitespace-only inputs yield None (never hashed into colliding sentinel)
        assert!(pprl_hmac_token(&k1, "name", "   ", NormalizeMode::KzRuLat).is_none());
        assert!(pprl_hmac_token(&k1, "iin_bin", "---", NormalizeMode::IinBin).is_none());
    }

    #[test]
    fn bloom_filter_handles_kk_ru_unicode_typos_and_dice_similarity() {
        let key = test_key("bloom-v1");
        let cfg = BloomConfig::default();

        // Cross-script exact match -> Dice == 1.0
        let bf_kz = BloomFilter::encode(&key, &cfg, "name", "Әлібек Қайратұлы", NormalizeMode::KzRuLat)
            .expect("valid cfg")
            .expect("non-empty");
        let bf_lat = BloomFilter::encode(&key, &cfg, "name", "Alibek Kairatuly", NormalizeMode::KzRuLat)
            .expect("valid cfg")
            .expect("non-empty");
        assert!((bf_kz.dice_similarity(&bf_lat).expect("compat") - 1.0).abs() < 1e-12);

        // 1-char typo -> high Dice similarity (> 0.75) while unrelated name -> low Dice (< 0.35)
        let bf_typo = BloomFilter::encode(&key, &cfg, "name", "Alibek Kairatuli", NormalizeMode::KzRuLat)
            .expect("valid cfg")
            .expect("non-empty");
        let bf_other = BloomFilter::encode(&key, &cfg, "name", "Динара Серикова", NormalizeMode::KzRuLat)
            .expect("valid cfg")
            .expect("non-empty");
        let sim_typo = bf_kz.dice_similarity(&bf_typo).expect("compat");
        let sim_other = bf_kz.dice_similarity(&bf_other).expect("compat");
        assert!(sim_typo > 0.75, "expected high typo Dice similarity, got {sim_typo}");
        assert!(sim_other < 0.35, "expected low unrelated Dice similarity, got {sim_other}");
        assert!(sim_typo > sim_other);

        // Single-char KK/RU / NBSP / combining mark / emoji / truncation on char boundaries -> zero panics!
        let tiny_cfg = BloomConfig { max_input_chars: 5, ..BloomConfig::default() };
        for tricky in ["ә", "Қ", "ё", "Нұрлан\u{00A0}Ахметов", "Ә\u{0301}ғқңөұүһі", "🇰🇿Қазақстан"]
        {
            let bf = BloomFilter::encode(&key, &tiny_cfg, "name", tricky, NormalizeMode::None)
                .expect("valid cfg")
                .expect("non-empty");
            assert!(bf.popcount() > 0);
            let encoded = bf.to_hex_token();
            let decoded = BloomFilter::from_hex_token(&encoded).expect("decode bloom");
            assert_eq!(bf, decoded);
        }

        // Incompatible key_id or parameters fail cleanly
        let key2 = test_key("bloom-v2");
        let bf_other_key = BloomFilter::encode(&key2, &cfg, "name", "Alibek Kairatuly", NormalizeMode::KzRuLat)
            .expect("valid cfg")
            .expect("non-empty");
        assert!(matches!(bf_kz.dice_similarity(&bf_other_key), Err(PprlError::IncompatibleBloomFilters { .. })));
    }

    #[test]
    fn bloom_params_reject_overflow_and_invalid_bounds() {
        assert!(BloomConfig::try_new(0, 15, 2).is_err());
        assert!(BloomConfig::try_new(63, 15, 2).is_err());
        assert!(BloomConfig::try_new(MAX_BLOOM_BITS + 1, 15, 2).is_err());
        assert!(BloomConfig::try_new(u32::MAX, 15, 2).is_err());
        assert!(BloomConfig::try_new(1024, 0, 2).is_err());
        assert!(BloomConfig::try_new(1024, MAX_BLOOM_HASHES + 1, 2).is_err());
        assert!(BloomConfig::try_new(1024, 15, 0).is_err());
        assert!(BloomConfig::try_new(1024, 15, MAX_Q_GRAM_LEN + 1).is_err());

        // Non-multiple-of-64 valid m_bits (e.g. 65 bits) rejects non-zero padding bits on decode
        let key = test_key("odd-m");
        let cfg = BloomConfig::try_new(65, 3, 2).expect("65 bits valid");
        let bf =
            BloomFilter::encode(&key, &cfg, "name", "Astana", NormalizeMode::LowerTrim).expect("encode").expect("some");
        let tok = bf.to_hex_token();
        assert_eq!(BloomFilter::from_hex_token(&tok).expect("round-trip"), bf);
        // Flip high unused padding bit in last byte (bit 7 of byte 8 -> 0x80)
        let bad_tok = format!("pprlbf1:odd-m:65:3:2:{}80", "00".repeat(8));
        assert!(matches!(BloomFilter::from_hex_token(&bad_tok), Err(PprlError::InvalidTokenFormat(_))));

        // Reject oversized hex payloads BEFORE hex decoding and invalid untrusted JSON deserialization
        let huge_hex = "ab".repeat(MAX_PPRL_KEY_BYTES + 1);
        assert!(matches!(PprlKey::from_hex("k1", &huge_hex), Err(PprlError::WeakKey { .. })));
        assert!(matches!(PprlHmacToken::from_prefixed_hex("pprl1:k1:abcd"), Err(PprlError::InvalidTokenFormat(_))));
        let bad_bf_json = r#"{"key_id":"k1","m_bits":0,"k_hashes":1,"q_gram_len":2,"words":[]}"#;
        assert!(serde_json::from_str::<BloomFilter>(bad_bf_json).is_err());
        let bad_words_json = r#"{"key_id":"k1","m_bits":64,"k_hashes":1,"q_gram_len":2,"words":[0,0]}"#;
        assert!(serde_json::from_str::<BloomFilter>(bad_words_json).is_err());
        let bad_pad_json = r#"{"key_id":"k1","m_bits":65,"k_hashes":1,"q_gram_len":2,"words":[0,2]}"#;
        assert!(serde_json::from_str::<BloomFilter>(bad_pad_json).is_err());
        let bad_ver_json =
            r#"{"version":2,"key_id":"k1","digest":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}"#;
        assert!(serde_json::from_str::<PprlHmacToken>(bad_ver_json).is_err());
    }

    #[test]
    fn pprl_normalizer_blinds_record_and_composite_clk() {
        let norm = PprlNormalizer::new(test_key("prod-2026"), BloomConfig::default()).expect("valid");
        let mut rec = HashMap::new();
        rec.insert("name".to_string(), "Нұрлан Ахметов".to_string());
        rec.insert("phone".to_string(), "+7 (701) 555-12-34".to_string());
        rec.insert("empty_field".to_string(), "   ".to_string());

        let blinded = norm.blind_record(
            &rec,
            &[
                ("name", NormalizeMode::KzRuLat),
                ("phone", NormalizeMode::Phone),
                ("empty_field", NormalizeMode::LowerTrim),
            ],
        );
        assert_eq!(blinded.len(), 2);
        assert!(!blinded.contains_key("empty_field"));
        assert!(blinded["name"].starts_with("pprl1:prod-2026:"));
        assert!(blinded["phone"].starts_with("pprl1:prod-2026:"));

        let clk_a = norm
            .blind_composite_bloom(&[
                ("name", "Нұрлан Ахметов", NormalizeMode::KzRuLat),
                ("phone", "+7 (701) 555-12-34", NormalizeMode::Phone),
            ])
            .expect("clk_a");
        let clk_b = norm
            .blind_composite_bloom(&[
                ("name", "Nurlan Akhmetov", NormalizeMode::KzRuLat),
                ("phone", "87015551234", NormalizeMode::Phone),
            ])
            .expect("clk_b");
        assert!((clk_a.dice_similarity(&clk_b).expect("clk dice") - 1.0).abs() < 1e-12);
    }
}
