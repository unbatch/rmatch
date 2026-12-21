//! Hybrid dense-vector columnar storage and unit-vector cosine similarity (`CosineVector`).

/// Maximum supported dense-vector dimensionality (caps untrusted input and index allocations).
pub const MAX_VECTOR_DIM: usize = 4096;

/// Maximum accepted byte length for text vector parsing (`parse_vector_str`), capping untrusted
/// input before scanning.
pub const MAX_VECTOR_STR_BYTES: usize = MAX_VECTOR_DIM * 64;

/// Minimum L2 norm accepted for unit normalization; vectors at or below this threshold are treated
/// as zero/degenerate and marked invalid.
const MIN_NORM: f64 = 1e-12;

/// Maximum permitted deviation of a valid stored vector's squared L2 norm from `1.0` during
/// [`VectorColumn::from_raw`] deserialization.
const MAX_UNIT_NORM_SQ_ERR: f64 = 1e-3;

/// Normalize `input` into a unit L2 `f32` vector written into `out`.
///
/// Computes the squared L2 norm in `f64` to avoid `f32` overflow/underflow on extreme scales
/// (such as `1e20` or `1e-20`). Returns `false` if `input` is empty, lengths differ,
/// dimensionality exceeds [`MAX_VECTOR_DIM`], any element is non-finite (`NaN`/`Inf`), or the
/// Euclidean norm is `<= 1e-12`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "unit-normalized f64 components lie in [-1.0, 1.0] and convert cleanly to f32"
)]
pub fn normalize_unit_f32(input: &[f32], out: &mut [f32]) -> bool {
    if input.is_empty() || input.len() != out.len() || input.len() > MAX_VECTOR_DIM {
        return false;
    }
    let mut norm_sq = 0.0_f64;
    for &v in input {
        if !v.is_finite() {
            return false;
        }
        let d = f64::from(v);
        norm_sq += d * d;
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm <= MIN_NORM {
        return false;
    }
    for (dst, &src) in out.iter_mut().zip(input.iter()) {
        let scaled = (f64::from(src) / norm) as f32;
        if !scaled.is_finite() {
            return false;
        }
        *dst = scaled;
    }
    true
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "unit-normalized f64 components lie in [-1.0, 1.0] and convert cleanly to f32"
)]
fn normalize_unit_f64_to_f32(input: &[f64], out: &mut [f32]) -> bool {
    if input.is_empty() || input.len() != out.len() || input.len() > MAX_VECTOR_DIM {
        return false;
    }
    let mut max_abs = 0.0_f64;
    for &v in input {
        if !v.is_finite() {
            return false;
        }
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 {
        return false;
    }
    let mut scaled_sq = 0.0_f64;
    for &v in input {
        let r = v / max_abs;
        scaled_sq += r * r;
    }
    let scaled_norm = scaled_sq.sqrt();
    if !scaled_norm.is_finite() || (max_abs <= MIN_NORM && max_abs * scaled_norm <= MIN_NORM) {
        return false;
    }
    for (dst, &src) in out.iter_mut().zip(input.iter()) {
        let scaled = ((src / max_abs) / scaled_norm) as f32;
        if !scaled.is_finite() {
            return false;
        }
        *dst = scaled;
    }
    true
}

/// Strictly parse a dense vector from text (`"[0.1, -0.2, 0.3]"` or `"0.1, -0.2, 0.3"`).
///
/// Enforces byte-length bound [`MAX_VECTOR_STR_BYTES`], dimensionality `1..=MAX_VECTOR_DIM`,
/// optional `expected_dim`, balanced brackets, non-empty comma-separated items, and finite `f32`
/// values. Returns `None` on any violation.
#[must_use]
pub fn parse_vector_str(raw: &str, expected_dim: Option<usize>) -> Option<Vec<f32>> {
    if raw.len() > MAX_VECTOR_STR_BYTES {
        return None;
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(exp) = expected_dim
        && (exp == 0 || exp > MAX_VECTOR_DIM)
    {
        return None;
    }
    let inner = if trimmed.starts_with('[') || trimmed.ends_with(']') {
        trimmed.strip_prefix('[')?.strip_suffix(']')?.trim()
    } else {
        trimmed
    };
    if inner.is_empty() {
        return None;
    }

    let cap = expected_dim.unwrap_or(16).min(MAX_VECTOR_DIM);
    let mut out = Vec::with_capacity(cap);
    for token in inner.split(',') {
        let tok = token.trim();
        if tok.is_empty() || out.len() >= MAX_VECTOR_DIM {
            return None;
        }
        if let Some(exp) = expected_dim
            && out.len() >= exp
        {
            return None;
        }
        let val = tok.parse::<f32>().ok()?;
        if !val.is_finite() {
            return None;
        }
        out.push(val);
    }
    if out.is_empty() {
        return None;
    }
    if let Some(exp) = expected_dim
        && out.len() != exp
    {
        return None;
    }
    Some(out)
}

/// 4-way unrolled dot product over pre-normalized unit `f32` vectors, clamped to `[-1.0, 1.0]`.
///
/// Returns `None` if either slice is empty, lengths differ, or the computed dot product is
/// non-finite (`NaN`/`Inf`).
#[must_use]
pub fn cosine_unit_f32(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.is_empty() || a.len() != b.len() {
        return None;
    }
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    let (chunks_a, rem_a) = a.as_chunks::<4>();
    let (chunks_b, rem_b) = b.as_chunks::<4>();
    for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }
    let mut dot = (s0 + s1) + (s2 + s3);
    for (&xa, &xb) in rem_a.iter().zip(rem_b.iter()) {
        dot += xa * xb;
    }
    if !dot.is_finite() {
        return None;
    }
    Some(dot.clamp(-1.0, 1.0))
}

/// Contiguous, row-major columnar store for unit-normalized dense `f32` embeddings with a compact
/// 1-bit-per-row validity bitmap.
///
/// Rows with missing, malformed, dimension-mismatched, non-finite, or near-zero (`norm <= 1e-12`)
/// vectors are stored as zeros with validity bit `0`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct VectorColumn {
    dim: u32,
    row_count: usize,
    values: Vec<f32>,
    valid_bits: Vec<u64>,
}

impl VectorColumn {
    /// Create an empty [`VectorColumn`] with dimensionality `dim` (`0` = unset, inferred on first
    /// valid vector push).
    ///
    /// # Errors
    ///
    /// Returns `Err` if `dim > MAX_VECTOR_DIM`.
    pub fn try_new(dim: usize) -> Result<Self, String> {
        if dim > MAX_VECTOR_DIM {
            return Err(format!("vector dimensionality {dim} exceeds MAX_VECTOR_DIM ({MAX_VECTOR_DIM})"));
        }
        let dim_u32 = u32::try_from(dim).map_err(|_| format!("vector dimensionality {dim} exceeds u32::MAX"))?;
        Ok(Self { dim: dim_u32, row_count: 0, values: Vec::new(), valid_bits: Vec::new() })
    }

    /// Create an empty [`VectorColumn`] pre-allocated for `rows` vectors of dimensionality `dim`.
    ///
    /// # Errors
    ///
    /// Returns `Err` if `dim > MAX_VECTOR_DIM` or `rows * dim` overflows `usize`.
    pub fn try_with_capacity(dim: usize, rows: usize) -> Result<Self, String> {
        if dim > MAX_VECTOR_DIM {
            return Err(format!("vector dimensionality {dim} exceeds MAX_VECTOR_DIM ({MAX_VECTOR_DIM})"));
        }
        let dim_u32 = u32::try_from(dim).map_err(|_| format!("vector dimensionality {dim} exceeds u32::MAX"))?;
        let val_cap = rows.checked_mul(dim).ok_or_else(|| format!("vector capacity overflow for {rows} x {dim}"))?;
        let bit_cap = rows.div_ceil(64);
        Ok(Self {
            dim: dim_u32,
            row_count: 0,
            values: Vec::with_capacity(val_cap),
            valid_bits: Vec::with_capacity(bit_cap),
        })
    }

    /// Construct a [`VectorColumn`] directly from raw flat buffers (for zero-copy / `RMATCH01`
    /// section loading), strictly validating bounds, bitmap length, padding bits, finiteness, and
    /// unit L2 norm on every valid row.
    ///
    /// # Errors
    ///
    /// Returns `Err` if dimensionality exceeds [`MAX_VECTOR_DIM`], buffer lengths disagree with
    /// `row_count` and `dim`, unused trailing bits in `valid_bits` are set, valid rows exist when
    /// `dim == 0`, or any valid row contains non-finite values or deviates from unit L2 norm
    /// (`|norm_sq - 1.0| > 1e-3`).
    pub fn from_raw(dim: u32, row_count: usize, values: Vec<f32>, valid_bits: Vec<u64>) -> Result<Self, String> {
        let dim_usize = dim as usize;
        if dim_usize > MAX_VECTOR_DIM {
            return Err(format!("vector dimensionality {dim_usize} exceeds MAX_VECTOR_DIM ({MAX_VECTOR_DIM})"));
        }
        let expected_values = row_count
            .checked_mul(dim_usize)
            .ok_or_else(|| format!("vector buffer size overflow for {row_count} x {dim_usize}"))?;
        if values.len() != expected_values {
            return Err(format!("vector values length mismatch: got {}, expected {expected_values}", values.len()));
        }
        let expected_words = row_count.div_ceil(64);
        if valid_bits.len() != expected_words {
            return Err(format!(
                "vector valid_bits word count mismatch: got {}, expected {expected_words}",
                valid_bits.len()
            ));
        }
        let rem_bits = row_count % 64;
        if rem_bits != 0
            && let Some(&last_word) = valid_bits.last()
            && (last_word >> rem_bits) != 0
        {
            return Err("vector valid_bits contains non-zero trailing padding bits".to_string());
        }
        if dim_usize == 0 {
            if valid_bits.iter().any(|&w| w != 0) {
                return Err("vector valid_bits marks valid rows while dim == 0".to_string());
            }
            return Ok(Self { dim, row_count, values, valid_bits });
        }
        for row in 0..row_count {
            let valid = (valid_bits[row / 64] & (1u64 << (row % 64))) != 0;
            if valid {
                let start = row * dim_usize;
                let slice = &values[start..start + dim_usize];
                let mut norm_sq = 0.0_f64;
                for &v in slice {
                    if !v.is_finite() {
                        return Err(format!("valid vector row {row} contains non-finite f32 value"));
                    }
                    let d = f64::from(v);
                    norm_sq += d * d;
                }
                if !norm_sq.is_finite() || (norm_sq - 1.0).abs() > MAX_UNIT_NORM_SQ_ERR {
                    return Err(format!("valid vector row {row} is not unit-normalized (norm_sq = {norm_sq})"));
                }
            }
        }
        Ok(Self { dim, row_count, values, valid_bits })
    }

    fn ensure_bit_word(&mut self, row: usize) {
        let word = row / 64;
        if word >= self.valid_bits.len() {
            self.valid_bits.resize(word + 1, 0);
        }
    }

    fn set_valid_bit(&mut self, row: usize) {
        self.ensure_bit_word(row);
        self.valid_bits[row / 64] |= 1u64 << (row % 64);
    }

    fn push_invalid(&mut self) {
        let row = self.row_count;
        self.ensure_bit_word(row);
        let d = self.dim as usize;
        if d > 0 {
            self.values.resize(self.values.len() + d, 0.0);
        }
        self.row_count += 1;
    }

    fn push_normalized_in_place<F>(&mut self, src_len: usize, write_unit: F)
    where
        F: FnOnce(&mut [f32]) -> bool,
    {
        if src_len == 0 || src_len > MAX_VECTOR_DIM || (self.dim != 0 && self.dim as usize != src_len) {
            self.push_invalid();
            return;
        }
        let backfill = if self.dim == 0 {
            let Some(bf) = self.row_count.checked_mul(src_len) else {
                self.push_invalid();
                return;
            };
            bf
        } else {
            0
        };
        let old_len = self.values.len();
        self.values.resize(old_len + src_len, 0.0);
        if !write_unit(&mut self.values[old_len..old_len + src_len]) {
            self.values.truncate(old_len);
            self.push_invalid();
            return;
        }
        if self.dim == 0 {
            let Ok(dim_u32) = u32::try_from(src_len) else {
                self.values.truncate(old_len);
                self.push_invalid();
                return;
            };
            if backfill > 0 {
                self.values.resize(old_len + backfill + src_len, 0.0);
                self.values.copy_within(old_len..old_len + src_len, old_len + backfill);
                self.values[old_len..old_len + backfill].fill(0.0);
            }
            self.dim = dim_u32;
        }
        let row = self.row_count;
        self.set_valid_bit(row);
        self.row_count += 1;
    }

    /// Append an optional `f32` vector row, normalizing it to unit L2 length directly in place.
    pub fn push_slice(&mut self, slice: Option<&[f32]>) {
        let Some(src) = slice else {
            self.push_invalid();
            return;
        };
        self.push_normalized_in_place(src.len(), |dst| normalize_unit_f32(src, dst));
    }

    /// Append an optional `f64` vector row, normalizing in `f64` precision directly into unit `f32`.
    pub fn push_f64_slice(&mut self, slice: Option<&[f64]>) {
        let Some(src) = slice else {
            self.push_invalid();
            return;
        };
        self.push_normalized_in_place(src.len(), |dst| normalize_unit_f64_to_f32(src, dst));
    }

    /// Parse and append a vector from text (`"[0.1, -0.2, 0.3]"` or `"0.1, -0.2, 0.3"`).
    /// Empty or invalid strings are recorded as invalid/null rows without panicking.
    pub fn push_str(&mut self, raw: &str) {
        let expected = (self.dim != 0).then_some(self.dim as usize);
        let parsed = parse_vector_str(raw, expected);
        self.push_slice(parsed.as_deref());
    }

    /// Return `true` if `row` is in bounds and holds a valid unit vector.
    #[must_use]
    #[inline]
    pub fn is_valid(&self, row: usize) -> bool {
        if row >= self.row_count {
            return false;
        }
        self.valid_bits.get(row / 64).is_some_and(|&word| (word & (1u64 << (row % 64))) != 0)
    }

    /// Borrow the pre-normalized unit vector at `row`, or `None` if out of bounds or invalid.
    #[must_use]
    #[inline]
    pub fn get(&self, row: usize) -> Option<&[f32]> {
        if !self.is_valid(row) || self.dim == 0 {
            return None;
        }
        let d = self.dim as usize;
        let start = row.checked_mul(d)?;
        let end = start.checked_add(d)?;
        self.values.get(start..end)
    }

    /// Compute cosine similarity in `[-1.0, 1.0]` between stored rows `a` and `b`.
    #[must_use]
    #[inline]
    pub fn cosine_rows(&self, a: usize, b: usize) -> Option<f32> {
        let va = self.get(a)?;
        let vb = self.get(b)?;
        cosine_unit_f32(va, vb)
    }

    /// Compute cosine similarity in `[-1.0, 1.0]` between a pre-normalized `unit_query` and `row`.
    #[must_use]
    #[inline]
    pub fn cosine_query(&self, unit_query: &[f32], row: usize) -> Option<f32> {
        let vr = self.get(row)?;
        cosine_unit_f32(unit_query, vr)
    }

    /// Number of rows stored in this column (valid + invalid).
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.row_count
    }

    /// Return `true` if this column contains zero rows.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.row_count == 0
    }

    /// Vector dimensionality (`0` if unset/empty).
    #[must_use]
    #[inline]
    pub const fn dim(&self) -> usize {
        self.dim as usize
    }

    /// Raw contiguous row-major `f32` buffer (`len() * dim()` elements).
    #[must_use]
    #[inline]
    pub fn raw_values(&self) -> &[f32] {
        &self.values
    }

    /// Raw 1-bit-per-row validity bitmap (`len().div_ceil(64)` words).
    #[must_use]
    #[inline]
    pub fn raw_valid_bits(&self) -> &[u64] {
        &self.valid_bits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn exact_cosine_values_and_unrolled_paths() {
        let mut col = VectorColumn::try_with_capacity(6, 5).expect("valid capacity");
        col.push_slice(Some(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0])); // 0: +e0
        col.push_slice(Some(&[0.0, 1.0, 0.0, 0.0, 0.0, 0.0])); // 1: +e1 (orthogonal)
        col.push_slice(Some(&[-2.0, 0.0, 0.0, 0.0, 0.0, 0.0])); // 2: -e0 (opposite)
        // cos(60 deg) = 0.5 -> [1, sqrt(3), 0, 0, 0, 0]
        col.push_slice(Some(&[1.0, 3.0_f32.sqrt(), 0.0, 0.0, 0.0, 0.0])); // 3
        col.push_slice(Some(&[3.0, 4.0, 0.0, 0.0, 0.0, 0.0])); // 4

        assert_eq!(col.len(), 5);
        assert_eq!(col.dim(), 6);
        assert!(approx_eq(col.cosine_rows(0, 0).expect("cos 1"), 1.0, 1e-6));
        assert!(approx_eq(col.cosine_rows(0, 1).expect("cos 0"), 0.0, 1e-6));
        assert!(approx_eq(col.cosine_rows(0, 2).expect("cos -1"), -1.0, 1e-6));
        assert!(approx_eq(col.cosine_rows(0, 3).expect("cos 0.5"), 0.5, 1e-6));

        let mut query = [0.0_f32; 6];
        assert!(normalize_unit_f32(&[3.0, 4.0, 0.0, 0.0, 0.0, 0.0], &mut query));
        assert!(approx_eq(col.cosine_query(&query, 4).expect("query self"), 1.0, 1e-6));
        assert_eq!(col.cosine_query(&[1.0, 0.0], 4), None); // dim mismatch
    }

    #[test]
    fn invalid_inputs_nan_inf_zero_norm_and_dim_mismatch() {
        assert!(VectorColumn::try_new(MAX_VECTOR_DIM + 1).is_err());
        assert!(VectorColumn::try_with_capacity(MAX_VECTOR_DIM + 1, 1).is_err());
        assert!(VectorColumn::try_with_capacity(2, usize::MAX).is_err());

        let mut col = VectorColumn::try_new(3).expect("valid dim");
        col.push_slice(None); // 0: null
        col.push_slice(Some(&[0.0, 0.0, 0.0])); // 1: zero norm
        col.push_slice(Some(&[f32::NAN, 1.0, 0.0])); // 2: NaN
        col.push_slice(Some(&[f32::INFINITY, 1.0, 0.0])); // 3: Inf
        col.push_slice(Some(&[1.0, 2.0])); // 4: dim mismatch
        col.push_slice(Some(&[1.0, 0.0, 0.0])); // 5: valid

        for r in 0..5 {
            assert!(!col.is_valid(r), "row {r} must be invalid");
            assert_eq!(col.get(r), None);
            assert_eq!(col.cosine_rows(r, 5), None);
        }
        assert!(col.is_valid(5));
        assert_eq!(col.cosine_rows(5, 5), Some(1.0));
        assert_eq!(col.cosine_rows(5, 99), None);

        // Direct cosine_unit_f32 guards
        assert_eq!(cosine_unit_f32(&[], &[]), None);
        assert_eq!(cosine_unit_f32(&[1.0], &[1.0, 0.0]), None);
        assert_eq!(cosine_unit_f32(&[f32::NAN], &[1.0]), None);
        assert_eq!(cosine_unit_f32(&[f32::INFINITY], &[1.0]), None);
    }

    #[test]
    fn extreme_scale_stability_via_f64_norm() {
        // 1e20 squared overflows f32 (1e40 > f32::MAX), but succeeds accurately in f64.
        let mut out = [0.0_f32; 2];
        assert!(normalize_unit_f32(&[3e20_f32, 4e20_f32], &mut out));
        assert!(approx_eq(out[0], 0.6, 1e-6));
        assert!(approx_eq(out[1], 0.8, 1e-6));

        // 1e-11 squared is tiny in f32 (~1e-22) yet well above MIN_NORM (1e-12) in f64.
        assert!(normalize_unit_f32(&[3e-11_f32, 4e-11_f32], &mut out));
        assert!(approx_eq(out[0], 0.6, 1e-6));
        assert!(approx_eq(out[1], 0.8, 1e-6));

        // 1e-20 has exact f64 norm 5e-20 <= 1e-12 and is cleanly rejected without NaN/Inf.
        assert!(!normalize_unit_f32(&[3e-20_f32, 4e-20_f32], &mut out));

        // push_f64_slice normalizes in f64 even at 1e200 and f64::MAX without spurious overflow.
        let mut col = VectorColumn::try_new(2).expect("valid dim");
        col.push_f64_slice(Some(&[3e200_f64, 4e200_f64]));
        col.push_f64_slice(Some(&[3e-20_f64, 4e-20_f64]));
        col.push_f64_slice(Some(&[f64::MAX, f64::MAX]));
        assert!(col.is_valid(0));
        let v0 = col.get(0).expect("valid scaled f64 row");
        assert!(approx_eq(v0[0], 0.6, 1e-6));
        assert!(approx_eq(v0[1], 0.8, 1e-6));
        assert!(!col.is_valid(1));
        assert!(col.is_valid(2));
        let v2 = col.get(2).expect("valid f64::MAX row");
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        assert!(approx_eq(v2[0], inv_sqrt2, 1e-6));
        assert!(approx_eq(v2[1], inv_sqrt2, 1e-6));
    }

    #[test]
    fn lazy_dim_inference_and_string_parsing() {
        let mut col = VectorColumn::default();
        assert!(col.is_empty());
        assert_eq!(col.dim(), 0);

        col.push_str(""); // 0: empty -> invalid, dim still 0
        col.push_str("not a vector"); // 1: malformed -> invalid, dim still 0
        assert_eq!(col.dim(), 0);

        col.push_str("[3.0, 4.0]"); // 2: infers dim = 2 and backfills rows 0..2
        col.push_str("0.6, 0.8"); // 3: unbracketed valid
        col.push_str("[1.0, 2.0, 3.0]"); // 4: wrong dim
        col.push_str("[0.0, 0.0]"); // 5: zero norm

        assert_eq!(col.len(), 6);
        assert_eq!(col.dim(), 2);
        assert_eq!(col.raw_values().len(), 12);
        assert!(!col.is_valid(0));
        assert!(!col.is_valid(1));
        assert!(col.is_valid(2));
        assert!(col.is_valid(3));
        assert!(!col.is_valid(4));
        assert!(!col.is_valid(5));
        assert!(approx_eq(col.cosine_rows(2, 3).expect("identical dir"), 1.0, 1e-6));

        // String parser edge cases + MAX_VECTOR_STR_BYTES bound
        assert_eq!(parse_vector_str("", None), None);
        assert_eq!(parse_vector_str("[]", None), None);
        assert_eq!(parse_vector_str("[1.0, 2.0", None), None);
        assert_eq!(parse_vector_str("1.0, 2.0]", None), None);
        assert_eq!(parse_vector_str("[1.0, , 2.0]", None), None);
        assert_eq!(parse_vector_str("[1.0, NaN]", None), None);
        assert_eq!(parse_vector_str("[1.0, inf]", None), None);
        assert_eq!(parse_vector_str("[1.0, 2.0]", Some(3)), None);
        assert_eq!(parse_vector_str("[1.0, -2.5]", Some(2)), Some(vec![1.0, -2.5]));
        let oversized = " ".repeat(MAX_VECTOR_STR_BYTES + 1);
        assert_eq!(parse_vector_str(&oversized, None), None);
    }

    #[test]
    fn from_raw_roundtrip_and_bounds_validation() {
        let mut col = VectorColumn::try_new(4).expect("valid dim");
        for i in 0..70 {
            if i % 3 == 0 {
                col.push_slice(None);
            } else {
                col.push_slice(Some(&[1.0, 2.0, 3.0, 4.0]));
            }
        }
        let rebuilt = VectorColumn::from_raw(4, col.len(), col.raw_values().to_vec(), col.raw_valid_bits().to_vec())
            .expect("valid roundtrip");
        assert_eq!(rebuilt, col);
        assert!(approx_eq(rebuilt.cosine_rows(1, 2).expect("valid"), 1.0, 1e-6));
        assert_eq!(rebuilt.cosine_rows(0, 1), None);

        // Reject dim > MAX_VECTOR_DIM
        let too_large = u32::try_from(MAX_VECTOR_DIM + 1).expect("MAX_VECTOR_DIM + 1 fits in u32");
        assert!(VectorColumn::from_raw(too_large, 0, vec![], vec![]).is_err());
        // Reject values length mismatch
        assert!(VectorColumn::from_raw(2, 2, vec![1.0, 0.0], vec![0b11]).is_err());
        // Reject valid_bits length mismatch
        assert!(VectorColumn::from_raw(2, 1, vec![1.0, 0.0], vec![]).is_err());
        // Reject dirty trailing padding bits
        assert!(VectorColumn::from_raw(2, 1, vec![1.0, 0.0], vec![0b11]).is_err());
        // Reject valid bit when dim == 0
        assert!(VectorColumn::from_raw(0, 1, vec![], vec![0b1]).is_err());
        // Reject NaN inside valid row
        assert!(VectorColumn::from_raw(2, 1, vec![f32::NAN, 0.0], vec![0b1]).is_err());
        // Reject zero, unnormalized, and overflow-scale vectors marked valid
        assert!(VectorColumn::from_raw(2, 1, vec![0.0, 0.0], vec![0b1]).is_err());
        assert!(VectorColumn::from_raw(2, 1, vec![10.0, 0.0], vec![0b1]).is_err());
        assert!(VectorColumn::from_raw(2, 1, vec![1e20, 0.0], vec![0b1]).is_err());
    }
}
