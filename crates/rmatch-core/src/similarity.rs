//! High-throughput string, token, numeric, date, geographic, and `MinHash` similarity primitives.

use crate::hash::{fnv1a_64, splitmix64};
use crate::normalize::parse_date_days;

/// Jaro string similarity in `[0.0, 1.0]`.
#[must_use]
pub fn jaro(a: &str, b: &str) -> f64 {
    if a == b {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    if a.is_ascii() && b.is_ascii() {
        return jaro_slice(a.as_bytes(), b.as_bytes());
    }
    let ca: Vec<char> = a.chars().collect();
    let cb: Vec<char> = b.chars().collect();
    jaro_slice(&ca, &cb)
}

#[expect(clippy::many_single_char_names, reason = "standard Jaro algorithm variable notation (a, b, i, j, k)")]
#[expect(clippy::cast_precision_loss, reason = "Jaro similarity ratios intentionally convert string lengths to f64")]
fn jaro_slice<T: PartialEq>(a: &[T], b: &[T]) -> f64 {
    let la = a.len();
    let lb = b.len();
    let match_dist = (la.max(lb) / 2).saturating_sub(1);

    let mut stack_a = [false; 128];
    let mut stack_b = [false; 128];
    let mut heap_a = Vec::new();
    let mut heap_b = Vec::new();
    let a_matched: &mut [bool] = if la <= 128 {
        &mut stack_a[..la]
    } else {
        heap_a.resize(la, false);
        heap_a.as_mut_slice()
    };
    let b_matched: &mut [bool] = if lb <= 128 {
        &mut stack_b[..lb]
    } else {
        heap_b.resize(lb, false);
        heap_b.as_mut_slice()
    };
    let mut matches = 0usize;

    for i in 0..la {
        let start = i.saturating_sub(match_dist);
        let end = (i + match_dist + 1).min(lb);
        for j in start..end {
            if !b_matched[j] && a[i] == b[j] {
                a_matched[i] = true;
                b_matched[j] = true;
                matches += 1;
                break;
            }
        }
    }

    if matches == 0 {
        return 0.0;
    }

    let mut transpositions = 0usize;
    let mut k = 0usize;
    for i in 0..la {
        if !a_matched[i] {
            continue;
        }
        while !b_matched[k] {
            k += 1;
        }
        if a[i] != b[k] {
            transpositions += 1;
        }
        k += 1;
    }

    let m = matches as f64;
    let t = (transpositions / 2) as f64;
    (m / la as f64 + m / lb as f64 + (m - t) / m) / 3.0
}

/// Jaro-Winkler similarity in `[0.0, 1.0]` with standard prefix scaling `p = 0.1` (up to 4 chars).
#[must_use]
#[expect(clippy::cast_precision_loss, reason = "prefix length is bounded by 4")]
pub fn jaro_winkler(a: &str, b: &str) -> f64 {
    let j = jaro(a, b);
    if j <= 0.7 {
        return j;
    }
    let prefix = a.chars().zip(b.chars()).take(4).take_while(|(ca, cb)| ca == cb).count();
    (j + 0.1 * prefix as f64 * (1.0 - j)).min(1.0)
}

/// Optimal String Alignment (restricted Damerau-Levenshtein) edit distance.
#[must_use]
pub fn damerau_levenshtein_distance(a: &str, b: &str) -> usize {
    if a == b {
        return 0;
    }
    if a.is_ascii() && b.is_ascii() {
        return dl_slice(a.as_bytes(), b.as_bytes());
    }
    let ca: Vec<char> = a.chars().collect();
    let cb: Vec<char> = b.chars().collect();
    dl_slice(&ca, &cb)
}

#[expect(clippy::cast_possible_truncation, reason = "u16 DP path is guarded by la < u16::MAX and lb < u16::MAX")]
fn dl_slice<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let la = a.len();
    let lb = b.len();
    if la == 0 {
        return lb;
    }
    if lb == 0 {
        return la;
    }
    // Use compact `u16` DP rows whenever max edit distance fits in `u16` (4x lower L1 cache footprint on 64-bit CPUs).
    if la < usize::from(u16::MAX) && lb < usize::from(u16::MAX) {
        if lb <= 128 {
            let mut prev2 = [0u16; 129];
            let mut prev1 = [0u16; 129];
            let mut curr = [0u16; 129];
            for (j, slot) in prev1.iter_mut().enumerate().take(lb + 1) {
                *slot = j as u16;
            }
            for i in 1..=la {
                curr[0] = i as u16;
                for j in 1..=lb {
                    let cost = u16::from(a[i - 1] != b[j - 1]);
                    let mut val = (prev1[j] + 1).min(curr[j - 1] + 1).min(prev1[j - 1] + cost);
                    if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                        val = val.min(prev2[j - 2] + 1);
                    }
                    curr[j] = val;
                }
                std::mem::swap(&mut prev2, &mut prev1);
                std::mem::swap(&mut prev1, &mut curr);
            }
            return usize::from(prev1[lb]);
        }
        let mut prev2: Vec<u16> = vec![0; lb + 1];
        let mut prev1: Vec<u16> = (0..=lb).map(|j| j as u16).collect();
        let mut curr: Vec<u16> = vec![0; lb + 1];
        for i in 1..=la {
            curr[0] = i as u16;
            for j in 1..=lb {
                let cost = u16::from(a[i - 1] != b[j - 1]);
                let mut val = (prev1[j] + 1).min(curr[j - 1] + 1).min(prev1[j - 1] + cost);
                if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                    val = val.min(prev2[j - 2] + 1);
                }
                curr[j] = val;
            }
            std::mem::swap(&mut prev2, &mut prev1);
            std::mem::swap(&mut prev1, &mut curr);
        }
        return usize::from(prev1[lb]);
    }

    let mut prev2: Vec<usize> = vec![0; lb + 1];
    let mut prev1: Vec<usize> = (0..=lb).collect();
    let mut curr: Vec<usize> = vec![0; lb + 1];

    for i in 1..=la {
        curr[0] = i;
        for j in 1..=lb {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut val = (prev1[j] + 1).min(curr[j - 1] + 1).min(prev1[j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                val = val.min(prev2[j - 2] + 1);
            }
            curr[j] = val;
        }
        std::mem::swap(&mut prev2, &mut prev1);
        std::mem::swap(&mut prev1, &mut curr);
    }
    prev1[lb]
}

/// Normalized Damerau-Levenshtein similarity `1.0 - dist / max(len_a, len_b)` in `[0.0, 1.0]`.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "normalized edit similarity intentionally converts distance and length to f64"
)]
pub fn damerau_levenshtein_sim(a: &str, b: &str) -> f64 {
    if a == b {
        return 1.0;
    }
    let (la, lb, dist) = if a.is_ascii() && b.is_ascii() {
        (a.len(), b.len(), dl_slice(a.as_bytes(), b.as_bytes()))
    } else {
        let ca: Vec<char> = a.chars().collect();
        let cb: Vec<char> = b.chars().collect();
        (ca.len(), cb.len(), dl_slice(&ca, &cb))
    };
    let max_len = la.max(lb);
    if max_len == 0 {
        return 1.0;
    }
    (1.0 - dist as f64 / max_len as f64).clamp(0.0, 1.0)
}

const STACK_TOKENS_CAP: usize = 32;

/// Stack-backed token buffer avoiding heap allocations for strings with `<= 32` whitespace tokens.
#[expect(
    clippy::large_enum_variant,
    reason = "inline 32-token stack buffer intentionally avoids heap allocation on the hot path"
)]
enum TokenBuf<'a> {
    Stack { buf: [&'a str; STACK_TOKENS_CAP], len: usize },
    Heap(Vec<&'a str>),
}

impl<'a> TokenBuf<'a> {
    #[inline]
    fn from_whitespace(s: &'a str) -> Self {
        let mut buf = [""; STACK_TOKENS_CAP];
        let mut len = 0usize;
        let mut iter = s.split_whitespace();
        for tok in iter.by_ref() {
            if len < STACK_TOKENS_CAP {
                buf[len] = tok;
                len += 1;
            } else {
                let mut v = Vec::with_capacity(STACK_TOKENS_CAP * 2);
                v.extend_from_slice(&buf);
                v.push(tok);
                v.extend(iter);
                return Self::Heap(v);
            }
        }
        Self::Stack { buf, len }
    }

    #[inline]
    fn as_slice(&self) -> &[&'a str] {
        match self {
            Self::Stack { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn sort_and_dedup(&mut self) -> &[&'a str] {
        match self {
            Self::Stack { buf, len } => {
                let slice = &mut buf[..*len];
                slice.sort_unstable();
                if *len > 1 {
                    let mut w = 1usize;
                    for r in 1..*len {
                        if slice[r] != slice[w - 1] {
                            slice[w] = slice[r];
                            w += 1;
                        }
                    }
                    *len = w;
                }
                &buf[..*len]
            }
            Self::Heap(v) => {
                v.sort_unstable();
                v.dedup();
                v.as_slice()
            }
        }
    }
}

/// Token-level Jaccard similarity in `[0.0, 1.0]`.
#[must_use]
#[expect(clippy::cast_precision_loss, reason = "Jaccard ratio intentionally converts token counts to f64")]
pub fn jaccard_tokens(a: &str, b: &str) -> f64 {
    if a == b {
        return if a.is_empty() { 0.0 } else { 1.0 };
    }
    let mut buf_a = TokenBuf::from_whitespace(a);
    let mut buf_b = TokenBuf::from_whitespace(b);
    let ta = buf_a.sort_and_dedup();
    let tb = buf_b.sort_and_dedup();
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }

    let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
    while i < ta.len() && j < tb.len() {
        match ta[i].cmp(tb[j]) {
            std::cmp::Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    let union = ta.len() + tb.len() - inter;
    if union == 0 { 0.0 } else { inter as f64 / union as f64 }
}

const STACK_TRIGRAMS_CAP: usize = 128;

#[expect(
    clippy::large_enum_variant,
    reason = "inline 128-trigram stack buffer intentionally avoids heap allocation on the hot path"
)]
enum TrigramBuf {
    Stack { buf: [u64; STACK_TRIGRAMS_CAP], len: usize },
    Heap(Vec<u64>),
}

impl TrigramBuf {
    /// Extract sorted 64-bit FNV-1a trigram hashes with zero heap allocations for strings `<= 130` chars.
    fn from_str_sorted(s: &str) -> Self {
        let mut stack = [0u64; STACK_TRIGRAMS_CAP];
        let mut len = 0usize;
        let mut heap: Option<Vec<u64>> = None;

        let mut push_hash = |h: u64| {
            if let Some(ref mut v) = heap {
                v.push(h);
            } else if len < STACK_TRIGRAMS_CAP {
                stack[len] = h;
                len += 1;
            } else {
                let mut v = Vec::with_capacity(STACK_TRIGRAMS_CAP * 2);
                v.extend_from_slice(&stack);
                v.push(h);
                heap = Some(v);
            }
        };

        if s.is_ascii() {
            let bytes = s.as_bytes();
            if bytes.is_empty() {
                return Self::Stack { buf: stack, len: 0 };
            }
            if bytes.len() < 3 {
                push_hash(fnv1a_64(bytes));
            } else {
                for win in bytes.windows(3) {
                    push_hash(fnv1a_64(win));
                }
            }
        } else {
            let mut chars = s.chars();
            let Some(mut c0) = chars.next() else {
                return Self::Stack { buf: stack, len: 0 };
            };
            let Some(mut c1) = chars.next() else {
                push_hash(fnv1a_64(s.as_bytes()));
                return Self::Stack { buf: stack, len };
            };
            let Some(mut c2) = chars.next() else {
                push_hash(fnv1a_64(s.as_bytes()));
                return Self::Stack { buf: stack, len };
            };
            let mut buf = [0u8; 12];
            loop {
                let n0 = c0.encode_utf8(&mut buf[0..]).len();
                let n1 = c1.encode_utf8(&mut buf[n0..]).len();
                let n2 = c2.encode_utf8(&mut buf[n0 + n1..]).len();
                push_hash(fnv1a_64(&buf[..n0 + n1 + n2]));
                if let Some(next_c) = chars.next() {
                    c0 = c1;
                    c1 = c2;
                    c2 = next_c;
                } else {
                    break;
                }
            }
        }

        if let Some(mut v) = heap {
            v.sort_unstable();
            Self::Heap(v)
        } else {
            stack[..len].sort_unstable();
            Self::Stack { buf: stack, len }
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Stack { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

/// Character trigram cosine similarity in `[0.0, 1.0]` (zero-allocation stack path for `<= 130` chars).
#[must_use]
pub fn cosine_trigrams(a: &str, b: &str) -> f64 {
    if a == b {
        return if a.is_empty() { 0.0 } else { 1.0 };
    }
    let buf_a = TrigramBuf::from_str_sorted(a);
    let buf_b = TrigramBuf::from_str_sorted(b);
    let ha = buf_a.as_slice();
    let hb = buf_b.as_slice();
    if ha.is_empty() || hb.is_empty() {
        return 0.0;
    }

    // Single run-length merge scan over both sorted hash slices: computes `dot`, `norm_a`, `norm_b` with zero extra buffers.
    let (mut i, mut j) = (0usize, 0usize);
    let (mut dot, mut norm_a, mut norm_b) = (0.0f64, 0.0f64, 0.0f64);
    while i < ha.len() || j < hb.len() {
        let next_a = ha.get(i).copied();
        let next_b = hb.get(j).copied();
        match (next_a, next_b) {
            (Some(va), Some(vb)) if va == vb => {
                let mut ca = 1u32;
                i += 1;
                while i < ha.len() && ha[i] == va {
                    ca += 1;
                    i += 1;
                }
                let mut cb = 1u32;
                j += 1;
                while j < hb.len() && hb[j] == vb {
                    cb += 1;
                    j += 1;
                }
                let fa = f64::from(ca);
                let fb = f64::from(cb);
                norm_a += fa * fa;
                norm_b += fb * fb;
                dot += fa * fb;
            }
            (Some(va), Some(vb)) if va < vb => {
                let mut ca = 1u32;
                i += 1;
                while i < ha.len() && ha[i] == va {
                    ca += 1;
                    i += 1;
                }
                let fa = f64::from(ca);
                norm_a += fa * fa;
            }
            (Some(va), None) => {
                let mut ca = 1u32;
                i += 1;
                while i < ha.len() && ha[i] == va {
                    ca += 1;
                    i += 1;
                }
                let fa = f64::from(ca);
                norm_a += fa * fa;
            }
            (_, Some(vb)) => {
                let mut cb = 1u32;
                j += 1;
                while j < hb.len() && hb[j] == vb {
                    cb += 1;
                    j += 1;
                }
                let fb = f64::from(cb);
                norm_b += fb * fb;
            }
            (None, None) => break,
        }
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 { 0.0 } else { (dot / denom).clamp(0.0, 1.0) }
}

/// Symmetric Monge-Elkan token-aligned soft similarity in `[0.0, 1.0]` with initial-aware token matching.
///
/// Excels on names with initials (`"akhmetov n k"` vs `"akhmetov nurlan kairatuly"`) as well as
/// noisy multi-word product and company titles where tokens appear in varying order.
#[must_use]
pub fn monge_elkan(a: &str, b: &str) -> f64 {
    if a == b {
        return if a.is_empty() { 0.0 } else { 1.0 };
    }
    let buf_a = TokenBuf::from_whitespace(a);
    let buf_b = TokenBuf::from_whitespace(b);
    monge_elkan_tokens(buf_a.as_slice(), buf_b.as_slice())
}

/// Single-pass symmetric Monge-Elkan over pre-split token slices (zero heap allocs for `<= 16` tokens).
#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "Monge-Elkan mean intentionally divides accumulated similarity by token count as f64"
)]
fn monge_elkan_tokens(ta: &[&str], tb: &[&str]) -> f64 {
    let na = ta.len();
    let nb = tb.len();
    if na == 0 || nb == 0 {
        return 0.0;
    }
    if na == 1 && nb == 1 {
        return token_soft_sim(ta[0], tb[0]);
    }
    let mut row_stack = [0.0f64; 16];
    let mut col_stack = [0.0f64; 16];
    let mut row_heap = Vec::new();
    let mut col_heap = Vec::new();
    let row_best: &mut [f64] = if na <= 16 {
        &mut row_stack[..na]
    } else {
        row_heap.resize(na, 0.0);
        row_heap.as_mut_slice()
    };
    let col_best: &mut [f64] = if nb <= 16 {
        &mut col_stack[..nb]
    } else {
        col_heap.resize(nb, 0.0);
        col_heap.as_mut_slice()
    };

    for (i, &u) in ta.iter().enumerate() {
        let mut rb = row_best[i];
        for (j, &v) in tb.iter().enumerate() {
            let s = token_soft_sim(u, v);
            if s > rb {
                rb = s;
            }
            if s > col_best[j] {
                col_best[j] = s;
            }
        }
        row_best[i] = rb;
    }
    let sum_a: f64 = row_best.iter().sum();
    let sum_b: f64 = col_best.iter().sum();
    f64::midpoint(sum_a / na as f64, sum_b / nb as f64)
}

#[inline]
fn ascii_char_mask(s: &str) -> Option<u64> {
    let mut mask = 0u64;
    for &b in s.as_bytes() {
        if b >= 0x80 {
            return None;
        }
        let bit = match b {
            b'a'..=b'z' => u32::from(b - b'a'),
            b'A'..=b'Z' => u32::from(b - b'A'),
            b'0'..=b'9' => 26 + u32::from(b - b'0'),
            b' ' => continue,
            _ => 36 + u32::from(b % 28),
        };
        mask |= 1u64 << bit;
    }
    Some(mask)
}

#[inline]
fn token_soft_sim(a: &str, b: &str) -> f64 {
    if a == b {
        return 1.0;
    }
    // Initial-aware match: 1-char alphabetic initial ("n") matching prefix of full token ("nurlan")
    let mut ca = a.chars();
    let mut cb = b.chars();
    if let (Some(fa), Some(fb)) = (ca.next(), cb.next())
        && fa == fb
        && fa.is_alphabetic()
        && (ca.next().is_none() || cb.next().is_none())
    {
        return 0.90;
    }
    if a.bytes().all(|x| x.is_ascii_digit()) && b.bytes().all(|x| x.is_ascii_digit()) {
        return damerau_levenshtein_sim(a, b);
    }
    jaro_winkler(a, b)
}

/// Relative numeric difference `|a - b| / max(|a|, |b|, 1e-12)` (`None` if unparseable).
#[must_use]
pub fn relative_numeric_diff(a: &str, b: &str) -> Option<f64> {
    let va = parse_numeric_str(a)?;
    let vb = parse_numeric_str(b)?;
    let denom = va.abs().max(vb.abs()).max(1e-12);
    Some((va - vb).abs() / denom)
}

/// Best-of-pair similarity across multi-valued alias strings (e.g. `"alias1|alias2"` or JSON `["a","b"]`).
#[must_use]
pub fn alias_best_match(a: &str, b: &str, sep: &str) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let ta = a.trim();
    let tb = b.trim();
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    // Zero-allocation stack path for delimiter-separated normalized alias strings (100% of AliasKzRuLat columns).
    let a_json = ta.starts_with('[') && ta.ends_with(']');
    let b_json = tb.starts_with('[') && tb.ends_with(']');
    if !a_json && !b_json {
        let sep_s = if sep.is_empty() { "|" } else { sep };
        let mut stack_a = [""; 24];
        let mut stack_b = [""; 24];
        let mut heap_a = Vec::new();
        let mut heap_b = Vec::new();
        let slice_a = split_sep_stack(ta, sep_s, &mut stack_a, &mut heap_a);
        let slice_b = split_sep_stack(tb, sep_s, &mut stack_b, &mut heap_b);
        return alias_best_match_slices(slice_a, slice_b);
    }

    let aliases_a = split_aliases(ta, sep);
    let aliases_b = split_aliases(tb, sep);
    let refs_a: Vec<&str> = aliases_a.iter().map(std::borrow::Cow::as_ref).collect();
    let refs_b: Vec<&str> = aliases_b.iter().map(std::borrow::Cow::as_ref).collect();
    alias_best_match_slices(&refs_a, &refs_b)
}

#[inline]
fn split_sep_stack<'a, 'b>(
    s: &'a str,
    sep: &str,
    stack: &'b mut [&'a str; 24],
    heap: &'b mut Vec<&'a str>,
) -> &'b [&'a str] {
    let mut n = 0usize;
    for part in s.split(sep) {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        if n < stack.len() {
            stack[n] = trimmed;
            n += 1;
        } else {
            if heap.is_empty() {
                heap.reserve(48);
                heap.extend_from_slice(stack);
            }
            heap.push(trimmed);
        }
    }
    if heap.is_empty() { &stack[..n] } else { heap.as_slice() }
}

#[expect(
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "pairwise alias matcher compares left/right alias lists with exact, token, and fuzzy fallbacks"
)]
fn alias_best_match_slices(aliases_a: &[&str], aliases_b: &[&str]) -> f64 {
    if aliases_a.is_empty() || aliases_b.is_empty() {
        return 0.0;
    }
    // Pass 1: O(|A|*|B|) exact-match short-circuit before any fuzzy work.
    for &ua in aliases_a {
        for &ub in aliases_b {
            if ua == ub {
                return 1.0;
            }
        }
    }

    // Precompute ASCII char bitmasks and flat token arrays ONCE per alias (instead of |A|*|B| splits).
    let na = aliases_a.len();
    let nb = aliases_b.len();
    let mut masks_a_stack = [None; 24];
    let mut masks_b_stack = [None; 24];
    let mut masks_a_heap = Vec::new();
    let mut masks_b_heap = Vec::new();
    let masks_a: &mut [Option<u64>] = if na <= 24 {
        &mut masks_a_stack[..na]
    } else {
        masks_a_heap.resize(na, None);
        masks_a_heap.as_mut_slice()
    };
    let masks_b: &mut [Option<u64>] = if nb <= 24 {
        &mut masks_b_stack[..nb]
    } else {
        masks_b_heap.resize(nb, None);
        masks_b_heap.as_mut_slice()
    };
    for (slot, &ua) in masks_a.iter_mut().zip(aliases_a.iter()) {
        *slot = ascii_char_mask(ua);
    }
    for (slot, &ub) in masks_b.iter_mut().zip(aliases_b.iter()) {
        *slot = ascii_char_mask(ub);
    }

    let mut toks_a_stack = [""; 64];
    let mut toks_a_heap = Vec::new();
    let mut toks_a_len = 0usize;
    let mut off_a_stack = [0usize; 25];
    let mut off_a_heap = Vec::new();
    let off_a: &mut [usize] = if na <= 24 {
        &mut off_a_stack[..=na]
    } else {
        off_a_heap.resize(na + 1, 0);
        off_a_heap.as_mut_slice()
    };
    for (i, &ua) in aliases_a.iter().enumerate() {
        for tok in ua.split_whitespace() {
            if toks_a_heap.is_empty() && toks_a_len < toks_a_stack.len() {
                toks_a_stack[toks_a_len] = tok;
                toks_a_len += 1;
            } else {
                if toks_a_heap.is_empty() {
                    toks_a_heap.reserve(128);
                    toks_a_heap.extend_from_slice(&toks_a_stack[..toks_a_len]);
                }
                toks_a_heap.push(tok);
                toks_a_len += 1;
            }
        }
        off_a[i + 1] = toks_a_len;
    }
    let toks_a: &[&str] = if toks_a_heap.is_empty() { &toks_a_stack[..toks_a_len] } else { &toks_a_heap };

    let mut toks_b_stack = [""; 64];
    let mut toks_b_heap = Vec::new();
    let mut toks_b_len = 0usize;
    let mut off_b_stack = [0usize; 25];
    let mut off_b_heap = Vec::new();
    let off_b: &mut [usize] = if nb <= 24 {
        &mut off_b_stack[..=nb]
    } else {
        off_b_heap.resize(nb + 1, 0);
        off_b_heap.as_mut_slice()
    };
    for (j, &ub) in aliases_b.iter().enumerate() {
        for tok in ub.split_whitespace() {
            if toks_b_heap.is_empty() && toks_b_len < toks_b_stack.len() {
                toks_b_stack[toks_b_len] = tok;
                toks_b_len += 1;
            } else {
                if toks_b_heap.is_empty() {
                    toks_b_heap.reserve(128);
                    toks_b_heap.extend_from_slice(&toks_b_stack[..toks_b_len]);
                }
                toks_b_heap.push(tok);
                toks_b_len += 1;
            }
        }
        off_b[j + 1] = toks_b_len;
    }
    let toks_b: &[&str] = if toks_b_heap.is_empty() { &toks_b_stack[..toks_b_len] } else { &toks_b_heap };

    let mut best = 0.0f64;
    for (i, &ua) in aliases_a.iter().enumerate() {
        let ma = masks_a[i];
        let ta = &toks_a[off_a[i]..off_a[i + 1]];
        let single_a = ta.len() == 1 && ta[0].len() == ua.len();
        for (j, &ub) in aliases_b.iter().enumerate() {
            if let (Some(xa), Some(xb)) = (ma, masks_b[j])
                && (xa & xb) == 0
            {
                continue;
            }
            let tb = &toks_b[off_b[j]..off_b[j + 1]];
            let s = if single_a && tb.len() == 1 && tb[0].len() == ub.len() {
                token_soft_sim(ua, ub)
            } else {
                let me = monge_elkan_tokens(ta, tb);
                let jw = jaro_winkler(ua, ub);
                me.max(jw)
            };
            if s > best {
                best = s;
                if best >= 0.9999 {
                    return best;
                }
            }
        }
    }
    best
}

fn split_aliases<'a>(raw: &'a str, sep: &str) -> Vec<std::borrow::Cow<'a, str>> {
    use std::borrow::Cow;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.starts_with('[')
        && trimmed.ends_with(']')
        && let Ok(arr) = serde_json::from_str::<Vec<String>>(trimmed)
    {
        return arr
            .into_iter()
            .filter_map(|s| {
                let t = s.trim();
                if t.is_empty() { None } else { Some(Cow::Owned(t.to_string())) }
            })
            .collect();
    }
    let sep = if sep.is_empty() { "|" } else { sep };
    trimmed.split(sep).map(str::trim).filter(|s| !s.is_empty()).map(Cow::Borrowed).collect()
}

/// Parse a numeric string handling both English thousands separators (`"1,500"`, `"1,234.56"`)
/// and European decimal commas (`"100,5"`, `"1.500,25"`, `"0,125"`).
fn parse_numeric_str(raw: &str) -> Option<f64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let val = if !s.contains(',') {
        s.parse::<f64>().ok()?
    } else if let (Some(last_comma), Some(last_dot)) = (s.rfind(','), s.rfind('.')) {
        if last_dot > last_comma {
            // English style: "1,500.25"
            s.replace(',', "").parse::<f64>().ok()?
        } else {
            // European style: "1.500,25"
            s.replace('.', "").replace(',', ".").parse::<f64>().ok()?
        }
    } else {
        // Contains `,` and no `.`
        let parts: Vec<&str> = s.split(',').collect();
        if parts.len() > 2 {
            // Multiple commas -> thousands separators ("1,234,567")
            let head = parts[0].strip_prefix(['+', '-']).unwrap_or(parts[0]);
            let valid_thousands = !head.is_empty()
                && head.len() <= 3
                && head.bytes().all(|b| b.is_ascii_digit())
                && parts[1..].iter().all(|p| p.len() == 3 && p.bytes().all(|b| b.is_ascii_digit()));
            if valid_thousands {
                s.replace(',', "").parse::<f64>().ok()?
            } else {
                return None;
            }
        } else {
            let left = parts[0].strip_prefix(['+', '-']).unwrap_or(parts[0]);
            let right = parts[1];
            let is_thousands = !left.is_empty()
                && left.len() <= 3
                && !left.starts_with('0')
                && left.bytes().all(|b| b.is_ascii_digit())
                && right.len() == 3
                && right.bytes().all(|b| b.is_ascii_digit());
            if is_thousands {
                s.replace(',', "").parse::<f64>().ok()?
            } else {
                s.replace(',', ".").parse::<f64>().ok()?
            }
        }
    };
    if val.is_finite() { Some(val) } else { None }
}

/// Absolute numeric difference `|a - b|`, returning `None` if either value is not a finite number.
#[must_use]
pub fn numeric_abs_diff(a: &str, b: &str) -> Option<f64> {
    let va = parse_numeric_str(a)?;
    let vb = parse_numeric_str(b)?;
    Some((va - vb).abs())
}

/// Absolute difference in days between two date strings, or `None` if unparseable.
#[must_use]
pub fn date_abs_diff_days(a: &str, b: &str) -> Option<u32> {
    let da = parse_date_days(a)?;
    let db = parse_date_days(b)?;
    Some(da.abs_diff(db))
}

/// Parse `"lat,lon"` coordinate pair and compute Haversine distance in kilometers.
#[must_use]
pub fn geo_haversine_km(a: &str, b: &str) -> Option<f64> {
    const R_KM: f64 = 6371.0088;
    let (lat1, lon1) = parse_lat_lon(a)?;
    let (lat2, lon2) = parse_lat_lon(b)?;
    let dlat = (lat2 - lat1).to_radians();
    let dlon = (lon2 - lon1).to_radians();
    let sin_lat = (dlat / 2.0).sin();
    let sin_lon = (dlon / 2.0).sin();
    let h = sin_lat * sin_lat + lat1.to_radians().cos() * lat2.to_radians().cos() * sin_lon * sin_lon;
    Some(2.0 * R_KM * h.sqrt().min(1.0).asin())
}

fn parse_lat_lon(s: &str) -> Option<(f64, f64)> {
    let mut parts = s.split([',', ';', ' ']).filter(|p| !p.is_empty());
    let lat: f64 = parts.next()?.parse().ok()?;
    let lon: f64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    if (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon) { Some((lat, lon)) } else { None }
}

/// Compute `MinHash` signature of length `num_hashes` over character k-shingles (and whitespace tokens).
#[must_use]
pub fn minhash_signature(text: &str, num_hashes: usize, shingle_k: usize) -> Vec<u64> {
    let mut sig = vec![u64::MAX; num_hashes];
    if text.is_empty() || num_hashes == 0 {
        return sig;
    }
    let k = shingle_k.max(2);
    let chars: Vec<char> = text.chars().collect();
    let mut shingle_hashes = Vec::new();
    if chars.len() < k {
        shingle_hashes.push(fnv1a_64(text.as_bytes()));
    } else {
        let mut buf = Vec::with_capacity(k * 4);
        for win in chars.windows(k) {
            buf.clear();
            let mut tmp = [0u8; 4];
            for &ch in win {
                buf.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
            shingle_hashes.push(fnv1a_64(&buf));
        }
    }
    for tok in text.split_whitespace() {
        if tok.len() >= 2 {
            shingle_hashes.push(fnv1a_64(tok.as_bytes()) ^ 0xa5a5_5a5a_f0f0_0f0f);
        }
    }

    for &sh in &shingle_hashes {
        for (i, slot) in sig.iter_mut().enumerate() {
            let seed = (i as u64).wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let h = splitmix64(sh ^ seed);
            if h < *slot {
                *slot = h;
            }
        }
    }
    sig
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn string_similarities_behave_monotonically() {
        assert!((jaro_winkler("nurlan", "nurlan") - 1.0).abs() < 1e-12);
        assert!(jaro_winkler("nurlan", "nurlam") > 0.9);
        assert!(jaro_winkler("nurlan", "zzzzzz") < 0.1);

        assert_eq!(damerau_levenshtein_distance("astana", "atsana"), 1);
        assert!((damerau_levenshtein_sim("astana", "atsana") - (1.0 - 1.0 / 6.0)).abs() < 1e-9);

        assert!((jaccard_tokens("astana stroi group", "stroi astana") - 2.0 / 3.0).abs() < 1e-9);
        assert!((cosine_trigrams("kazmunaigaz", "kazmunaygaz") - (6.0 / 9.0)).abs() < 1e-9);
    }

    #[test]
    fn numeric_date_and_geo_comparators() {
        assert_eq!(numeric_abs_diff("100.5", "102.0"), Some(1.5));
        assert_eq!(date_abs_diff_days("1990-05-14", "15.05.1990"), Some(1));
        let dist = geo_haversine_km("51.1694,71.4491", "51.1694,71.4491").unwrap();
        assert!(dist < 1e-6);
        let astana_almaty = geo_haversine_km("51.1694,71.4491", "43.2220,76.8512").unwrap();
        assert!((900.0..=1050.0).contains(&astana_almaty));

        // English thousands separators vs European decimal commas
        assert_eq!(numeric_abs_diff("1,500", "1500"), Some(0.0));
        assert_eq!(numeric_abs_diff("1,234,567.89", "1234567.89"), Some(0.0));
        assert_eq!(numeric_abs_diff("1.500,25", "1500.25"), Some(0.0));
        assert_eq!(numeric_abs_diff("0,125", "0.125"), Some(0.0));
        assert_eq!(numeric_abs_diff("100,5", "100.5"), Some(0.0));
        assert_eq!(numeric_abs_diff("NaN", "1.0"), None);
    }

    #[test]
    fn minhash_similar_strings_share_bands() {
        let s1 = minhash_signature("подшипник роликовый конический 30205 skf", 32, 3);
        let s2 = minhash_signature("подшипник роликовый конический 30205 skf россия", 32, 3);
        let same = s1.iter().zip(&s2).filter(|(a, b)| a == b).count();
        assert!(same >= 12, "expected high MinHash overlap, got {same}/32");
    }

    #[test]
    fn monge_elkan_relative_numeric_alias_and_long_strings() {
        assert!(monge_elkan("akhmetov n k", "akhmetov nurlan kairatuly") > 0.90);
        assert!(monge_elkan("acme global holdings", "holdings global acme") > 0.99);
        assert!((relative_numeric_diff("100.0", "105.0").unwrap() - (5.0 / 105.0)).abs() < 1e-9);
        assert_eq!(relative_numeric_diff("0", "0"), Some(0.0));
        assert!((alias_best_match("ivan petrov|petr ivanov", "petr ivanov|john doe", "|") - 1.0).abs() < 1e-12);
        assert!(alias_best_match("nurlan ahmetov|n ahmetov", "nurlan akhmetov", "|") > 0.90);

        // Exercise heap fallback (> 128 bytes) alongside stack fast path (<= 128 bytes)
        let long_a = "abcdefghij".repeat(16);
        let mut long_b = long_a.clone();
        long_b.replace_range(10..12, "ba");
        assert_eq!(damerau_levenshtein_distance(&long_a, &long_b), 1);
        assert!(jaro_winkler(&long_a, &long_b) > 0.95);
        assert!(cosine_trigrams(&long_a, &long_b) > 0.90);

        // Exercise > 32 tokens heap fallback in jaccard_tokens & monge_elkan, plus non-ASCII trigrams
        let many_toks_a = (0..40).map(|i| format!("tok{i}")).collect::<Vec<_>>().join(" ");
        let many_toks_b = (0..38).map(|i| format!("tok{i}")).collect::<Vec<_>>().join(" ");
        assert!((jaccard_tokens(&many_toks_a, &many_toks_b) - (38.0 / 40.0)).abs() < 1e-9);
        assert!(monge_elkan(&many_toks_a, &many_toks_b) > 0.95);
        assert!(cosine_trigrams("нұрлан ахметов", "нурлан ахметов") > 0.5);

        // Numeric tokens must NOT false-match as initials in monge_elkan, JSON aliases work directly,
        // and trailing garbage in lat/lon is rejected.
        assert!(monge_elkan("model 2", "model 256") < 0.85);
        assert!((alias_best_match(r#"["alpha","beta"]"#, r#"["gamma","beta"]"#, "|") - 1.0).abs() < 1e-12);
        assert_eq!(geo_haversine_km("51.1, 71.4, garbage", "51.1, 71.4"), None);
    }
}
