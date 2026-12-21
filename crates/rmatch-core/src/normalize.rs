//! Global and KZ/RU/Latin cross-script normalizers, phonetics, IIN/BIN parser, OPF stripping,
//! name tokenization, phone normalization, and date parsing.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};

/// Normalization strategy applied to a column before blocking or comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormalizeMode {
    /// Leave raw trimmed string untouched.
    None,
    /// Lowercase and collapse whitespace.
    #[default]
    LowerTrim,
    /// Lowercase, strip diacritics, keep ASCII alphanumerics + spaces.
    AsciiFold,
    /// Cross-script KZ/RU Cyrillic + Qazaq Latin + ICAO/SWIFT canonical Latin folding.
    KzRuLat,
    /// KZ/RU/Lat-aware phonetic code (post-transliteration Double Metaphone-inspired).
    Phonetic,
    /// Legal entity name normalization: strip OPF (`ТОО`, `ЖШС`, `LLP`, `АО`, `Акционерлік қоғам`, `JSC`, `ООО`, `LLC`, etc.) + cross-script fold.
    OpfStrip,
    /// Person name normalization: cross-script fold + strip patronymics (`-ұлы/-қызы/-ович/-овна`) + token sort.
    NameTokens,
    /// Phone normalization: digits only, KZ/RU `87...` -> `77...`.
    Phone,
    /// Date normalization: canonical `YYYY-MM-DD`.
    Date,
    /// Kazakhstan 12-digit IIN/BIN digits extraction (keeps 12 digits if present).
    IinBin,
    /// Canonical email normalization (lowercase, trim, Gmail dot/plus-tag folding).
    Email,
    /// Uppercase ASCII alphanumeric identifier (IBAN, LEI, passport, INN, company registration number).
    IdAlnum,
    /// Multi-valued alias list normalization (folds each `|`-separated or JSON array alias via `KzRuLat`).
    AliasKzRuLat,
    /// Extract ASCII digits only (INN, OGRN, EDRPOU, RNOKPP, numeric codes).
    Digits,
    /// Zero-dependency Arabic/Persian/Urdu script to canonical Latin folding.
    ArabicLat,
    /// Zero-dependency monotonic & polytonic Greek (ISO 843) to canonical Latin folding.
    GreekLat,
    /// CJK / universal Unicode to ASCII transliteration (requires `--features transliterate`).
    CjkLat,
    /// Universal Unicode to ASCII transliteration (requires `--features transliterate`).
    UnicodeTranslit,
}

/// Entity kind inferred from a valid Kazakhstan 12-digit IIN/BIN.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IinBinKind {
    IndividualIin,
    LegalBin,
}

/// Gender extracted from a valid Kazakhstan IIN (7th digit parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gender {
    Male,
    Female,
}

/// Parsed metadata from a validated Kazakhstan 12-digit IIN or BIN.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IinBinInfo {
    pub normalized: String,
    pub kind: IinBinKind,
    /// ISO birth date (`YYYY-MM-DD`) extracted from a valid IIN (absent for legal entity BINs).
    pub birth_date: Option<String>,
    /// Gender extracted from the 7th digit of a valid IIN (absent for legal entity BINs).
    pub gender: Option<Gender>,
}

/// Apply the requested [`NormalizeMode`] to `input`, returning a zero-allocation borrowed slice
/// when the input is already canonical.
///
/// # Examples
///
/// ```
/// use rmatch_core::normalize::{NormalizeMode, normalize_value_cow};
///
/// assert_eq!(normalize_value_cow("Нұрлан Ахметов", NormalizeMode::KzRuLat), "nurlan ahmetov");
/// assert_eq!(normalize_value_cow("ТОО \"Астана-Строй\"", NormalizeMode::OpfStrip), "astana stroi");
/// ```
#[must_use]
pub fn normalize_value_cow(input: &str, mode: NormalizeMode) -> Cow<'_, str> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Cow::Borrowed("");
    }
    match mode {
        NormalizeMode::None => Cow::Borrowed(trimmed),
        NormalizeMode::LowerTrim => normalize_lower_trim_cow(trimmed),
        NormalizeMode::AsciiFold => Cow::Owned(ascii_fold(trimmed)),
        NormalizeMode::KzRuLat => Cow::Owned(fold_kz_ru_lat(trimmed)),
        NormalizeMode::Phonetic => Cow::Owned(phonetic_key(trimmed)),
        NormalizeMode::OpfStrip => Cow::Owned(strip_opf(trimmed)),
        NormalizeMode::NameTokens => Cow::Owned(normalize_name_tokens(trimmed)),
        NormalizeMode::Phone => {
            if trimmed.bytes().all(|b| b.is_ascii_digit())
                && !(trimmed.len() == 11 && trimmed.starts_with('8'))
                && !(trimmed.len() == 10 && trimmed.starts_with('7'))
            {
                Cow::Borrowed(trimmed)
            } else {
                Cow::Owned(normalize_phone(trimmed))
            }
        }
        NormalizeMode::Date => normalize_date_cow(trimmed),
        NormalizeMode::IinBin => {
            if trimmed.bytes().all(|b| b.is_ascii_digit()) {
                Cow::Borrowed(trimmed)
            } else {
                Cow::Owned(extract_iin_bin_digits(trimmed))
            }
        }
        NormalizeMode::Email => Cow::Owned(normalize_email(trimmed)),
        NormalizeMode::IdAlnum => {
            if trimmed.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit()) {
                Cow::Borrowed(trimmed)
            } else {
                Cow::Owned(normalize_id_alnum(trimmed))
            }
        }
        NormalizeMode::AliasKzRuLat => Cow::Owned(normalize_aliases_kz_ru_lat(trimmed)),
        NormalizeMode::Digits => {
            if trimmed.bytes().all(|b| b.is_ascii_digit()) {
                Cow::Borrowed(trimmed)
            } else {
                Cow::Owned(trimmed.chars().filter(char::is_ascii_digit).collect())
            }
        }
        NormalizeMode::ArabicLat => Cow::Owned(crate::transliterate::normalize_arabic_lat(trimmed)),
        NormalizeMode::GreekLat => Cow::Owned(crate::transliterate::normalize_greek_lat(trimmed)),
        NormalizeMode::CjkLat | NormalizeMode::UnicodeTranslit => {
            match crate::transliterate::normalize_unicode_translit(trimmed) {
                Ok(s) => Cow::Owned(s),
                Err(_) => Cow::Owned(ascii_fold(trimmed)),
            }
        }
    }
}

fn normalize_lower_trim_cow(trimmed: &str) -> Cow<'_, str> {
    let mut prev_space = false;
    let mut clean_ascii = true;
    for b in trimmed.bytes() {
        if !b.is_ascii()
            || b.is_ascii_uppercase()
            || matches!(b, b'\t' | b'\n' | b'\x0b' | b'\x0c' | b'\r')
            || (b == b' ' && prev_space)
        {
            clean_ascii = false;
            break;
        }
        prev_space = b == b' ';
    }
    if clean_ascii {
        return Cow::Borrowed(trimmed);
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut prev_ws = true;
    for ch in trimmed.chars().flat_map(char::to_lowercase) {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    Cow::Owned(out)
}

fn normalize_date_cow(trimmed: &str) -> Cow<'_, str> {
    let bytes = trimmed.as_bytes();
    if bytes.len() == 10
        && bytes[4] == b'-'
        && bytes[7] == b'-'
        && bytes[0..4].iter().all(u8::is_ascii_digit)
        && bytes[5..7].iter().all(u8::is_ascii_digit)
        && bytes[8..10].iter().all(u8::is_ascii_digit)
        && let (Ok(y), Ok(m), Ok(d)) =
            (trimmed[0..4].parse::<i32>(), trimmed[5..7].parse::<u8>(), trimmed[8..10].parse::<u8>())
        && (1000..=2999).contains(&y)
        && is_valid_ymd(y, m, d)
    {
        return Cow::Borrowed(trimmed);
    }
    if let Some((y, m, d)) = parse_date_ymd(trimmed) {
        Cow::Owned(format!("{y:04}-{m:02}-{d:02}"))
    } else {
        Cow::Borrowed(trimmed)
    }
}

/// Apply the requested [`NormalizeMode`] to `input`.
#[must_use]
pub fn normalize_value(input: &str, mode: NormalizeMode) -> String {
    normalize_value_cow(input, mode).into_owned()
}

/// Canonical email normalization: lowercase, strip whitespace, fold `+tag` and Gmail dots in local part.
#[must_use]
pub fn normalize_email(input: &str) -> String {
    let lower = input.trim().to_ascii_lowercase();
    let Some((local, domain)) = lower.split_once('@') else {
        return collapse_ws(&lower);
    };
    let domain = domain.trim();
    if local.is_empty() || domain.is_empty() {
        return String::new();
    }
    let local_no_plus = local.split_once('+').map_or(local, |(l, _)| l);
    let canon_domain = if domain == "googlemail.com" { "gmail.com" } else { domain };
    if canon_domain == "gmail.com" {
        let nodots: String = local_no_plus.chars().filter(|&c| c != '.').collect();
        format!("{nodots}@{canon_domain}")
    } else {
        format!("{local_no_plus}@{canon_domain}")
    }
}

/// Extract canonical uppercase ASCII alphanumeric identifier (IBAN, LEI, INN, passport, company number).
#[must_use]
pub fn normalize_id_alnum(input: &str) -> String {
    input.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_uppercase()).collect()
}

/// Normalize a `|`-delimited or JSON-array multi-alias field by folding each alias with `fold_kz_ru_lat`.
#[must_use]
pub fn normalize_aliases_kz_ru_lat(input: &str) -> String {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut parts: Vec<String> = Vec::new();
    if trimmed.starts_with('[')
        && trimmed.ends_with(']')
        && let Ok(arr) = serde_json::from_str::<Vec<String>>(trimmed)
    {
        for item in arr {
            let folded = fold_kz_ru_lat(&item);
            if !folded.is_empty() {
                parts.push(folded);
            }
        }
    }
    if parts.is_empty() {
        for item in trimmed.split('|') {
            let folded = fold_kz_ru_lat(item);
            if !folded.is_empty() {
                parts.push(folded);
            }
        }
    }
    parts.sort_unstable();
    parts.dedup();
    parts.join("|")
}

/// Collapse runs of whitespace into a single ASCII space and trim ends.
#[must_use]
pub fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

#[inline]
fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0300}'..='\u{036F}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE20}'..='\u{FE2F}'
    )
}

/// Strip common Latin diacritics, Unicode combining marks, and non-alphanumeric punctuation, collapsing spaces.
#[must_use]
pub fn ascii_fold(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = true;
    for ch in input.chars().flat_map(char::to_lowercase) {
        if is_combining_mark(ch) {
            continue;
        }
        let mapped = match ch {
            'a'..='z' | '0'..='9' => Some(ch),
            'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' | 'ā' | 'ă' | 'ą' => Some('a'),
            'ç' | 'ć' | 'č' => Some('c'),
            'ď' | 'đ' => Some('d'),
            'é' | 'è' | 'ê' | 'ë' | 'ē' | 'ė' | 'ę' | 'ě' => Some('e'),
            'ğ' | 'ģ' => Some('g'),
            'í' | 'ì' | 'î' | 'ï' | 'ī' | 'į' | 'ı' => Some('i'),
            'ķ' => Some('k'),
            'ł' | 'ļ' | 'ľ' => Some('l'),
            'ñ' | 'ń' | 'ņ' | 'ň' => Some('n'),
            'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'ø' | 'ō' | 'ő' => Some('o'),
            'ř' => Some('r'),
            'ś' | 'ş' | 'š' | 'ș' => Some('s'),
            'ţ' | 'ť' | 'ț' => Some('t'),
            'ú' | 'ù' | 'û' | 'ü' | 'ū' | 'ů' | 'ű' | 'ų' => Some('u'),
            'ý' | 'ÿ' => Some('y'),
            'ź' | 'ż' | 'ž' => Some('z'),
            _ if ch.is_alphanumeric() => Some(ch),
            _ => None,
        };
        if let Some(c) = mapped {
            out.push(c);
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Cross-script KZ/RU Cyrillic + Qazaq Latin 2021 + ICAO/SWIFT + GOST canonical Latin folding.
///
/// Maps Kazakh Cyrillic (`ә, ғ, қ, ң, ө, ұ, ү, һ, і`), Russian Cyrillic, and Latin variants
/// into a unified canonical ASCII representation so `НҰРЛАН`, `НУРЛАН`, `NURLAN` and
/// `АХМЕТОВ`, `AKHMETOV`, `AHMETOV` and `ҚАЗАҚСТАН`, `QAZAQSTAN`, `KAZAKHSTAN` match cleanly.
#[must_use]
pub fn fold_kz_ru_lat(input: &str) -> String {
    let mut stage1 = String::with_capacity(input.len() + 8);
    let mut prev_space = true;

    for ch in input.chars().flat_map(char::to_lowercase) {
        if is_combining_mark(ch) {
            continue;
        }
        let rep: &str = match ch {
            // Kazakh, Russian, Ukrainian, Belarusian Cyrillic + Latin diacritics folded to canonical Latin
            'ә' | 'а' | 'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' | 'ā' | 'ă' | 'ą' => "a",
            'б' => "b",
            'в' => "v",
            'ғ' | 'г' | 'ґ' | 'ğ' | 'ģ' => "g",
            'д' | 'ď' | 'đ' => "d",
            'е' | 'ё' | 'э' | 'є' | 'é' | 'è' | 'ê' | 'ë' | 'ē' | 'ė' | 'ę' | 'ě' => "e",
            'ж' | 'ž' | 'ź' | 'ż' => "j",
            'з' => "z",
            'і' | 'ї' | 'и' | 'й' | 'ы' | 'ý' | 'ÿ' | 'ı' | 'í' | 'ì' | 'î' | 'ï' | 'ī' | 'į' => "i",
            'қ' | 'к' | 'ķ' => "k",
            'л' | 'ł' | 'ļ' | 'ľ' => "l",
            'м' => "m",
            'ң' | 'н' | 'ń' | 'ñ' | 'ņ' | 'ň' => "n",
            'ө' | 'о' | 'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'ø' | 'ō' | 'ő' => "o",
            'п' => "p",
            'р' | 'ř' => "r",
            'с' => "s",
            'т' | 'ţ' | 'ť' | 'ț' => "t",
            'ұ' | 'ү' | 'у' | 'ў' | 'ú' | 'ù' | 'û' | 'ü' | 'ū' | 'ů' | 'ű' | 'ų' => "u",
            'ф' => "f",
            'һ' | 'х' => "h",
            'ц' => "ts",
            'ч' | 'ç' | 'č' | 'ć' => "ch",
            'ш' | 'щ' | 'ş' | 'š' | 'ś' | 'ș' => "sh",
            'ъ' | 'ь' | '\'' | '’' | '`' => continue,
            'ю' => "yu",
            'я' => "ya",
            'ß' => "ss",
            // Direct ASCII and non-Cyrillic/non-Latin Unicode alphanumerics (CJK, Arabic, Greek, etc.)
            c if c.is_alphanumeric() => {
                stage1.push(c);
                prev_space = false;
                continue;
            }
            _ => {
                if !prev_space {
                    stage1.push(' ');
                    prev_space = true;
                }
                continue;
            }
        };
        stage1.push_str(rep);
        prev_space = false;
    }
    if stage1.ends_with(' ') {
        stage1.pop();
    }

    // Stage 2: Canonicalize common Latin/ICAO/SWIFT/GOST transliteration variants:
    // kh -> h, gh -> g, ph -> f, shch -> sh, tch -> ch, ck -> k, q -> k, w -> v, y -> i (except yu/ya), x -> ks
    canonicalize_latin_digraphs(&stage1)
}

fn canonicalize_latin_digraphs(s: &str) -> String {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;
    while i < len {
        let b = bytes[i];
        let next = if i + 1 < len { bytes[i + 1] } else { 0 };
        let next2 = if i + 2 < len { bytes[i + 2] } else { 0 };
        let next3 = if i + 3 < len { bytes[i + 3] } else { 0 };

        if b == b's' && next == b'h' && next2 == b'c' && next3 == b'h' {
            out.push_str("sh");
            i += 4;
        } else if b == b't' && next == b'c' && next2 == b'h' {
            out.push_str("ch");
            i += 3;
        } else if b == b'z' && next == b'h' {
            out.push('j');
            i += 2;
        } else if b == b'k' && next == b'h' {
            out.push('h');
            i += 2;
        } else if b == b'g' && next == b'h' {
            out.push('g');
            i += 2;
        } else if b == b'p' && next == b'h' {
            out.push('f');
            i += 2;
        } else if b == b'c' && next == b'k' {
            out.push('k');
            i += 2;
        } else if b == b'q' {
            out.push('k');
            i += 1;
        } else if b == b'w' {
            out.push('v');
            i += 1;
        } else if b == b'x' {
            out.push_str("ks");
            i += 1;
        } else if b == b'y' && (next == b'e' || next == b'o') {
            out.push('e');
            i += 2;
        } else if b == b'y' && next != b'u' && next != b'a' {
            out.push('i');
            i += 1;
        } else if b == b'c' && next != b'h' {
            if matches!(next, b'e' | b'i' | b'y') {
                out.push('s');
            } else {
                out.push('k');
            }
            i += 1;
        } else if b >= 0x80 {
            let Some(ch) = s[i..].chars().next() else {
                break;
            };
            out.push(ch);
            i += ch.len_utf8();
        } else {
            out.push(b as char);
            i += 1;
        }
    }
    out
}

/// KZ/RU/Latin-aware phonetic key (adapted Double Metaphone / consonant skeleton).
///
/// Cross-script folds first so Cyrillic, Kazakh, and Latin spellings of the same surname
/// produce identical phonetic blocking keys (e.g., `Ахметов` / `Akhmetov` / `Ahmetov`).
#[must_use]
pub fn phonetic_key(input: &str) -> String {
    let folded = fold_kz_ru_lat(input);
    if folded.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(folded.len());
    for (tok_idx, token) in folded.split_whitespace().enumerate() {
        if tok_idx > 0 {
            out.push(' ');
        }
        let bytes = token.as_bytes();
        let mut i = 0usize;
        let mut prev_code = 0u8;
        let mut emitted = 0usize;
        while i < bytes.len() && emitted < 8 {
            let b = bytes[i];
            let next = if i + 1 < bytes.len() { bytes[i + 1] } else { 0 };
            let (code, step) = match (b, next) {
                (b'z' | b's' | b'c', b'h') => (b'X', 2),
                (b't', b's') => (b'S', 2),
                (b'y', b'a' | b'u' | b'o') => (b'A', 2),
                (b'a' | b'e' | b'i' | b'o' | b'u' | b'y', _) => {
                    if i == 0 {
                        (b'A', 1)
                    } else {
                        (0, 1)
                    }
                }
                (b'b' | b'p', _) => (b'P', 1),
                (b'd' | b't', _) => (b'T', 1),
                (b'g' | b'k' | b'q' | b'c', _) => (b'K', 1),
                (b'f' | b'v' | b'w', _) => (b'F', 1),
                (b's' | b'z', _) => (b'S', 1),
                (b'j', _) => (b'X', 1),
                (b'h', _) => {
                    if i == 0 {
                        (b'H', 1)
                    } else {
                        (b'K', 1)
                    }
                }
                (b'l', _) => (b'L', 1),
                (b'm', _) => (b'M', 1),
                (b'n', _) => (b'N', 1),
                (b'r', _) => (b'R', 1),
                (b'0'..=b'9', _) => (b, 1),
                _ => (0, 1),
            };
            i += step;
            if code != 0 && code != prev_code {
                out.push(code as char);
                prev_code = code;
                emitted += 1;
            }
        }
    }
    out
}

/// Legal organizational forms (OPF) stripped from company names in KZ, RU, and global datasets.
const OPF_TOKENS: &[&str] = &[
    // Folded Cyrillic/Kazakh/Russian/Ukrainian OPFs (post `fold_kz_ru_lat`)
    "too",
    "jshs",
    "zhshs",
    "ao",
    "ip",
    "jk",
    "zhk",
    "ooo",
    "oao",
    "zao",
    "pao",
    "tov",
    "gkp",
    "rgp",
    "kgu",
    "gu",
    "nao",
    "fkp",
    "mup",
    "ano",
    "nko",
    "kf",
    "pf",
    "oo",
    "sp",
    "kt",
    "pt",
    "pk",
    "h",
    "sh",
    // Global English/European legal forms (post `fold_kz_ru_lat`: c->k, w->v, zh->j)
    "llp",
    "llk",
    "llc",
    "jsk",
    "jsc",
    "ojsk",
    "ojsc",
    "pjsk",
    "pjsc",
    "kjsk",
    "cjsc",
    "ltd",
    "limited",
    "ink",
    "inc",
    "inkorporated",
    "korp",
    "corp",
    "korporation",
    "gmbh",
    "ag",
    "plk",
    "plc",
    "sa",
    "srl",
    "bv",
    "nv",
    "pte",
    "lp",
    "gp",
    "ko",
    "co",
    "kompani",
    "company",
    // Full Russian & Kazakh legal form words (post `fold_kz_ru_lat`)
    "tovarishestvo",
    "aktsionernoe",
    "obshestvo",
    "ogranichennoi",
    "otvetstvennostyu",
    "otvetstvennostiu",
    "publichnoe",
    "zakritoe",
    "otkritoe",
    "jauapkershiligi",
    "shekteuli",
    "seriktestigi",
    "aktsionerlik",
    "kogami",
    "kogam",
    "kasipker",
];

/// Strip legal organizational forms (OPF), quotes, and punctuation, returning canonical folded name.
///
/// Example: `ТОО "Астана-Строй"` -> `"astana stroi"`, `ZHSHS ASTANA STROY LLP` -> `"astana stroi"`.
#[must_use]
pub fn strip_opf(input: &str) -> String {
    let folded = fold_kz_ru_lat(input);
    let kept: Vec<&str> = folded.split_whitespace().filter(|tok| !OPF_TOKENS.contains(tok)).collect();
    if kept.is_empty() { folded } else { kept.join(" ") }
}

/// Patronymic suffixes stripped during order-invariant person name tokenization.
const PATRONYMIC_SUFFIXES: &[&str] =
    &["uli", "uly", "kizi", "kyzy", "ovich", "evich", "ovna", "evna", "ichna", "inichna"];

/// Order-invariant person name normalization: cross-script fold, drop patronymic tokens when >= 3
/// tokens are present, and sort tokens lexicographically.
#[must_use]
pub fn normalize_name_tokens(input: &str) -> String {
    let folded = fold_kz_ru_lat(input);
    let mut tokens: Vec<&str> = folded.split_whitespace().collect();
    if tokens.len() >= 3 {
        let filtered: Vec<&str> = tokens
            .iter()
            .copied()
            .filter(|t| t.len() <= 4 || !PATRONYMIC_SUFFIXES.iter().any(|suf| t.ends_with(suf)))
            .collect();
        if filtered.len() >= 2 {
            tokens = filtered;
        }
    }
    tokens.sort_unstable();
    tokens.dedup();
    tokens.join(" ")
}

/// Normalize phone numbers to canonical digit string (KZ/RU `87...` -> `77...`, 10-digit `7...` -> `77...`).
#[must_use]
pub fn normalize_phone(input: &str) -> String {
    let mut digits: String = input.chars().filter(char::is_ascii_digit).collect();
    if digits.len() == 11 && digits.starts_with('8') {
        digits.replace_range(0..1, "7");
    } else if digits.len() == 10 && digits.starts_with('7') {
        digits.insert(0, '7');
    }
    digits
}

/// Extract digits from an IIN/BIN field (preserving only ASCII digits).
#[must_use]
pub fn extract_iin_bin_digits(input: &str) -> String {
    input.chars().filter(char::is_ascii_digit).collect()
}

/// Validate a Kazakhstan 12-digit IIN or BIN, returning parsed metadata (entity kind, birth date, gender).
///
/// Implements the official mod-11 two-pass check-digit algorithm.
#[must_use]
pub fn validate_iin_bin(input: &str) -> Option<IinBinInfo> {
    const W1: [u32; 11] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    const W2: [u32; 11] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2];
    let mut raw_digits = [0u8; 12];
    let mut count = 0usize;
    for b in input.bytes() {
        if b.is_ascii_digit() {
            if count >= 12 {
                return None;
            }
            raw_digits[count] = b;
            count += 1;
        }
    }
    if count != 12 {
        return None;
    }
    let mut d = [0u32; 12];
    for i in 0..12 {
        d[i] = u32::from(raw_digits[i] - b'0');
    }

    let mut check: u32 = d[..11].iter().zip(W1).map(|(&a, w)| a * w).sum::<u32>() % 11;
    if check == 10 {
        check = d[..11].iter().zip(W2).map(|(&a, w)| a * w).sum::<u32>() % 11;
    }
    if check == 10 || check != d[11] {
        return None;
    }

    let fifth = d[4];
    if (4..=6).contains(&fifth) {
        // Legal entity BIN: digits 2..4 are registration month (01..12)
        let reg_month = d[2] * 10 + d[3];
        if !(1..=12).contains(&reg_month) {
            return None;
        }
        let normalized = std::str::from_utf8(&raw_digits).ok()?.to_string();
        return Some(IinBinInfo { normalized, kind: IinBinKind::LegalBin, birth_date: None, gender: None });
    }

    // Individual IIN: d[0..6] = YYMMDD, d[6] = century & gender (1..=6)
    let seventh = d[6];
    let (century, gender) = match seventh {
        1 => (1800, Gender::Male),
        2 => (1800, Gender::Female),
        3 => (1900, Gender::Male),
        4 => (1900, Gender::Female),
        5 => (2000, Gender::Male),
        6 => (2000, Gender::Female),
        _ => return None,
    };
    let year = century + i32::try_from(d[0] * 10 + d[1]).ok()?;
    let month = u8::try_from(d[2] * 10 + d[3]).ok()?;
    let day = u8::try_from(d[4] * 10 + d[5]).ok()?;
    if !is_valid_ymd(year, month, day) {
        return None;
    }
    let normalized = std::str::from_utf8(&raw_digits).ok()?.to_string();
    Some(IinBinInfo {
        normalized,
        kind: IinBinKind::IndividualIin,
        birth_date: Some(format!("{year:04}-{month:02}-{day:02}")),
        gender: Some(gender),
    })
}

/// Compute the valid 12th check digit for an 11-digit Kazakhstan IIN/BIN prefix (returns `None` if invalid prefix).
#[must_use]
pub fn compute_iin_bin_check_digit(prefix11: &str) -> Option<u8> {
    const W1: [u32; 11] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    const W2: [u32; 11] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2];
    let bytes = prefix11.as_bytes();
    if bytes.len() != 11 || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let mut d = [0u32; 11];
    for i in 0..11 {
        d[i] = u32::from(bytes[i] - b'0');
    }
    let mut check: u32 = d.iter().zip(W1).map(|(&a, w)| a * w).sum::<u32>() % 11;
    if check == 10 {
        check = d.iter().zip(W2).map(|(&a, w)| a * w).sum::<u32>() % 11;
    }
    if check == 10 { None } else { u8::try_from(check).ok() }
}

fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn is_valid_ymd(year: i32, month: u8, day: u8) -> bool {
    if !(1..=12).contains(&month) || day == 0 {
        return false;
    }
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => return false,
    };
    day <= max_day
}

/// Convert civil date `(year, month, day)` to days since Unix epoch (`1970-01-01`).
/// Uses Howard Hinnant's branch-free Gregorian calendar algorithm.
#[must_use]
pub fn days_from_civil(year: i32, month: u8, day: u8) -> i32 {
    let y = year - i32::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = i32::from(month);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + i32::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Parse common date formats (`YYYY-MM-DD`, `DD.MM.YYYY`, `DD/MM/YYYY`, `YYYY/MM/DD`, `YYYYMMDD`)
/// into `(year, month, day)`.
#[must_use]
pub fn parse_date_ymd(input: &str) -> Option<(i32, u8, u8)> {
    let s = input.trim();
    if s.is_empty() {
        return None;
    }
    // Strip trailing ISO timestamp if present (e.g. `2020-05-14T10:00:00Z`)
    let date_part = s.split(['T', ' ']).next().unwrap_or(s);

    let (y, m, d) = if date_part.len() == 8 && date_part.bytes().all(|b| b.is_ascii_digit()) {
        let y = date_part[0..4].parse::<i32>().ok()?;
        let m = date_part[4..6].parse::<u8>().ok()?;
        let d = date_part[6..8].parse::<u8>().ok()?;
        (y, m, d)
    } else if date_part.contains('-') {
        let mut parts = date_part.split('-');
        let a = parts.next()?.parse::<i32>().ok()?;
        let b = parts.next()?.parse::<u8>().ok()?;
        let c = parts.next()?.parse::<i32>().ok()?;
        if parts.next().is_some() {
            return None;
        }
        if a >= 1000 {
            (a, b, u8::try_from(c).ok()?)
        } else if (1..=12).contains(&b) {
            (c, b, u8::try_from(a).ok()?)
        } else if (1..=12).contains(&a) {
            (c, u8::try_from(a).ok()?, b)
        } else {
            return None;
        }
    } else if date_part.contains('.') {
        let mut parts = date_part.split('.');
        let a = parts.next()?.parse::<i32>().ok()?;
        let b = parts.next()?.parse::<u8>().ok()?;
        let c = parts.next()?.parse::<i32>().ok()?;
        if parts.next().is_some() {
            return None;
        }
        if a >= 1000 { (a, b, u8::try_from(c).ok()?) } else { (c, b, u8::try_from(a).ok()?) }
    } else if date_part.contains('/') {
        let mut parts = date_part.split('/');
        let a = parts.next()?.parse::<i32>().ok()?;
        let b = parts.next()?.parse::<u8>().ok()?;
        let c = parts.next()?.parse::<i32>().ok()?;
        if parts.next().is_some() {
            return None;
        }
        if a >= 1000 {
            (a, b, u8::try_from(c).ok()?)
        } else if (1..=12).contains(&b) {
            (c, b, u8::try_from(a).ok()?)
        } else if (1..=12).contains(&a) {
            (c, u8::try_from(a).ok()?, b)
        } else {
            return None;
        }
    } else {
        return None;
    };

    if !(1000..=2999).contains(&y) || !is_valid_ymd(y, m, d) {
        return None;
    }
    Some((y, m, d))
}

/// Parse date string into Unix day count (`i32`).
#[must_use]
pub fn parse_date_days(input: &str) -> Option<i32> {
    let (y, m, d) = parse_date_ymd(input)?;
    Some(days_from_civil(y, m, d))
}

/// Normalize date string into canonical `YYYY-MM-DD`, or return trimmed lowercase fallback if unparseable.
#[must_use]
pub fn normalize_date(input: &str) -> String {
    if let Some((y, m, d)) = parse_date_ymd(input) { format!("{y:04}-{m:02}-{d:02}") } else { input.trim().to_string() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kz_ru_lat_cross_script_folding() {
        assert_eq!(fold_kz_ru_lat("НҰРЛАН"), fold_kz_ru_lat("NURLAN"));
        assert_eq!(fold_kz_ru_lat("НУРЛАН"), fold_kz_ru_lat("Nurlan"));
        assert_eq!(fold_kz_ru_lat("ҚАЗАҚСТАН"), fold_kz_ru_lat("QAZAQSTAN"));
        assert_eq!(fold_kz_ru_lat("АХМЕТОВ"), fold_kz_ru_lat("AKHMETOV"));
        assert_eq!(fold_kz_ru_lat("АХМЕТОВ"), fold_kz_ru_lat("AHMETOV"));
        assert_eq!(fold_kz_ru_lat("ӘЛІБЕК"), fold_kz_ru_lat("ALIBEK"));
    }

    #[test]
    fn opf_stripping_kz_ru_global() {
        assert_eq!(strip_opf(r#"ТОО "Астана-Строй""#), "astana stroi");
        assert_eq!(strip_opf("ZHSHS ASTANA STROY LLP"), "astana stroi");
        assert_eq!(strip_opf("АО «КазМунайГаз»"), "kazmunaigaz");
        assert_eq!(strip_opf("JSC KazMunayGaz"), "kazmunaigaz");
    }

    #[test]
    fn phonetic_cross_script_matches() {
        assert_eq!(phonetic_key("Ахметов"), phonetic_key("Akhmetov"));
        assert_eq!(phonetic_key("Ахметов"), phonetic_key("Ahmetov"));
        assert_eq!(phonetic_key("Сүлейменов"), phonetic_key("Suleimenov"));
    }

    #[test]
    fn name_tokens_order_and_patronymic_invariant() {
        assert_eq!(normalize_name_tokens("Иванов Иван Иванович"), normalize_name_tokens("Иван Иванов"));
        assert_eq!(normalize_name_tokens("Нұрлан Қайратұлы Ахметов"), normalize_name_tokens("Akhmetov Nurlan"));
    }

    #[test]
    fn iin_bin_validation_and_extraction() {
        // Construct a valid individual IIN: 900514 3 0012 + check digit (1990-05-14, Male)
        let prefix = "90051430012";
        let cd = compute_iin_bin_check_digit(prefix).expect("valid prefix");
        let iin = format!("{prefix}{cd}");
        let info = validate_iin_bin(&iin).expect("valid IIN");
        assert_eq!(info.kind, IinBinKind::IndividualIin);
        assert_eq!(info.birth_date.as_deref(), Some("1990-05-14"));
        assert_eq!(info.gender, Some(Gender::Male));

        // Flip last digit -> invalid
        let bad_cd = (cd + 1) % 10;
        let bad_iin = format!("{prefix}{bad_cd}");
        assert!(validate_iin_bin(&bad_iin).is_none());

        // Synthetic legal entity BIN: 20014002302 + check digit
        let bin_prefix = "20014002302";
        let bin_cd = compute_iin_bin_check_digit(bin_prefix).expect("valid BIN prefix");
        let bin = format!("{bin_prefix}{bin_cd}");
        let binfo = validate_iin_bin(&bin).expect("valid BIN");
        assert_eq!(binfo.kind, IinBinKind::LegalBin);
        assert_eq!(binfo.birth_date, None);
        assert_eq!(binfo.gender, None);
    }

    #[test]
    fn phone_and_date_normalization() {
        assert_eq!(normalize_phone("+7 (701) 555-12-34"), "77015551234");
        assert_eq!(normalize_phone("8 701 555 12 34"), "77015551234");
        assert_eq!(normalize_date("14.05.1990"), "1990-05-14");
        assert_eq!(normalize_date("1990.05.14"), "1990-05-14");
        assert_eq!(normalize_date("19900514"), "1990-05-14");
        assert_eq!(parse_date_days("1970-01-01"), Some(0));
        assert_eq!(parse_date_days("1970-01-02"), Some(1));
        assert_eq!(normalize_date("05/28/1990"), "1990-05-28");
    }

    #[test]
    fn combining_marks_turkish_i_east_slavic_digraphs_and_opf_fixes() {
        assert_eq!(ascii_fold("İstanbul"), "istanbul");
        assert_eq!(fold_kz_ru_lat("İstanbul"), "istanbul");
        assert_eq!(ascii_fold("nai\u{0308}ve"), "naive");
        assert_eq!(fold_kz_ru_lat("Ержан"), fold_kz_ru_lat("Yerzhan"));
        assert_eq!(fold_kz_ru_lat("Ержан"), fold_kz_ru_lat("Erjan"));
        assert_eq!(fold_kz_ru_lat("Жанар"), fold_kz_ru_lat("Zhanar"));
        assert_eq!(fold_kz_ru_lat("Жанар"), fold_kz_ru_lat("Janar"));
        assert_eq!(fold_kz_ru_lat("Артём"), fold_kz_ru_lat("Artyom"));
        assert_eq!(fold_kz_ru_lat("Євген Київ Ґудзь Ўладзімір"), "evgen kiiv gudz uladzimir");
        assert_eq!(strip_opf("AK Bars OJSC"), "ak bars");
        assert_eq!(strip_opf("S&P Global"), "s p global");
        assert_eq!(strip_opf("ТОО КХ Восток"), "vostok");
        assert_eq!(strip_opf("Жауапкершілігі шектеулі серіктестігі Астана"), "astana");
    }

    #[test]
    fn email_id_alnum_and_alias_normalizers() {
        assert_eq!(normalize_value("  J.Doe+promo@GoogleMail.com ", NormalizeMode::Email), "jdoe@gmail.com");
        assert_eq!(normalize_value("a.b+tag@example.org", NormalizeMode::Email), "a.b@example.org");
        assert_eq!(normalize_value("kz-12 345/ab_9", NormalizeMode::IdAlnum), "KZ12345AB9");
        assert_eq!(
            normalize_value(r#"["Нұрлан Ахметов", "Nurlan Akhmetov", "Нурлан Ахметов"]"#, NormalizeMode::AliasKzRuLat),
            "nurlan ahmetov"
        );
        assert_eq!(
            normalize_value("Ахметов Нұрлан | Nurlan Akhmetov", NormalizeMode::AliasKzRuLat),
            "ahmetov nurlan|nurlan ahmetov"
        );
        // Russian "ответственностью" OPF stripping + German ß + non-Cyrillic/non-Latin preservation
        assert_eq!(strip_opf("Общество с ограниченной ответственностью Восток"), "s vostok");
        assert_eq!(fold_kz_ru_lat("Straße"), "strasse");
        assert_eq!(fold_kz_ru_lat("東京株式会社"), "東京株式会社");
    }

    #[test]
    fn normalize_value_cow_borrows_canonical_inputs() {
        assert!(matches!(normalize_value_cow("  raw  ", NormalizeMode::None), Cow::Borrowed("raw")));
        assert!(matches!(
            normalize_value_cow("already clean", NormalizeMode::LowerTrim),
            Cow::Borrowed("already clean")
        ));
        assert!(
            matches!(normalize_value_cow("  Mixed   Case\tHere ", NormalizeMode::LowerTrim), Cow::Owned(ref s) if s == "mixed case here")
        );
        assert!(matches!(normalize_value_cow("1990-05-14", NormalizeMode::Date), Cow::Borrowed("1990-05-14")));
        assert!(
            matches!(normalize_value_cow("14.05.1990", NormalizeMode::Date), Cow::Owned(ref s) if s == "1990-05-14")
        );
        assert!(matches!(normalize_value_cow("900514300124", NormalizeMode::IinBin), Cow::Borrowed("900514300124")));
        assert!(matches!(normalize_value_cow("77015551234", NormalizeMode::Phone), Cow::Borrowed("77015551234")));
        assert!(
            matches!(normalize_value_cow("87015551234", NormalizeMode::Phone), Cow::Owned(ref s) if s == "77015551234")
        );
        assert!(matches!(normalize_value_cow("KZ12345AB9", NormalizeMode::IdAlnum), Cow::Borrowed("KZ12345AB9")));
    }
}
