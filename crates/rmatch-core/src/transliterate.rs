//! Cross-script transliterators: zero-dependency Arabic/Persian/Urdu and ISO 843 Greek folding,
//! plus opt-in global/CJK Unicode transliteration behind `--features transliterate`.

/// Return `true` if `rmatch-core` was compiled with the `transliterate` feature (`any_ascii`).
#[must_use]
pub const fn is_transliterate_enabled() -> bool {
    cfg!(feature = "transliterate")
}

#[inline]
fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0300}'..='\u{036F}'
            | '\u{0610}'..='\u{061A}'
            | '\u{064B}'..='\u{065F}'
            | '\u{0670}'
            | '\u{06D6}'..='\u{06ED}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE20}'..='\u{FE2F}'
    )
}

/// Zero-dependency Arabic, Persian, and Urdu to lowercase ASCII Latin transliterator.
///
/// Strips tashkil/harakat diacritics, tatweel (`ـ`), and invisible Arabic formatting/bidi controls
/// (`ALM`, `ZWNJ`, `ZWJ`, `LRM`, `RLM`), normalizes Alef forms (`أإآٱ` -> `a`), Yeh/Alef Maksura
/// (`ىيی` -> `y`), Ta marbuta (`ة` -> `h`), Persian/Urdu extensions (`پ`->`p`, `چ`->`ch`,
/// `ژ`->`zh`, `گ`->`g`, `ک`->`k`), converts Eastern (`٠-٩`) and Extended (`۰-۹`) Arabic-Indic
/// digits to ASCII `0-9`, and collapses whitespace to single ASCII spaces.
#[must_use]
pub fn normalize_arabic_lat(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = true;

    for ch in input.chars() {
        if matches!(ch, '\u{061C}' | '\u{0621}' | '\u{0640}' | '\u{200C}' | '\u{200D}' | '\u{200E}' | '\u{200F}')
            || is_combining_mark(ch)
        {
            // Skip tatweel, standalone hamza, invisible bidi/joiner controls, and diacritics/tashkil.
            continue;
        }
        let mapped: Option<&str> = match ch {
            // Alef variants
            'ا' | 'أ' | 'إ' | 'آ' | 'ٱ' | 'ع' => Some("a"),
            // Core Arabic alphabet
            'ب' => Some("b"),
            'ت' | 'ٹ' | 'ط' => Some("t"),
            'ة' | 'ه' | 'ھ' | 'ہ' | 'ۀ' | 'ح' => Some("h"),
            'ث' => Some("th"),
            'ج' => Some("j"),
            'خ' => Some("kh"),
            'د' | 'ض' | 'ڈ' => Some("d"),
            'ذ' => Some("dh"),
            'ر' | 'ڑ' => Some("r"),
            'ز' | 'ظ' => Some("z"),
            'س' | 'ص' => Some("s"),
            'ش' => Some("sh"),
            'غ' => Some("gh"),
            'ف' => Some("f"),
            'ق' => Some("q"),
            'ك' | 'ک' => Some("k"),
            'ل' => Some("l"),
            'م' => Some("m"),
            'ن' | 'ں' => Some("n"),
            'و' | 'ؤ' => Some("w"),
            'ى' | 'ي' | 'ی' | 'ئ' | 'ے' => Some("y"),
            // Persian / Urdu extensions
            'پ' => Some("p"),
            'چ' => Some("ch"),
            'ژ' => Some("zh"),
            'گ' => Some("g"),
            'ڤ' => Some("v"),
            // Presentation form Lam-Alef ligatures
            '\u{FEF5}'..='\u{FEFC}' => Some("la"),
            // Eastern Arabic-Indic digits (٠..٩)
            '٠' | '۰' => Some("0"),
            '١' | '۱' => Some("1"),
            '٢' | '۲' => Some("2"),
            '٣' | '۳' => Some("3"),
            '٤' | '۴' => Some("4"),
            '٥' | '۵' => Some("5"),
            '٦' | '۶' => Some("6"),
            '٧' | '۷' => Some("7"),
            '٨' | '۸' => Some("8"),
            '٩' | '۹' => Some("9"),
            _ => None,
        };
        if let Some(s) = mapped {
            out.push_str(s);
            prev_space = false;
        } else if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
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

#[derive(Debug, Clone, Copy)]
enum GreekToken {
    /// Base lowercase Greek letter (`'α'..='ω'`), whether it carried dialytika (`ϊ`, `ϋ`, `ῗ`, `ῧ`,
    /// or NFD `\u{0308}`/`\u{0344}`), and whether it carried an accent (tonos/oxia/varia/perispomeni).
    Letter { base: char, dialytika: bool, accented: bool },
    /// Already-lowercased ASCII alphanumeric character.
    Ascii(char),
    /// Separator / non-alphanumeric boundary.
    Sep,
}

#[inline]
#[expect(
    clippy::too_many_lines,
    reason = "complete monotonic + polytonic Greek Extended Unicode table distinguishing dialytika and accents"
)]
fn classify_greek_char(ch: char) -> GreekToken {
    if ch.is_ascii_alphanumeric() {
        return GreekToken::Ascii(ch.to_ascii_lowercase());
    }
    let (base, dialytika, accented) = match ch {
        // Alpha: unaccented vs accented (monotonic + polytonic Greek Extended)
        'Α'
        | 'α'
        | '\u{1F00}'..='\u{1F01}'
        | '\u{1F08}'..='\u{1F09}'
        | '\u{1F80}'..='\u{1F81}'
        | '\u{1F88}'..='\u{1F89}'
        | '\u{1FB0}'..='\u{1FB1}'
        | '\u{1FB3}'
        | '\u{1FB8}'..='\u{1FB9}'
        | '\u{1FBC}' => ('α', false, false),
        'Ά'
        | 'ά'
        | '\u{1F02}'..='\u{1F07}'
        | '\u{1F0A}'..='\u{1F0F}'
        | '\u{1F70}'..='\u{1F71}'
        | '\u{1F82}'..='\u{1F87}'
        | '\u{1F8A}'..='\u{1F8F}'
        | '\u{1FB2}'
        | '\u{1FB4}'
        | '\u{1FB6}'..='\u{1FB7}'
        | '\u{1FBA}'..='\u{1FBB}' => ('α', false, true),
        'Β' | 'β' => ('β', false, false),
        'Γ' | 'γ' => ('γ', false, false),
        'Δ' | 'δ' => ('δ', false, false),
        // Epsilon: unaccented vs accented
        'Ε' | 'ε' | '\u{1F10}'..='\u{1F11}' | '\u{1F18}'..='\u{1F19}' => ('ε', false, false),
        'Έ'
        | 'έ'
        | '\u{1F12}'..='\u{1F15}'
        | '\u{1F1A}'..='\u{1F1D}'
        | '\u{1F72}'..='\u{1F73}'
        | '\u{1FC8}'..='\u{1FC9}' => ('ε', false, true),
        'Ζ' | 'ζ' => ('ζ', false, false),
        // Eta: unaccented vs accented
        'Η'
        | 'η'
        | '\u{1F20}'..='\u{1F21}'
        | '\u{1F28}'..='\u{1F29}'
        | '\u{1F90}'..='\u{1F91}'
        | '\u{1F98}'..='\u{1F99}'
        | '\u{1FC3}'
        | '\u{1FCC}' => ('η', false, false),
        'Ή'
        | 'ή'
        | '\u{1F22}'..='\u{1F27}'
        | '\u{1F2A}'..='\u{1F2F}'
        | '\u{1F74}'..='\u{1F75}'
        | '\u{1F92}'..='\u{1F97}'
        | '\u{1F9A}'..='\u{1F9F}'
        | '\u{1FC2}'
        | '\u{1FC4}'
        | '\u{1FC6}'..='\u{1FC7}'
        | '\u{1FCA}'..='\u{1FCB}' => ('η', false, true),
        'Θ' | 'θ' => ('θ', false, false),
        // Iota: unaccented, accented, dialytika-only, dialytika+accent
        'Ι'
        | 'ι'
        | '\u{1F30}'..='\u{1F31}'
        | '\u{1F38}'..='\u{1F39}'
        | '\u{1FD0}'..='\u{1FD1}'
        | '\u{1FD8}'..='\u{1FD9}' => ('ι', false, false),
        'Ί'
        | 'ί'
        | '\u{1F32}'..='\u{1F37}'
        | '\u{1F3A}'..='\u{1F3F}'
        | '\u{1F76}'..='\u{1F77}'
        | '\u{1FD6}'
        | '\u{1FDA}'..='\u{1FDB}' => ('ι', false, true),
        'Ϊ' | 'ϊ' => ('ι', true, false),
        'ΐ' | '\u{1FD2}'..='\u{1FD3}' | '\u{1FD7}' => ('ι', true, true),
        'Κ' | 'κ' => ('κ', false, false),
        'Λ' | 'λ' => ('λ', false, false),
        'Μ' | 'μ' => ('μ', false, false),
        'Ν' | 'ν' => ('ν', false, false),
        'Ξ' | 'ξ' => ('ξ', false, false),
        // Omicron: unaccented vs accented
        'Ο' | 'ο' | '\u{1F40}'..='\u{1F41}' | '\u{1F48}'..='\u{1F49}' => ('ο', false, false),
        'Ό'
        | 'ό'
        | '\u{1F42}'..='\u{1F45}'
        | '\u{1F4A}'..='\u{1F4D}'
        | '\u{1F78}'..='\u{1F79}'
        | '\u{1FF8}'..='\u{1FF9}' => ('ο', false, true),
        'Π' | 'π' => ('π', false, false),
        'Ρ' | 'ρ' | '\u{1FE4}'..='\u{1FE5}' | '\u{1FEC}' => ('ρ', false, false),
        'Σ' | 'σ' | 'ς' => ('σ', false, false),
        'Τ' | 'τ' => ('τ', false, false),
        // Upsilon: unaccented, accented, dialytika-only, dialytika+accent
        'Υ' | 'υ' | '\u{1F50}'..='\u{1F51}' | '\u{1F59}' | '\u{1FE0}'..='\u{1FE1}' | '\u{1FE8}'..='\u{1FE9}' => {
            ('υ', false, false)
        }
        'Ύ'
        | 'ύ'
        | '\u{1F52}'..='\u{1F57}'
        | '\u{1F5B}'
        | '\u{1F5D}'
        | '\u{1F5F}'
        | '\u{1F7A}'..='\u{1F7B}'
        | '\u{1FE6}'
        | '\u{1FEA}'..='\u{1FEB}' => ('υ', false, true),
        'Ϋ' | 'ϋ' => ('υ', true, false),
        'ΰ' | '\u{1FE2}'..='\u{1FE3}' | '\u{1FE7}' => ('υ', true, true),
        'Φ' | 'φ' => ('φ', false, false),
        'Χ' | 'χ' => ('χ', false, false),
        'Ψ' | 'ψ' => ('ψ', false, false),
        // Omega: unaccented vs accented
        'Ω'
        | 'ω'
        | '\u{1F60}'..='\u{1F61}'
        | '\u{1F68}'..='\u{1F69}'
        | '\u{1FA0}'..='\u{1FA1}'
        | '\u{1FA8}'..='\u{1FA9}'
        | '\u{1FF3}'
        | '\u{1FFC}' => ('ω', false, false),
        'Ώ'
        | 'ώ'
        | '\u{1F62}'..='\u{1F67}'
        | '\u{1F6A}'..='\u{1F6F}'
        | '\u{1F7C}'..='\u{1F7D}'
        | '\u{1FA2}'..='\u{1FA7}'
        | '\u{1FAA}'..='\u{1FAF}'
        | '\u{1FF2}'
        | '\u{1FF4}'
        | '\u{1FF6}'..='\u{1FF7}'
        | '\u{1FFA}'..='\u{1FFB}' => ('ω', false, true),
        _ => return GreekToken::Sep,
    };
    GreekToken::Letter { base, dialytika, accented }
}

fn tokenize_greek(input: &str) -> Vec<GreekToken> {
    let mut tokens = Vec::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\u{0308}' => {
                if let Some(GreekToken::Letter { dialytika, .. }) = tokens.last_mut() {
                    *dialytika = true;
                }
            }
            '\u{0344}' => {
                if let Some(GreekToken::Letter { dialytika, accented, .. }) = tokens.last_mut() {
                    *dialytika = true;
                    *accented = true;
                }
            }
            '\u{0300}' | '\u{0301}' | '\u{0342}' => {
                if let Some(GreekToken::Letter { accented, .. }) = tokens.last_mut() {
                    *accented = true;
                }
            }
            _ if is_combining_mark(ch) => {}
            _ => tokens.push(classify_greek_char(ch)),
        }
    }
    tokens
}

#[inline]
const fn is_greek_voiceless_after_u(next: Option<GreekToken>) -> bool {
    match next {
        Some(GreekToken::Letter { base, .. }) => {
            matches!(base, 'θ' | 'κ' | 'ξ' | 'π' | 'σ' | 'τ' | 'φ' | 'χ' | 'ψ')
        }
        None | Some(GreekToken::Sep | GreekToken::Ascii(_)) => true,
    }
}

/// Zero-dependency ISO 843 monotonic and polytonic Greek to lowercase ASCII Latin transliterator.
///
/// Handles monotonic accents, polytonic Greek Extended (`\u{1F00}..\u{1FFF}`), combining marks,
/// final sigma (`ς` -> `s`), and standard ISO 843 digraphs (`ου` -> `ou`, `αυ` -> `av`/`af`,
/// `ευ` -> `ev`/`ef`, `ηυ` -> `iv`/`if`), while preserving ASCII alphanumerics and single-space
/// word boundaries.
#[must_use]
pub fn normalize_greek_lat(input: &str) -> String {
    let tokens = tokenize_greek(input);
    let mut out = String::with_capacity(input.len());
    let mut prev_space = true;
    let mut i = 0usize;

    while i < tokens.len() {
        match tokens[i] {
            GreekToken::Sep => {
                if !prev_space {
                    out.push(' ');
                    prev_space = true;
                }
                i += 1;
            }
            GreekToken::Ascii(c) => {
                out.push(c);
                prev_space = false;
                i += 1;
            }
            GreekToken::Letter { base, accented, .. } => {
                let next = tokens.get(i + 1).copied();
                let next2 = tokens.get(i + 2).copied();

                // Digraph checks require the first vowel to be unaccented and the second vowel
                // not to carry dialytika (breaks diphthongs like "άυλος", "αϋπνία", "προϋπόθεση").
                if !accented && let Some(GreekToken::Letter { base: nb, dialytika: false, .. }) = next {
                    let digraph: Option<&str> = match (base, nb) {
                        ('ο', 'υ') => Some("ou"),
                        ('α', 'υ') => Some(if is_greek_voiceless_after_u(next2) { "af" } else { "av" }),
                        ('ε', 'υ') => Some(if is_greek_voiceless_after_u(next2) { "ef" } else { "ev" }),
                        ('η', 'υ') => Some(if is_greek_voiceless_after_u(next2) { "if" } else { "iv" }),
                        _ => None,
                    };
                    if let Some(rep) = digraph {
                        out.push_str(rep);
                        prev_space = false;
                        i += 2;
                        continue;
                    }
                }

                let rep = match base {
                    'α' => "a",
                    'β' => "v",
                    'γ' => "g",
                    'δ' => "d",
                    'ε' => "e",
                    'ζ' => "z",
                    'η' | 'ι' => "i",
                    'θ' => "th",
                    'κ' => "k",
                    'λ' => "l",
                    'μ' => "m",
                    'ν' => "n",
                    'ξ' => "x",
                    'ο' | 'ω' => "o",
                    'π' => "p",
                    'ρ' => "r",
                    'σ' => "s",
                    'τ' => "t",
                    'υ' => "y",
                    'φ' => "f",
                    'χ' => "ch",
                    'ψ' => "ps",
                    _ => "",
                };
                if !rep.is_empty() {
                    out.push_str(rep);
                    prev_space = false;
                }
                i += 1;
            }
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Global Unicode/CJK/Hangul/Kana/Devanagari/Georgian/Armenian transliteration to lowercase ASCII
/// alphanumerics + single spaces.
///
/// Requires compiling `rmatch-core` with `--features transliterate`.
///
/// # Errors
///
/// Returns `Err` when `rmatch-core` is compiled without the `transliterate` feature.
pub fn normalize_unicode_translit(input: &str) -> Result<String, &'static str> {
    #[cfg(feature = "transliterate")]
    {
        let ascii = any_ascii::any_ascii(input);
        let mut out = String::with_capacity(ascii.len());
        let mut prev_space = true;
        for b in ascii.bytes() {
            if b.is_ascii_alphanumeric() {
                out.push(b.to_ascii_lowercase() as char);
                prev_space = false;
            } else if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        }
        if out.ends_with(' ') {
            out.pop();
        }
        Ok(out)
    }
    #[cfg(not(feature = "transliterate"))]
    {
        let _ = input;
        Err("Unicode/CJK transliteration requires compiling rmatch-core with --features transliterate")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arabic_persian_urdu_folding() {
        // Diacritic and tatweel invariance
        assert_eq!(normalize_arabic_lat("مُحَمَّد"), normalize_arabic_lat("محمد"));
        assert_eq!(normalize_arabic_lat("مـحـمـد"), "mhmd");
        // Alef forms collapse identically
        assert_eq!(normalize_arabic_lat("أحمد"), "ahmd");
        assert_eq!(normalize_arabic_lat("إحمد"), "ahmd");
        assert_eq!(normalize_arabic_lat("آحمد"), "ahmd");
        assert_eq!(normalize_arabic_lat("ٱحمد"), "ahmd");
        // Yeh / Alef Maksura & Ta marbuta
        assert_eq!(normalize_arabic_lat("موسى"), "mwsy");
        assert_eq!(normalize_arabic_lat("القاهرة"), "alqahrh");
        // Persian / Urdu specific letters
        assert_eq!(normalize_arabic_lat("پژمان چنگیز گلی کبیر"), "pzhman chngyz gly kbyr");
        // Eastern & Extended Arabic-Indic digits + mixed ASCII + invisible bidi/joiner controls
        assert_eq!(normalize_arabic_lat("شركة ١٢٣٤٥ / ۰۹۸۷۶ LLC"), "shrkh 12345 09876 llc");
        assert_eq!(normalize_arabic_lat("مح\u{200D}م\u{200E}د\u{200F}\u{061C}"), "mhmd");
        assert_eq!(normalize_arabic_lat("محمد\u{200C}رضا"), normalize_arabic_lat("محمدرضا"));
        assert_eq!(normalize_arabic_lat("   "), "");
    }

    #[test]
    fn greek_monotonic_and_polytonic_iso843() {
        assert_eq!(normalize_greek_lat("Αθήνα"), "athina");
        assert_eq!(normalize_greek_lat("Θεσσαλονίκη"), "thessaloniki");
        assert_eq!(normalize_greek_lat("Νικόλαος Παπαδόπουλος"), "nikolaos papadopoulos");
        assert_eq!(normalize_greek_lat("Ευρώπη"), "evropi");
        assert_eq!(normalize_greek_lat("Αυστρία"), "afstria");
        assert_eq!(normalize_greek_lat("Ουρανός"), "ouranos");
        // Dialytika breaks diphthong (NFC, NFD combining U+0308, and polytonic ῧ U+1FE7)
        assert_eq!(normalize_greek_lat("Μαΐου"), "maiou");
        assert_eq!(normalize_greek_lat("αϋπνία"), "aypnia");
        assert_eq!(normalize_greek_lat("αυ\u{0308}πνία"), normalize_greek_lat("αϋπνία"));
        assert_eq!(normalize_greek_lat("προϋπόθεση"), "proypothesi");
        assert_eq!(normalize_greek_lat("πρου\u{0308}πο\u{0301}θεση"), normalize_greek_lat("προϋπόθεση"));
        assert_eq!(normalize_greek_lat("αῧπνος"), "aypnos");
        // Accent on first vowel breaks diphthong ("άυλος", "άυπνος", both NFC and NFD)
        assert_eq!(normalize_greek_lat("άυλος"), "aylos");
        assert_eq!(normalize_greek_lat("α\u{0301}υλος"), "aylos");
        assert_eq!(normalize_greek_lat("άυπνος"), "aypnos");
        // Polytonic Greek Extended (smooth breathing, circumflex, iota subscript)
        assert_eq!(normalize_greek_lat("Ἀθήνῃσι"), "athinisi");
        assert_eq!(normalize_greek_lat("Ὅμηρος 2025"), "omiros 2025");
        // NFD decomposed combining accent matches NFC
        assert_eq!(normalize_greek_lat("Αθη\u{0301}να"), normalize_greek_lat("Αθήνα"));
        assert_eq!(normalize_greek_lat("   —   "), "");
    }

    #[test]
    fn unicode_translit_feature_gate() {
        #[cfg(feature = "transliterate")]
        {
            assert!(is_transliterate_enabled());
            let han = normalize_unicode_translit("北京有限公司").expect("feature enabled");
            assert_eq!(han, "beijingyouxiangongsi");
            let kana = normalize_unicode_translit("東京タワー 2025").expect("feature enabled");
            assert_eq!(kana, "dongjingtawa 2025");
            let hangul = normalize_unicode_translit("삼성전자").expect("feature enabled");
            assert_eq!(hangul, "samseongjeonja");
            let georgian = normalize_unicode_translit("თბილისი").expect("feature enabled");
            assert_eq!(georgian, "tbilisi");
        }
        #[cfg(not(feature = "transliterate"))]
        {
            assert!(!is_transliterate_enabled());
            let err = normalize_unicode_translit("北京").expect_err("feature disabled");
            assert!(err.contains("--features transliterate"));
        }
    }
}
