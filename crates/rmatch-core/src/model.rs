//! Declarative Entity Resolution model specification (`model.toml` / JSON).

use std::collections::HashMap;
use std::io::{self, ErrorKind};

use serde::{Deserialize, Serialize};

use crate::normalize::NormalizeMode;

/// Linkage mode controlling whether intra-source pairs are evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkMode {
    /// Deduplicate all records (within and across sources).
    #[default]
    Dedupe,
    /// Link records strictly across distinct sources (`source_id(a) != source_id(b)`).
    LinkOnly,
}

/// One field contributing to an equi-blocking composite key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockingField {
    pub column: String,
    #[serde(default)]
    pub normalizer: NormalizeMode,
    /// Optional prefix length in Unicode chars (e.g. `4` for birth year `YYYY`).
    #[serde(default)]
    pub prefix_len: Option<usize>,
    /// Optional suffix length in Unicode chars (e.g. `7` for last 7 digits of phone).
    #[serde(default)]
    pub suffix_len: Option<usize>,
    /// Optional stop tokens stripped before building the blocking key (IDF/high-frequency guard).
    #[serde(default)]
    pub stop_tokens: Vec<String>,
}

/// Candidate-generation blocking pass specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BlockingRule {
    /// Composite equality blocking over one or more normalized fields.
    Equi {
        name: String,
        fields: Vec<BlockingField>,
        #[serde(default = "default_max_block_size")]
        max_block_size: usize,
    },
    /// Sorted Neighborhood Method (SNM) sliding window over sorted normalized column values.
    SortedNeighborhood {
        name: String,
        column: String,
        #[serde(default)]
        normalizer: NormalizeMode,
        #[serde(default = "default_snm_window")]
        window: usize,
        #[serde(default = "default_max_block_size")]
        max_block_size: usize,
        /// Optional stop tokens stripped from normalized keys before sorting.
        #[serde(default)]
        stop_tokens: Vec<String>,
    },
    /// `MinHash` LSH banding over character/token k-shingles for long text/product/company names.
    #[serde(rename = "minhash_lsh", alias = "min_hash_lsh")]
    MinHashLsh {
        name: String,
        column: String,
        #[serde(default)]
        normalizer: NormalizeMode,
        #[serde(default = "default_lsh_hashes")]
        num_hashes: usize,
        #[serde(default = "default_lsh_bands")]
        bands: usize,
        #[serde(default = "default_shingle_k")]
        shingle_k: usize,
        #[serde(default = "default_max_block_size")]
        max_block_size: usize,
        /// Optional stop tokens stripped from text prior to shingling (e.g. `"llc"`, `"inc"`, `"limited"`).
        #[serde(default)]
        stop_tokens: Vec<String>,
    },
}

impl BlockingRule {
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Equi { name, .. } | Self::SortedNeighborhood { name, .. } | Self::MinHashLsh { name, .. } => name,
        }
    }

    #[must_use]
    pub const fn max_block_size(&self) -> usize {
        match self {
            Self::Equi { max_block_size, .. }
            | Self::SortedNeighborhood { max_block_size, .. }
            | Self::MinHashLsh { max_block_size, .. } => *max_block_size,
        }
    }

    /// Return the primary column names touched by this blocking rule (held fixed during EM pass).
    #[must_use]
    pub fn columns(&self) -> Vec<&str> {
        match self {
            Self::Equi { fields, .. } => fields.iter().map(|f| f.column.as_str()).collect(),
            Self::SortedNeighborhood { column, .. } | Self::MinHashLsh { column, .. } => vec![column.as_str()],
        }
    }
}

const fn default_max_block_size() -> usize {
    1000
}
const fn default_snm_window() -> usize {
    8
}
const fn default_lsh_hashes() -> usize {
    32
}
const fn default_lsh_bands() -> usize {
    8
}
const fn default_shingle_k() -> usize {
    3
}
const fn default_tf_weight() -> f64 {
    1.0
}
const fn default_prior_lambda() -> f64 {
    0.001
}
const fn default_match_threshold() -> f64 {
    0.85
}
const fn default_review_threshold() -> f64 {
    0.50
}
const fn default_true() -> bool {
    true
}
const fn default_anti_chaining_cut() -> f64 {
    0.65
}
const fn default_anti_chaining_missing_edge_penalty() -> f64 {
    0.10
}

/// Pairwise attribute comparator algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComparatorKind {
    Exact,
    Jaro,
    JaroWinkler,
    DamerauLevenshtein,
    JaccardTokens,
    CosineTrigram,
    /// Matches when `|a - b| <= threshold` (lower distance = stronger match).
    NumericTolerance,
    /// Matches when `|a - b| / max(|a|, |b|, 1e-12) <= threshold` (lower distance = stronger match).
    RelativeNumericTolerance,
    /// Matches when `|date(a) - date(b)| <= threshold` days.
    DateToleranceDays,
    /// Matches when Haversine distance `(lat,lon)` `<= threshold` km.
    GeoHaversineKm,
    /// Kazakhstan 12-digit IIN/BIN comparator with strict check-digit validation and optional `cannot-link` veto on conflicting valid IDs.
    IinBin,
    /// Symmetric Monge-Elkan token-aligned soft similarity with initial-aware token matching.
    MongeElkan,
    /// Best-of-pair similarity across multi-valued alias strings (`|`-separated or `AliasKzRuLat`).
    AliasBestMatch,
    /// Russian 10-digit (legal) or 12-digit (individual) INN with official weighted mod-11 check digits.
    RuInn,
    /// Russian 13-digit OGRN (`1`/`5`) or 15-digit OGRNIP (`3`) with official mod-11 / mod-13 check digit.
    RuOgrn,
    /// Ukrainian 8-digit EDRPOU with dual-range weighted mod-11 check digit.
    UaEdrpou,
    /// Ukrainian 10-digit RNOKPP (taxpayer ID) with signed weighted mod-11 check digit.
    UaRnokpp,
    /// European Union VAT number (all 27 member states + checksum validation for major states).
    EuVat,
    /// ISO 17442 20-character Legal Entity Identifier (LEI) with Mod 97-10 check digits.
    Lei,
    /// ISO 13616 International Bank Account Number (IBAN) with country length + Mod 97-10 check digits.
    Iban,
    /// ISO 9362 Business Identifier Code (BIC/SWIFT, 8 or 11 characters; canonicalizes trailing `XXX`).
    Bic,
    /// Dense L2-normalized embedding cosine similarity (`[-1.0, 1.0]`).
    CosineVector,
}

impl ComparatorKind {
    /// Returns `true` if `threshold` represents a maximum distance (`<= threshold`) rather than minimum similarity (`>= threshold`).
    #[must_use]
    pub const fn is_distance(self) -> bool {
        matches!(
            self,
            Self::NumericTolerance | Self::RelativeNumericTolerance | Self::DateToleranceDays | Self::GeoHaversineKm
        )
    }

    /// Map validated regional/financial ID comparators to their [`crate::validators::ValidatedIdKind`].
    #[must_use]
    pub const fn validated_id_kind(self) -> Option<crate::validators::ValidatedIdKind> {
        use crate::validators::ValidatedIdKind;
        match self {
            Self::IinBin => Some(ValidatedIdKind::KzIinBin),
            Self::RuInn => Some(ValidatedIdKind::RuInn),
            Self::RuOgrn => Some(ValidatedIdKind::RuOgrn),
            Self::UaEdrpou => Some(ValidatedIdKind::UaEdrpou),
            Self::UaRnokpp => Some(ValidatedIdKind::UaRnokpp),
            Self::EuVat => Some(ValidatedIdKind::EuVat),
            Self::Lei => Some(ValidatedIdKind::Lei),
            Self::Iban => Some(ValidatedIdKind::Iban),
            Self::Bic => Some(ValidatedIdKind::Bic),
            _ => None,
        }
    }
}

/// One discrete Fellegi-Sunter comparison level inside a [`ComparisonRule`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComparisonLevel {
    pub label: String,
    /// Similarity floor (`>= threshold`) or distance ceiling (`<= threshold`); `None` denotes the catch-all `else` level.
    #[serde(default)]
    pub threshold: Option<f64>,
    /// Probability of observing this level given the pair is a true match: `P(gamma = l | M)`.
    pub m: f64,
    /// Probability of observing this level given the pair is a non-match: `P(gamma = l | U)`.
    pub u: f64,
    /// Enable Term Frequency (TF) adjustment on this level (typically exact-match levels).
    #[serde(default)]
    pub tf_adjustment: bool,
    /// Blending weight in `[0.0, 1.0]` for TF adjustment (`1.0` = full TF weight).
    #[serde(default = "default_tf_weight")]
    pub tf_weight: f64,
    /// If `true`, observing this level triggers an immediate `cannot-link` hard veto.
    #[serde(default)]
    pub cannot_link: bool,
}

/// Comparison rule evaluating one normalized attribute column between two records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComparisonRule {
    pub name: String,
    pub column: String,
    #[serde(default)]
    pub normalizer: NormalizeMode,
    pub comparator: ComparatorKind,
    /// If `true` and comparator is `IinBin` (or `Exact`), two distinct valid non-empty values trigger a hard `cannot-link` veto.
    #[serde(default)]
    pub cannot_link_on_mismatch: bool,
    /// Optional partner column for cross-column swap detection (e.g. `first_name` <-> `surname`).
    /// When set, comparison evaluates `max(sim(left.col, right.col), min(sim(left.col, right.swap), sim(left.swap, right.col)))`.
    #[serde(default)]
    pub swap_column: Option<String>,
    /// Optional delimiter for `AliasBestMatch` (defaults to `"|"`).
    #[serde(default)]
    pub alias_separator: Option<String>,
    /// Ordered levels from strongest match to catch-all `else` level (`threshold = None`).
    pub levels: Vec<ComparisonLevel>,
}

/// Survivorship rule selecting the canonical value for a column in a Golden Record.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "strategy", rename_all = "snake_case")]
pub enum SurvivorshipStrategy {
    /// Pick the most frequent non-empty value (ties broken by Unicode char length, UTF-8 byte length, then lowest `RecordId`).
    #[default]
    MostFrequent,
    /// Pick the longest non-empty value.
    Longest,
    /// Pick the value from the cluster member with the highest number of populated fields.
    MostComplete,
    /// Pick the non-empty value from the highest-priority source dataset.
    SourcePriority { sources: Vec<String> },
    /// Pick the first non-empty value in deterministic `RecordId` order.
    First,
}

/// Complete declarative Entity Resolution model configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    #[serde(default = "default_model_name")]
    pub name: String,
    #[serde(default)]
    pub link_mode: LinkMode,
    /// Column name containing unique external record IDs (optional; falls back to `id` or synthetic `rec_<n>`).
    #[serde(default)]
    pub id_column: Option<String>,
    /// Display name column used for reports, UI, and `RGRAPH01` node names.
    #[serde(default)]
    pub display_column: Option<String>,
    /// Prior match probability `lambda = P(M)` in `(0, 1)`.
    #[serde(default = "default_prior_lambda")]
    pub prior_lambda: f64,
    /// Minimum posterior match probability for automatic clustering (`Match`).
    #[serde(default = "default_match_threshold")]
    pub match_threshold: f64,
    /// Minimum posterior probability for `PossibleMatch` (emitted for review / `RGRAPH01` edges).
    #[serde(default = "default_review_threshold")]
    pub review_threshold: f64,
    /// Enable local Correlation Clustering anti-chaining over WCC components.
    #[serde(default = "default_true")]
    pub anti_chaining: bool,
    /// Correlation clustering cut threshold (edges below this pull clusters apart).
    #[serde(default = "default_anti_chaining_cut")]
    pub anti_chaining_cut_threshold: f64,
    /// Repulsion penalty assigned to absent edges during local Correlation Clustering (`>= 0`, default `0.10`).
    #[serde(default = "default_anti_chaining_missing_edge_penalty")]
    pub anti_chaining_missing_edge_penalty: f64,
    /// Blocking passes generating candidate pairs.
    #[serde(default)]
    pub blocking: Vec<BlockingRule>,
    /// Fellegi-Sunter field comparison rules.
    #[serde(default)]
    pub comparisons: Vec<ComparisonRule>,
    /// Optional per-column Golden Record survivorship overrides.
    #[serde(default)]
    pub survivorship: HashMap<String, SurvivorshipStrategy>,
    /// Columns whose values are exported as shared `Attribute` nodes in `--emit-rgraph`.
    #[serde(default)]
    pub rgraph_attribute_columns: Vec<String>,
    /// Whether to emit `CANNOT_LINK` edges for hard-vetoed pairs in `--emit-rgraph` (default `false`).
    #[serde(default)]
    pub rgraph_emit_cannot_link: bool,
}

fn default_model_name() -> String {
    "default".to_string()
}

impl Default for ModelSpec {
    fn default() -> Self {
        Self::default_person_kz()
    }
}

impl ModelSpec {
    /// Parse a declarative `model.toml` configuration.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidData`] if `input` is not valid TOML or fails [`ModelSpec::validate`].
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> std::io::Result<()> {
    /// use rmatch_core::model::ModelSpec;
    ///
    /// let spec = ModelSpec::default_person_global();
    /// let toml = spec.to_toml_string()?;
    /// let parsed = ModelSpec::from_toml_str(&toml)?;
    /// assert_eq!(parsed.name, spec.name);
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_toml_str(input: &str) -> io::Result<Self> {
        let spec: Self = toml::from_str(input)
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("invalid model.toml: {e}")))?;
        spec.validate()?;
        Ok(spec)
    }

    /// Serialize this model specification to pretty TOML.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidData`] if TOML serialization fails.
    pub fn to_toml_string(&self) -> io::Result<String> {
        toml::to_string_pretty(self)
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("failed to serialize model.toml: {e}")))
    }

    /// Parse from JSON (used by `RMATCH01` `ModelSection`, HTTP, and FFI).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidData`] if `input` is not valid JSON or fails [`ModelSpec::validate`].
    pub fn from_json_str(input: &str) -> io::Result<Self> {
        let spec: Self = serde_json::from_str(input)
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("invalid model JSON: {e}")))?;
        spec.validate()?;
        Ok(spec)
    }

    /// Serialize to compact JSON.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidData`] if JSON serialization fails.
    pub fn to_json_string(&self) -> io::Result<String> {
        serde_json::to_string(self)
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("failed to serialize model JSON: {e}")))
    }

    /// Inspect the model for common statistical pitfalls (correlated duplicate-column comparisons,
    /// wide blocking windows, or invalid swap references) and return human-readable warnings.
    #[must_use]
    pub fn diagnostics(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        let mut col_counts: HashMap<&str, Vec<&str>> = HashMap::new();
        for c in &self.comparisons {
            col_counts.entry(c.column.as_str()).or_default().push(c.name.as_str());
            if let Some(ref swap) = c.swap_column
                && swap == &c.column
            {
                warnings
                    .push(format!("comparison '{}' sets swap_column equal to its own column '{}'", c.name, c.column));
            }
        }
        for (col, names) in col_counts {
            if names.len() > 1 {
                warnings.push(format!(
                    "column '{col}' is referenced by {} comparisons ({}); conditional independence may double-count evidence",
                    names.len(),
                    names.join(", ")
                ));
            }
        }
        warnings
    }

    /// Global person preset (English/Latin + cross-script safe, no KZ-specific IIN assumptions).
    #[must_use]
    #[expect(clippy::too_many_lines, reason = "declarative preset literal defining full blocking and comparison rules")]
    pub fn default_person_global() -> Self {
        Self {
            name: "person_global_v1".to_string(),
            link_mode: LinkMode::Dedupe,
            id_column: Some("id".to_string()),
            display_column: Some("first_name".to_string()),
            prior_lambda: 0.0005,
            match_threshold: 0.85,
            review_threshold: 0.50,
            anti_chaining: true,
            anti_chaining_cut_threshold: 0.65,
            anti_chaining_missing_edge_penalty: 0.10,
            blocking: vec![
                BlockingRule::Equi {
                    name: "exact_email".to_string(),
                    fields: vec![BlockingField {
                        column: "email".to_string(),
                        normalizer: NormalizeMode::Email,
                        prefix_len: None,
                        suffix_len: None,
                        stop_tokens: Vec::new(),
                    }],
                    max_block_size: 200,
                },
                BlockingRule::Equi {
                    name: "dob_surname_phonetic".to_string(),
                    fields: vec![
                        BlockingField {
                            column: "dob".to_string(),
                            normalizer: NormalizeMode::Date,
                            prefix_len: None,
                            suffix_len: None,
                            stop_tokens: Vec::new(),
                        },
                        BlockingField {
                            column: "surname".to_string(),
                            normalizer: NormalizeMode::Phonetic,
                            prefix_len: Some(5),
                            suffix_len: None,
                            stop_tokens: Vec::new(),
                        },
                    ],
                    max_block_size: 500,
                },
                BlockingRule::Equi {
                    name: "first_surname".to_string(),
                    fields: vec![
                        BlockingField {
                            column: "first_name".to_string(),
                            normalizer: NormalizeMode::AsciiFold,
                            prefix_len: Some(4),
                            suffix_len: None,
                            stop_tokens: Vec::new(),
                        },
                        BlockingField {
                            column: "surname".to_string(),
                            normalizer: NormalizeMode::AsciiFold,
                            prefix_len: Some(4),
                            suffix_len: None,
                            stop_tokens: Vec::new(),
                        },
                    ],
                    max_block_size: 500,
                },
            ],
            comparisons: vec![
                ComparisonRule {
                    name: "first_name".to_string(),
                    column: "first_name".to_string(),
                    normalizer: NormalizeMode::AsciiFold,
                    comparator: ComparatorKind::JaroWinkler,
                    cannot_link_on_mismatch: false,
                    swap_column: Some("surname".to_string()),
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact".to_string(),
                            threshold: Some(0.999),
                            m: 0.70,
                            u: 0.005,
                            tf_adjustment: true,
                            tf_weight: 0.8,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "high_jw".to_string(),
                            threshold: Some(0.88),
                            m: 0.20,
                            u: 0.02,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.10,
                            u: 0.975,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
                ComparisonRule {
                    name: "surname".to_string(),
                    column: "surname".to_string(),
                    normalizer: NormalizeMode::AsciiFold,
                    comparator: ComparatorKind::JaroWinkler,
                    cannot_link_on_mismatch: false,
                    swap_column: Some("first_name".to_string()),
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact".to_string(),
                            threshold: Some(0.999),
                            m: 0.72,
                            u: 0.003,
                            tf_adjustment: true,
                            tf_weight: 0.85,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "high_jw".to_string(),
                            threshold: Some(0.88),
                            m: 0.18,
                            u: 0.015,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.10,
                            u: 0.982,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
                ComparisonRule {
                    name: "dob".to_string(),
                    column: "dob".to_string(),
                    normalizer: NormalizeMode::Date,
                    comparator: ComparatorKind::DateToleranceDays,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact_date".to_string(),
                            threshold: Some(0.0),
                            m: 0.88,
                            u: 0.002,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "within_31d".to_string(),
                            threshold: Some(31.0),
                            m: 0.06,
                            u: 0.015,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.06,
                            u: 0.983,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
                ComparisonRule {
                    name: "email".to_string(),
                    column: "email".to_string(),
                    normalizer: NormalizeMode::Email,
                    comparator: ComparatorKind::Exact,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact_email".to_string(),
                            threshold: Some(1.0),
                            m: 0.75,
                            u: 0.0002,
                            tf_adjustment: true,
                            tf_weight: 0.8,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.25,
                            u: 0.9998,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
            ],
            survivorship: HashMap::new(),
            rgraph_attribute_columns: vec!["email".to_string()],
            rgraph_emit_cannot_link: false,
        }
    }

    /// Corporate / legal entity preset (`name`, `reg_id`, `country`, `city`, `aliases`).
    #[must_use]
    #[expect(clippy::too_many_lines, reason = "declarative preset literal defining full blocking and comparison rules")]
    pub fn default_company() -> Self {
        let stop_tokens = vec![
            "llc".to_string(),
            "ltd".to_string(),
            "limited".to_string(),
            "inc".to_string(),
            "corp".to_string(),
            "group".to_string(),
            "holdings".to_string(),
            "company".to_string(),
            "co".to_string(),
            "the".to_string(),
        ];
        Self {
            name: "company_v1".to_string(),
            link_mode: LinkMode::Dedupe,
            id_column: Some("id".to_string()),
            display_column: Some("name".to_string()),
            prior_lambda: 0.0005,
            match_threshold: 0.85,
            review_threshold: 0.50,
            anti_chaining: true,
            anti_chaining_cut_threshold: 0.65,
            anti_chaining_missing_edge_penalty: 0.10,
            blocking: vec![
                BlockingRule::Equi {
                    name: "exact_reg_id".to_string(),
                    fields: vec![BlockingField {
                        column: "reg_id".to_string(),
                        normalizer: NormalizeMode::IdAlnum,
                        prefix_len: None,
                        suffix_len: None,
                        stop_tokens: Vec::new(),
                    }],
                    max_block_size: 200,
                },
                BlockingRule::MinHashLsh {
                    name: "lsh_company_name".to_string(),
                    column: "name".to_string(),
                    normalizer: NormalizeMode::OpfStrip,
                    num_hashes: 32,
                    bands: 8,
                    shingle_k: 3,
                    max_block_size: 500,
                    stop_tokens: stop_tokens.clone(),
                },
                BlockingRule::SortedNeighborhood {
                    name: "snm_company_name".to_string(),
                    column: "name".to_string(),
                    normalizer: NormalizeMode::OpfStrip,
                    window: 8,
                    max_block_size: 1000,
                    stop_tokens,
                },
            ],
            comparisons: vec![
                ComparisonRule {
                    name: "reg_id".to_string(),
                    column: "reg_id".to_string(),
                    normalizer: NormalizeMode::IdAlnum,
                    comparator: ComparatorKind::Exact,
                    cannot_link_on_mismatch: true,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact_reg_id".to_string(),
                            threshold: Some(1.0),
                            m: 0.92,
                            u: 0.00005,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.08,
                            u: 0.99995,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
                ComparisonRule {
                    name: "name".to_string(),
                    column: "name".to_string(),
                    normalizer: NormalizeMode::OpfStrip,
                    comparator: ComparatorKind::MongeElkan,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact".to_string(),
                            threshold: Some(0.999),
                            m: 0.65,
                            u: 0.0005,
                            tf_adjustment: true,
                            tf_weight: 0.85,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "high_monge_elkan".to_string(),
                            threshold: Some(0.88),
                            m: 0.25,
                            u: 0.006,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "medium_monge_elkan".to_string(),
                            threshold: Some(0.75),
                            m: 0.07,
                            u: 0.03,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.03,
                            u: 0.9635,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
                ComparisonRule {
                    name: "country".to_string(),
                    column: "country".to_string(),
                    normalizer: NormalizeMode::AsciiFold,
                    comparator: ComparatorKind::Exact,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact_country".to_string(),
                            threshold: Some(1.0),
                            m: 0.90,
                            u: 0.15,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.10,
                            u: 0.85,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
                ComparisonRule {
                    name: "city".to_string(),
                    column: "city".to_string(),
                    normalizer: NormalizeMode::KzRuLat,
                    comparator: ComparatorKind::Exact,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact_city".to_string(),
                            threshold: Some(1.0),
                            m: 0.78,
                            u: 0.08,
                            tf_adjustment: true,
                            tf_weight: 0.5,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.22,
                            u: 0.92,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
            ],
            survivorship: HashMap::new(),
            rgraph_attribute_columns: vec!["reg_id".to_string()],
            rgraph_emit_cannot_link: false,
        }
    }

    /// E-commerce / catalog product matching preset (`title`, `brand`, `sku`, `price`).
    #[must_use]
    #[expect(clippy::too_many_lines, reason = "declarative preset literal defining full blocking and comparison rules")]
    pub fn default_product() -> Self {
        let stop_tokens = vec![
            "the".to_string(),
            "new".to_string(),
            "with".to_string(),
            "for".to_string(),
            "pack".to_string(),
            "edition".to_string(),
        ];
        Self {
            name: "product_v1".to_string(),
            link_mode: LinkMode::Dedupe,
            id_column: Some("id".to_string()),
            display_column: Some("title".to_string()),
            prior_lambda: 0.0005,
            match_threshold: 0.85,
            review_threshold: 0.50,
            anti_chaining: true,
            anti_chaining_cut_threshold: 0.65,
            anti_chaining_missing_edge_penalty: 0.10,
            blocking: vec![
                BlockingRule::Equi {
                    name: "exact_sku".to_string(),
                    fields: vec![BlockingField {
                        column: "sku".to_string(),
                        normalizer: NormalizeMode::IdAlnum,
                        prefix_len: None,
                        suffix_len: None,
                        stop_tokens: Vec::new(),
                    }],
                    max_block_size: 200,
                },
                BlockingRule::MinHashLsh {
                    name: "lsh_title".to_string(),
                    column: "title".to_string(),
                    normalizer: NormalizeMode::AsciiFold,
                    num_hashes: 32,
                    bands: 8,
                    shingle_k: 3,
                    max_block_size: 500,
                    stop_tokens,
                },
            ],
            comparisons: vec![
                ComparisonRule {
                    name: "sku".to_string(),
                    column: "sku".to_string(),
                    normalizer: NormalizeMode::IdAlnum,
                    comparator: ComparatorKind::Exact,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact_sku".to_string(),
                            threshold: Some(1.0),
                            m: 0.85,
                            u: 0.0001,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.15,
                            u: 0.9999,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
                ComparisonRule {
                    name: "title".to_string(),
                    column: "title".to_string(),
                    normalizer: NormalizeMode::AsciiFold,
                    comparator: ComparatorKind::MongeElkan,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact".to_string(),
                            threshold: Some(0.999),
                            m: 0.55,
                            u: 0.0005,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "high_sim".to_string(),
                            threshold: Some(0.85),
                            m: 0.30,
                            u: 0.008,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "medium_sim".to_string(),
                            threshold: Some(0.70),
                            m: 0.10,
                            u: 0.03,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.05,
                            u: 0.9615,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
                ComparisonRule {
                    name: "brand".to_string(),
                    column: "brand".to_string(),
                    normalizer: NormalizeMode::AsciiFold,
                    comparator: ComparatorKind::JaroWinkler,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact_brand".to_string(),
                            threshold: Some(0.999),
                            m: 0.85,
                            u: 0.04,
                            tf_adjustment: true,
                            tf_weight: 0.6,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "high_brand".to_string(),
                            threshold: Some(0.88),
                            m: 0.08,
                            u: 0.06,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.07,
                            u: 0.90,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
                ComparisonRule {
                    name: "price".to_string(),
                    column: "price".to_string(),
                    normalizer: NormalizeMode::None,
                    comparator: ComparatorKind::RelativeNumericTolerance,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "within_5pct".to_string(),
                            threshold: Some(0.05),
                            m: 0.65,
                            u: 0.05,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "within_20pct".to_string(),
                            threshold: Some(0.20),
                            m: 0.25,
                            u: 0.15,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.10,
                            u: 0.80,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
            ],
            survivorship: HashMap::new(),
            rgraph_attribute_columns: vec!["sku".to_string()],
            rgraph_emit_cannot_link: false,
        }
    }

    /// Validate mathematical invariants (`lambda`, probabilities, thresholds, non-empty rules).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidData`] if any probability, threshold, blocking rule, or
    /// comparison level violates model invariants.
    #[expect(clippy::too_many_lines, reason = "validates all model invariants in one sequential checklist")]
    pub fn validate(&self) -> io::Result<()> {
        let bad = |msg: String| io::Error::new(ErrorKind::InvalidData, msg);
        if self.prior_lambda <= 0.0 || self.prior_lambda >= 1.0 || !self.prior_lambda.is_finite() {
            return Err(bad(format!("prior_lambda must be in (0, 1), got {}", self.prior_lambda)));
        }
        if !(0.0..=1.0).contains(&self.match_threshold) || !self.match_threshold.is_finite() {
            return Err(bad(format!("match_threshold must be in [0, 1], got {}", self.match_threshold)));
        }
        if !(0.0..=1.0).contains(&self.review_threshold) || !self.review_threshold.is_finite() {
            return Err(bad(format!("review_threshold must be in [0, 1], got {}", self.review_threshold)));
        }
        if self.review_threshold > self.match_threshold {
            return Err(bad(format!(
                "review_threshold ({}) cannot exceed match_threshold ({})",
                self.review_threshold, self.match_threshold
            )));
        }
        if !self.anti_chaining_cut_threshold.is_finite() || !(0.0..=1.0).contains(&self.anti_chaining_cut_threshold) {
            return Err(bad(format!(
                "anti_chaining_cut_threshold must be finite and in [0, 1], got {}",
                self.anti_chaining_cut_threshold
            )));
        }
        if !self.anti_chaining_missing_edge_penalty.is_finite() || self.anti_chaining_missing_edge_penalty < 0.0 {
            return Err(bad(format!(
                "anti_chaining_missing_edge_penalty must be finite and >= 0, got {}",
                self.anti_chaining_missing_edge_penalty
            )));
        }
        if self.blocking.is_empty() {
            return Err(bad("model must define at least one [[blocking]] rule".to_string()));
        }
        for b in &self.blocking {
            if b.name().trim().is_empty() {
                return Err(bad("blocking rule name cannot be empty".to_string()));
            }
            if b.max_block_size() < 2 {
                return Err(bad(format!("blocking rule '{}' max_block_size must be >= 2", b.name())));
            }
            match b {
                BlockingRule::Equi { fields, .. } => {
                    if fields.is_empty() {
                        return Err(bad(format!("equi blocking rule '{}' requires at least one field", b.name())));
                    }
                    for f in fields {
                        if matches!(f.normalizer, NormalizeMode::CjkLat | NormalizeMode::UnicodeTranslit)
                            && !crate::transliterate::is_transliterate_enabled()
                        {
                            return Err(bad(format!(
                                "blocking rule '{}' field '{}' uses {:?}, which requires building rmatch-core with --features transliterate",
                                b.name(),
                                f.column,
                                f.normalizer
                            )));
                        }
                        if f.column.trim().is_empty() {
                            return Err(bad(format!(
                                "equi blocking rule '{}' contains an empty column name",
                                b.name()
                            )));
                        }
                        if f.prefix_len.is_some() && f.suffix_len.is_some() {
                            return Err(bad(format!(
                                "equi blocking rule '{}' field '{}' cannot set both prefix_len and suffix_len",
                                b.name(),
                                f.column
                            )));
                        }
                    }
                }
                BlockingRule::SortedNeighborhood { column, normalizer, window, .. } => {
                    if matches!(normalizer, NormalizeMode::CjkLat | NormalizeMode::UnicodeTranslit)
                        && !crate::transliterate::is_transliterate_enabled()
                    {
                        return Err(bad(format!(
                            "sorted_neighborhood rule '{}' uses {:?}, which requires building rmatch-core with --features transliterate",
                            b.name(),
                            normalizer
                        )));
                    }
                    if column.trim().is_empty() {
                        return Err(bad(format!("sorted_neighborhood rule '{}' column cannot be empty", b.name())));
                    }
                    if *window == 0 || *window > 10_000 {
                        return Err(bad(format!(
                            "sorted_neighborhood rule '{}' window must be in 1..=10000, got {window}",
                            b.name()
                        )));
                    }
                }
                BlockingRule::MinHashLsh { column, normalizer, num_hashes, bands, .. } => {
                    if matches!(normalizer, NormalizeMode::CjkLat | NormalizeMode::UnicodeTranslit)
                        && !crate::transliterate::is_transliterate_enabled()
                    {
                        return Err(bad(format!(
                            "minhash_lsh rule '{}' uses {:?}, which requires building rmatch-core with --features transliterate",
                            b.name(),
                            normalizer
                        )));
                    }
                    if column.trim().is_empty() {
                        return Err(bad(format!("minhash_lsh rule '{}' column cannot be empty", b.name())));
                    }
                    if *num_hashes == 0
                        || *num_hashes > 4096
                        || *bands == 0
                        || *bands > 256
                        || *bands > *num_hashes
                        || !num_hashes.is_multiple_of(*bands)
                    {
                        return Err(bad(format!(
                            "minhash_lsh rule '{}' requires num_hashes ({num_hashes}, 1..=4096) divisible by bands ({bands}, 1..=256)",
                            b.name()
                        )));
                    }
                }
            }
        }
        if self.comparisons.is_empty() {
            return Err(bad("model must define at least one [[comparisons]] rule".to_string()));
        }
        for c in &self.comparisons {
            if matches!(c.normalizer, NormalizeMode::CjkLat | NormalizeMode::UnicodeTranslit)
                && !crate::transliterate::is_transliterate_enabled()
            {
                return Err(bad(format!(
                    "comparison '{}' uses {:?}, which requires building rmatch-core with --features transliterate",
                    c.name, c.normalizer
                )));
            }
            if c.name.trim().is_empty() || c.column.trim().is_empty() {
                return Err(bad("comparison rule name and column cannot be empty".to_string()));
            }
            if c.levels.len() < 2 {
                return Err(bad(format!("comparison '{}' must have at least 2 levels (including else)", c.name)));
            }
            if c.levels.len() > 254 {
                return Err(bad(format!(
                    "comparison '{}' has {} levels, exceeding maximum of 254",
                    c.name,
                    c.levels.len()
                )));
            }
            if c.levels.last().is_none_or(|l| l.threshold.is_some()) {
                return Err(bad(format!("comparison '{}' final level must be catch-all (threshold omitted)", c.name)));
            }
            let is_dist = c.comparator.is_distance();
            let mut prev_t: Option<f64> = None;
            for (lv_idx, lv) in c.levels.iter().enumerate() {
                let is_last = lv_idx + 1 == c.levels.len();
                if !is_last {
                    let Some(t) = lv.threshold else {
                        return Err(bad(format!(
                            "comparison '{}' non-final level '{}' must define a threshold",
                            c.name, lv.label
                        )));
                    };
                    if !t.is_finite() {
                        return Err(bad(format!(
                            "comparison '{}' level '{}' threshold must be finite, got {}",
                            c.name, lv.label, t
                        )));
                    }
                    if c.comparator == ComparatorKind::CosineVector && !(-1.0..=1.0).contains(&t) {
                        return Err(bad(format!(
                            "comparison '{}' (cosine_vector) level '{}' threshold must be in [-1.0, 1.0], got {t}",
                            c.name, lv.label
                        )));
                    }
                    if let Some(pt) = prev_t {
                        let invalid_order = if is_dist { t < pt } else { t > pt };
                        if invalid_order {
                            return Err(bad(format!(
                                "comparison '{}' thresholds out of order at level '{}' ({t} after {pt})",
                                c.name, lv.label
                            )));
                        }
                    }
                    prev_t = Some(t);
                }
                if !lv.m.is_finite() || !lv.u.is_finite() || lv.m <= 0.0 || lv.m >= 1.0 || lv.u <= 0.0 || lv.u >= 1.0 {
                    return Err(bad(format!(
                        "comparison '{}' level '{}' probabilities m={} u={} must be finite and in (0, 1)",
                        c.name, lv.label, lv.m, lv.u
                    )));
                }
                if !lv.tf_weight.is_finite() || !(0.0..=1.0).contains(&lv.tf_weight) {
                    return Err(bad(format!(
                        "comparison '{}' level '{}' tf_weight must be finite and in [0, 1]",
                        c.name, lv.label
                    )));
                }
            }
        }
        Ok(())
    }

    /// Preset model for KZ/RU/Global individuals (`name`, `iin_bin`, `dob`, `phone`, `city`).
    #[must_use]
    #[expect(clippy::too_many_lines, reason = "declarative preset literal defining full blocking and comparison rules")]
    pub fn default_person_kz() -> Self {
        Self {
            name: "kz_person_default".to_string(),
            link_mode: LinkMode::Dedupe,
            id_column: Some("id".to_string()),
            display_column: Some("name".to_string()),
            prior_lambda: 0.002,
            match_threshold: 0.85,
            review_threshold: 0.50,
            anti_chaining: true,
            anti_chaining_cut_threshold: 0.65,
            anti_chaining_missing_edge_penalty: default_anti_chaining_missing_edge_penalty(),
            blocking: vec![
                BlockingRule::Equi {
                    name: "exact_iin".to_string(),
                    fields: vec![BlockingField {
                        column: "iin_bin".to_string(),
                        normalizer: NormalizeMode::IinBin,
                        prefix_len: None,
                        suffix_len: None,
                        stop_tokens: Vec::new(),
                    }],
                    max_block_size: 200,
                },
                BlockingRule::Equi {
                    name: "phone_last7".to_string(),
                    fields: vec![BlockingField {
                        column: "phone".to_string(),
                        normalizer: NormalizeMode::Phone,
                        prefix_len: None,
                        suffix_len: Some(7),
                        stop_tokens: Vec::new(),
                    }],
                    max_block_size: 200,
                },
                BlockingRule::Equi {
                    name: "phonetic_name_dob_year".to_string(),
                    fields: vec![
                        BlockingField {
                            column: "name".to_string(),
                            normalizer: NormalizeMode::Phonetic,
                            prefix_len: Some(6),
                            suffix_len: None,
                            stop_tokens: Vec::new(),
                        },
                        BlockingField {
                            column: "dob".to_string(),
                            normalizer: NormalizeMode::Date,
                            prefix_len: Some(4),
                            suffix_len: None,
                            stop_tokens: Vec::new(),
                        },
                    ],
                    max_block_size: 500,
                },
                BlockingRule::SortedNeighborhood {
                    name: "snm_name_tokens".to_string(),
                    column: "name".to_string(),
                    normalizer: NormalizeMode::NameTokens,
                    window: 8,
                    max_block_size: 1000,
                    stop_tokens: Vec::new(),
                },
            ],
            comparisons: vec![
                ComparisonRule {
                    name: "iin_bin".to_string(),
                    column: "iin_bin".to_string(),
                    normalizer: NormalizeMode::IinBin,
                    comparator: ComparatorKind::IinBin,
                    cannot_link_on_mismatch: true,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact_valid_iin_bin".to_string(),
                            threshold: Some(1.0),
                            m: 0.95,
                            u: 0.000_05,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.05,
                            u: 0.999_95,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
                ComparisonRule {
                    name: "name".to_string(),
                    column: "name".to_string(),
                    normalizer: NormalizeMode::NameTokens,
                    comparator: ComparatorKind::JaroWinkler,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact".to_string(),
                            threshold: Some(0.999),
                            m: 0.65,
                            u: 0.001,
                            tf_adjustment: true,
                            tf_weight: 0.85,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "high_jaro_winkler".to_string(),
                            threshold: Some(0.88),
                            m: 0.25,
                            u: 0.006,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "medium_jaro_winkler".to_string(),
                            threshold: Some(0.75),
                            m: 0.07,
                            u: 0.03,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.03,
                            u: 0.963,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
                ComparisonRule {
                    name: "dob".to_string(),
                    column: "dob".to_string(),
                    normalizer: NormalizeMode::Date,
                    comparator: ComparatorKind::DateToleranceDays,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact_date".to_string(),
                            threshold: Some(0.0),
                            m: 0.88,
                            u: 0.002,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "within_31d".to_string(),
                            threshold: Some(31.0),
                            m: 0.07,
                            u: 0.015,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.05,
                            u: 0.983,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
                ComparisonRule {
                    name: "phone".to_string(),
                    column: "phone".to_string(),
                    normalizer: NormalizeMode::Phone,
                    comparator: ComparatorKind::Exact,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact_phone".to_string(),
                            threshold: Some(1.0),
                            m: 0.80,
                            u: 0.0005,
                            tf_adjustment: true,
                            tf_weight: 0.8,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.20,
                            u: 0.9995,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
                ComparisonRule {
                    name: "city".to_string(),
                    column: "city".to_string(),
                    normalizer: NormalizeMode::KzRuLat,
                    comparator: ComparatorKind::Exact,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact_city".to_string(),
                            threshold: Some(1.0),
                            m: 0.78,
                            u: 0.12,
                            tf_adjustment: true,
                            tf_weight: 0.5,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.22,
                            u: 0.88,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                },
            ],
            survivorship: HashMap::new(),
            rgraph_attribute_columns: vec!["iin_bin".to_string(), "phone".to_string()],
            rgraph_emit_cannot_link: false,
        }
    }

    /// Auto-generate a sensible model from arbitrary CSV column names (used by WASM demo & quickstart).
    #[must_use]
    #[expect(clippy::too_many_lines, reason = "heuristic schema mapper covering person, company, and product columns")]
    pub fn auto_from_columns(columns: &[String]) -> Self {
        let mut blocking = Vec::new();
        let mut comparisons = Vec::new();
        let mut id_column = None;
        let mut display_column = None;
        let mut rgraph_attrs = Vec::new();

        for col in columns {
            let low = col.to_ascii_lowercase();
            if id_column.is_none() && matches!(low.as_str(), "id" | "record_id" | "rec_id" | "key" | "uid") {
                id_column = Some(col.clone());
                continue;
            }
            if is_iin_bin_column(&low) {
                rgraph_attrs.push(col.clone());
                blocking.push(BlockingRule::Equi {
                    name: format!("equi_{low}"),
                    fields: vec![BlockingField {
                        column: col.clone(),
                        normalizer: NormalizeMode::IinBin,
                        prefix_len: None,
                        suffix_len: None,
                        stop_tokens: Vec::new(),
                    }],
                    max_block_size: 200,
                });
                comparisons.push(ComparisonRule {
                    name: col.clone(),
                    column: col.clone(),
                    normalizer: NormalizeMode::IinBin,
                    comparator: ComparatorKind::IinBin,
                    cannot_link_on_mismatch: true,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact_valid".to_string(),
                            threshold: Some(1.0),
                            m: 0.95,
                            u: 0.000_05,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.05,
                            u: 0.999_95,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                });
            } else if has_col_token(&low, &["phone", "telephone", "tel", "mobile", "cell"]) {
                rgraph_attrs.push(col.clone());
                blocking.push(BlockingRule::Equi {
                    name: format!("phone_{low}"),
                    fields: vec![BlockingField {
                        column: col.clone(),
                        normalizer: NormalizeMode::Phone,
                        prefix_len: None,
                        suffix_len: Some(7),
                        stop_tokens: Vec::new(),
                    }],
                    max_block_size: 200,
                });
                comparisons.push(ComparisonRule {
                    name: col.clone(),
                    column: col.clone(),
                    normalizer: NormalizeMode::Phone,
                    comparator: ComparatorKind::Exact,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact".to_string(),
                            threshold: Some(1.0),
                            m: 0.80,
                            u: 0.0005,
                            tf_adjustment: true,
                            tf_weight: 0.8,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.20,
                            u: 0.9995,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                });
            } else if has_col_token(&low, &["dob", "birth", "birthdate", "birthday", "date"]) {
                comparisons.push(ComparisonRule {
                    name: col.clone(),
                    column: col.clone(),
                    normalizer: NormalizeMode::Date,
                    comparator: ComparatorKind::DateToleranceDays,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact".to_string(),
                            threshold: Some(0.0),
                            m: 0.88,
                            u: 0.002,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "within_31d".to_string(),
                            threshold: Some(31.0),
                            m: 0.07,
                            u: 0.015,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.05,
                            u: 0.983,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                });
            } else if has_col_token(&low, &["company", "org", "organization", "organisation", "vendor", "supplier"]) {
                if display_column.is_none() {
                    display_column = Some(col.clone());
                }
                blocking.push(BlockingRule::MinHashLsh {
                    name: format!("lsh_{low}"),
                    column: col.clone(),
                    normalizer: NormalizeMode::OpfStrip,
                    num_hashes: 32,
                    bands: 8,
                    shingle_k: 3,
                    max_block_size: 500,
                    stop_tokens: Vec::new(),
                });
                comparisons.push(ComparisonRule {
                    name: col.clone(),
                    column: col.clone(),
                    normalizer: NormalizeMode::OpfStrip,
                    comparator: ComparatorKind::JaroWinkler,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact".to_string(),
                            threshold: Some(0.999),
                            m: 0.70,
                            u: 0.0005,
                            tf_adjustment: true,
                            tf_weight: 0.8,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "high_sim".to_string(),
                            threshold: Some(0.86),
                            m: 0.22,
                            u: 0.006,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.08,
                            u: 0.9935,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                });
            } else if has_col_token(
                &low,
                &["name", "fullname", "firstname", "lastname", "givenname", "surname", "fio", "title"],
            ) {
                if display_column.is_none() {
                    display_column = Some(col.clone());
                }
                blocking.push(BlockingRule::Equi {
                    name: format!("phonetic_{low}"),
                    fields: vec![BlockingField {
                        column: col.clone(),
                        normalizer: NormalizeMode::Phonetic,
                        prefix_len: Some(6),
                        suffix_len: None,
                        stop_tokens: Vec::new(),
                    }],
                    max_block_size: 500,
                });
                blocking.push(BlockingRule::SortedNeighborhood {
                    name: format!("snm_{low}"),
                    column: col.clone(),
                    normalizer: NormalizeMode::NameTokens,
                    window: 8,
                    max_block_size: 1000,
                    stop_tokens: Vec::new(),
                });
                comparisons.push(ComparisonRule {
                    name: col.clone(),
                    column: col.clone(),
                    normalizer: NormalizeMode::NameTokens,
                    comparator: ComparatorKind::JaroWinkler,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact".to_string(),
                            threshold: Some(0.999),
                            m: 0.65,
                            u: 0.001,
                            tf_adjustment: true,
                            tf_weight: 0.8,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "high_sim".to_string(),
                            threshold: Some(0.86),
                            m: 0.25,
                            u: 0.008,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.10,
                            u: 0.991,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                });
            } else {
                if display_column.is_none() {
                    display_column = Some(col.clone());
                }
                comparisons.push(ComparisonRule {
                    name: col.clone(),
                    column: col.clone(),
                    normalizer: NormalizeMode::KzRuLat,
                    comparator: ComparatorKind::JaroWinkler,
                    cannot_link_on_mismatch: false,
                    swap_column: None,
                    alias_separator: None,
                    levels: vec![
                        ComparisonLevel {
                            label: "exact".to_string(),
                            threshold: Some(0.999),
                            m: 0.72,
                            u: 0.02,
                            tf_adjustment: true,
                            tf_weight: 0.5,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "high_sim".to_string(),
                            threshold: Some(0.85),
                            m: 0.16,
                            u: 0.04,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                        ComparisonLevel {
                            label: "else".to_string(),
                            threshold: None,
                            m: 0.12,
                            u: 0.94,
                            tf_adjustment: false,
                            tf_weight: 1.0,
                            cannot_link: false,
                        },
                    ],
                });
            }
        }

        if comparisons.is_empty()
            && let Some(first) = columns.first()
        {
            comparisons.push(ComparisonRule {
                name: first.clone(),
                column: first.clone(),
                normalizer: NormalizeMode::KzRuLat,
                comparator: ComparatorKind::JaroWinkler,
                cannot_link_on_mismatch: false,
                swap_column: None,
                alias_separator: None,
                levels: vec![
                    ComparisonLevel {
                        label: "exact".to_string(),
                        threshold: Some(0.999),
                        m: 0.80,
                        u: 0.01,
                        tf_adjustment: false,
                        tf_weight: 1.0,
                        cannot_link: false,
                    },
                    ComparisonLevel {
                        label: "else".to_string(),
                        threshold: None,
                        m: 0.20,
                        u: 0.99,
                        tf_adjustment: false,
                        tf_weight: 1.0,
                        cannot_link: false,
                    },
                ],
            });
        }

        if blocking.is_empty()
            && let Some(first) =
                columns.iter().find(|c| Some(c.as_str()) != id_column.as_deref()).or_else(|| columns.first())
        {
            blocking.push(BlockingRule::SortedNeighborhood {
                name: format!("snm_{first}"),
                column: first.clone(),
                normalizer: NormalizeMode::KzRuLat,
                window: 8,
                max_block_size: 1000,
                stop_tokens: Vec::new(),
            });
        }

        Self {
            name: "auto_model".to_string(),
            link_mode: LinkMode::Dedupe,
            id_column,
            display_column,
            prior_lambda: 0.002,
            match_threshold: 0.85,
            review_threshold: 0.50,
            anti_chaining: true,
            anti_chaining_cut_threshold: 0.65,
            anti_chaining_missing_edge_penalty: default_anti_chaining_missing_edge_penalty(),
            blocking,
            comparisons,
            survivorship: HashMap::new(),
            rgraph_attribute_columns: rgraph_attrs,
            rgraph_emit_cannot_link: false,
        }
    }
}

fn has_col_token(low: &str, targets: &[&str]) -> bool {
    if targets.contains(&low) {
        return true;
    }
    low.split(|c: char| !c.is_ascii_alphanumeric()).any(|tok| targets.contains(&tok))
}

fn is_iin_bin_column(low: &str) -> bool {
    if matches!(low, "iin" | "bin" | "iin_bin" | "bin_iin" | "iinbin" | "rnn") {
        return true;
    }
    has_col_token(low, &["iin", "bin"])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_model_roundtrips_toml_and_json() {
        let model = ModelSpec::default_person_kz();
        model.validate().expect("default model valid");
        let toml_str = model.to_toml_string().expect("to toml");
        let parsed = ModelSpec::from_toml_str(&toml_str).expect("from toml");
        assert_eq!(parsed.name, model.name);
        assert_eq!(parsed.blocking.len(), model.blocking.len());
        assert_eq!(parsed.comparisons.len(), model.comparisons.len());

        let json_str = model.to_json_string().expect("to json");
        let parsed_json = ModelSpec::from_json_str(&json_str).expect("from json");
        assert_eq!(parsed_json.comparisons.len(), model.comparisons.len());
    }

    #[test]
    fn auto_from_columns_does_not_misclassify_cabin_as_bin_and_handles_id_only() {
        let m = ModelSpec::auto_from_columns(&["id".into(), "cabin".into(), "name".into()]);
        m.validate().expect("valid auto model");
        let cabin = m.comparisons.iter().find(|c| c.column == "cabin").expect("cabin rule");
        assert_ne!(cabin.comparator, ComparatorKind::IinBin, "'cabin' must not be misclassified as IIN/BIN");
        assert!(!cabin.cannot_link_on_mismatch);

        let m_iin = ModelSpec::auto_from_columns(&["id".into(), "client_bin".into(), "name".into()]);
        let bin_rule = m_iin.comparisons.iter().find(|c| c.column == "client_bin").expect("client_bin rule");
        assert_eq!(bin_rule.comparator, ComparatorKind::IinBin);

        let id_only = ModelSpec::auto_from_columns(&["id".into()]);
        id_only.validate().expect("id-only auto model should still be valid");

        // Token-boundary guards: hotel/origin/candidate/tax_id must NOT trigger false heuristics
        let m2 = ModelSpec::auto_from_columns(&[
            "id".into(),
            "hotel".into(),
            "origin".into(),
            "candidate".into(),
            "tax_id".into(),
        ]);
        m2.validate().expect("valid");
        for (col, bad_comp) in [
            ("hotel", ComparatorKind::Exact),
            ("candidate", ComparatorKind::DateToleranceDays),
            ("tax_id", ComparatorKind::IinBin),
        ] {
            let r = m2.comparisons.iter().find(|c| c.column == col).unwrap();
            assert_ne!(r.comparator, bad_comp, "column '{col}' misclassified");
        }
        let origin = m2.comparisons.iter().find(|c| c.column == "origin").unwrap();
        assert_ne!(origin.normalizer, NormalizeMode::OpfStrip, "'origin' must not be treated as company/OPF");
    }

    #[test]
    fn validate_rejects_nan_and_excessive_levels() {
        let mut m = ModelSpec::default_person_kz();
        m.comparisons[0].levels[0].m = f64::NAN;
        assert!(m.validate().is_err(), "NaN m must be rejected");

        let mut m2 = ModelSpec::default_person_kz();
        m2.comparisons[0].levels[0].threshold = Some(f64::NAN);
        assert!(m2.validate().is_err(), "NaN threshold must be rejected");

        let mut m3 = ModelSpec::default_person_kz();
        m3.anti_chaining_missing_edge_penalty = f64::NAN;
        assert!(m3.validate().is_err(), "NaN missing_edge_penalty must be rejected");

        let mut m4 = ModelSpec::default_person_kz();
        let mut levels = Vec::with_capacity(255);
        for i in 0..254 {
            levels.push(ComparisonLevel {
                label: format!("l{i}"),
                threshold: Some(0.5),
                m: 0.003,
                u: 0.003,
                tf_adjustment: false,
                tf_weight: 1.0,
                cannot_link: false,
            });
        }
        levels.push(ComparisonLevel {
            label: "else".into(),
            threshold: None,
            m: 0.01,
            u: 0.01,
            tf_adjustment: false,
            tf_weight: 1.0,
            cannot_link: false,
        });
        m4.comparisons[0].levels = levels;
        assert!(m4.validate().is_err(), "levels.len() > 254 must be rejected");
    }

    #[test]
    fn presets_validate_and_diagnostics_detect_correlated_columns() {
        for preset in [
            ModelSpec::default_person_global(),
            ModelSpec::default_person_kz(),
            ModelSpec::default_company(),
            ModelSpec::default_product(),
        ] {
            preset.validate().expect("preset must validate");
            assert!(preset.diagnostics().is_empty(), "preset {} should have no diagnostics", preset.name);
            let toml = preset.to_toml_string().expect("serialize");
            let back = ModelSpec::from_toml_str(&toml).expect("roundtrip");
            assert_eq!(back.name, preset.name);
        }

        let mut dup = ModelSpec::default_person_global();
        let extra = dup.comparisons[0].clone();
        dup.comparisons.push(ComparisonRule { name: "first_name_dup".into(), ..extra });
        let diags = dup.diagnostics();
        assert!(!diags.is_empty(), "duplicate column references should emit conditional independence warning");
    }
}
