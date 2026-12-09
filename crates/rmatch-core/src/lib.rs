//! `rmatch-core`: Bounded-RAM Entity Resolution & Record Linkage engine.
//!
//! Provides compact columnar storage (`RecordId(u32)`), Global + KZ/RU/Lat cross-script
//! normalizers & Kazakhstan IIN/BIN validation, bounded-RAM external-memory blocking
//! (Equi, Sorted Neighborhood, `MinHash` LSH) with canonical pass deduplication,
//! Fellegi-Sunter + Multi-Pass EM + Term Frequency (TF) adjustment + `cannot-link` hard vetoes +
//! Waterfall explainability, Afforest WCC + local Anti-Chaining Correlation Clustering +
//! Golden Record survivorship, single-file `RMATCH01` zero-copy `mmap` index format, and
//! native `RGRAPH01` binary snapshot export.

pub mod blocking;
pub mod cluster;
#[cfg(all(feature = "mmap", not(target_family = "wasm")))]
pub mod external;
pub mod hash;
pub mod index;
pub mod model;
pub mod normalize;
pub mod pipeline;
pub mod region;
pub mod rgraph_export;
pub mod scoring;
pub mod similarity;
pub mod storage;
