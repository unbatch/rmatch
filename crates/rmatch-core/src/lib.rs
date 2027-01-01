//! `rmatch-core`: Bounded-RAM Entity Resolution & Record Linkage engine.
//!
//! Provides compact columnar storage (`RecordId(u32)`), Global + KZ/RU/Lat cross-script
//! normalizers & Kazakhstan IIN/BIN validation, bounded-RAM external-memory blocking
//! (Equi, Sorted Neighborhood, `MinHash` LSH) with canonical pass deduplication,
//! Fellegi-Sunter + Multi-Pass EM + Term Frequency (TF) adjustment + `cannot-link` hard vetoes +
//! Waterfall explainability, Afforest WCC + local Anti-Chaining Correlation Clustering +
//! Golden Record survivorship, single-file `RMATCH01` zero-copy `mmap` index format, and
//! native `RGRAPH01` binary snapshot export.
//!
//! # Examples
//!
//! Deduplicate records in memory and open the resulting `RMATCH01` index from bytes:
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//! use rmatch_core::index::{RmatchIndex, VerifyMode};
//! use rmatch_core::model::ModelSpec;
//! use rmatch_core::pipeline::{RunOptions, run_resolution};
//! use rmatch_core::storage::RecordTable;
//!
//! let mut table = RecordTable::new(vec![
//!     "name".into(),
//!     "iin_bin".into(),
//!     "dob".into(),
//!     "phone".into(),
//!     "city".into(),
//! ]);
//! let src = table.intern_source("crm");
//! table.push_row("r1", src, &["Нурлан Ахметов", "", "1990-05-14", "+77015551234", "Astana"]);
//! table.push_row("r2", src, &["Nurlan Akhmetov", "", "1990-05-14", "+77015551234", "Astana"]);
//!
//! let model = ModelSpec::default_person_kz();
//! let res = run_resolution(&table, &model, &RunOptions::default())?;
//! assert_eq!(res.clusters.cluster_count(), 1);
//!
//! let index = RmatchIndex::build("demo", &table, &model, &res.clusters, res.blocking_stats);
//! let bytes: Arc<[u8]> = index.to_bytes()?.into();
//! let opened = RmatchIndex::open_shared(bytes, VerifyMode::Full)?;
//! assert_eq!(opened.record_count(), 2);
//! # Ok(())
//! # }
//! ```

pub mod blocking;
pub mod cluster;
pub mod delta;
#[cfg(all(feature = "mmap", not(target_family = "wasm")))]
pub mod external;
pub mod hash;
pub mod index;
pub mod model;
pub mod normalize;
pub mod pipeline;
pub mod pprl;
pub mod region;
pub mod rgraph_export;
pub mod scoring;
pub mod similarity;
pub mod storage;
pub mod transliterate;
pub mod validators;
pub mod vector;
