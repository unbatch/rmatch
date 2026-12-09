#![no_main]

use std::collections::HashMap;
use std::sync::Arc;

use libfuzzer_sys::fuzz_target;
use rmatch_core::index::{RmatchIndex, VerifyMode};
use rmatch_core::model::ModelSpec;
use rmatch_core::scoring::TfTable;
use rmatch_core::storage::{ClusterId, RecordId};

fuzz_target!(|data: &[u8]| {
    // 1. Fuzz TOML model parser and legacy binary TF decoder
    if let Ok(s) = std::str::from_utf8(data) {
        let _ = ModelSpec::from_toml_str(s);
    }
    let _ = TfTable::from_bytes(data);

    // 2. Fuzz untrusted RMATCH01 decoding across all 3 VerifyModes
    let _ = RmatchIndex::open_bytes(data, VerifyMode::HeaderOnly);
    let _ = RmatchIndex::open_bytes(data, VerifyMode::Structural);

    let shared: Arc<[u8]> = Arc::from(data);
    if let Ok(idx) = RmatchIndex::open_shared(shared, VerifyMode::Full) {
        let n = idx.record_count();
        let c = idx.cluster_count();
        let _ = idx.top_clusters(5, 1);
        if n > 0 {
            let _ = idx.get_entity(RecordId(0));
            let _ = idx.get_entity(RecordId((n - 1) as u32));
            let k0 = idx.record_key(RecordId(0));
            let _ = idx.resolve_key(k0);
            if n <= 4_096 {
                let mut q = HashMap::new();
                if let Some(col) = idx.column_names.first() {
                    q.insert(col.clone(), idx.cold_value(0, RecordId(0)).to_string());
                }
                let _ = idx.match_record_grouped(&q, 5, 0.5, false);
                let _ = idx.match_record_grouped(&q, 5, 0.5, true);
            }
        }
        if c > 0 {
            let _ = idx.get_cluster(ClusterId(0));
        }
    }
});
