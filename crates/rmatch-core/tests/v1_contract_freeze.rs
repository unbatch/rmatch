//! `v1.0` compatibility freeze tests pinning the `RMATCH01` binary index wire contract,
//! section IDs, 64-byte alignment, CRC32C checksum verification, persistent entity IDs,
//! dense vector sections, and PPRL deterministic normalizer contracts.

use std::collections::BTreeMap;
use std::sync::Arc;

use rmatch_core::hash::crc32c;
use rmatch_core::index::{
    BLOCK_FENCE_STRIDE, COMPAT_FLAG_CHECKSUM_CRC32C, INCOMPAT_FLAG_POD_TF, RMATCH_FORMAT_VERSION, RMATCH_MAGIC,
    RmatchIndex, SECTION_OPTIONAL, VerifyMode,
};
use rmatch_core::model::{ComparatorKind, ComparisonLevel, ComparisonRule, ModelSpec};
use rmatch_core::normalize::NormalizeMode;
use rmatch_core::pipeline::{RunOptions, generate_synthetic_kz_dataset, run_resolution};
use rmatch_core::pprl::{BloomConfig, BloomFilter, PprlHmacToken, PprlKey, PprlNormalizer, pprl_hmac_token};
use rmatch_core::storage::RecordTable;

const HEADER_FIXED_BYTES: usize = 40;
const DIR_ENTRY_BYTES: usize = 40;

#[derive(Debug)]
struct ParsedDirEntry {
    kind: u32,
    elem_size: u32,
    offset: u64,
    elem_len: u64,
    checksum: u64,
    flags: u64,
}

impl ParsedDirEntry {
    fn byte_len(&self) -> u64 {
        u64::from(self.elem_size) * self.elem_len
    }
}

#[expect(clippy::unwrap_used, clippy::expect_used, reason = "integration test binary header parser")]
fn parse_rmatch01_directory(bytes: &[u8]) -> (u32, u32, u32, String, Vec<ParsedDirEntry>, u64) {
    assert!(bytes.len() >= HEADER_FIXED_BYTES + 8);
    assert_eq!(&bytes[0..8], RMATCH_MAGIC);
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    assert_eq!(version, RMATCH_FORMAT_VERSION);

    let flags = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let record_count = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let cluster_count = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
    let section_count = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;
    let dataset_len = u32::from_le_bytes(bytes[36..40].try_into().unwrap()) as usize;
    let dataset = std::str::from_utf8(&bytes[HEADER_FIXED_BYTES..HEADER_FIXED_BYTES + dataset_len])
        .expect("UTF-8 dataset")
        .to_string();

    let dir_start = (HEADER_FIXED_BYTES + dataset_len + 7) & !7;
    let dir_end = dir_start + section_count * DIR_ENTRY_BYTES;
    let stored_hdr_crc = u64::from_le_bytes(bytes[dir_end..dir_end + 8].try_into().unwrap());
    let computed_hdr_crc = u64::from(crc32c(&bytes[..dir_end]));
    assert_eq!(stored_hdr_crc, computed_hdr_crc, "header+directory CRC32C mismatch");

    let mut entries = Vec::with_capacity(section_count);
    for i in 0..section_count {
        let base = dir_start + i * DIR_ENTRY_BYTES;
        entries.push(ParsedDirEntry {
            kind: u32::from_le_bytes(bytes[base..base + 4].try_into().unwrap()),
            elem_size: u32::from_le_bytes(bytes[base + 4..base + 8].try_into().unwrap()),
            offset: u64::from_le_bytes(bytes[base + 8..base + 16].try_into().unwrap()),
            elem_len: u64::from_le_bytes(bytes[base + 16..base + 24].try_into().unwrap()),
            checksum: u64::from_le_bytes(bytes[base + 24..base + 32].try_into().unwrap()),
            flags: u64::from_le_bytes(bytes[base + 32..base + 40].try_into().unwrap()),
        });
    }
    (flags, record_count, cluster_count, dataset, entries, stored_hdr_crc)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end RMATCH01 wire-format, 33-section inventory, and corruption freeze test"
)]
fn rmatch01_v1_header_envelope_flags_sections_alignment_and_crc32c_are_frozen() {
    // 1. Frozen wire constants.
    assert_eq!(RMATCH_MAGIC, b"RMATCH01");
    assert_eq!(RMATCH_FORMAT_VERSION, 1);
    assert_eq!(INCOMPAT_FLAG_POD_TF, 1 << 0);
    assert_eq!(COMPAT_FLAG_CHECKSUM_CRC32C, 1 << 17);
    assert_eq!(SECTION_OPTIONAL, 1 << 0);
    assert_eq!(BLOCK_FENCE_STRIDE, 512);

    // 2. Build a full index exercising required sections + POD TF + persistent entity IDs + vector sections.
    let (mut table, _) = generate_synthetic_kz_dataset(40, 2026);
    // Append an embedding column so sections 45..=47 are also serialized and frozen!
    let mut cols = table.column_names().to_vec();
    cols.push("emb".to_string());
    let mut enriched = RecordTable::new(cols);
    let src = enriched.intern_source("crm");
    for r in 0..table.len() {
        let rid = rmatch_core::storage::RecordId(u32::try_from(r).unwrap());
        let mut vals: Vec<String> = (0..table.column_names().len()).map(|c| table.get(rid, c).to_string()).collect();
        let bucket = u8::try_from(r % 5).unwrap();
        vals.push(format!("[1.0,{:.3},0.0]", f32::from(bucket) * 0.1));
        let refs: Vec<&str> = vals.iter().map(String::as_str).collect();
        enriched.push_row(table.record_key(rid), src, &refs);
    }
    table = enriched;

    let mut model = ModelSpec::default_person_kz();
    model.comparisons.push(ComparisonRule {
        name: "emb".to_string(),
        column: "emb".to_string(),
        normalizer: NormalizeMode::None,
        comparator: ComparatorKind::CosineVector,
        swap_column: None,
        alias_separator: None,
        cannot_link_on_mismatch: false,
        levels: vec![
            ComparisonLevel {
                label: "close".to_string(),
                threshold: Some(0.95),
                m: 0.85,
                u: 0.05,
                tf_adjustment: false,
                tf_weight: 0.0,
                cannot_link: false,
            },
            ComparisonLevel {
                label: "else".to_string(),
                threshold: None,
                m: 0.15,
                u: 0.95,
                tf_adjustment: false,
                tf_weight: 0.0,
                cannot_link: false,
            },
        ],
    });

    let res = run_resolution(&table, &model, &RunOptions::default()).expect("run resolution");
    let mut idx = RmatchIndex::build("v1-freeze", &table, &model, &res.clusters, res.blocking_stats);
    let persistent_ids: Vec<u64> = (1000..1000 + u64::from(idx.provenance.cluster_count)).collect();
    idx.set_persistent_entity_ids(persistent_ids.clone(), 1000 + u64::from(idx.provenance.cluster_count))
        .expect("set persistent entity ids");

    let bytes = idx.to_bytes().expect("serialize RMATCH01");
    let (flags, rec_count, cl_count, dataset, entries, _hdr_crc) = parse_rmatch01_directory(&bytes);
    assert_eq!(dataset, "v1-freeze");
    assert_eq!(rec_count, 40);
    assert_eq!(cl_count, idx.provenance.cluster_count);
    assert_ne!(flags & COMPAT_FLAG_CHECKSUM_CRC32C, 0, "CRC32C flag must be set");
    assert_ne!(flags & INCOMPAT_FLAG_POD_TF, 0, "POD TF flag must be set");
    assert_eq!(flags & 0x0000_FFFF, INCOMPAT_FLAG_POD_TF, "only INCOMPAT_FLAG_POD_TF expected in low 16 bits");

    // 3. Frozen section ID inventory (all 33 assigned v1 section IDs and optional flags).
    let expected_sections: BTreeMap<u32, (u32, bool)> = BTreeMap::from([
        (1, (1, false)),  // ModelSection (u8)
        (2, (1, false)),  // TfDictSection (u8)
        (3, (8, false)),  // BlockPassRanges (u64)
        (4, (8, false)),  // BlockPostingKeys (u64)
        (5, (8, false)),  // BlockFenceIndex (u64)
        (6, (8, false)),  // BlockFenceRanges (u64)
        (7, (8, false)),  // BlockPostingOff (u64)
        (8, (4, false)),  // BlockPostingRecs (u32)
        (10, (1, false)), // RecordKeyBlob (u8)
        (11, (8, false)), // RecordKeyOff (u64)
        (12, (8, false)), // RecordKeyHashes (u64)
        (13, (4, false)), // RecordKeyIds (u32)
        (14, (2, false)), // RecordSourceIds (u16)
        (15, (1, false)), // NormColBlob (u8)
        (16, (8, false)), // NormColOff (u64)
        (20, (4, false)), // RecordToCluster (u32)
        (21, (4, false)), // ClusterOff (u32)
        (22, (4, false)), // ClusterMembers (u32)
        (23, (4, false)), // ClusterConfidence (f32)
        (30, (1, false)), // ColdAttrBlob (u8)
        (31, (8, false)), // ColdAttrOff (u64)
        (32, (8, true)),  // SnmPassRanges (u64)
        (33, (1, true)),  // SnmKeyBlob (u8)
        (34, (8, true)),  // SnmKeyOff (u64)
        (35, (4, true)),  // SnmRecs (u32)
        (40, (1, true)),  // MetadataJson (u8)
        (41, (8, true)),  // TfColMeta (u64)
        (42, (8, true)),  // TfHashes (u64)
        (43, (4, true)),  // TfCounts (u32)
        (44, (8, true)),  // ClusterPersistentIds (u64)
        (45, (8, true)),  // VecColMeta (u64)
        (46, (4, true)),  // VecColValues (f32)
        (47, (8, true)),  // VecColValidBits (u64)
    ]);
    assert_eq!(expected_sections.len(), 33);
    assert_eq!(entries.len(), 33, "expected all 33 v1 sections present in full index");

    for entry in &entries {
        let &(exp_elem_size, exp_optional) =
            expected_sections.get(&entry.kind).unwrap_or_else(|| panic!("unexpected section kind {}", entry.kind));
        assert_eq!(entry.elem_size, exp_elem_size, "elem_size drift for section {}", entry.kind);
        let is_opt = (entry.flags & SECTION_OPTIONAL) != 0;
        assert_eq!(is_opt, exp_optional, "optional flag drift for section {}", entry.kind);
        assert_eq!(entry.offset % 64, 0, "section {} offset {} not 64-byte aligned", entry.kind, entry.offset);
        let start = usize::try_from(entry.offset).unwrap();
        let len = usize::try_from(entry.byte_len()).unwrap();
        let actual_crc = u64::from(crc32c(&bytes[start..start + len]));
        assert_eq!(entry.checksum, actual_crc, "section {} CRC32C mismatch", entry.kind);
    }

    // 4. Round-trip reopen in all 3 VerifyModes preserves persistent IDs and vector matching.
    let shared: Arc<[u8]> = bytes.clone().into();
    for mode in [VerifyMode::Full, VerifyMode::Structural, VerifyMode::HeaderOnly] {
        let reopened = RmatchIndex::open_shared(Arc::clone(&shared), mode).expect("reopen");
        assert_eq!(reopened.record_count(), 40);
        assert_eq!(reopened.cluster_entity_ids(), Some(persistent_ids.as_slice()));
        assert_eq!(reopened.next_entity_id(), Some(1000 + u64::from(idx.provenance.cluster_count)));
    }

    // 5. Bit-flip in header MUST fail even under VerifyMode::HeaderOnly.
    let mut bad_hdr = bytes.clone();
    bad_hdr[16] ^= 0x01;
    assert!(
        RmatchIndex::open_bytes(&bad_hdr, VerifyMode::HeaderOnly).is_err(),
        "corrupted header must fail unconditionally"
    );

    // 6. Unknown incompatible flag bit MUST fail closed.
    let mut bad_incompat = bytes.clone();
    let bad_flags = flags | (1 << 1);
    bad_incompat[12..16].copy_from_slice(&bad_flags.to_le_bytes());
    let dir_start = (HEADER_FIXED_BYTES + dataset.len() + 7) & !7;
    let dir_end = dir_start + entries.len() * DIR_ENTRY_BYTES;
    let recomputed_crc = u64::from(crc32c(&bad_incompat[..dir_end]));
    bad_incompat[dir_end..dir_end + 8].copy_from_slice(&recomputed_crc.to_le_bytes());
    assert!(
        RmatchIndex::open_bytes(&bad_incompat, VerifyMode::HeaderOnly).is_err(),
        "unknown incompatible flag must fail closed"
    );

    // 7. Bit-flip inside section payload MUST fail VerifyMode::Full.
    let model_sec = entries.iter().find(|e| e.kind == 1).unwrap();
    let mut bad_payload = bytes;
    bad_payload[usize::try_from(model_sec.offset).unwrap()] ^= 0x80;
    assert!(
        RmatchIndex::open_bytes(&bad_payload, VerifyMode::Full).is_err(),
        "corrupted section payload must fail VerifyMode::Full"
    );
}

#[test]
fn pprl_v1_token_and_bloom_wire_format_contract_is_frozen() {
    let key = PprlKey::new("v1-key", b"0123456789abcdef0123456789abcdef".to_vec()).expect("valid key");
    let tok = pprl_hmac_token(&key, "name", "Нұрлан Ахметов", NormalizeMode::KzRuLat).expect("token");
    let encoded = tok.to_prefixed_hex();
    assert!(encoded.starts_with("pprl1:v1-key:"));
    assert_eq!(encoded.len(), "pprl1:v1-key:".len() + 64);
    let parsed = PprlHmacToken::from_prefixed_hex(&encoded).expect("decode hmac token");
    assert!(parsed.constant_time_eq(&tok));

    let norm = PprlNormalizer::new(key, BloomConfig::default()).expect("normalizer");
    let bf_a = norm.blind_bloom("name", "Нұрлан Ахметов", NormalizeMode::KzRuLat).expect("bf_a");
    let bf_b = norm.blind_bloom("name", "Nurlan Akhmetov", NormalizeMode::KzRuLat).expect("bf_b");
    assert!((bf_a.dice_similarity(&bf_b).expect("dice") - 1.0).abs() < 1e-12);
    let bf_encoded = bf_a.to_hex_token();
    assert!(bf_encoded.starts_with("pprlbf1:v1-key:1024:15:2:"));
    assert_eq!(BloomFilter::from_hex_token(&bf_encoded).expect("decode bloom"), bf_a);
}
