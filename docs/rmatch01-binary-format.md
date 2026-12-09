# `RMATCH01` Binary Format Specification

`RMATCH01` is `rmatch`'s single-file, little-endian, 64-byte-aligned read-only binary index format designed for `< 1 ms` `mmap` opening, zero-copy online Fellegi-Sunter matching, and constant-RAM streaming generation (`StreamingRmatchWriter`) up to `4.29 billion` records (`RecordId(u32)`).

---

## 1. High-Level File Layout

```text
Offset       Size           Field
──────────────────────────────────────────────────────────────────────────
0x00         8 B            magic = b"RMATCH01"
0x08         4 B            format_version = 1u32 (LE)
0x0C         4 B            flags: u32 (LE)
                              bit 17 (1 << 17): COMPAT_FLAG_CHECKSUM_CRC32C
0x10         4 B            record_count: u32 (LE)
0x14         4 B            cluster_count: u32 (LE)
0x18         8 B            created_at: i64 (LE, Unix epoch seconds)
0x20         4 B            section_count: u32 (LE, <= 128)
0x24         4 B            dataset_len: u32 (LE)
0x28         dataset_len    dataset: UTF-8 bytes
[pad to 8]   0..7 B         zero padding to 8-byte alignment
dir_start    40 * N B       Section Directory (N = section_count entries)
dir_end      8 B            header_dir_checksum: u64 (LE, CRC32C of [0..dir_end])
[pad to 64]  0..63 B        zero padding to 64-byte alignment
sections     variable       64-byte aligned section payloads (each padded to 64 B)
```

### Section Directory Entry (40 bytes, LE)

| Offset | Size | Field | Description |
|---:|---:|---|---|
| `0` | `4 B` | `kind: u32` | `SectionKind` discriminant (`1`–`43`) |
| `4` | `4 B` | `elem_size: u32` | Size in bytes of each typed element (`1`, `4`, `8`, etc.) |
| `8` | `8 B` | `offset: u64` | Absolute byte offset in file (64-byte aligned) |
| `16` | `8 B` | `elem_len: u64` | Number of elements (`byte_len = elem_size * elem_len`) |
| `24` | `8 B` | `checksum: u64` | CRC32C checksum over `[offset .. offset + byte_len]` |
| `32` | `8 B` | `flags: u64` | Bit 0 (`SECTION_OPTIONAL = 1 << 0`): safe to ignore if unknown |

---

## 2. Section Inventory

| Kind ID | Name | Element Type | Optional | Hot / Cold | Purpose |
|---:|---|---|:---:|---|---|
| `1` | `ModelSection` | `u8` (JSON) | No | Hot (open) | Serialized `ModelSpec`, `column_names`, and `source_names` |
| `2` | `TfDictSection` | `u8` (LE binary) | No | Legacy | Legacy little-endian binary TF dictionary (empty header stub when zero-copy POD sections `41`–`43` are present) |
| `3` | `BlockPassRanges` | `u64` | No | Hot | Per-blocking-pass `(start, end)` key ranges into `BlockPostingKeys` |
| `4` | `BlockPostingKeys` | `u64` | No | Warm | Sorted 64-bit hashes of Equi and MinHash LSH blocking keys |
| `5` | `BlockFenceIndex` | `u64` | No | **Hot** | Page-fence key sample every `BLOCK_FENCE_STRIDE = 512` keys (4 KiB = 1 OS/NVMe page) |
| `6` | `BlockFenceRanges` | `u64` | No | **Hot** | Per-pass `(start, end)` ranges into `BlockFenceIndex` |
| `7` | `BlockPostingOff` | `u64` | No | Warm | CSR offsets into `BlockPostingRecs` (length `keys + 1`) |
| `8` | `BlockPostingRecs` | `u32` | No | Warm | Flattened `RecordId` posting lists per blocking key |
| `10` | `RecordKeyBlob` | `u8` | No | Cold | Concatenated UTF-8 external `record_key` bytes |
| `11` | `RecordKeyOff` | `u64` | No | Warm | Offsets into `RecordKeyBlob` (`record_count + 1`) |
| `12` | `RecordKeyHashes` | `u64` | No | Warm | Sorted FNV-1a-64 hashes of `record_key` for `O(log N)` ID lookup |
| `13` | `RecordKeyIds` | `u32` | No | Warm | `RecordId` parallel to `RecordKeyHashes` |
| `14` | `RecordSourceIds` | `u16` | No | Warm | Source index (`0..source_names.len()`) per record |
| `15` | `NormColBlob` | `u8` | No | Warm/Cold | Pre-normalized UTF-8 column values for every comparison rule |
| `16` | `NormColOff` | `u64` | No | Warm | Offsets into `NormColBlob` (`n_comp * record_count + 1`) |
| `20` | `RecordToCluster` | `u32` | No | Hot | `RecordId -> ClusterId` mapping (`record_count` entries) |
| `21` | `ClusterOff` | `u32` | No | Hot | CSR offsets into `ClusterMembers` (`cluster_count + 1`) |
| `22` | `ClusterMembers` | `u32` | No | Warm | Flattened member `RecordId`s per cluster |
| `23` | `ClusterConfidence` | `f32` | No | Hot | Confidence score per cluster (`cluster_count` entries) |
| `30` | `ColdAttrBlob` | `u8` | No | Cold | Raw attribute strings fetched only for top-K winning hits |
| `31` | `ColdAttrOff` | `u64` | No | Cold | Offsets into `ColdAttrBlob` |
| `32` | `SnmPassRanges` | `u64` | Yes | Warm | Per-SNM-pass `(start, end)` ranges into sorted SNM arrays |
| `33` | `SnmKeyBlob` | `u8` | Yes | Warm | Concatenated normalized SNM sort keys |
| `34` | `SnmKeyOff` | `u64` | Yes | Warm | Offsets into `SnmKeyBlob` |
| `35` | `SnmRecs` | `u32` | Yes | Warm | Sorted `RecordId`s for online SNM neighborhood probes |
| `40` | `MetadataJson` | `u8` (JSON) | Yes | Cold | `ClusterSummary`, `BlockingStats`, 10-bin `score_histogram`, `veto_count` |
| `41` | `TfColMeta` | `u64` | Yes | **Hot** | Zero-copy POD TF metadata: `n_comp * 3` entries `[total_non_null, start_idx, end_idx]` |
| `42` | `TfHashes` | `u64` | Yes | Warm | Zero-copy sorted FNV-1a-64 hashes of TF values (pruned to `count > 1`) |
| `43` | `TfCounts` | `u32` | Yes | Warm | Zero-copy occurrence counts parallel to `TfHashes` |

---

## 3. Page-Fence Blocking & Zero-Copy POD TF

### 4 KiB Page-Fence Index (`BLOCK_FENCE_STRIDE = 512`)
For billion-row indexes, a standard binary search over `BlockPostingKeys` (`u64`) causes `log2(N)` random page faults across tens of gigabytes. `RMATCH01` stores every 512th key (`512 * 8 B = 4 KiB`, exactly one OS/NVMe page) in `BlockFenceIndex` (section `5`):
1. Online matching binary-searches the tiny `BlockFenceIndex` (typically a few MiB, kept hot in RAM by `warm_hybrid()`).
2. That narrows the target key down to **one single 4 KiB page** inside `BlockPostingKeys` (`section 4`), turning `~28` random page faults into **1 page read**.

### Zero-Copy POD Term Frequency Sections (`41`–`43`)
Earlier index versions serialized TF tables as a little-endian binary stream (`TfDictSection = 2`), which required `O(distinct_values)` heap `FastMap` allocation on open. Current `RMATCH01` writers emit zero-copy POD arrays (`TfColMeta`, `TfHashes`, `TfCounts`), pruning singletons (`count == 1`, since unfound hashes fall back to `count = 1`):
- **Open latency**: constant `O(sections)` — **`0.276 ms` on a `1.59 GiB` 5M-row index** (`VerifyMode::HeaderOnly`), zero heap `FastMap` deserialization.
- **Backward compatibility**: readers transparently support legacy indexes that only populate `TfDictSection = 2`, and writers automatically pack legacy `TfTable` data into sections `41`–`43` on re-serialization.

---

## 4. Verification & Warmup Modes

### `VerifyMode` on Open

| Mode | CLI / Service Flag | Checks Performed | Typical Open Time (5M / 1.59 GiB) |
|---|---|---|---|
| `Full` | `--verify` | Header magic/version, header+directory CRC32C, **every section's CRC32C**, alignment, bounds, UTF-8 | ~150–300 ms (NVMe sequential CRC32C) |
| `Structural` (default) | *(default)* | Header magic/version, header+directory CRC32C, alignment, bounds, structural CSR invariants | ~1–5 ms |
| `HeaderOnly` | `--trusted-open` | Header magic/version, header+directory CRC32C, section byte-range bounds | **`0.28 ms`** (`< 1 ms` at any scale) |

Use `VerifyMode::Full` whenever loading untrusted files from external storage; use `VerifyMode::HeaderOnly` for trusted locally built or pre-verified production snapshots.

### `warm()` vs `warm_hybrid()`

- **`warm_hybrid()`** (default in `rmatchd`): issues `MADV_RANDOM` on large demand-paged payload sections (`BlockPostingKeys`, `BlockPostingOff`, `BlockPostingRecs`, `RecordKey*`, `NormCol*`, `ColdAttr*`, `Snm*`, `TfHashes`, `TfCounts`, `ClusterMembers`) so the OS stops wasting RAM on sequential read-ahead, and prefaults only the compact hot sections (`BlockPassRanges`, `BlockFenceIndex`, `BlockFenceRanges`, `TfColMeta`). Recommended for 50M–1B+ row indexes.
- **`warm()`**: prefaults all hot/warm index arrays into RAM using `std::hint::black_box` touches for minimum tail latency when the entire index fits in host RAM.

---

## 5. Streaming `RGRAPH01` Export (`--emit-rgraph`)

When `--emit-rgraph <PATH.rgraph>` is passed to `rmatch dedupe` or `rmatch link`, `rmatch` writes a verified `RGRAPH01` binary graph directly via a 2-pass flat CSR streaming writer (no intermediate CSV/Parquet ETL):

- **Node Types**:
  - `GoldenEntity` (`<cid>`): resolved canonical entities (`NodeHotScores` = cluster confidence) with populated `NodeAttrs` (`cluster_size`, `confidence`, plus surviving Golden Record fields).
  - `SourceRecord` (`<source>:<record_key>`): original source records with `NodeAttrs` (`source`, `record_key`).
  - `Attribute` (`<col>:<norm>`): shared normalized attributes listed in `rgraph_attribute_columns` (e.g., `iin_bin`, `phone`, `email`) — automatically degree-penalized in `rgraph` pathfinding.
- **Edge Types**:
  - `RESOLVED_AS`: `SourceRecord -> GoldenEntity` (with cluster `confidence` in `EdgeAttrs`).
  - `POSSIBLE_MATCH`: `SourceRecord <-> SourceRecord` for non-vetoed scored pairs with `p >= review_threshold`, storing `match_probability` and `match_weight` in `EdgeAttrs`.
  - `HAS_ATTR`: `SourceRecord -> Attribute`.
  - `CANNOT_LINK` *(optional, `rgraph_emit_cannot_link = true`)*: `SourceRecord <-> SourceRecord` for hard-vetoed pairs (`vetoed` + `match_weight` in `EdgeAttrs`).
- **Key Lookup**: includes `KeyRadixIndex` (section `38`, 4 KiB page-fence every `KEY_RADIX_STRIDE = 512` `key_hashes` entries) and CRC32C section checksums, verified end-to-end by `rgraph inspect <PATH.rgraph> --verify`.
