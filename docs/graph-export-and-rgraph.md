# Graph Export & `rgraph` Integration

`rmatch` connects directly to [`unbatch/rgraph`](https://github.com/unbatch/rgraph) in two complementary ways: native streaming `RGRAPH01` emission (`--emit-rgraph`) and upstream entity resolution inside `rgraph` dataset ETL pipelines (`build_eu_ted.py --rmatch`).

---

## 1. Native Streaming `RGRAPH01` Export (`--emit-rgraph`)

Passing `--emit-rgraph <OUT.rgraph>` to `rmatch dedupe` (both in-memory and `--external`) invokes [`rgraph_export.rs`](https://github.com/unbatch/rmatch/blob/main/crates/rmatch-core/src/rgraph_export.rs), a 2-pass flat CSR streaming writer that produces a verified `RGRAPH01` binary snapshot directly without CSV intermediates.

### Emitted Graph Schema

- **Node labels**:
  - `GoldenEntity` (unpenalized): one canonical node per resolved cluster with consolidated Golden Record fields, `member_count`, and `confidence` stored in `NodeAttrs` and `NodeHotScores` (section `32`).
  - `SourceRecord` (unpenalized): raw source records with `source` and `record_key` in `NodeAttrs`.
  - `Attribute` (penalized): shared identifiers (`iin_bin`, `phone`, `email`, etc. listed in `rgraph_attribute_columns`) so high-degree hubs automatically receive logarithmic degree penalties in `rgraph` pathfinding.
- **Edge types**:
  - `RESOLVED_AS` (`SourceRecord -> GoldenEntity`, directed, weight `1.0`): carries cluster `confidence` in `EdgeAttrs`.
  - `POSSIBLE_MATCH` (`SourceRecord <-> SourceRecord`, undirected): review-tier candidate links (`review_threshold <= p < match_threshold`) with `match_probability`, `match_weight`, and weight `1.0 / p`.
  - `HAS_ATTR` (`SourceRecord -> Attribute`, directed): connects records to shared attributes.
  - `CANNOT_LINK` (`SourceRecord <-> SourceRecord`, undirected, optional via `rgraph_emit_cannot_link = true`): explicit hard-veto edges for investigator review.
- **Format parity sections**: emits `COMPAT_FLAG_SORTED_CSR | COMPAT_FLAG_CHECKSUM_CRC32C`, `MetadataJson` (section `28`), `NodeHotScores` (section `32`), compressed Roaring/bitpacked `LabelIndex` (section `35`), and `KeyRadixIndex` (section `38`).

### Build & Verify Example

```bash
rmatch dedupe --external \
  --input data/entities.parquet \
  --model examples/model_kz_entities.toml \
  --emit-rgraph out/entities.rgraph

rgraph inspect out/entities.rgraph --verify
rgraph path out/entities.rgraph SourceRecord:crm:crm_01 SourceRecord:crm:crm_04 --attrs
```

On `MusicBrainz 200K` (`--external`), `--emit-rgraph` builds an `84.34 MiB` verified snapshot (`354,564` nodes, `244,282` edges) in **1.98 s**; `rgraph inspect --verify` validates all 30 CRC32C sections in **24.6 ms**.

---

## 2. Upstream Entity Resolution in `rgraph` Procurement Graphs (`EU TED 2023`)

Real-world procurement graphs suffer from severe node fragmentation when buyers and suppliers appear with missing tax IDs, punctuation or quote differences, diacritics, consortium role suffixes, or legal-form abbreviations (`Sp. z o.o.` vs `Spółka z ograniczoną odpowiedzialnością`, `S.A.` vs `Sociedad Anónima`, `SARL` vs omitted form).

`rgraph`'s EU TED 2023 builder (`scripts/datasets/build_eu_ted.py`) integrates `rmatch` natively via `--rmatch`:

```bash
python3 scripts/datasets/build_eu_ted.py \
  --rgraph ./target/release/rgraph \
  --rmatch /path/to/rmatch \
  --out-dir ./r2_ready/eu-ted-2023-er
```

### Measured Impact on Full EU TED 2023 (`1,098,451` Contract Award Notices)

Using the built-in calibrated `eu_ted_org_er` model (hard `cannot-link` vetoes on distinct country, valid national ID, numeric tokens, and differing towns; Unicode-safe folding preserving Latin, Greek, and Cyrillic scripts; `damerau_levenshtein` on legal-form-stripped core + prefix; anti-chaining correlation clustering):

| Metric | Before `rmatch` | After `rmatch` | Change |
|---|---:|---:|---:|
| `Buyer` nodes | 45,769 | 42,639 | **-3,130** (`-6.84%`, 2,791 merged clusters) |
| `Supplier` nodes | 258,771 | 224,038 | **-34,733** (`-13.42%`, 22,550 merged clusters) |
| `AWARDED_TO` edges | 434,759 | 419,811 | **-14,948** duplicate edges consolidated (EUR totals summed) |
| Verified `RGRAPH01` snapshot | 140.18 MiB (307,553 nodes) | **130.91 MiB** (269,690 nodes) | **-9.27 MiB** (`rgraph inspect --verify` OK) |
| `rmatch dedupe --external` runtime | n/a | **1.11 s** (`0.39 s` buyers + `0.71 s` suppliers) | +2.5% over 41.3 s archive parse |
| Precision spot-check (60 clusters) | n/a | **60 / 60 (100.0%)** | Top-10 largest + 50 random clusters audited |

Connectivity impact: **18,119** merged suppliers gained cross-buyer edges, revealing **7,894** previously isolated single-buyer suppliers as multi-buyer contractors. Previously unreachable buyer pairs (`agence de services et de paiement <-> departement de la mayenne`, `Gmina Lanckorona <-> Gmina Miasto Nowy Targ`, `Państwowa Agencja Atomistyki <-> Centralny Zarząd Służby Więziennej`) resolve into direct 2-hop shared-contractor paths in `0.21` to `0.90 ms` under `rgraph path --profile contracts`.
