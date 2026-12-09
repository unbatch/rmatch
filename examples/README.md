# rmatch Examples & `rmatch -> rgraph` Pipeline

These samples showcase KZ/RU/Latin cross-script deduplication, Kazakhstan IIN/BIN check-digit validation with `cannot-link` hard vetoes (`crm_01` vs `crm_04` share identical name/DOB/phone/city but have **different valid 12-digit IINs**, so anti-chaining refuses to merge them!), OPF stripping (`ТОО "Астана-Строй"` ↔ `ZHSHS ASTANA STROY LLP`), and direct `RGRAPH01` export.

## Included Files

- [`entities_crm.csv`](entities_crm.csv): 14 dirty KZ/RU/Latin person & company records with cross-script transliteration, swapped tokens, patronymics, OPF variants, missing IINs, and a conflicting-IIN hard-veto pair.
- [`sanctions_watchlist.csv`](sanctions_watchlist.csv): SWIFT-style Latin watchlist records for cross-script `rmatch link` screening.
- [`model_kz_entities.toml`](model_kz_entities.toml): Declarative Fellegi-Sunter model with multi-pass blocking, TF adjustment, `cannot_link_on_mismatch = true` on `iin_bin`, and Golden Record survivorship rules.

## 1. Deduplicate, Build `RMATCH01` Index, Emit `RGRAPH01`, and Generate HTML Report

```bash
rmatch dedupe \
  --input examples/entities_crm.csv \
  --model examples/model_kz_entities.toml \
  --out-clusters out/clusters.csv \
  --out-golden out/golden.parquet \
  --out-index out/entities.rmatch \
  --emit-rgraph out/entities.rgraph \
  --report out/report.html
```

## 2. Inspect & Verify Both Binary Formats (`RMATCH01` + `RGRAPH01`)

```bash
rmatch inspect --verify out/entities.rmatch
rgraph inspect --verify out/entities.rgraph
```

## 3. Explain a `cannot-link` Veto via Waterfall JSON

```bash
rmatch explain --index out/entities.rmatch --left crm_01 --right crm_04
```

## 4. Link CRM Against Watchlist (SWIFT Latin vs Cyrillic)

```bash
rmatch link \
  --left examples/entities_crm.csv --left-source crm \
  --right examples/sanctions_watchlist.csv --right-source watchlist \
  --model examples/model_kz_entities.toml \
  --out-pairs out/watchlist_hits.jsonl
```

## 5. Serve Real-Time Matching + Waterfall Explorer UI + MCP

```bash
rmatchd --index out/entities.rmatch --bind 127.0.0.1:8090
# Open http://127.0.0.1:8090/ or POST JSON to /v1/match or /mcp
```
