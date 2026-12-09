# `rmatch-py`

PyO3 (`abi3-py39`) Python bindings for `rmatch` with a fluent `Model` / `ModelBuilder` DSL, domain presets, zero-copy Arrow C Data Interface (`__arrow_c_stream__`) interop for PyArrow, Polars, DuckDB, and Pandas (`clusters`, `pairs`, and `golden` tables), Jupyter `_repr_html_()` Waterfall and EM views, and sub-millisecond `RMATCH01` memory-mapped index matching.

Ships PEP 561 type stubs (`py.typed` and `_rmatch.pyi`) and accepts `str | os.PathLike[str]` paths.

## Installation

```bash
maturin develop --manifest-path crates/rmatch-py/Cargo.toml --locked
```

## Quick Example

```python
from pathlib import Path
import pyarrow as pa
import rmatch

# Build from a domain preset or fluent ModelBuilder DSL
model = (
    rmatch.Model.person_global()
    .thresholds(match=0.85, review=0.50)
    .rgraph_attributes(["email", "phone"], emit_cannot_link=True)
)
print(model.diagnostics())

tbl = pa.table({
    "id": ["r1", "r2", "r3"],
    "name": ["Нұрлан Ахметов", "Nurlan Akhmetov", "Әлия Серікова"],
    "dob": ["1990-05-14", "14.05.1990", "1988-02-20"],
    "phone": ["+7 (701) 555-12-34", "87015551234", "+7 702 111 22 33"],
    "city": ["Астана", "Astana", "Алматы"],
})

# Semi-supervised or unsupervised EM training (renders HTML in Jupyter)
trained = rmatch.train(tbl, labeled_pairs=[("r1", "r2", True), ("r1", "r3", False)])

# Zero-copy Arrow C Stream deduplication -> clusters, pairs, and golden Arrow tables
res = rmatch.dedupe(
    tbl,
    model=trained.model,
    out_index_path=Path("entities.rmatch"),
    emit_rgraph_path=Path("entities.rgraph"),
)
print(res.golden)  # pyarrow.Table queryable directly from DuckDB or Polars

# Pairwise Waterfall explanation (renders HTML bar chart in Jupyter)
expl = rmatch.explain(
    {"name": "Нұрлан Ахметов", "dob": "1990-05-14"},
    {"name": "Nurlan Akhmetov", "dob": "14.05.1990"},
    model=trained.model,
)

# Sub-millisecond real-time matching with warm_hybrid, grouping, batch, and inline explain
with rmatch.Index.open(Path("entities.rmatch"), verify_mode="full").warm_hybrid() as idx:
    hits = idx.match(
        {"name": "NURLAN AHMETOV", "phone": 87015551234, "city": "Astana"},
        top_k=5,
        min_probability=0.5,
        group_by_cluster=True,
    )
    batch_hits = idx.match_batch([{"name": "Nurlan Akhmetov"}, {"name": "Aliya Serikova"}])
    largest = idx.top_clusters(limit=10, min_size=2)
    pair_wf = idx.explain_records({"name": "Nurlan Akhmetov"}, {"name": "Нұрлан Ахметов"})
```

## Build & Test

```bash
PYO3_NO_PYTHON=1 cargo clippy --manifest-path crates/rmatch-py/Cargo.toml --locked --features pyo3/extension-module --all-targets -- -D warnings
maturin develop --manifest-path crates/rmatch-py/Cargo.toml --locked
cd crates/rmatch-py
python -m pytest -v
```

## Documentation

[Language Bindings](https://github.com/unbatch/rmatch/blob/main/docs/language-bindings.md) · [Benchmarks](https://github.com/unbatch/rmatch/blob/main/docs/benchmarks.md)
