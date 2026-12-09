# Contributing to `rmatch`

Contributions are welcome. Keep pull requests focused and follow the engineering constraints below.

## Design Constraints

1. **Lean, `wasm32`-clean core**: `crates/rmatch-core` must continue compiling under `--no-default-features` (no `memmap2`, no OS-specific file I/O) for `wasm32-unknown-unknown` and embedded builds. Keep Parquet/Arrow I/O in `crates/rmatch-io`, HTTP/MCP in `crates/rmatch-service`, and bindings in their respective crates.
2. **External-memory parity**: any new normalizer, comparator, blocking rule, `cannot-link` rule, or `RMATCH01`/`RGRAPH01` section must preserve exact equivalence between in-memory and `--external` disk-backed pipelines. Verify parity with regression tests.
3. **Explainable probabilistic core**: every match decision must produce a deterministic, additive log2-odds Waterfall breakdown (`MatchExplanation`). Never add silent post-hoc score overrides outside the documented Fellegi-Sunter + `cannot-link` + anti-chaining model.
4. **Public/synthetic test data only**: never commit private, proprietary, or real PII datasets into the repository, tests, docs, or benchmarks.

## Prerequisites

- **MSRV**: Rust `1.100+` (`rust-version = "1.100"` in [`Cargo.toml`](Cargo.toml)).
- **Tooling for full CI parity**: `rustfmt`, `clippy`, `wasm32-unknown-unknown` target, Go `1.24+`, and Python `3.12+` with `maturin`, `pytest`, `pyarrow`, `duckdb`.

## Local Verification Checklist

Run the checks enforced by [`.github/workflows/ci.yml`](.github/workflows/ci.yml) before opening a pull request:

```bash
# 1. Formatting (workspace + excluded Python and fuzz crates)
cargo fmt --all -- --check
cargo fmt --manifest-path crates/rmatch-py/Cargo.toml -- --check
cargo fmt --manifest-path fuzz/Cargo.toml -- --check

# 2. Clippy across workspace, no-default-features core, and Python bindings (warnings denied)
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked -p rmatch-core --no-default-features --all-targets -- -D warnings
PYO3_NO_PYTHON=1 cargo clippy --manifest-path crates/rmatch-py/Cargo.toml --locked --features pyo3/extension-module --all-targets -- -D warnings

# 3. License and advisory audit (deny.toml)
cargo deny check
cargo deny --manifest-path crates/rmatch-py/Cargo.toml check

# 4. Workspace tests, zero-mmap core, WASM, and rustdoc
cargo test --locked --workspace
cargo test --locked -p rmatch-core --no-default-features
cargo build --locked --release --target wasm32-unknown-unknown -p rmatch-wasm
cargo test --locked -p rmatch-wasm
RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --no-deps
```

When modifying Python or Go bindings, also run:

- **Python bindings**: `maturin develop --manifest-path crates/rmatch-py/Cargo.toml --locked` and `python -m pytest -v` inside `crates/rmatch-py`
- **Go SDK**: `go vet ./...` and `go test -v ./...` inside `bindings/go` (see [`docs/language-bindings.md`](docs/language-bindings.md))

## Pull Requests

Include targeted regression tests for edge cases affected by your change (empty inputs, multi-round external SNM merge, >128-partition spill, legacy `RMATCH01` re-serialization, `cannot-link` vetoes, swap columns, sparse JSONL schemas, Bearer auth, and hot-reload). Ensure all checks above pass without warnings.
