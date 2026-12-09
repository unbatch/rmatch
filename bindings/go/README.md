# `rmatch` Go SDK (`bindings/go`)

Self-contained idiomatic Go bindings over `rmatch_ffi` for sub-millisecond read-only entity matching over `RMATCH01` memory-mapped indexes, parallel batch queries, Waterfall explainability, and KZ/RU/Latin normalization and IIN/BIN validation.

- **Windows (`amd64`/`arm64`)**: `CGO_ENABLED=0` via `syscall.LazyDLL`, eager symbol verification, and lossless IEEE-754 `math.Float64bits` (`*_bits_json`) calls matching Unix CGo bit-for-bit.
- **Linux / macOS (`unix && cgo`)**: self-contained `cgo` `dlopen`/`dlsym` loader with zero external header path dependencies (compatible with external `go get`).
- **Unix without cgo (`unix && !cgo`)** and unsupported platforms: compile-time stubs returning descriptive errors.

## Quick Example

```go
package main

import (
	"fmt"
	"log"

	rmatch "github.com/unbatch/rmatch/bindings/go"
)

func main() {
	idx, err := rmatch.Open("entities.rmatch", rmatch.VerifyFull)
	if err != nil {
		log.Fatal(err)
	}
	defer idx.Close()

	idx.WarmHybrid()

	resp, err := idx.MatchGrouped(map[string]string{
		"name":  "Nurlan Akhmetov",
		"dob":   "1990-05-14",
		"phone": "87015551234",
		"city":  "Astana",
	}, 5, 0.5, true)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("evaluated=%d hits=%d\n", resp.CandidatesEvaluated, len(resp.Hits))
}
```

## Main Methods

| Method / Function | Purpose |
|---|---|
| `Open(path, mode)` / `OpenBytes(data, mode)` | Open `RMATCH01` from disk (`mmap`) or bytes (`VerifyStructural`, `VerifyFull`, `VerifyHeaderOnly`) |
| `Warm()` / `WarmHybrid()` | Prefault hot sections or hybrid fence/TF headers + `MADV_RANDOM` cold blobs |
| `Match(rec, topK, minProb)` / `MatchGrouped(rec, topK, minProb, groupByCluster)` | Single-record real-time match (`topK == 0` returns candidate count with empty hits) |
| `MatchBatch(recs, topK, minProb, groupByCluster)` | Parallel batch matching over a slice of query records |
| `TopClusters(limit, minSize)` | Largest clusters (`O(C log k)`) |
| `ExplainIDs(leftKey, rightKey)` / `ExplainRecords(recA, recB)` | Pairwise Waterfall breakdown against the loaded model and TF dictionary |
| `GetEntity(keyOrID)` / `GetCluster(clusterID)` / `Stats()` | Record, cluster, and index metadata lookups |
| `NormalizeText(mode, input)` / `ValidateIinBin(input)` | Stateless cross-script normalizer and mod-11 Kazakhstan IIN/BIN validator |

## Build & Test

```bash
cargo build --locked --release -p rmatch-ffi -p rmatch-cli
./target/release/rmatch build-index --input examples/entities_crm.csv --model examples/model_kz_entities.toml --out /tmp/entities.rmatch

cd bindings/go
RMATCH_FFI_LIB=../../target/release/librmatch_ffi.so \
RMATCH_TEST_INDEX=/tmp/entities.rmatch \
go test -v -race ./...
```

On Windows PowerShell (`CGO_ENABLED=0`):

```powershell
$env:CGO_ENABLED = "0"
$env:RMATCH_FFI_LIB = "..\..\target\release\rmatch_ffi.dll"
$env:RMATCH_TEST_INDEX = "$env:TEMP\entities.rmatch"
go vet ./...
go test -v ./...
```

## Documentation

[C-ABI Reference](https://github.com/unbatch/rmatch/blob/main/crates/rmatch-ffi/README.md) · [Language Bindings](https://github.com/unbatch/rmatch/blob/main/docs/language-bindings.md)
