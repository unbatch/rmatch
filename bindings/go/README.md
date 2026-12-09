# rmatch Go SDK (`bindings/go`)

Self-contained idiomatic Go bindings over `rmatch_ffi` for sub-millisecond read-only entity matching over `RMATCH01` memory-mapped indexes, Waterfall explainability, and KZ/RU/Lat normalization / IIN-BIN validation.

- **Windows (`amd64`/`arm64`)**: `CGO_ENABLED=0` via `syscall.LazyDLL` + eager symbol verification + pure-integer `rmatch_index_match_ppm_json` ABI.
- **Linux / macOS (`unix && cgo`)**: self-contained `cgo` `dlopen`/`dlsym` loader with zero external header path dependencies (compatible with external `go get`).
- **Unix without cgo (`unix && !cgo`)** and unsupported platforms: clean compile-time stubs returning descriptive errors.

## Usage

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

	resp, err := idx.Match(map[string]string{
		"name":  "Nurlan Akhmetov",
		"dob":   "1990-05-14",
		"phone": "87015551234",
		"city":  "Astana",
	}, 5, 0.5)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("evaluated=%d hits=%d\n", resp.CandidatesEvaluated, len(resp.Hits))
}
```

## Build & Test

```bash
cargo build --locked --release -p rmatch-ffi -p rmatch-cli
./target/release/rmatch build-index --input examples/entities_crm.csv --model examples/model_kz_entities.toml --out /tmp/entities.rmatch

cd bindings/go
RMATCH_FFI_LIB=../../target/release/librmatch_ffi.so \
RMATCH_TEST_INDEX=/tmp/entities.rmatch \
go test -v ./...
```

## License

Apache-2.0 ([LICENSE](LICENSE))
