//go:build unix && !cgo

package rmatch

import "errors"

func loadDefaultLib() (ffiLib, error) {
	return nil, errors.New("rmatch: Unix Go bindings require CGO_ENABLED=1")
}

func LoadLibrary(_ string) error {
	return errors.New("rmatch: Unix Go bindings require CGO_ENABLED=1")
}
