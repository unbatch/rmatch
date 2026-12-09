//go:build !unix && !(windows && (amd64 || arm64))

package rmatch

import "errors"

func loadDefaultLib() (ffiLib, error) {
	return nil, errors.New("rmatch: unsupported platform for native FFI loader")
}

func LoadLibrary(_ string) error {
	return errors.New("rmatch: unsupported platform for native FFI loader")
}
