//go:build windows && (amd64 || arm64)

package rmatch

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"unsafe"
)

const expectedABIVersion = 1

type windowsLib struct {
	dll *syscall.LazyDLL

	abiVersion     *syscall.LazyProc
	lastError      *syscall.LazyProc
	freeString     *syscall.LazyProc
	openPathProc   *syscall.LazyProc
	openBytesProc  *syscall.LazyProc
	closeProc      *syscall.LazyProc
	warmProc       *syscall.LazyProc
	warmHybridProc *syscall.LazyProc
	recordCountP   *syscall.LazyProc
	clusterCountP  *syscall.LazyProc
	statsJSONP     *syscall.LazyProc
	matchGroupedP  *syscall.LazyProc
	matchBatchP    *syscall.LazyProc
	topClustersP   *syscall.LazyProc
	explainIDsP    *syscall.LazyProc
	explainRecsP   *syscall.LazyProc
	getEntityP     *syscall.LazyProc
	getClusterP    *syscall.LazyProc
	normalizeTextP *syscall.LazyProc
	validateIinP   *syscall.LazyProc
}

var (
	defaultLibMu sync.Mutex
	defaultLib   ffiLib
)

func loadDefaultLib() (ffiLib, error) {
	defaultLibMu.Lock()
	defer defaultLibMu.Unlock()
	if defaultLib != nil {
		return defaultLib, nil
	}
	lib, err := loadLibrary(os.Getenv("RMATCH_FFI_LIB"))
	if err != nil {
		return nil, err
	}
	defaultLib = lib
	return lib, nil
}

// LoadLibrary explicitly loads a specific rmatch_ffi.dll shared library path.
func LoadLibrary(path string) error {
	lib, err := loadLibrary(path)
	if err != nil {
		return err
	}
	defaultLibMu.Lock()
	defaultLib = lib
	defaultLibMu.Unlock()
	return nil
}

func loadLibrary(explicitPath string) (ffiLib, error) {
	candidates := []string{}
	if explicitPath != "" {
		candidates = append(candidates, explicitPath)
	} else {
		candidates = append(candidates,
			"rmatch_ffi.dll",
			filepath.Join("..", "..", "target", "release", "rmatch_ffi.dll"),
			filepath.Join("..", "..", "target", "debug", "rmatch_ffi.dll"),
		)
	}

	var dll *syscall.LazyDLL
	var lastErr error
	for _, cand := range candidates {
		d := syscall.NewLazyDLL(cand)
		if err := d.Load(); err == nil {
			dll = d
			break
		} else {
			lastErr = err
		}
	}
	if dll == nil {
		return nil, fmt.Errorf("rmatch: failed to load rmatch_ffi.dll (set RMATCH_FFI_LIB): %w", lastErr)
	}

	l := &windowsLib{
		dll:            dll,
		abiVersion:     dll.NewProc("rmatch_abi_version"),
		lastError:      dll.NewProc("rmatch_last_error"),
		freeString:     dll.NewProc("rmatch_free_string"),
		openPathProc:   dll.NewProc("rmatch_index_open"),
		openBytesProc:  dll.NewProc("rmatch_index_open_bytes"),
		closeProc:      dll.NewProc("rmatch_index_close"),
		warmProc:       dll.NewProc("rmatch_index_warm"),
		warmHybridProc: dll.NewProc("rmatch_index_warm_hybrid"),
		recordCountP:   dll.NewProc("rmatch_index_record_count"),
		clusterCountP:  dll.NewProc("rmatch_index_cluster_count"),
		statsJSONP:     dll.NewProc("rmatch_index_stats_json"),
		matchGroupedP:  dll.NewProc("rmatch_index_match_grouped_bits_json"),
		matchBatchP:    dll.NewProc("rmatch_index_match_batch_bits_json"),
		topClustersP:   dll.NewProc("rmatch_index_top_clusters_json"),
		explainIDsP:    dll.NewProc("rmatch_index_explain_ids_json"),
		explainRecsP:   dll.NewProc("rmatch_index_explain_records_json"),
		getEntityP:     dll.NewProc("rmatch_index_get_entity_json"),
		getClusterP:    dll.NewProc("rmatch_index_get_cluster_json"),
		normalizeTextP: dll.NewProc("rmatch_normalize_text"),
		validateIinP:   dll.NewProc("rmatch_validate_iin_bin"),
	}
	procs := []*syscall.LazyProc{
		l.abiVersion,
		l.lastError,
		l.freeString,
		l.openPathProc,
		l.openBytesProc,
		l.closeProc,
		l.warmProc,
		l.warmHybridProc,
		l.recordCountP,
		l.clusterCountP,
		l.statsJSONP,
		l.matchGroupedP,
		l.matchBatchP,
		l.topClustersP,
		l.explainIDsP,
		l.explainRecsP,
		l.getEntityP,
		l.getClusterP,
		l.normalizeTextP,
		l.validateIinP,
	}
	for _, p := range procs {
		if err := p.Find(); err != nil {
			return nil, fmt.Errorf("rmatch: missing symbol %s in rmatch_ffi.dll: %w", p.Name, err)
		}
	}
	ver, _, _ := l.abiVersion.Call()
	if uint32(ver) != expectedABIVersion {
		return nil, fmt.Errorf("rmatch: ABI version mismatch (got %d, want %d)", uint32(ver), expectedABIVersion)
	}
	return l, nil
}

func cStringBytes(s string) ([]byte, error) {
	if strings.IndexByte(s, 0) >= 0 {
		return nil, errors.New("rmatch: string contains interior NUL byte")
	}
	b := make([]byte, len(s)+1)
	copy(b, s)
	return b, nil
}

func goStringFromPtr(p uintptr) string {
	if p == 0 {
		return ""
	}
	// p points to memory allocated by Rust (outside Go's GC heap).
	base := *(*unsafe.Pointer)(unsafe.Pointer(&p))
	length := 0
	for *(*byte)(unsafe.Add(base, length)) != 0 {
		length++
	}
	if length == 0 {
		return ""
	}
	return string(unsafe.Slice((*byte)(base), length))
}

func (l *windowsLib) errString(fallback string) error {
	p, _, _ := l.lastError.Call()
	if p == 0 {
		return errors.New(fallback)
	}
	return errors.New(goStringFromPtr(p))
}

func (l *windowsLib) takeOwnedString(p uintptr, fallback string) (string, error) {
	if p == 0 {
		return "", l.errString(fallback)
	}
	defer l.freeString.Call(p)
	return goStringFromPtr(p), nil
}

func (l *windowsLib) openPath(path string, verify VerifyMode) (uintptr, error) {
	cb, err := cStringBytes(path)
	if err != nil {
		return 0, err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	h, _, _ := l.openPathProc.Call(uintptr(unsafe.Pointer(&cb[0])), uintptr(verify))
	runtime.KeepAlive(cb)
	if h == 0 {
		return 0, l.errString("rmatch_index_open failed")
	}
	return h, nil
}

func (l *windowsLib) openBytes(data []byte, verify VerifyMode) (uintptr, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if len(data) == 0 {
		return 0, errors.New("rmatch: empty RMATCH01 buffer")
	}
	h, _, _ := l.openBytesProc.Call(uintptr(unsafe.Pointer(&data[0])), uintptr(len(data)), uintptr(verify))
	runtime.KeepAlive(data)
	if h == 0 {
		return 0, l.errString("rmatch_index_open_bytes failed")
	}
	return h, nil
}

func (l *windowsLib) close(handle uintptr) {
	l.closeProc.Call(handle)
}

func (l *windowsLib) warm(handle uintptr) {
	l.warmProc.Call(handle)
}

func (l *windowsLib) warmHybrid(handle uintptr) {
	l.warmHybridProc.Call(handle)
}

func (l *windowsLib) recordCount(handle uintptr) uint32 {
	r, _, _ := l.recordCountP.Call(handle)
	return uint32(r)
}

func (l *windowsLib) clusterCount(handle uintptr) uint32 {
	r, _, _ := l.clusterCountP.Call(handle)
	return uint32(r)
}

func (l *windowsLib) statsJSON(handle uintptr) (string, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	p, _, _ := l.statsJSONP.Call(handle)
	return l.takeOwnedString(p, "rmatch_index_stats_json failed")
}

func (l *windowsLib) matchGroupedJSON(handle uintptr, queryJSON string, topK uint32, minProb float64, groupByCluster bool) (string, error) {
	if math.IsNaN(minProb) || math.IsInf(minProb, 0) {
		return "", errors.New("rmatch: minProb must be finite")
	}
	cb, err := cStringBytes(queryJSON)
	if err != nil {
		return "", err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var grp uintptr
	if groupByCluster {
		grp = 1
	}
	// Lossless IEEE-754 f64 bits passed in a 64-bit integer register: exact parity with Unix CGo and 100% immune to XMM ABI drift.
	bits := uintptr(math.Float64bits(minProb))
	p, _, _ := l.matchGroupedP.Call(handle, uintptr(unsafe.Pointer(&cb[0])), uintptr(topK), bits, grp)
	runtime.KeepAlive(cb)
	return l.takeOwnedString(p, "rmatch_index_match_grouped_bits_json failed")
}

func (l *windowsLib) matchBatchJSON(handle uintptr, queriesJSON string, topK uint32, minProb float64, groupByCluster bool) (string, error) {
	if math.IsNaN(minProb) || math.IsInf(minProb, 0) {
		return "", errors.New("rmatch: minProb must be finite")
	}
	cb, err := cStringBytes(queriesJSON)
	if err != nil {
		return "", err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var grp uintptr
	if groupByCluster {
		grp = 1
	}
	bits := uintptr(math.Float64bits(minProb))
	p, _, _ := l.matchBatchP.Call(handle, uintptr(unsafe.Pointer(&cb[0])), uintptr(topK), bits, grp)
	runtime.KeepAlive(cb)
	return l.takeOwnedString(p, "rmatch_index_match_batch_bits_json failed")
}

func (l *windowsLib) topClustersJSON(handle uintptr, limit, minSize uint32) (string, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	p, _, _ := l.topClustersP.Call(handle, uintptr(limit), uintptr(minSize))
	return l.takeOwnedString(p, "rmatch_index_top_clusters_json failed")
}

func (l *windowsLib) explainIDsJSON(handle uintptr, leftKey, rightKey string) (string, error) {
	lb, err := cStringBytes(leftKey)
	if err != nil {
		return "", err
	}
	rb, err := cStringBytes(rightKey)
	if err != nil {
		return "", err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	p, _, _ := l.explainIDsP.Call(handle, uintptr(unsafe.Pointer(&lb[0])), uintptr(unsafe.Pointer(&rb[0])))
	runtime.KeepAlive(lb)
	runtime.KeepAlive(rb)
	return l.takeOwnedString(p, "rmatch_index_explain_ids_json failed")
}

func (l *windowsLib) explainRecordsJSON(handle uintptr, recAJSON, recBJSON string) (string, error) {
	ab, err := cStringBytes(recAJSON)
	if err != nil {
		return "", err
	}
	bb, err := cStringBytes(recBJSON)
	if err != nil {
		return "", err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	p, _, _ := l.explainRecsP.Call(handle, uintptr(unsafe.Pointer(&ab[0])), uintptr(unsafe.Pointer(&bb[0])))
	runtime.KeepAlive(ab)
	runtime.KeepAlive(bb)
	return l.takeOwnedString(p, "rmatch_index_explain_records_json failed")
}

func (l *windowsLib) getEntityJSON(handle uintptr, keyOrID string) (string, error) {
	kb, err := cStringBytes(keyOrID)
	if err != nil {
		return "", err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	p, _, _ := l.getEntityP.Call(handle, uintptr(unsafe.Pointer(&kb[0])))
	runtime.KeepAlive(kb)
	return l.takeOwnedString(p, "rmatch_index_get_entity_json failed")
}

func (l *windowsLib) getClusterJSON(handle uintptr, clusterID uint32) (string, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	p, _, _ := l.getClusterP.Call(handle, uintptr(clusterID))
	return l.takeOwnedString(p, "rmatch_index_get_cluster_json failed")
}

func (l *windowsLib) normalizeText(mode, input string) (string, error) {
	mb, err := cStringBytes(mode)
	if err != nil {
		return "", err
	}
	ib, err := cStringBytes(input)
	if err != nil {
		return "", err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	p, _, _ := l.normalizeTextP.Call(uintptr(unsafe.Pointer(&mb[0])), uintptr(unsafe.Pointer(&ib[0])))
	runtime.KeepAlive(mb)
	runtime.KeepAlive(ib)
	return l.takeOwnedString(p, "rmatch_normalize_text failed")
}

func (l *windowsLib) validateIinBin(input string) (string, error) {
	ib, err := cStringBytes(input)
	if err != nil {
		return "", err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	p, _, _ := l.validateIinP.Call(uintptr(unsafe.Pointer(&ib[0])))
	runtime.KeepAlive(ib)
	return l.takeOwnedString(p, "rmatch_validate_iin_bin failed")
}
