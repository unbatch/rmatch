//go:build unix && cgo

package rmatch

/*
#cgo linux LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct RmatchIndexHandle RmatchIndexHandle;

typedef uint32_t (*fn_abi_version)(void);
typedef const char* (*fn_last_error)(void);
typedef void (*fn_free_string)(char*);
typedef RmatchIndexHandle* (*fn_open)(const char*, uint32_t);
typedef RmatchIndexHandle* (*fn_open_bytes)(const uint8_t*, size_t, uint32_t);
typedef void (*fn_close)(RmatchIndexHandle*);
typedef void (*fn_warm)(const RmatchIndexHandle*);
typedef uint32_t (*fn_record_count)(const RmatchIndexHandle*);
typedef uint32_t (*fn_cluster_count)(const RmatchIndexHandle*);
typedef char* (*fn_stats_json)(const RmatchIndexHandle*);
typedef char* (*fn_match_grouped_json)(const RmatchIndexHandle*, const char*, uint32_t, double, uint32_t);
typedef char* (*fn_match_batch_json)(const RmatchIndexHandle*, const char*, uint32_t, double, uint32_t);
typedef char* (*fn_top_clusters_json)(const RmatchIndexHandle*, uint32_t, uint32_t);
typedef char* (*fn_explain_ids)(const RmatchIndexHandle*, const char*, const char*);
typedef char* (*fn_explain_records)(const RmatchIndexHandle*, const char*, const char*);
typedef char* (*fn_get_entity)(const RmatchIndexHandle*, const char*);
typedef char* (*fn_get_cluster)(const RmatchIndexHandle*, uint32_t);
typedef char* (*fn_normalize)(const char*, const char*);
typedef char* (*fn_validate_iin)(const char*);

static uint32_t call_abi_version(void* f) { return ((fn_abi_version)f)(); }
static const char* call_last_error(void* f) { return ((fn_last_error)f)(); }
static void call_free_string(void* f, char* s) { ((fn_free_string)f)(s); }
static uintptr_t call_open(void* f, const char* p, uint32_t m) { return (uintptr_t)((fn_open)f)(p, m); }
static uintptr_t call_open_bytes(void* f, const uint8_t* d, size_t n, uint32_t m) { return (uintptr_t)((fn_open_bytes)f)(d, n, m); }
static void call_close(void* f, uintptr_t h) { ((fn_close)f)((RmatchIndexHandle*)h); }
static void call_warm(void* f, uintptr_t h) { ((fn_warm)f)((const RmatchIndexHandle*)h); }
static uint32_t call_record_count(void* f, uintptr_t h) { return ((fn_record_count)f)((const RmatchIndexHandle*)h); }
static uint32_t call_cluster_count(void* f, uintptr_t h) { return ((fn_cluster_count)f)((const RmatchIndexHandle*)h); }
static char* call_stats_json(void* f, uintptr_t h) { return ((fn_stats_json)f)((const RmatchIndexHandle*)h); }
static char* call_match_grouped_json(void* f, uintptr_t h, const char* q, uint32_t k, double p, uint32_t g) { return ((fn_match_grouped_json)f)((const RmatchIndexHandle*)h, q, k, p, g); }
static char* call_match_batch_json(void* f, uintptr_t h, const char* q, uint32_t k, double p, uint32_t g) { return ((fn_match_batch_json)f)((const RmatchIndexHandle*)h, q, k, p, g); }
static char* call_top_clusters_json(void* f, uintptr_t h, uint32_t lim, uint32_t ms) { return ((fn_top_clusters_json)f)((const RmatchIndexHandle*)h, lim, ms); }
static char* call_explain_ids(void* f, uintptr_t h, const char* l, const char* r) { return ((fn_explain_ids)f)((const RmatchIndexHandle*)h, l, r); }
static char* call_explain_records(void* f, uintptr_t h, const char* a, const char* b) { return ((fn_explain_records)f)((const RmatchIndexHandle*)h, a, b); }
static char* call_get_entity(void* f, uintptr_t h, const char* k) { return ((fn_get_entity)f)((const RmatchIndexHandle*)h, k); }
static char* call_get_cluster(void* f, uintptr_t h, uint32_t c) { return ((fn_get_cluster)f)((const RmatchIndexHandle*)h, c); }
static char* call_normalize(void* f, const char* m, const char* i) { return ((fn_normalize)f)(m, i); }
static char* call_validate_iin(void* f, const char* i) { return ((fn_validate_iin)f)(i); }
*/
import "C"

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"unsafe"
)

const expectedABIVersion = 1

type unixLib struct {
	dl             unsafe.Pointer
	abiVersion     unsafe.Pointer
	lastError      unsafe.Pointer
	freeString     unsafe.Pointer
	openPathProc   unsafe.Pointer
	openBytesProc  unsafe.Pointer
	closeProc      unsafe.Pointer
	warmProc       unsafe.Pointer
	warmHybridProc unsafe.Pointer
	recordCountP   unsafe.Pointer
	clusterCountP  unsafe.Pointer
	statsJSONP     unsafe.Pointer
	matchGroupedP  unsafe.Pointer
	matchBatchP    unsafe.Pointer
	topClustersP   unsafe.Pointer
	explainIDsP    unsafe.Pointer
	explainRecsP   unsafe.Pointer
	getEntityP     unsafe.Pointer
	getClusterP    unsafe.Pointer
	normalizeTextP unsafe.Pointer
	validateIinP   unsafe.Pointer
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

// LoadLibrary explicitly loads a specific librmatch_ffi shared library path.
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

func checkedCString(s string) (*C.char, error) {
	if strings.IndexByte(s, 0) >= 0 {
		return nil, errors.New("rmatch: string contains interior NUL byte")
	}
	return C.CString(s), nil
}

func loadLibrary(explicitPath string) (ffiLib, error) {
	libName := "librmatch_ffi.so"
	if runtime.GOOS == "darwin" {
		libName = "librmatch_ffi.dylib"
	}
	candidates := []string{}
	if explicitPath != "" {
		candidates = append(candidates, explicitPath)
	} else {
		candidates = append(candidates,
			libName,
			filepath.Join("..", "..", "target", "release", libName),
			filepath.Join("..", "..", "target", "debug", libName),
		)
	}
	var dl unsafe.Pointer
	var lastDlErr string
	func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		for _, c := range candidates {
			if strings.IndexByte(c, 0) >= 0 {
				lastDlErr = "library path contains interior NUL byte"
				continue
			}
			cs := C.CString(c)
			h := C.dlopen(cs, C.RTLD_NOW|C.RTLD_LOCAL)
			C.free(unsafe.Pointer(cs))
			if h != nil {
				dl = h
				return
			}
			if e := C.dlerror(); e != nil {
				lastDlErr = C.GoString(e)
			}
		}
	}()
	if dl == nil {
		if lastDlErr != "" {
			return nil, fmt.Errorf("rmatch: failed to dlopen %s (set RMATCH_FFI_LIB): %s", libName, lastDlErr)
		}
		return nil, fmt.Errorf("rmatch: failed to dlopen %s (set RMATCH_FFI_LIB)", libName)
	}
	sym := func(name string) (unsafe.Pointer, error) {
		cs := C.CString(name)
		defer C.free(unsafe.Pointer(cs))
		p := C.dlsym(dl, cs)
		if p == nil {
			return nil, fmt.Errorf("rmatch: missing symbol %s", name)
		}
		return p, nil
	}
	l := &unixLib{dl: dl}
	var err error
	load := func(dst *unsafe.Pointer, name string) {
		if err == nil {
			*dst, err = sym(name)
		}
	}
	load(&l.abiVersion, "rmatch_abi_version")
	load(&l.lastError, "rmatch_last_error")
	load(&l.freeString, "rmatch_free_string")
	load(&l.openPathProc, "rmatch_index_open")
	load(&l.openBytesProc, "rmatch_index_open_bytes")
	load(&l.closeProc, "rmatch_index_close")
	load(&l.warmProc, "rmatch_index_warm")
	load(&l.warmHybridProc, "rmatch_index_warm_hybrid")
	load(&l.recordCountP, "rmatch_index_record_count")
	load(&l.clusterCountP, "rmatch_index_cluster_count")
	load(&l.statsJSONP, "rmatch_index_stats_json")
	load(&l.matchGroupedP, "rmatch_index_match_grouped_json")
	load(&l.matchBatchP, "rmatch_index_match_batch_json")
	load(&l.topClustersP, "rmatch_index_top_clusters_json")
	load(&l.explainIDsP, "rmatch_index_explain_ids_json")
	load(&l.explainRecsP, "rmatch_index_explain_records_json")
	load(&l.getEntityP, "rmatch_index_get_entity_json")
	load(&l.getClusterP, "rmatch_index_get_cluster_json")
	load(&l.normalizeTextP, "rmatch_normalize_text")
	load(&l.validateIinP, "rmatch_validate_iin_bin")
	if err != nil {
		C.dlclose(dl)
		return nil, err
	}

	if v := uint32(C.call_abi_version(l.abiVersion)); v != expectedABIVersion {
		C.dlclose(dl)
		return nil, fmt.Errorf("rmatch: ABI version mismatch (got %d, want %d)", v, expectedABIVersion)
	}
	return l, nil
}

func (l *unixLib) takeStr(p *C.char, fallback string) (string, error) {
	if p == nil {
		ep := C.call_last_error(l.lastError)
		if ep != nil {
			return "", errors.New(C.GoString(ep))
		}
		return "", errors.New(fallback)
	}
	defer C.call_free_string(l.freeString, p)
	return C.GoString(p), nil
}

func (l *unixLib) openPath(path string, verify VerifyMode) (uintptr, error) {
	cs, err := checkedCString(path)
	if err != nil {
		return 0, err
	}
	defer C.free(unsafe.Pointer(cs))
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	h := uintptr(C.call_open(l.openPathProc, cs, C.uint32_t(verify)))
	if h == 0 {
		ep := C.call_last_error(l.lastError)
		if ep != nil {
			return 0, errors.New(C.GoString(ep))
		}
		return 0, errors.New("rmatch_index_open failed")
	}
	return h, nil
}

func (l *unixLib) openBytes(data []byte, verify VerifyMode) (uintptr, error) {
	if len(data) == 0 {
		return 0, errors.New("empty RMATCH01 buffer")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	h := uintptr(C.call_open_bytes(l.openBytesProc, (*C.uint8_t)(unsafe.Pointer(&data[0])), C.size_t(len(data)), C.uint32_t(verify)))
	runtime.KeepAlive(data)
	if h == 0 {
		ep := C.call_last_error(l.lastError)
		if ep != nil {
			return 0, errors.New(C.GoString(ep))
		}
		return 0, errors.New("rmatch_index_open_bytes failed")
	}
	return h, nil
}

func (l *unixLib) close(handle uintptr) {
	C.call_close(l.closeProc, C.uintptr_t(handle))
}

func (l *unixLib) warm(handle uintptr) {
	C.call_warm(l.warmProc, C.uintptr_t(handle))
}

func (l *unixLib) warmHybrid(handle uintptr) {
	C.call_warm(l.warmHybridProc, C.uintptr_t(handle))
}

func (l *unixLib) recordCount(handle uintptr) uint32 {
	return uint32(C.call_record_count(l.recordCountP, C.uintptr_t(handle)))
}

func (l *unixLib) clusterCount(handle uintptr) uint32 {
	return uint32(C.call_cluster_count(l.clusterCountP, C.uintptr_t(handle)))
}

func (l *unixLib) statsJSON(handle uintptr) (string, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	return l.takeStr(C.call_stats_json(l.statsJSONP, C.uintptr_t(handle)), "stats failed")
}

func (l *unixLib) matchGroupedJSON(handle uintptr, queryJSON string, topK uint32, minProb float64, groupByCluster bool) (string, error) {
	cq, err := checkedCString(queryJSON)
	if err != nil {
		return "", err
	}
	defer C.free(unsafe.Pointer(cq))
	var grp C.uint32_t
	if groupByCluster {
		grp = 1
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	return l.takeStr(C.call_match_grouped_json(l.matchGroupedP, C.uintptr_t(handle), cq, C.uint32_t(topK), C.double(minProb), grp), "match failed")
}

func (l *unixLib) matchBatchJSON(handle uintptr, queriesJSON string, topK uint32, minProb float64, groupByCluster bool) (string, error) {
	cq, err := checkedCString(queriesJSON)
	if err != nil {
		return "", err
	}
	defer C.free(unsafe.Pointer(cq))
	var grp C.uint32_t
	if groupByCluster {
		grp = 1
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	return l.takeStr(C.call_match_batch_json(l.matchBatchP, C.uintptr_t(handle), cq, C.uint32_t(topK), C.double(minProb), grp), "match_batch failed")
}

func (l *unixLib) topClustersJSON(handle uintptr, limit, minSize uint32) (string, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	return l.takeStr(C.call_top_clusters_json(l.topClustersP, C.uintptr_t(handle), C.uint32_t(limit), C.uint32_t(minSize)), "top_clusters failed")
}

func (l *unixLib) explainIDsJSON(handle uintptr, leftKey, rightKey string) (string, error) {
	cl, err := checkedCString(leftKey)
	if err != nil {
		return "", err
	}
	defer C.free(unsafe.Pointer(cl))
	cr, err := checkedCString(rightKey)
	if err != nil {
		return "", err
	}
	defer C.free(unsafe.Pointer(cr))
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	return l.takeStr(C.call_explain_ids(l.explainIDsP, C.uintptr_t(handle), cl, cr), "explain failed")
}

func (l *unixLib) explainRecordsJSON(handle uintptr, recAJSON, recBJSON string) (string, error) {
	ca, err := checkedCString(recAJSON)
	if err != nil {
		return "", err
	}
	defer C.free(unsafe.Pointer(ca))
	cb, err := checkedCString(recBJSON)
	if err != nil {
		return "", err
	}
	defer C.free(unsafe.Pointer(cb))
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	return l.takeStr(C.call_explain_records(l.explainRecsP, C.uintptr_t(handle), ca, cb), "explain_records failed")
}

func (l *unixLib) getEntityJSON(handle uintptr, keyOrID string) (string, error) {
	ck, err := checkedCString(keyOrID)
	if err != nil {
		return "", err
	}
	defer C.free(unsafe.Pointer(ck))
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	return l.takeStr(C.call_get_entity(l.getEntityP, C.uintptr_t(handle), ck), "get_entity failed")
}

func (l *unixLib) getClusterJSON(handle uintptr, clusterID uint32) (string, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	return l.takeStr(C.call_get_cluster(l.getClusterP, C.uintptr_t(handle), C.uint32_t(clusterID)), "get_cluster failed")
}

func (l *unixLib) normalizeText(mode, input string) (string, error) {
	cm, err := checkedCString(mode)
	if err != nil {
		return "", err
	}
	defer C.free(unsafe.Pointer(cm))
	ci, err := checkedCString(input)
	if err != nil {
		return "", err
	}
	defer C.free(unsafe.Pointer(ci))
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	return l.takeStr(C.call_normalize(l.normalizeTextP, cm, ci), "normalize failed")
}

func (l *unixLib) validateIinBin(input string) (string, error) {
	ci, err := checkedCString(input)
	if err != nil {
		return "", err
	}
	defer C.free(unsafe.Pointer(ci))
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	return l.takeStr(C.call_validate_iin(l.validateIinP, ci), "validate_iin_bin failed")
}
