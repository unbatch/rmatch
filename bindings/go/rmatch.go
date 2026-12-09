// Package rmatch provides idiomatic Go bindings over the flat rmatch_ffi C-ABI
// for sub-millisecond read-only entity matching over RMATCH01 mmap indexes,
// Waterfall explainability, and KZ/RU/Lat normalization / IIN-BIN validation.
package rmatch

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sync"
)

// VerifyMode controls RMATCH01 integrity verification on open.
type VerifyMode uint32

const (
	VerifyStructural VerifyMode = 0
	VerifyFull       VerifyMode = 1
	VerifyHeaderOnly VerifyMode = 2
)

// WaterfallStep represents one Fellegi-Sunter field comparison step.
type WaterfallStep struct {
	Comparison         string   `json:"comparison"`
	Column             string   `json:"column"`
	LeftValue          string   `json:"left_value"`
	RightValue         string   `json:"right_value"`
	LevelLabel         string   `json:"level_label"`
	Similarity         *float64 `json:"similarity"`
	IsNull             bool     `json:"is_null"`
	M                  float64  `json:"m"`
	U                  float64  `json:"u"`
	TfValue            *float64 `json:"tf_value"`
	TfAdjustmentLog2   float64  `json:"tf_adjustment_log2"`
	BayesFactorLog2    float64  `json:"bayes_factor_log2"`
	CumulativeLog2Odds float64  `json:"cumulative_log2_odds"`
	Vetoed             bool     `json:"vetoed"`
}

// MatchExplanation is a complete per-field Waterfall breakdown.
type MatchExplanation struct {
	LeftID           string          `json:"left_id"`
	RightID          string          `json:"right_id"`
	PriorLambda      float64         `json:"prior_lambda"`
	PriorLog2Odds    float64         `json:"prior_log2_odds"`
	Steps            []WaterfallStep `json:"steps"`
	MatchWeight      float64         `json:"match_weight"`
	MatchProbability float64         `json:"match_probability"`
	Decision         string          `json:"decision"`
	VetoReason       *string         `json:"veto_reason"`
}

// MatchHit represents one ranked entity match candidate.
type MatchHit struct {
	RecordID          uint32            `json:"record_id"`
	RecordKey         string            `json:"record_key"`
	Source            string            `json:"source"`
	ClusterID         uint32            `json:"cluster_id"`
	ClusterSize       int               `json:"cluster_size"`
	ClusterConfidence float32           `json:"cluster_confidence"`
	MatchWeight       float64           `json:"match_weight"`
	MatchProbability  float64           `json:"match_probability"`
	Decision          string            `json:"decision"`
	Attributes        map[string]string `json:"attributes"`
	Explanation       MatchExplanation  `json:"explanation"`
}

// MatchResponse is returned by Index.Match.
type MatchResponse struct {
	CandidatesEvaluated int        `json:"candidates_evaluated"`
	Hits                []MatchHit `json:"hits"`
}

// EntityRecordView describes one indexed entity record.
type EntityRecordView struct {
	RecordID          uint32            `json:"record_id"`
	RecordKey         string            `json:"record_key"`
	Source            string            `json:"source"`
	ClusterID         uint32            `json:"cluster_id"`
	ClusterSize       int               `json:"cluster_size"`
	ClusterConfidence float32           `json:"cluster_confidence"`
	Attributes        map[string]string `json:"attributes"`
}

// ClusterView describes a resolved entity cluster and all its members.
type ClusterView struct {
	ClusterID  uint32             `json:"cluster_id"`
	Size       int                `json:"size"`
	Confidence float32            `json:"confidence"`
	Members    []EntityRecordView `json:"members"`
}

// IinBinInfo holds metadata extracted from a valid Kazakhstan 12-digit IIN/BIN.
type IinBinInfo struct {
	Normalized string  `json:"normalized"`
	Kind       string  `json:"kind"`
	BirthDate  *string `json:"birth_date"`
	Gender     *string `json:"gender"`
}

// IinBinValidation is returned by ValidateIinBin.
type IinBinValidation struct {
	Valid bool        `json:"valid"`
	Info  *IinBinInfo `json:"info"`
}

type ffiLib interface {
	openPath(path string, verify VerifyMode) (uintptr, error)
	openBytes(data []byte, verify VerifyMode) (uintptr, error)
	close(handle uintptr)
	warm(handle uintptr)
	warmHybrid(handle uintptr)
	recordCount(handle uintptr) uint32
	clusterCount(handle uintptr) uint32
	statsJSON(handle uintptr) (string, error)
	matchGroupedJSON(handle uintptr, queryJSON string, topK uint32, minProb float64, groupByCluster bool) (string, error)
	matchBatchJSON(handle uintptr, queriesJSON string, topK uint32, minProb float64, groupByCluster bool) (string, error)
	topClustersJSON(handle uintptr, limit, minSize uint32) (string, error)
	explainIDsJSON(handle uintptr, leftKey, rightKey string) (string, error)
	explainRecordsJSON(handle uintptr, recAJSON, recBJSON string) (string, error)
	getEntityJSON(handle uintptr, keyOrID string) (string, error)
	getClusterJSON(handle uintptr, clusterID uint32) (string, error)
	normalizeText(mode, input string) (string, error)
	validateIinBin(input string) (string, error)
}

// Index is a thread-safe handle to a read-only zero-copy RMATCH01 index.
type Index struct {
	mu     sync.RWMutex
	lib    ffiLib
	handle uintptr
}

// Open maps an RMATCH01 file on disk using the specified VerifyMode.
func Open(path string, verify VerifyMode) (*Index, error) {
	lib, err := loadDefaultLib()
	if err != nil {
		return nil, err
	}
	h, err := lib.openPath(path, verify)
	if err != nil {
		return nil, err
	}
	return &Index{lib: lib, handle: h}, nil
}

// OpenBytes opens an RMATCH01 index from an in-memory byte slice.
func OpenBytes(data []byte, verify VerifyMode) (*Index, error) {
	lib, err := loadDefaultLib()
	if err != nil {
		return nil, err
	}
	h, err := lib.openBytes(data, verify)
	if err != nil {
		return nil, err
	}
	return &Index{lib: lib, handle: h}, nil
}

// Close releases the underlying native RMATCH01 handle and memory mapping.
func (idx *Index) Close() error {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	if idx.handle != 0 {
		idx.lib.close(idx.handle)
		idx.handle = 0
	}
	return nil
}

// RecordCount returns the number of indexed source records.
func (idx *Index) RecordCount() uint32 {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	if idx.handle == 0 {
		return 0
	}
	return idx.lib.recordCount(idx.handle)
}

// ClusterCount returns the number of resolved entity clusters.
func (idx *Index) ClusterCount() uint32 {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	if idx.handle == 0 {
		return 0
	}
	return idx.lib.clusterCount(idx.handle)
}

// StatsJSON returns raw JSON provenance and model statistics.
func (idx *Index) StatsJSON() (string, error) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	if idx.handle == 0 {
		return "", errors.New("rmatch: index is closed")
	}
	return idx.lib.statsJSON(idx.handle)
}

// Warm prefaults all pages of the memory-mapped index into the OS page cache.
func (idx *Index) Warm() error {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	if idx.handle == 0 {
		return errors.New("rmatch: index is closed")
	}
	idx.lib.warm(idx.handle)
	return nil
}

// WarmHybrid prefaults hot blocking/TF/cluster sections while advising MADV_RANDOM on cold payload sections.
func (idx *Index) WarmHybrid() error {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	if idx.handle == 0 {
		return errors.New("rmatch: index is closed")
	}
	idx.lib.warmHybrid(idx.handle)
	return nil
}

// Match runs real-time Fellegi-Sunter matching with Waterfall explainability.
func (idx *Index) Match(record map[string]string, topK uint32, minProb float64) (*MatchResponse, error) {
	return idx.MatchGrouped(record, topK, minProb, false)
}

// MatchGrouped runs real-time Fellegi-Sunter matching with optional cluster-level deduplication of hits.
func (idx *Index) MatchGrouped(record map[string]string, topK uint32, minProb float64, groupByCluster bool) (*MatchResponse, error) {
	if math.IsNaN(minProb) || math.IsInf(minProb, 0) {
		return nil, errors.New("rmatch: minProb must be finite")
	}
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	if idx.handle == 0 {
		return nil, errors.New("rmatch: index is closed")
	}
	queryJSON := "{}"
	if record != nil {
		qBytes, err := json.Marshal(record)
		if err != nil {
			return nil, fmt.Errorf("rmatch: marshal query: %w", err)
		}
		queryJSON = string(qBytes)
	}
	if topK > 10_000 {
		topK = 10_000
	}
	raw, err := idx.lib.matchGroupedJSON(idx.handle, queryJSON, topK, minProb, groupByCluster)
	if err != nil {
		return nil, err
	}
	var resp MatchResponse
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return nil, fmt.Errorf("rmatch: unmarshal match response: %w", err)
	}
	return &resp, nil
}

// MatchBatch scores a slice of query records in parallel across CPU cores inside Rust.
func (idx *Index) MatchBatch(records []map[string]string, topK uint32, minProb float64, groupByCluster bool) ([]MatchResponse, error) {
	if math.IsNaN(minProb) || math.IsInf(minProb, 0) {
		return nil, errors.New("rmatch: minProb must be finite")
	}
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	if idx.handle == 0 {
		return nil, errors.New("rmatch: index is closed")
	}
	sanitized := make([]map[string]string, len(records))
	for i, r := range records {
		if r == nil {
			sanitized[i] = map[string]string{}
		} else {
			sanitized[i] = r
		}
	}
	qBytes, err := json.Marshal(sanitized)
	if err != nil {
		return nil, fmt.Errorf("rmatch: marshal batch queries: %w", err)
	}
	if topK > 10_000 {
		topK = 10_000
	}
	raw, err := idx.lib.matchBatchJSON(idx.handle, string(qBytes), topK, minProb, groupByCluster)
	if err != nil {
		return nil, err
	}
	var resp []MatchResponse
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return nil, fmt.Errorf("rmatch: unmarshal batch match response: %w", err)
	}
	return resp, nil
}

// TopClusters returns the largest resolved entity clusters (each having at least minSize members).
func (idx *Index) TopClusters(limit, minSize uint32) ([]ClusterView, error) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	if idx.handle == 0 {
		return nil, errors.New("rmatch: index is closed")
	}
	if limit > 10_000 {
		limit = 10_000
	}
	if minSize == 0 {
		minSize = 1
	}
	raw, err := idx.lib.topClustersJSON(idx.handle, limit, minSize)
	if err != nil {
		return nil, err
	}
	var clusters []ClusterView
	if err := json.Unmarshal([]byte(raw), &clusters); err != nil {
		return nil, fmt.Errorf("rmatch: unmarshal top clusters: %w", err)
	}
	return clusters, nil
}

// ExplainIDs returns the Waterfall explanation between two indexed record keys.
func (idx *Index) ExplainIDs(leftKey, rightKey string) (*MatchExplanation, error) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	if idx.handle == 0 {
		return nil, errors.New("rmatch: index is closed")
	}
	raw, err := idx.lib.explainIDsJSON(idx.handle, leftKey, rightKey)
	if err != nil {
		return nil, err
	}
	var expl MatchExplanation
	if err := json.Unmarshal([]byte(raw), &expl); err != nil {
		return nil, fmt.Errorf("rmatch: unmarshal explanation: %w", err)
	}
	return &expl, nil
}

// ExplainRecords returns the Waterfall explanation between two inline records using this index's model and TF table.
func (idx *Index) ExplainRecords(recordA, recordB map[string]string) (*MatchExplanation, error) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	if idx.handle == 0 {
		return nil, errors.New("rmatch: index is closed")
	}
	aJSON := "{}"
	if recordA != nil {
		b, err := json.Marshal(recordA)
		if err != nil {
			return nil, fmt.Errorf("rmatch: marshal recordA: %w", err)
		}
		aJSON = string(b)
	}
	bJSON := "{}"
	if recordB != nil {
		b, err := json.Marshal(recordB)
		if err != nil {
			return nil, fmt.Errorf("rmatch: marshal recordB: %w", err)
		}
		bJSON = string(b)
	}
	raw, err := idx.lib.explainRecordsJSON(idx.handle, aJSON, bJSON)
	if err != nil {
		return nil, err
	}
	var expl MatchExplanation
	if err := json.Unmarshal([]byte(raw), &expl); err != nil {
		return nil, fmt.Errorf("rmatch: unmarshal explanation: %w", err)
	}
	return &expl, nil
}

// GetEntity fetches one indexed source record by record_key or numeric record_id.
func (idx *Index) GetEntity(keyOrID string) (*EntityRecordView, error) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	if idx.handle == 0 {
		return nil, errors.New("rmatch: index is closed")
	}
	raw, err := idx.lib.getEntityJSON(idx.handle, keyOrID)
	if err != nil {
		return nil, err
	}
	var view EntityRecordView
	if err := json.Unmarshal([]byte(raw), &view); err != nil {
		return nil, fmt.Errorf("rmatch: unmarshal entity: %w", err)
	}
	return &view, nil
}

// GetCluster fetches all members of a resolved entity cluster.
func (idx *Index) GetCluster(clusterID uint32) (*ClusterView, error) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	if idx.handle == 0 {
		return nil, errors.New("rmatch: index is closed")
	}
	raw, err := idx.lib.getClusterJSON(idx.handle, clusterID)
	if err != nil {
		return nil, err
	}
	var view ClusterView
	if err := json.Unmarshal([]byte(raw), &view); err != nil {
		return nil, fmt.Errorf("rmatch: unmarshal cluster: %w", err)
	}
	return &view, nil
}

// NormalizeText applies any rmatch normalizer (`none`, `lower_trim`, `ascii_fold`, `kz_ru_lat`, `opf_strip`, `phonetic`, `name_tokens`, `phone`, `date`, `iin_bin`, `email`, `id_alnum`, `alias_kz_ru_lat`).
func NormalizeText(mode, input string) (string, error) {
	lib, err := loadDefaultLib()
	if err != nil {
		return "", err
	}
	return lib.normalizeText(mode, input)
}

// ValidateIinBin validates a Kazakhstan 12-digit IIN/BIN and extracts birth date and gender.
func ValidateIinBin(input string) (*IinBinValidation, error) {
	lib, err := loadDefaultLib()
	if err != nil {
		return nil, err
	}
	raw, err := lib.validateIinBin(input)
	if err != nil {
		return nil, err
	}
	var res IinBinValidation
	if err := json.Unmarshal([]byte(raw), &res); err != nil {
		return nil, fmt.Errorf("rmatch: unmarshal iin_bin result: %w", err)
	}
	return &res, nil
}
