package rmatch

import (
	"math"
	"os"
	"testing"
)

func TestNormalizeAndIinValidation(t *testing.T) {
	got, err := NormalizeText("opf_strip", `ТОО "Астана-Строй"`)
	if err != nil {
		t.Fatalf("NormalizeText failed: %v", err)
	}
	if got != "astana stroi" {
		t.Fatalf("got %q, want %q", got, "astana stroi")
	}

	folded, err := NormalizeText("kz_ru_lat", "НҰРЛАН АХМЕТОВ")
	if err != nil {
		t.Fatalf("NormalizeText kz_ru_lat failed: %v", err)
	}
	if folded != "nurlan ahmetov" {
		t.Fatalf("got %q, want %q", folded, "nurlan ahmetov")
	}

	// Test invalid IIN
	inv, err := ValidateIinBin("123456789012")
	if err != nil {
		t.Fatalf("ValidateIinBin failed: %v", err)
	}
	if inv.Valid {
		t.Fatalf("expected invalid IIN for 123456789012")
	}
}

func TestOpenAndMatchIndex(t *testing.T) {
	idxPath := os.Getenv("RMATCH_TEST_INDEX")
	if idxPath == "" {
		t.Skip("set RMATCH_TEST_INDEX to run live RMATCH01 matching test")
	}
	idx, err := Open(idxPath, VerifyFull)
	if err != nil {
		t.Fatalf("Open(%s) failed: %v", idxPath, err)
	}
	defer idx.Close()

	if idx.RecordCount() == 0 || idx.ClusterCount() == 0 {
		t.Fatalf("unexpected empty index: records=%d clusters=%d", idx.RecordCount(), idx.ClusterCount())
	}

	stats, err := idx.StatsJSON()
	if err != nil || len(stats) < 10 {
		t.Fatalf("StatsJSON failed: %v", err)
	}

	resp, err := idx.Match(map[string]string{
		"name":  "Nurlan Akhmetov",
		"dob":   "1990-05-14",
		"phone": "87015551234",
		"city":  "Astana",
	}, 5, 0.2)
	if err != nil {
		t.Fatalf("Match failed: %v", err)
	}
	if len(resp.Hits) == 0 {
		t.Fatalf("expected at least 1 match hit, candidates=%d", resp.CandidatesEvaluated)
	}
	if resp.Hits[0].Explanation.MatchProbability <= 0.5 {
		t.Fatalf("expected high match probability, got %f", resp.Hits[0].Explanation.MatchProbability)
	}

	cl, err := idx.GetCluster(resp.Hits[0].ClusterID)
	if err != nil {
		t.Fatalf("GetCluster failed: %v", err)
	}
	if cl.Size == 0 {
		t.Fatalf("expected non-empty cluster")
	}

	// Verify minProb threshold filtering via pure-integer ppm ABI (0.0 vs 0.5 vs 1.0)
	q := map[string]string{
		"name":  "Nurlan Akhmetov",
		"dob":   "1990-05-14",
		"phone": "87015551234",
		"city":  "Astana",
	}
	rAll, err := idx.Match(q, 10, 0.0)
	if err != nil {
		t.Fatalf("Match(minProb=0.0) failed: %v", err)
	}
	rExactOne, err := idx.Match(q, 10, 1.0)
	if err != nil {
		t.Fatalf("Match(minProb=1.0) failed: %v", err)
	}
	if len(rAll.Hits) == 0 {
		t.Fatalf("expected hits at minProb=0.0")
	}
	if len(rExactOne.Hits) != 0 {
		t.Fatalf("expected 0 hits at minProb=1.0, got %d", len(rExactOne.Hits))
	}

	// Verify OpenBytes, GetEntity, ExplainIDs, and thread-local error reporting
	rawBytes, err := os.ReadFile(idxPath)
	if err != nil {
		t.Fatalf("ReadFile failed: %v", err)
	}
	memIdx, err := OpenBytes(rawBytes, VerifyFull)
	if err != nil {
		t.Fatalf("OpenBytes failed: %v", err)
	}
	defer memIdx.Close()
	ent, err := memIdx.GetEntity(resp.Hits[0].RecordKey)
	if err != nil || ent.RecordKey != resp.Hits[0].RecordKey {
		t.Fatalf("GetEntity failed: ent=%+v err=%v", ent, err)
	}
	if len(cl.Members) >= 2 {
		expl, err := memIdx.ExplainIDs(cl.Members[0].RecordKey, cl.Members[1].RecordKey)
		if err != nil || expl.MatchProbability <= 0.5 {
			t.Fatalf("ExplainIDs failed: expl=%+v err=%v", expl, err)
		}
	}
	if _, err := memIdx.GetEntity("does_not_exist_99999"); err == nil {
		t.Fatalf("expected error for missing entity")
	}

	// Verify nil query map is marshaled as "{}" (not "null") and NaN minProb is rejected cleanly
	nilResp, err := memIdx.Match(nil, 5, 0.5)
	if err != nil {
		t.Fatalf("Match(nil, ...) failed: %v", err)
	}
	if len(nilResp.Hits) != 0 {
		t.Fatalf("expected 0 hits for empty nil query, got %d", len(nilResp.Hits))
	}
	if _, err := memIdx.Match(q, 5, math.NaN()); err == nil {
		t.Fatalf("expected error for NaN minProb")
	}
	if _, err := NormalizeText("kz_ru_lat", "bad\x00nul"); err == nil {
		t.Fatalf("expected error for interior NUL byte")
	}

	// Verify Tier B Go parity: WarmHybrid, MatchGrouped, topK=0, MatchBatch, TopClusters, ExplainRecords
	if err := memIdx.WarmHybrid(); err != nil {
		t.Fatalf("WarmHybrid failed: %v", err)
	}
	rZero, err := memIdx.MatchGrouped(q, 0, 0.0, true)
	if err != nil || len(rZero.Hits) != 0 {
		t.Fatalf("MatchGrouped(topK=0) failed: hits=%d err=%v", len(rZero.Hits), err)
	}
	rGrouped, err := memIdx.MatchGrouped(q, 10, 0.5, true)
	if err != nil || len(rGrouped.Hits) == 0 {
		t.Fatalf("MatchGrouped failed: err=%v", err)
	}
	seenCids := map[uint32]bool{}
	for _, h := range rGrouped.Hits {
		if seenCids[h.ClusterID] {
			t.Fatalf("MatchGrouped returned duplicate cluster_id %d", h.ClusterID)
		}
		seenCids[h.ClusterID] = true
	}
	batchRes, err := memIdx.MatchBatch([]map[string]string{q, nil}, 5, 0.5, true)
	if err != nil || len(batchRes) != 2 || len(batchRes[0].Hits) == 0 || len(batchRes[1].Hits) != 0 {
		t.Fatalf("MatchBatch failed: res=%+v err=%v", batchRes, err)
	}
	topCl, err := memIdx.TopClusters(5, 1)
	if err != nil || len(topCl) == 0 {
		t.Fatalf("TopClusters failed: err=%v", err)
	}
	explRecs, err := memIdx.ExplainRecords(q, q)
	if err != nil || explRecs.Decision != "match" {
		t.Fatalf("ExplainRecords failed: expl=%+v err=%v", explRecs, err)
	}
}
