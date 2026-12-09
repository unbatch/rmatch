#!/usr/bin/env python3
"""Reproducible open-dataset Entity Resolution benchmark: rmatch vs Splink 5.0 (DuckDB).

Evaluates 5 public benchmark suites (zero private/internal data):
  Suite 1: Person Dedupe & Linkage — Splink `historical_50k` (50,578 rows, 5,156 clusters, MIT)
           and `febrl4a/4b` (5,000 x 5,000, MIT).
  Suite 2: Structured & Product M:N Linkage — Leipzig `DBLP-ACM`, `DBLP-Scholar`,
           and `Amazon-GoogleProducts` (CC-BY-4.0).
  Suite 3: Cross-Script Cyrillic<->Latin Sanctions ER — OpenSanctions `pairs-20251209.json.gz`
           Slice 3A (strictly Cyrillic-vs-Latin judged pairs).
  Suite 4: Large-Scale Multi-Source Dedupe + Spill + RMATCH01 Online Match —
           Leipzig `MusicBrainz 200K` (193,750 rows) and `MusicBrainz 2M` (1,937,500 rows,
           5 sources, exact CID cluster GT, CC-BY-4.0).
  Suite 5: Billion-Row External-Memory Pipeline Scale — reproducible `synth_2m` and `synth_5m`
           head-to-head vs Splink 5.0 (DuckDB).

Usage:
  python benchmarks/eval_open_datasets.py --data-dir /path/to/er-datasets --suites 1,2,3,4,5
"""

from __future__ import annotations

import argparse
import ctypes
import gzip
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import psutil

DATASET_URLS: dict[str, str] = {
    "historical_50k.parquet": (
        "https://raw.githubusercontent.com/moj-analytical-services/splink_datasets/master/"
        "data/historical_figures_with_errors_50k.parquet"
    ),
    "febrl4a.csv": (
        "https://raw.githubusercontent.com/moj-analytical-services/splink_datasets/master/"
        "data/febrl/dataset4a.csv"
    ),
    "febrl4b.csv": (
        "https://raw.githubusercontent.com/moj-analytical-services/splink_datasets/master/"
        "data/febrl/dataset4b.csv"
    ),
    "DBLP-ACM.zip": "https://dbs.uni-leipzig.de/files/datasets/DBLP-ACM.zip",
    "DBLP-Scholar.zip": "https://dbs.uni-leipzig.de/files/datasets/DBLP-Scholar.zip",
    "Amazon-GoogleProducts.zip": "https://dbs.uni-leipzig.de/files/datasets/Amazon-GoogleProducts.zip",
    "pairs-20251209.json.gz": "https://data.opensanctions.org/contrib/training/pairs-20251209.json.gz",
    "musicbrainz-200-A01.csv.dapo": "https://dbs.uni-leipzig.de/files/datasets/saeedi/musicbrainz-200-A01.csv.dapo",
    "musicbrainz-2000-A01.csv.dapo": "https://dbs.uni-leipzig.de/files/datasets/saeedi/musicbrainz-2000-A01.csv.dapo",
}

CYR_RE = re.compile(r"[\u0400-\u04FF]")
LAT_RE = re.compile(r"[A-Za-z]")


# ---------------------------------------------------------------------------
# Metrics helpers (exact O(N) cluster contingency table + pairwise P/R/F1/PR-AUC)
# ---------------------------------------------------------------------------


def cluster_f1_contingency(truth_ids: list[Any], pred_ids: list[Any]) -> dict[str, float]:
    """Exact O(N) pairwise Precision / Recall / F1 from cluster contingency table."""
    assert len(truth_ids) == len(pred_ids)
    t_cnt = Counter(truth_ids)
    p_cnt = Counter(pred_ids)
    tp_cnt = Counter(zip(truth_ids, pred_ids))

    def c2(k: int) -> int:
        return k * (k - 1) // 2

    total_true = sum(c2(v) for v in t_cnt.values())
    total_pred = sum(c2(v) for v in p_cnt.values())
    tp = sum(c2(v) for v in tp_cnt.values())
    fp = total_pred - tp
    fn = total_true - tp
    prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def pairwise_metrics(
    scored_pairs: list[tuple[tuple[str, str], float]],
    gt_pos: set[tuple[str, str]],
    threshold: float,
    gt_neg: set[tuple[str, str]] | None = None,
) -> dict[str, float]:
    """Compute Pairwise P/R/F1 and Average Precision (PR-AUC).

    If `gt_neg` is provided (incomplete judged corpus like OpenSanctions), evaluation is restricted
    strictly to judged pairs (`gt_pos | gt_neg`) and also reports hard-negative specificity.
    """
    best_scores: dict[tuple[str, str], float] = {}
    for pair, prob in scored_pairs:
        if pair not in best_scores or prob > best_scores[pair]:
            best_scores[pair] = prob

    if gt_neg is not None:
        judged = gt_pos | gt_neg
        best_scores = {k: v for k, v in best_scores.items() if k in judged}
        blocked_pos = sum(1 for k in best_scores if k in gt_pos)
        blocking_recall = blocked_pos / len(gt_pos) if gt_pos else 1.0
    else:
        blocking_recall = sum(1 for k in best_scores if k in gt_pos) / len(gt_pos) if gt_pos else 1.0

    pred_pos = {k for k, v in best_scores.items() if v >= threshold}
    tp = len(pred_pos & gt_pos)
    fp = len(pred_pos - gt_pos)
    fn = len(gt_pos - pred_pos)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    # Exact Average Precision (PR-AUC) over all ranked candidates
    ranked = sorted(best_scores.items(), key=lambda kv: kv[1], reverse=True)
    cum_tp = 0
    ap_sum = 0.0
    for rank, (k, _) in enumerate(ranked, start=1):
        if k in gt_pos:
            cum_tp += 1
            ap_sum += cum_tp / rank
    pr_auc = ap_sum / len(gt_pos) if gt_pos else 1.0

    out: dict[str, float] = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "candidate_recall_at_review": round(blocking_recall, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "pr_auc": round(pr_auc, 4),
    }
    if gt_neg is not None:
        neg_fp = len(pred_pos & gt_neg)
        tn = len(gt_neg) - neg_fp
        out["hard_neg_specificity"] = round(tn / len(gt_neg), 4) if gt_neg else 1.0
    return out


# ---------------------------------------------------------------------------
# Process runner with Peak RSS telemetry
# ---------------------------------------------------------------------------


def _sql_path(p: Path) -> str:
    return str(p).replace("'", "''")


def run_with_mem_stats(cmd: list[str], cwd: Path | None = None, timeout: float | None = None) -> tuple[float, float, float, str, str]:
    """Run a subprocess, sampling peak RSS and private memory (MiB) at 5ms intervals.

    On Windows, records `peak_wset` (Peak Working Set / Total RSS) and `private` (Private Commit).
    On Linux/macOS, records `rss` and `memory_full_info().uss` (Unique Set Size) when available.
    """
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=cwd)
    peak_rss_bytes = 0
    peak_priv_bytes = 0
    stop = threading.Event()
    is_win = sys.platform == "win32"

    def monitor() -> None:
        nonlocal peak_rss_bytes, peak_priv_bytes
        try:
            p = psutil.Process(proc.pid)
        except psutil.Error:
            return
        while not stop.is_set():
            try:
                procs = [p] + p.children(recursive=True)
                cur_rss = 0
                cur_peak = 0
                cur_priv = 0
                for cp in procs:
                    try:
                        mi = cp.memory_info()
                        cur_rss += mi.rss
                        cur_peak += getattr(mi, "peak_wset", mi.rss)
                        if is_win:
                            cur_priv += getattr(mi, "private", mi.rss)
                        else:
                            try:
                                cur_priv += cp.memory_full_info().uss
                            except psutil.Error:
                                cur_priv += mi.rss
                    except psutil.Error:
                        pass
                peak_rss_bytes = max(peak_rss_bytes, cur_rss, cur_peak)
                peak_priv_bytes = max(peak_priv_bytes, cur_priv)
            except psutil.Error:
                break
            time.sleep(0.005)

    th = threading.Thread(target=monitor, daemon=True)
    th.start()
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        stop.set()
        th.join(timeout=1.0)
        elapsed = time.perf_counter() - t0
        raise TimeoutError(
            f"Command timed out after {elapsed:.1f}s (peak_rss={peak_rss_bytes/(1024*1024):.1f} MiB, "
            f"peak_priv={peak_priv_bytes/(1024*1024):.1f} MiB): {' '.join(cmd)}"
        )
    stop.set()
    th.join(timeout=1.0)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDERR:\n{stderr}\nSTDOUT:\n{stdout}")
    return elapsed, peak_rss_bytes / (1024 * 1024), peak_priv_bytes / (1024 * 1024), stdout, stderr


def run_with_rss(cmd: list[str], cwd: Path | None = None) -> tuple[float, float, str, str]:
    """Run a subprocess, sampling peak RSS (MiB) at 5ms intervals, returning (sec, peak_rss_mib, stdout, stderr)."""
    elapsed, peak_rss, _peak_priv, stdout, stderr = run_with_mem_stats(cmd, cwd=cwd)
    return elapsed, peak_rss, stdout, stderr


def run_splink_isolated(
    script_code: str, payload: dict[str, Any], timeout: float | None = None
) -> tuple[float, float, dict[str, Any]]:
    """Run a Splink 5.0 DuckDB benchmark in a fresh child Python process for clean wall-time & Peak RSS."""
    with tempfile.TemporaryDirectory(prefix="rmatch_splink_") as td:
        td_p = Path(td)
        in_json = td_p / "in.json"
        out_json = td_p / "out.json"
        script_py = td_p / "run_splink.py"
        in_json.write_text(json.dumps(payload), encoding="utf-8")
        script_py.write_text(script_code, encoding="utf-8")
        elapsed, peak_rss, peak_priv, _out, _err = run_with_mem_stats(
            [sys.executable, str(script_py), str(in_json), str(out_json)],
            timeout=timeout,
        )
        res = json.loads(out_json.read_text(encoding="utf-8"))
        res["peak_private_mib"] = round(peak_priv, 1)
        return elapsed, peak_rss, res


# ---------------------------------------------------------------------------
# Online RMATCH01 index latency via rmatch_ffi shared library (ctypes)
# ---------------------------------------------------------------------------


def bench_rmatch_online_ffi(
    ffi_lib_path: Path,
    index_path: Path,
    sample_queries: list[dict[str, str]],
    miss_queries: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Measure RMATCH01 mmap open, warm_hybrid, and grouped online match p50/p95/p99 via rmatch_ffi."""
    import struct

    lib = ctypes.CDLL(str(ffi_lib_path))
    lib.rmatch_index_open.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
    lib.rmatch_index_open.restype = ctypes.c_void_p
    lib.rmatch_index_close.argtypes = [ctypes.c_void_p]
    lib.rmatch_index_close.restype = None
    lib.rmatch_index_warm_hybrid.argtypes = [ctypes.c_void_p]
    lib.rmatch_index_warm_hybrid.restype = None
    lib.rmatch_index_match_grouped_bits_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint32,
    ]
    lib.rmatch_index_match_grouped_bits_json.restype = ctypes.c_void_p
    lib.rmatch_free_string.argtypes = [ctypes.c_void_p]
    lib.rmatch_free_string.restype = None

    min_prob_bits = struct.unpack("<Q", struct.pack("<d", 0.5))[0]
    idx_bytes = str(index_path).encode("utf-8")
    t0 = time.perf_counter()
    # VerifyMode::HeaderOnly (2) measures true <1ms mmap open
    handle = lib.rmatch_index_open(idx_bytes, 2)
    open_ms = (time.perf_counter() - t0) * 1000.0
    if not handle:
        raise RuntimeError(f"Failed to open RMATCH01 index: {index_path}")

    try:
        t_warm = time.perf_counter()
        lib.rmatch_index_warm_hybrid(handle)
        warm_hybrid_ms = (time.perf_counter() - t_warm) * 1000.0

        # Separate warmup set (first 20 queries) from timed set so warmup never pollutes timed latencies
        warmup_qs = sample_queries[:20]
        timed_hits = sample_queries[20:220] if len(sample_queries) > 20 else sample_queries
        if miss_queries:
            # 75% hit + 25% synthetic miss workload
            n_miss = max(1, len(timed_hits) // 3)
            timed_qs: list[dict[str, str]] = []
            mi = 0
            for i, hq in enumerate(timed_hits[:150]):
                timed_qs.append(hq)
                if i % 3 == 2 and mi < min(n_miss, len(miss_queries)):
                    timed_qs.append(miss_queries[mi])
                    mi += 1
        else:
            timed_qs = timed_hits

        for q in warmup_qs:
            raw = json.dumps(q).encode("utf-8")
            ptr = lib.rmatch_index_match_grouped_bits_json(handle, raw, 5, min_prob_bits, 1)
            if ptr:
                lib.rmatch_free_string(ptr)

        lats_us: list[float] = []
        hits_found = 0
        for q in timed_qs:
            raw = json.dumps(q).encode("utf-8")
            tq = time.perf_counter()
            ptr = lib.rmatch_index_match_grouped_bits_json(handle, raw, 5, min_prob_bits, 1)
            dt_us = (time.perf_counter() - tq) * 1_000_000.0
            lats_us.append(dt_us)
            if ptr:
                resp = json.loads(ctypes.c_char_p(ptr).value.decode("utf-8"))
                if resp.get("hits"):
                    hits_found += 1
                lib.rmatch_free_string(ptr)
    finally:
        lib.rmatch_index_close(handle)

    lats_us.sort()

    def pct(p: float) -> float:
        idx = min(len(lats_us) - 1, max(0, int(round((len(lats_us) - 1) * p))))
        return round(lats_us[idx], 1)

    return {
        "index_mib": round(index_path.stat().st_size / (1024 * 1024), 2),
        "mmap_open_ms": round(open_ms, 3),
        "warm_hybrid_ms": round(warm_hybrid_ms, 3),
        "queries": len(timed_qs),
        "hits_found": hits_found,
        "p50_us": pct(0.50),
        "p95_us": pct(0.95),
        "p99_us": pct(0.99),
    }


# ---------------------------------------------------------------------------
# Suite 1: historical_50k + febrl4a/4b
# ---------------------------------------------------------------------------

HIST50K_MODEL_TOML = """
name = "historical_50k"
link_mode = "dedupe"
id_column = "unique_id"
display_column = "full_name"
prior_lambda = 0.0005
match_threshold = 0.85
review_threshold = 0.50
anti_chaining = true
anti_chaining_cut_threshold = 0.65
anti_chaining_missing_edge_penalty = 0.10

[[blocking]]
kind = "equi"
name = "fn_sn"
max_block_size = 500
fields = [
  { column = "first_name", normalizer = "ascii_fold" },
  { column = "surname", normalizer = "ascii_fold" },
]

[[blocking]]
kind = "equi"
name = "sn_dob"
max_block_size = 500
fields = [
  { column = "surname", normalizer = "ascii_fold" },
  { column = "dob", normalizer = "date" },
]

[[blocking]]
kind = "equi"
name = "fn_dob"
max_block_size = 500
fields = [
  { column = "first_name", normalizer = "ascii_fold" },
  { column = "dob", normalizer = "date" },
]

[[blocking]]
kind = "equi"
name = "dob_postcode"
max_block_size = 500
fields = [
  { column = "dob", normalizer = "date" },
  { column = "postcode_fake", normalizer = "lower_trim" },
]

[[blocking]]
kind = "equi"
name = "sn_birthplace"
max_block_size = 500
fields = [
  { column = "surname", normalizer = "ascii_fold" },
  { column = "birth_place", normalizer = "ascii_fold" },
]

[[blocking]]
kind = "equi"
name = "fn_postcode"
max_block_size = 500
fields = [
  { column = "first_name", normalizer = "ascii_fold" },
  { column = "postcode_fake", normalizer = "lower_trim" },
]

[[comparisons]]
name = "first_name"
column = "first_name"
swap_column = "surname"
normalizer = "ascii_fold"
comparator = "jaro_winkler"
[[comparisons.levels]]
label = "exact"
threshold = 0.999
m = 0.72
u = 0.003
tf_adjustment = true
tf_weight = 0.7
[[comparisons.levels]]
label = "high_jw"
threshold = 0.88
m = 0.18
u = 0.01
[[comparisons.levels]]
label = "else"
m = 0.10
u = 0.987

[[comparisons]]
name = "surname"
column = "surname"
swap_column = "first_name"
normalizer = "ascii_fold"
comparator = "jaro_winkler"
[[comparisons.levels]]
label = "exact"
threshold = 0.999
m = 0.72
u = 0.001
tf_adjustment = true
tf_weight = 0.7
[[comparisons.levels]]
label = "high_jw"
threshold = 0.88
m = 0.18
u = 0.008
[[comparisons.levels]]
label = "else"
m = 0.10
u = 0.991

[[comparisons]]
name = "dob"
column = "dob"
normalizer = "date"
comparator = "date_tolerance_days"
[[comparisons.levels]]
label = "exact"
threshold = 0.0
m = 0.75
u = 0.0005
[[comparisons.levels]]
label = "within_365d"
threshold = 365.0
m = 0.15
u = 0.02
[[comparisons.levels]]
label = "else"
m = 0.10
u = 0.9795

[[comparisons]]
name = "postcode_fake"
column = "postcode_fake"
normalizer = "lower_trim"
comparator = "exact"
[[comparisons.levels]]
label = "exact"
threshold = 1.0
m = 0.70
u = 0.002
[[comparisons.levels]]
label = "else"
m = 0.30
u = 0.998

[[comparisons]]
name = "birth_place"
column = "birth_place"
normalizer = "ascii_fold"
comparator = "jaro_winkler"
[[comparisons.levels]]
label = "exact"
threshold = 0.999
m = 0.65
u = 0.01
[[comparisons.levels]]
label = "high_jw"
threshold = 0.88
m = 0.15
u = 0.02
[[comparisons.levels]]
label = "else"
m = 0.20
u = 0.97

[[comparisons]]
name = "occupation"
column = "occupation"
normalizer = "ascii_fold"
comparator = "exact"
[[comparisons.levels]]
label = "exact"
threshold = 1.0
m = 0.65
u = 0.03
[[comparisons.levels]]
label = "else"
m = 0.35
u = 0.97
"""

FEBRL4_MODEL_TOML = """
name = "febrl4"
link_mode = "link_only"
id_column = "rec_id"
display_column = "surname"
prior_lambda = 0.0002
match_threshold = 0.85
review_threshold = 0.50
anti_chaining = true

[[blocking]]
kind = "equi"
name = "surname_prefix"
max_block_size = 500
fields = [
  { column = "surname", normalizer = "ascii_fold", prefix_len = 4 },
]

[[blocking]]
kind = "equi"
name = "dob_exact"
max_block_size = 500
fields = [
  { column = "date_of_birth", normalizer = "lower_trim" },
]

[[blocking]]
kind = "equi"
name = "soc_sec"
max_block_size = 200
fields = [
  { column = "soc_sec_id", normalizer = "lower_trim" },
]

[[blocking]]
kind = "equi"
name = "given_postcode"
max_block_size = 500
fields = [
  { column = "given_name", normalizer = "ascii_fold", prefix_len = 4 },
  { column = "postcode", normalizer = "lower_trim" },
]

[[comparisons]]
name = "given_name"
column = "given_name"
swap_column = "surname"
normalizer = "ascii_fold"
comparator = "jaro_winkler"
[[comparisons.levels]]
label = "exact"
threshold = 0.999
m = 0.72
u = 0.002
tf_adjustment = true
tf_weight = 0.7
[[comparisons.levels]]
label = "high_jw"
threshold = 0.85
m = 0.20
u = 0.01
[[comparisons.levels]]
label = "else"
m = 0.08
u = 0.988

[[comparisons]]
name = "surname"
column = "surname"
swap_column = "given_name"
normalizer = "ascii_fold"
comparator = "jaro_winkler"
[[comparisons.levels]]
label = "exact"
threshold = 0.999
m = 0.72
u = 0.001
tf_adjustment = true
tf_weight = 0.7
[[comparisons.levels]]
label = "high_jw"
threshold = 0.85
m = 0.20
u = 0.01
[[comparisons.levels]]
label = "else"
m = 0.08
u = 0.989

[[comparisons]]
name = "date_of_birth"
column = "date_of_birth"
normalizer = "lower_trim"
comparator = "damerau_levenshtein"
[[comparisons.levels]]
label = "exact"
threshold = 0.999
m = 0.80
u = 0.0005
[[comparisons.levels]]
label = "close"
threshold = 0.85
m = 0.12
u = 0.01
[[comparisons.levels]]
label = "else"
m = 0.08
u = 0.9895

[[comparisons]]
name = "address_1"
column = "address_1"
normalizer = "ascii_fold"
comparator = "jaro_winkler"
[[comparisons.levels]]
label = "exact"
threshold = 0.999
m = 0.70
u = 0.001
[[comparisons.levels]]
label = "high_jw"
threshold = 0.85
m = 0.18
u = 0.01
[[comparisons.levels]]
label = "else"
m = 0.12
u = 0.989

[[comparisons]]
name = "postcode"
column = "postcode"
normalizer = "lower_trim"
comparator = "exact"
[[comparisons.levels]]
label = "exact"
threshold = 1.0
m = 0.82
u = 0.002
[[comparisons.levels]]
label = "else"
m = 0.18
u = 0.998

[[comparisons]]
name = "soc_sec_id"
column = "soc_sec_id"
normalizer = "lower_trim"
comparator = "damerau_levenshtein"
[[comparisons.levels]]
label = "exact"
threshold = 0.999
m = 0.80
u = 0.0001
[[comparisons.levels]]
label = "close"
threshold = 0.80
m = 0.14
u = 0.005
[[comparisons.levels]]
label = "else"
m = 0.06
u = 0.9949
"""


def run_suite_1(rmatch_bin: Path, data_dir: Path) -> dict[str, Any]:
    print("\n=== Suite 1: Person Dedupe (historical_50k) & Linkage (febrl4a/4b) ===")
    results: dict[str, Any] = {}

    # --- 1A: historical_50k ---
    hist_pq = data_dir / "historical_50k.parquet"
    df_hist = pd.read_parquet(hist_pq)
    truth_map = dict(zip(df_hist["unique_id"].astype(str), df_hist["cluster"].astype(str)))

    with tempfile.TemporaryDirectory(prefix="rmatch_s1a_") as td:
        td_p = Path(td)
        model_p = td_p / "hist50k.toml"
        out_cl = td_p / "clusters.parquet"
        model_p.write_text(HIST50K_MODEL_TOML, encoding="utf-8")

        rm_sec, rm_rss, _out, _err = run_with_rss([
            str(rmatch_bin), "dedupe",
            "--input", str(hist_pq),
            "--model", str(model_p),
            "--out-clusters", str(out_cl),
            "--train-em",
        ])
        cl_df = pd.read_parquet(out_cl)
        pred_map = dict(zip(cl_df["record_key"].astype(str), cl_df["cluster_id"].astype(int)))
        keys = list(truth_map.keys())
        rm_acc = cluster_f1_contingency([truth_map[k] for k in keys], [pred_map[k] for k in keys])

        # Also evaluate pure WCC (anti_chaining = false) to quantify anti-chaining precision/recall tradeoff
        model_wcc_p = td_p / "hist50k_wcc.toml"
        out_cl_wcc = td_p / "clusters_wcc.parquet"
        model_wcc_p.write_text(HIST50K_MODEL_TOML.replace("anti_chaining = true", "anti_chaining = false"), encoding="utf-8")
        rm_wcc_sec, rm_wcc_rss, _, _ = run_with_rss([
            str(rmatch_bin), "dedupe",
            "--input", str(hist_pq),
            "--model", str(model_wcc_p),
            "--out-clusters", str(out_cl_wcc),
            "--train-em",
        ])
        cl_wcc_df = pd.read_parquet(out_cl_wcc)
        pred_wcc_map = dict(zip(cl_wcc_df["record_key"].astype(str), cl_wcc_df["cluster_id"].astype(int)))
        rm_wcc_acc = cluster_f1_contingency([truth_map[k] for k in keys], [pred_wcc_map[k] for k in keys])

    splink_s1a_script = """
import json, sys, time, pandas as pd
from splink import Linker, SettingsCreator, DuckDBAPI, block_on
import splink.comparison_library as cl
import splink.comparison_level_library as cll

cfg = json.loads(open(sys.argv[1]).read())
t0 = time.perf_counter()
df = pd.read_parquet(cfg["parquet"])
settings = SettingsCreator(
    link_type="dedupe_only",
    unique_id_column_name="unique_id",
    blocking_rules_to_generate_predictions=[
        block_on("first_name", "surname"),
        block_on("surname", "dob"),
        block_on("first_name", "dob"),
        block_on("dob", "postcode_fake"),
        block_on("surname", "birth_place"),
        block_on("first_name", "postcode_fake"),
    ],
    comparisons=[
        cl.JaroWinklerAtThresholds("first_name", [0.88]).configure(term_frequency_adjustments=True),
        cl.JaroWinklerAtThresholds("surname", [0.88]).configure(term_frequency_adjustments=True),
        cl.ExactMatch("dob"),
        cl.ExactMatch("postcode_fake"),
        cl.JaroWinklerAtThresholds("birth_place", [0.88]),
        cl.ExactMatch("occupation"),
    ],
)
api = DuckDBAPI()
linker = Linker(api.register(df), settings, log_level="ERROR")
linker.training.estimate_u_using_random_sampling(max_pairs=2e5, seed=42)
linker.training.estimate_parameters_using_expectation_maximisation(block_on("first_name", "surname"))
linker.training.estimate_parameters_using_expectation_maximisation(block_on("dob", "postcode_fake"))
preds = linker.inference.predict(threshold_match_probability=0.50)
clusters = linker.clustering.cluster_pairwise_predictions_at_threshold(preds, threshold_match_probability=0.85)
cdf = clusters.as_pandas_dataframe()
elapsed = time.perf_counter() - t0
pred_map = dict(zip(cdf["unique_id"].astype(str), cdf["cluster_id"].astype(str)))
open(sys.argv[2], "w").write(json.dumps({"elapsed_s": elapsed, "pred_map": pred_map}))
"""
    sp_wall, sp_rss, sp_out = run_splink_isolated(splink_s1a_script, {"parquet": str(hist_pq)})
    sp_acc = cluster_f1_contingency([truth_map[k] for k in keys], [sp_out["pred_map"][k] for k in keys])

    results["historical_50k"] = {
        "rows": len(df_hist),
        "true_clusters": int(df_hist["cluster"].nunique()),
        "rmatch_antichain": {"time_s": round(rm_sec, 3), "peak_rss_mib": round(rm_rss, 1), **rm_acc},
        "rmatch_wcc": {"time_s": round(rm_wcc_sec, 3), "peak_rss_mib": round(rm_wcc_rss, 1), **rm_wcc_acc},
        "splink": {"time_s": round(sp_out["elapsed_s"], 3), "wall_s": round(sp_wall, 3), "peak_rss_mib": round(sp_rss, 1), **sp_acc},
    }
    print(f"  historical_50k | rmatch (anti-chain): {rm_sec:.2f}s, RSS={rm_rss:.0f} MiB, F1={rm_acc['f1']:.4f} (P={rm_acc['precision']:.4f} R={rm_acc['recall']:.4f})")
    print(f"  historical_50k | rmatch (WCC)       : {rm_wcc_sec:.2f}s, RSS={rm_wcc_rss:.0f} MiB, F1={rm_wcc_acc['f1']:.4f} (P={rm_wcc_acc['precision']:.4f} R={rm_wcc_acc['recall']:.4f})")
    print(f"  historical_50k | Splink 5.0 (WCC)   : {sp_out['elapsed_s']:.2f}s, RSS={sp_rss:.0f} MiB, F1={sp_acc['f1']:.4f} (P={sp_acc['precision']:.4f} R={sp_acc['recall']:.4f})")

    # --- 1B: febrl4a vs febrl4b ---
    f4a = pd.read_csv(data_dir / "febrl4a.csv", dtype=str).fillna("")
    f4b = pd.read_csv(data_dir / "febrl4b.csv", dtype=str).fillna("")
    f4a.columns = [c.strip() for c in f4a.columns]
    f4b.columns = [c.strip() for c in f4b.columns]
    for col in f4a.columns:
        f4a[col] = f4a[col].str.strip()
        f4b[col] = f4b[col].str.strip()

    # Exact GT: rec-XXXX-org matches rec-XXXX-dup-0
    gt_f4: set[tuple[str, str]] = set()
    b_by_num = {r.split("-")[1]: r for r in f4b["rec_id"]}
    for r in f4a["rec_id"]:
        num = r.split("-")[1]
        if num in b_by_num:
            gt_f4.add((r, b_by_num[num]))

    with tempfile.TemporaryDirectory(prefix="rmatch_s1b_") as td:
        td_p = Path(td)
        p_a = td_p / "f4a.parquet"
        p_b = td_p / "f4b.parquet"
        f4a.to_parquet(p_a, index=False)
        f4b.to_parquet(p_b, index=False)
        model_p = td_p / "febrl4.toml"
        out_pairs = td_p / "pairs.parquet"
        model_p.write_text(FEBRL4_MODEL_TOML, encoding="utf-8")

        rm_sec, rm_rss, _, _ = run_with_rss([
            str(rmatch_bin), "link",
            "--left", str(p_a), "--right", str(p_b),
            "--model", str(model_p),
            "--out-pairs", str(out_pairs),
            "--train-em",
        ])
        pdf = pd.read_parquet(out_pairs)
        rm_pairs = []
        a_set = set(f4a["rec_id"])
        for row in pdf.itertuples(index=False):
            lk, rk = str(row.left_key), str(row.right_key)
            if lk not in a_set:
                lk, rk = rk, lk
            rm_pairs.append(((lk, rk), float(row.match_probability)))
        rm_f4_acc = pairwise_metrics(rm_pairs, gt_f4, threshold=0.85)

        splink_s1b_script = """
import json, sys, time, pandas as pd
from splink import Linker, SettingsCreator, DuckDBAPI, block_on
import splink.comparison_library as cl

cfg = json.loads(open(sys.argv[1]).read())
t0 = time.perf_counter()
dfa = pd.read_parquet(cfg["left"])
dfb = pd.read_parquet(cfg["right"])
settings = SettingsCreator(
    link_type="link_only",
    unique_id_column_name="rec_id",
    blocking_rules_to_generate_predictions=[
        "substr(l.surname, 1, 4) = substr(r.surname, 1, 4)",
        block_on("date_of_birth"),
        block_on("soc_sec_id"),
        "substr(l.given_name, 1, 4) = substr(r.given_name, 1, 4) AND l.postcode = r.postcode",
    ],
    comparisons=[
        cl.JaroWinklerAtThresholds("given_name", [0.85]).configure(term_frequency_adjustments=True),
        cl.JaroWinklerAtThresholds("surname", [0.85]).configure(term_frequency_adjustments=True),
        cl.DamerauLevenshteinAtThresholds("date_of_birth", [2]),
        cl.JaroWinklerAtThresholds("address_1", [0.85]),
        cl.ExactMatch("postcode"),
        cl.DamerauLevenshteinAtThresholds("soc_sec_id", [2]),
    ],
)
api = DuckDBAPI()
linker = Linker([api.register(dfa), api.register(dfb)], settings, log_level="ERROR")
linker.training.estimate_u_using_random_sampling(max_pairs=2e5, seed=42)
linker.training.estimate_parameters_using_expectation_maximisation(block_on("date_of_birth"))
linker.training.estimate_parameters_using_expectation_maximisation(block_on("soc_sec_id"))
preds = linker.inference.predict(threshold_match_probability=0.50).as_pandas_dataframe()
elapsed = time.perf_counter() - t0
pairs = [[str(r.rec_id_l), str(r.rec_id_r), float(r.match_probability)] for r in preds.itertuples(index=False)]
open(sys.argv[2], "w").write(json.dumps({"elapsed_s": elapsed, "pairs": pairs}))
"""
        sp_wall, sp_rss, sp_out = run_splink_isolated(splink_s1b_script, {"left": str(p_a), "right": str(p_b)})
        sp_pairs = [((a, b), p) for a, b, p in sp_out["pairs"]]
        sp_f4_acc = pairwise_metrics(sp_pairs, gt_f4, threshold=0.85)

    results["febrl4"] = {
        "rows_left": len(f4a),
        "rows_right": len(f4b),
        "gt_matches": len(gt_f4),
        "rmatch": {"time_s": round(rm_sec, 3), "peak_rss_mib": round(rm_rss, 1), **rm_f4_acc},
        "splink": {"time_s": round(sp_out["elapsed_s"], 3), "wall_s": round(sp_wall, 3), "peak_rss_mib": round(sp_rss, 1), **sp_f4_acc},
    }
    print(f"  febrl4 (5k x 5k) | rmatch: {rm_sec:.2f}s, RSS={rm_rss:.0f} MiB, F1={rm_f4_acc['f1']:.4f} PR-AUC={rm_f4_acc['pr_auc']:.4f}")
    print(f"  febrl4 (5k x 5k) | Splink: {sp_out['elapsed_s']:.2f}s, RSS={sp_rss:.0f} MiB, F1={sp_f4_acc['f1']:.4f} PR-AUC={sp_f4_acc['pr_auc']:.4f}")
    return results


# ---------------------------------------------------------------------------
# Suite 2: DBLP-ACM, DBLP-Scholar, Amazon-GoogleProducts
# ---------------------------------------------------------------------------

BIBLIO_MODEL_TOML = """
name = "biblio_link"
link_mode = "link_only"
id_column = "id"
display_column = "title"
prior_lambda = 0.0005
match_threshold = 0.85
review_threshold = 0.20
anti_chaining = true

[[blocking]]
kind = "minhash_lsh"
name = "lsh_title"
column = "title"
normalizer = "ascii_fold"
num_hashes = 32
bands = 8
shingle_k = 3
max_block_size = 500

[[blocking]]
kind = "equi"
name = "title_prefix_year"
max_block_size = 500
fields = [
  { column = "title", normalizer = "ascii_fold", prefix_len = 8 },
  { column = "year", normalizer = "lower_trim" },
]

[[blocking]]
kind = "sorted_neighborhood"
name = "snm_title"
column = "title"
normalizer = "ascii_fold"
window = 8
max_block_size = 500

[[comparisons]]
name = "title"
column = "title"
normalizer = "ascii_fold"
comparator = "monge_elkan"
[[comparisons.levels]]
label = "exact"
threshold = 0.96
m = 0.72
u = 0.0001
[[comparisons.levels]]
label = "high_me"
threshold = 0.85
m = 0.20
u = 0.002
[[comparisons.levels]]
label = "med_me"
threshold = 0.72
m = 0.05
u = 0.015
[[comparisons.levels]]
label = "else"
m = 0.03
u = 0.9829

[[comparisons]]
name = "authors"
column = "authors"
normalizer = "ascii_fold"
comparator = "jaccard_tokens"
[[comparisons.levels]]
label = "high"
threshold = 0.60
m = 0.72
u = 0.0005
[[comparisons.levels]]
label = "med"
threshold = 0.25
m = 0.20
u = 0.01
[[comparisons.levels]]
label = "else"
m = 0.08
u = 0.9895

[[comparisons]]
name = "venue"
column = "venue"
normalizer = "ascii_fold"
comparator = "jaro_winkler"
[[comparisons.levels]]
label = "high"
threshold = 0.85
m = 0.65
u = 0.02
[[comparisons.levels]]
label = "else"
m = 0.35
u = 0.98

[[comparisons]]
name = "year"
column = "year"
normalizer = "lower_trim"
comparator = "numeric_tolerance"
[[comparisons.levels]]
label = "exact"
threshold = 0.0
m = 0.88
u = 0.08
[[comparisons.levels]]
label = "within_1"
threshold = 1.0
m = 0.08
u = 0.16
[[comparisons.levels]]
label = "else"
m = 0.04
u = 0.76
"""

AMAZON_GOOGLE_MODEL_TOML = """
name = "amazon_google"
link_mode = "link_only"
id_column = "id"
display_column = "title"
prior_lambda = 0.0003
match_threshold = 0.85
review_threshold = 0.15
anti_chaining = true

[[blocking]]
kind = "minhash_lsh"
name = "lsh_title"
column = "title"
normalizer = "ascii_fold"
num_hashes = 48
bands = 16
shingle_k = 3
max_block_size = 500
stop_tokens = ["the", "for", "with", "and", "software", "edition", "new", "version"]

[[blocking]]
kind = "equi"
name = "title_prefix6"
max_block_size = 500
fields = [
  { column = "title", normalizer = "ascii_fold", prefix_len = 6 },
]

[[blocking]]
kind = "sorted_neighborhood"
name = "snm_title"
column = "title"
normalizer = "ascii_fold"
window = 12
max_block_size = 500

[[comparisons]]
name = "title_tri"
column = "title"
normalizer = "ascii_fold"
comparator = "cosine_trigram"
[[comparisons.levels]]
label = "very_high"
threshold = 0.75
m = 0.40
u = 0.0001
[[comparisons.levels]]
label = "high"
threshold = 0.55
m = 0.35
u = 0.001
[[comparisons.levels]]
label = "med"
threshold = 0.38
m = 0.17
u = 0.015
[[comparisons.levels]]
label = "else"
m = 0.08
u = 0.9839

[[comparisons]]
name = "description"
column = "description"
normalizer = "ascii_fold"
comparator = "jaccard_tokens"
[[comparisons.levels]]
label = "high"
threshold = 0.40
m = 0.45
u = 0.0005
[[comparisons.levels]]
label = "med"
threshold = 0.18
m = 0.35
u = 0.01
[[comparisons.levels]]
label = "else"
m = 0.20
u = 0.9895

[[comparisons]]
name = "manufacturer"
column = "manufacturer"
normalizer = "ascii_fold"
comparator = "jaro_winkler"
[[comparisons.levels]]
label = "high"
threshold = 0.85
m = 0.65
u = 0.02
[[comparisons.levels]]
label = "else"
m = 0.35
u = 0.98

[[comparisons]]
name = "price"
column = "price"
normalizer = "none"
comparator = "relative_numeric_tolerance"
[[comparisons.levels]]
label = "within_5pct"
threshold = 0.05
m = 0.45
u = 0.04
[[comparisons.levels]]
label = "within_15pct"
threshold = 0.15
m = 0.30
u = 0.12
[[comparisons.levels]]
label = "else"
m = 0.25
u = 0.84
"""


def _read_leipzig_csv(zf: zipfile.ZipFile, name: str) -> pd.DataFrame:
    with zf.open(name) as f:
        raw = f.read()
    # Clean UTF-8 BOM if present, decode latin1/utf-8 cleanly
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin1")
    from io import StringIO
    df = pd.read_csv(StringIO(text), dtype=str).fillna("")
    df.columns = [c.strip().strip('"').lstrip("\ufeff") for c in df.columns]
    return df


def _clean_price(val: str) -> str:
    s = str(val).strip().lower().replace(" gbp", "").replace("gbp", "").replace("$", "").strip()
    if not s:
        return ""
    try:
        v = float(s)
        if not math.isfinite(v) or v <= 0.0:
            return ""
        return f"{v:.2f}"
    except ValueError:
        return ""


def run_suite_2(rmatch_bin: Path, data_dir: Path) -> dict[str, Any]:
    print("\n=== Suite 2: Structured & Product M:N Linkage (DBLP-ACM, DBLP-Scholar, Amazon-Google) ===")
    results: dict[str, Any] = {}

    specs = [
        ("dblp_acm", "DBLP-ACM.zip", "DBLP2.csv", "ACM.csv", "DBLP-ACM_perfectMapping.csv", "idDBLP", "idACM", BIBLIO_MODEL_TOML, "biblio"),
        ("dblp_scholar", "DBLP-Scholar.zip", "DBLP1.csv", "Scholar.csv", "DBLP-Scholar_perfectMapping.csv", "idDBLP", "idScholar", BIBLIO_MODEL_TOML, "biblio"),
        ("amazon_google", "Amazon-GoogleProducts.zip", "Amazon.csv", "GoogleProducts.csv", "Amzon_GoogleProducts_perfectMapping.csv", "idAmazon", "idGoogleBase", AMAZON_GOOGLE_MODEL_TOML, "product"),
    ]

    for tag, zname, left_fn, right_fn, map_fn, map_l, map_r, model_toml, kind in specs:
        with zipfile.ZipFile(data_dir / zname) as zf:
            df_l = _read_leipzig_csv(zf, left_fn)
            df_r = _read_leipzig_csv(zf, right_fn)
            df_m = _read_leipzig_csv(zf, map_fn)

        if kind == "product":
            if "name" in df_r.columns and "title" not in df_r.columns:
                df_r = df_r.rename(columns={"name": "title"})
            for df in (df_l, df_r):
                df["price"] = df["price"].map(_clean_price)
        else:
            for df in (df_l, df_r):
                df["year"] = df["year"].map(lambda s: re.sub(r"\.0$", "", str(s).strip()))

        gt_pairs = {(str(a).strip(), str(b).strip()) for a, b in zip(df_m[map_l], df_m[map_r])}
        left_ids = set(df_l["id"].astype(str).str.strip())

        with tempfile.TemporaryDirectory(prefix=f"rmatch_s2_{tag}_") as td:
            td_p = Path(td)
            p_l = td_p / "left.parquet"
            p_r = td_p / "right.parquet"
            df_l.to_parquet(p_l, index=False)
            df_r.to_parquet(p_r, index=False)
            model_p = td_p / "model.toml"
            out_pairs = td_p / "pairs.parquet"
            model_p.write_text(model_toml, encoding="utf-8")

            rm_sec, rm_rss, _, _ = run_with_rss([
                str(rmatch_bin), "link",
                "--left", str(p_l), "--right", str(p_r),
                "--model", str(model_p),
                "--out-pairs", str(out_pairs),
                "--train-em",
            ])
            pdf = pd.read_parquet(out_pairs)
            rm_pairs = []
            for row in pdf.itertuples(index=False):
                lk, rk = str(row.left_key), str(row.right_key)
                if lk not in left_ids:
                    lk, rk = rk, lk
                rm_pairs.append(((lk, rk), float(row.match_probability)))
            rm_acc = pairwise_metrics(rm_pairs, gt_pairs, threshold=0.85)

            splink_s2_script = """
import json, re, sys, time, pandas as pd
from splink import Linker, SettingsCreator, DuckDBAPI, block_on
import splink.comparison_library as cl
import splink.comparison_level_library as cll

cfg = json.loads(open(sys.argv[1]).read())
t0 = time.perf_counter()
dfl = pd.read_parquet(cfg["left"])
dfr = pd.read_parquet(cfg["right"])

def norm_t(s):
    v = re.sub(r"\\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(s or "").lower())).strip()
    return v if len(v) >= 2 else None

def clean_s(s):
    v = str(s or "").strip()
    return v if len(v) >= 2 else None

for d in (dfl, dfr):
    d["title_norm"] = d["title"].map(norm_t)
    d["t_pref6"] = d["title_norm"].map(lambda x: x[:6] if isinstance(x, str) else None)
    toks = d["title_norm"].map(lambda x: x.split() if isinstance(x, str) else [])
    d["t_first"] = toks.map(lambda xs: xs[0] if xs else None)
    d["t_second"] = toks.map(lambda xs: xs[1] if len(xs) > 1 else None)
    for col in d.columns:
        if col not in ("id", "title_norm", "t_pref6", "t_first", "t_second"):
            d[col] = d[col].map(clean_s)

if cfg["kind"] == "biblio":
    dfl["year_s"] = dfl["year"].replace("", None)
    dfr["year_s"] = dfr["year"].replace("", None)
    settings = SettingsCreator(
        link_type="link_only",
        unique_id_column_name="id",
        blocking_rules_to_generate_predictions=[
            block_on("t_pref6", "year_s"),
            block_on("t_first", "t_second"),
        ],
        comparisons=[
            cl.JaroWinklerAtThresholds("title_norm", [0.95, 0.85]),
            cl.JaccardAtThresholds("authors", [0.5, 0.25]),
            cl.JaroWinklerAtThresholds("venue", [0.85]),
            cl.ExactMatch("year_s"),
        ],
    )
    api = DuckDBAPI()
    linker = Linker([api.register(dfl), api.register(dfr)], settings, log_level="ERROR")
    linker.training.estimate_u_using_random_sampling(max_pairs=2e5, seed=42)
    linker.training.estimate_parameters_using_expectation_maximisation(block_on("t_pref6", "year_s"))
    linker.training.estimate_parameters_using_expectation_maximisation(block_on("t_first", "t_second"))
    preds = linker.inference.predict(threshold_match_probability=0.20).as_pandas_dataframe()
else:
    dfl["price_f"] = pd.to_numeric(dfl["price"].replace("", None), errors="coerce")
    dfr["price_f"] = pd.to_numeric(dfr["price"].replace("", None), errors="coerce")
    # Pick longest informative token (>= 4 chars) & token arrays for fairer product linkage in Splink SQL
    stop = {"the", "for", "with", "and", "software", "edition", "new", "version", "pro", "mac", "win", "pc"}
    for d in (dfl, dfr):
        d["t_long"] = d["title_norm"].map(
            lambda x: max((w for w in x.split() if len(w) >= 4 and w not in stop), key=len, default=None) if isinstance(x, str) else None
        )
        d["t_toks"] = d["title_norm"].map(
            lambda x: list(dict.fromkeys(w for w in x.split() if len(w) >= 2 and w not in stop)) if isinstance(x, str) else None
        )
        d["desc_toks"] = d["description"].map(
            lambda x: list(dict.fromkeys(w for w in (norm_t(x) or "").split() if len(w) >= 4 and w not in stop))[:40] or None
        )
    settings = SettingsCreator(
        link_type="link_only",
        unique_id_column_name="id",
        blocking_rules_to_generate_predictions=[
            block_on("t_pref6"),
            block_on("t_first", "t_second"),
            block_on("t_long"),
        ],
        comparisons=[
            cl.ArrayIntersectAtSizes("t_toks", [4, 2, 1]),
            cl.JaroWinklerAtThresholds("title_norm", [0.90, 0.80]),
            cl.ArrayIntersectAtSizes("desc_toks", [5, 2]),
            cl.JaroWinklerAtThresholds("manufacturer", [0.85]),
            cl.CustomComparison(
                output_column_name="price_f",
                comparison_levels=[
                    cll.NullLevel("price_f"),
                    cll.CustomLevel(
                        "abs(price_f_l - price_f_r) / greatest(price_f_l, price_f_r, 1e-9) <= 0.05",
                        label_for_charts="within_5pct",
                    ),
                    cll.CustomLevel(
                        "abs(price_f_l - price_f_r) / greatest(price_f_l, price_f_r, 1e-9) <= 0.15",
                        label_for_charts="within_15pct",
                    ),
                    cll.ElseLevel(),
                ],
            ),
        ],
    )
    api = DuckDBAPI()
    linker = Linker([api.register(dfl), api.register(dfr)], settings, log_level="ERROR")
    linker.training.estimate_u_using_random_sampling(max_pairs=2e5, seed=42)
    try:
        linker.training.estimate_parameters_using_expectation_maximisation(block_on("t_pref6"))
    except ValueError:
        pass
    try:
        linker.training.estimate_parameters_using_expectation_maximisation(block_on("t_long"))
    except ValueError:
        pass
    preds = linker.inference.predict(threshold_match_probability=0.15).as_pandas_dataframe()

elapsed = time.perf_counter() - t0
pairs = [[str(r.id_l), str(r.id_r), float(r.match_probability)] for r in preds.itertuples(index=False)]
open(sys.argv[2], "w").write(json.dumps({"elapsed_s": elapsed, "pairs": pairs}))
"""
            sp_wall, sp_rss, sp_out = run_splink_isolated(
                splink_s2_script, {"left": str(p_l), "right": str(p_r), "kind": kind}
            )
            sp_pairs = [((a, b), p) for a, b, p in sp_out["pairs"]]
            sp_acc = pairwise_metrics(sp_pairs, gt_pairs, threshold=0.85)

        results[tag] = {
            "rows_left": len(df_l),
            "rows_right": len(df_r),
            "gt_matches": len(gt_pairs),
            "rmatch": {"time_s": round(rm_sec, 3), "peak_rss_mib": round(rm_rss, 1), **rm_acc},
            "splink": {"time_s": round(sp_out["elapsed_s"], 3), "wall_s": round(sp_wall, 3), "peak_rss_mib": round(sp_rss, 1), **sp_acc},
        }
        print(f"  {tag:14s} | rmatch: {rm_sec:.2f}s, RSS={rm_rss:.0f} MiB, CandRec={rm_acc['candidate_recall_at_review']:.4f} F1={rm_acc['f1']:.4f} PR-AUC={rm_acc['pr_auc']:.4f}")
        print(f"  {tag:14s} | Splink: {sp_out['elapsed_s']:.2f}s (wall {sp_wall:.2f}s), RSS={sp_rss:.0f} MiB, CandRec={sp_acc['candidate_recall_at_review']:.4f} F1={sp_acc['f1']:.4f} PR-AUC={sp_acc['pr_auc']:.4f}")

    return results


# ---------------------------------------------------------------------------
# Suite 3: OpenSanctions pairs-20251209.json.gz Slice 3A (Cyrillic vs Latin)
# ---------------------------------------------------------------------------

OPENSANCTIONS_MODEL_TOML = """
name = "opensanctions_cross_script"
link_mode = "dedupe"
id_column = "id"
display_column = "name"
prior_lambda = 0.0005
match_threshold = 0.80
review_threshold = 0.15
anti_chaining = true

[[blocking]]
kind = "equi"
name = "phonetic_name6"
max_block_size = 500
fields = [
  { column = "name", normalizer = "phonetic", prefix_len = 6 },
]

[[blocking]]
kind = "sorted_neighborhood"
name = "snm_name_tokens"
column = "name"
normalizer = "name_tokens"
window = 10
max_block_size = 500

[[blocking]]
kind = "minhash_lsh"
name = "lsh_name"
column = "name"
normalizer = "name_tokens"
num_hashes = 32
bands = 8
shingle_k = 3
max_block_size = 500

[[blocking]]
kind = "equi"
name = "dob_country"
max_block_size = 300
fields = [
  { column = "dob", normalizer = "date" },
  { column = "country", normalizer = "lower_trim" },
]

[[comparisons]]
name = "name_me"
column = "name"
normalizer = "name_tokens"
comparator = "monge_elkan"
[[comparisons.levels]]
label = "exact"
threshold = 0.96
m = 0.55
u = 0.0001
tf_adjustment = true
tf_weight = 0.6
[[comparisons.levels]]
label = "high_me"
threshold = 0.86
m = 0.30
u = 0.002
[[comparisons.levels]]
label = "med_me"
threshold = 0.76
m = 0.10
u = 0.02
[[comparisons.levels]]
label = "else"
m = 0.05
u = 0.9779

[[comparisons]]
name = "aliases"
column = "aliases"
normalizer = "alias_kz_ru_lat"
comparator = "alias_best_match"
[[comparisons.levels]]
label = "exact_alias"
threshold = 0.96
m = 0.55
u = 0.0002
[[comparisons.levels]]
label = "high_alias"
threshold = 0.86
m = 0.25
u = 0.004
[[comparisons.levels]]
label = "else"
m = 0.20
u = 0.9958

[[comparisons]]
name = "dob"
column = "dob"
normalizer = "date"
comparator = "date_tolerance_days"
[[comparisons.levels]]
label = "exact"
threshold = 0.0
m = 0.80
u = 0.0005
[[comparisons.levels]]
label = "within_365d"
threshold = 365.0
m = 0.10
u = 0.02
[[comparisons.levels]]
label = "else"
m = 0.10
u = 0.9795

[[comparisons]]
name = "country"
column = "country"
normalizer = "lower_trim"
comparator = "exact"
[[comparisons.levels]]
label = "exact"
threshold = 1.0
m = 0.80
u = 0.12
[[comparisons.levels]]
label = "else"
m = 0.20
u = 0.88

[[comparisons]]
name = "schema"
column = "schema"
normalizer = "lower_trim"
comparator = "exact"
cannot_link_on_mismatch = true
[[comparisons.levels]]
label = "exact"
threshold = 1.0
m = 0.98
u = 0.55
[[comparisons.levels]]
label = "else"
m = 0.02
u = 0.45
"""


def _extract_os_entity(ent: dict[str, Any]) -> dict[str, str]:
    props = ent.get("properties") or {}
    caption = str(ent.get("caption") or "").strip()
    names = [str(x).strip() for x in (props.get("name") or []) if str(x).strip()]
    name = caption if caption else (names[0] if names else "")
    alias_vals: list[str] = []
    for k in ("name", "alias", "weakAlias"):
        for v in (props.get(k) or []):
            sv = str(v).strip()
            if sv and sv not in alias_vals:
                alias_vals.append(sv)
    aliases_json = json.dumps(alias_vals[:16], ensure_ascii=False) if alias_vals else ""
    dobs = props.get("birthDate") or props.get("incorporationDate") or []
    dob = str(dobs[0]).strip() if dobs else ""
    countries = props.get("country") or props.get("nationality") or []
    country = str(countries[0]).strip().lower() if countries else ""
    schema = str(ent.get("schema") or "").strip()
    return {
        "id": str(ent.get("id") or ""),
        "name": name,
        "aliases": aliases_json,
        "dob": dob,
        "country": country,
        "schema": schema,
    }


def _is_cyrillic_only_or_has_cyr(s: str) -> bool:
    return bool(CYR_RE.search(s))


def _is_latin_only(s: str) -> bool:
    return bool(LAT_RE.search(s)) and not bool(CYR_RE.search(s))


def run_suite_3(rmatch_bin: Path, data_dir: Path) -> dict[str, Any]:
    print("\n=== Suite 3: OpenSanctions pairs-20251209 Slice 3A (Strictly Cyrillic vs Latin) ===")
    gz_path = data_dir / "pairs-20251209.json.gz"
    cache_pq = data_dir / "_slice3a_v2_entities.parquet"
    cache_gt = data_dir / "_slice3a_v2_gt.json"

    if cache_pq.exists() and cache_gt.exists():
        ent_df = pd.read_parquet(cache_pq)
        gt_obj = json.loads(cache_gt.read_text(encoding="utf-8"))
        gt_pos = {tuple(x) for x in gt_obj["pos"]}
        gt_neg = {tuple(x) for x in gt_obj["neg"]}
    else:
        t_scan = time.perf_counter()
        entities: dict[str, dict[str, str]] = {}
        gt_pos = set()
        gt_neg = set()
        total_lines = 0
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            for line in f:
                total_lines += 1
                obj = json.loads(line)
                j = obj.get("judgement")
                if j not in ("positive", "negative"):
                    continue
                le = _extract_os_entity(obj["left"])
                re_ = _extract_os_entity(obj["right"])
                if not le["id"] or not re_["id"] or le["id"] == re_["id"]:
                    continue
                ln, rn = le["name"], re_["name"]
                is_cross = (_is_cyrillic_only_or_has_cyr(ln) and _is_latin_only(rn)) or (
                    _is_latin_only(ln) and _is_cyrillic_only_or_has_cyr(rn)
                )
                if not is_cross:
                    continue
                entities.setdefault(le["id"], le)
                entities.setdefault(re_["id"], re_)
                pair = (le["id"], re_["id"]) if le["id"] < re_["id"] else (re_["id"], le["id"])
                if j == "positive":
                    gt_pos.add(pair)
                else:
                    gt_neg.add(pair)
        # Ensure disjoint (in case of duplicate judgement lines)
        gt_neg -= gt_pos
        ent_df = pd.DataFrame(list(entities.values()))
        ent_df.to_parquet(cache_pq, index=False)
        cache_gt.write_text(json.dumps({"pos": sorted(gt_pos), "neg": sorted(gt_neg)}), encoding="utf-8")
        print(f"  Scanned {total_lines:,} lines in {time.perf_counter() - t_scan:.1f}s -> {len(ent_df):,} entities, {len(gt_pos):,} pos + {len(gt_neg):,} neg cross-script pairs")

    print(f"  Slice 3A: {len(ent_df):,} entities | {len(gt_pos) + len(gt_neg):,} judged pairs ({len(gt_pos):,} pos, {len(gt_neg):,} neg)")

    with tempfile.TemporaryDirectory(prefix="rmatch_s3_") as td:
        td_p = Path(td)
        model_p = td_p / "os.toml"
        out_pairs = td_p / "pairs.parquet"
        model_p.write_text(OPENSANCTIONS_MODEL_TOML, encoding="utf-8")

        # 3.1 rmatch out-of-the-box
        rm_sec, rm_rss, _, _ = run_with_rss([
            str(rmatch_bin), "dedupe",
            "--input", str(cache_pq),
            "--model", str(model_p),
            "--out-pairs", str(out_pairs),
            "--train-em",
        ])
        pdf = pd.read_parquet(out_pairs)
        rm_pairs = []
        for row in pdf.itertuples(index=False):
            a, b = str(row.left_key), str(row.right_key)
            pair = (a, b) if a < b else (b, a)
            if not row.vetoed:
                rm_pairs.append((pair, float(row.match_probability)))
        rm_acc = pairwise_metrics(rm_pairs, gt_pos, threshold=0.80, gt_neg=gt_neg)

        # 3.2 Splink 5.0 out-of-the-box vs 3.3 Splink 5.0 + pure-Python translit
        splink_s3_script = """
import json, re, sys, time, pandas as pd
from splink import Linker, SettingsCreator, DuckDBAPI, block_on
import splink.comparison_library as cl

cfg = json.loads(open(sys.argv[1]).read())
t0 = time.perf_counter()
df = pd.read_parquet(cfg["parquet"])
if cfg["translit"]:
    tmap = str.maketrans({
        "а":"a","ә":"a","б":"b","в":"v","г":"g","ғ":"g","ґ":"g","д":"d","е":"e","ё":"e","є":"e",
        "ж":"zh","з":"z","и":"i","і":"i","ї":"i","й":"i","к":"k","қ":"k","л":"l","м":"m","н":"n",
        "ң":"n","о":"o","ө":"o","п":"p","р":"r","с":"s","т":"t","у":"u","ұ":"u","ү":"u","ў":"u",
        "ф":"f","х":"h","һ":"h","ц":"ts","ч":"ch","ш":"sh","щ":"sh","ъ":"","ы":"i","ь":"","э":"e",
        "ю":"yu","я":"ya",
    })
    def norm_name(s):
        s = str(s or "").lower().translate(tmap)
        s = re.sub(r"[^a-z0-9 ]+", " ", s)
        toks = sorted(set(s.split()))
        v = " ".join(toks)
        return v if len(v) >= 2 else None
    df["name_cmp"] = df["name"].map(norm_name)
else:
    df["name_cmp"] = df["name"].fillna("").str.lower().str.strip().map(lambda v: v if len(v) >= 2 else None)

df["name_p4"] = df["name_cmp"].map(lambda x: x[:4] if isinstance(x, str) else None)
df["dob_s"] = df["dob"].replace("", None)
df["country_s"] = df["country"].replace("", None)
df["name_tok1"] = df["name_cmp"].map(lambda x: x.split()[0] if isinstance(x, str) and x.split() else None)
df["name_tok2"] = df["name_cmp"].map(lambda x: x.split()[-1] if isinstance(x, str) and len(x.split()) > 1 else None)

# Fair SQL skew guard matching rmatch's max_block_size=500 so Splink does not blow up on common tokens/prefixes
if cfg.get("skew_guard", True):
    for col in ("name_p4", "name_tok1", "name_tok2"):
        vc = df[col].value_counts()
        skewed = set(vc[vc > 500].index)
        if skewed:
            df.loc[df[col].isin(skewed), col] = None

settings = SettingsCreator(
    link_type="dedupe_only",
    unique_id_column_name="id",
    blocking_rules_to_generate_predictions=[
        block_on("name_p4"),
        block_on("name_tok1"),
        block_on("name_tok2"),
        block_on("dob_s", "country_s"),
    ],
    comparisons=[
        cl.JaroWinklerAtThresholds("name_cmp", [0.95, 0.88, 0.78]).configure(term_frequency_adjustments=True),
        cl.JaccardAtThresholds("name_cmp", [0.85, 0.50]),
        cl.ExactMatch("dob_s"),
        cl.ExactMatch("country_s"),
        cl.ExactMatch("schema"),
    ],
)
api = DuckDBAPI()
linker = Linker(api.register(df), settings, log_level="ERROR")
linker.training.estimate_u_using_random_sampling(max_pairs=2e5, seed=42)
for br in (block_on("dob_s", "country_s"), block_on("name_tok1")):
    try:
        linker.training.estimate_parameters_using_expectation_maximisation(br)
    except ValueError:
        pass
preds = linker.inference.predict(threshold_match_probability=0.15).as_pandas_dataframe()
elapsed = time.perf_counter() - t0
pairs = []
for r in preds.itertuples(index=False):
    a, b = str(r.id_l), str(r.id_r)
    if a > b:
        a, b = b, a
    pairs.append([a, b, float(r.match_probability)])
open(sys.argv[2], "w").write(json.dumps({"elapsed_s": elapsed, "pairs": pairs}))
"""
        sp_raw_wall, sp_raw_rss, sp_raw_out = run_splink_isolated(
            splink_s3_script, {"parquet": str(cache_pq), "translit": False, "skew_guard": True}
        )
        sp_raw_acc = pairwise_metrics([((a, b), p) for a, b, p in sp_raw_out["pairs"]], gt_pos, threshold=0.80, gt_neg=gt_neg)

        sp_tr_wall, sp_tr_rss, sp_tr_out = run_splink_isolated(
            splink_s3_script, {"parquet": str(cache_pq), "translit": True, "skew_guard": True}
        )
        sp_tr_acc = pairwise_metrics([((a, b), p) for a, b, p in sp_tr_out["pairs"]], gt_pos, threshold=0.80, gt_neg=gt_neg)

    print(f"  rmatch (out-of-box)    | {rm_sec:.2f}s, RSS={rm_rss:.0f} MiB, CandRec={rm_acc['candidate_recall_at_review']:.4f}, F1={rm_acc['f1']:.4f}, PR-AUC={rm_acc['pr_auc']:.4f}, Spec={rm_acc['hard_neg_specificity']:.4f}")
    print(f"  Splink 5 (raw+skewgrd) | {sp_raw_out['elapsed_s']:.2f}s (wall {sp_raw_wall:.2f}s), RSS={sp_raw_rss:.0f} MiB, CandRec={sp_raw_acc['candidate_recall_at_review']:.4f}, F1={sp_raw_acc['f1']:.4f}, PR-AUC={sp_raw_acc['pr_auc']:.4f}, Spec={sp_raw_acc['hard_neg_specificity']:.4f}")
    print(f"  Splink 5 + Py translit | {sp_tr_out['elapsed_s']:.2f}s (wall {sp_tr_wall:.2f}s), RSS={sp_tr_rss:.0f} MiB, CandRec={sp_tr_acc['candidate_recall_at_review']:.4f}, F1={sp_tr_acc['f1']:.4f}, PR-AUC={sp_tr_acc['pr_auc']:.4f}, Spec={sp_tr_acc['hard_neg_specificity']:.4f}")

    return {
        "entities": len(ent_df),
        "judged_pairs": len(gt_pos) + len(gt_neg),
        "judged_pos": len(gt_pos),
        "judged_neg": len(gt_neg),
        "rmatch_oob": {"time_s": round(rm_sec, 3), "peak_rss_mib": round(rm_rss, 1), **rm_acc},
        "splink_oob": {"time_s": round(sp_raw_out["elapsed_s"], 3), "wall_s": round(sp_raw_wall, 3), "peak_rss_mib": round(sp_raw_rss, 1), **sp_raw_acc},
        "splink_translit": {"time_s": round(sp_tr_out["elapsed_s"], 3), "wall_s": round(sp_tr_wall, 3), "peak_rss_mib": round(sp_tr_rss, 1), **sp_tr_acc},
    }


# ---------------------------------------------------------------------------
# Suite 4: Leipzig MusicBrainz 200K & MusicBrainz 2M + Spill + Online Match
# ---------------------------------------------------------------------------

MUSICBRAINZ_MODEL_TOML = """
name = "musicbrainz_dedupe"
link_mode = "dedupe"
id_column = "TID"
display_column = "title"
prior_lambda = 0.00001
match_threshold = 0.85
review_threshold = 0.50
anti_chaining = true
anti_chaining_cut_threshold = 0.65
anti_chaining_missing_edge_penalty = 0.10

[[blocking]]
kind = "equi"
name = "title_prefix8"
max_block_size = 200
fields = [
  { column = "title", normalizer = "ascii_fold", prefix_len = 8 },
]

[[blocking]]
kind = "equi"
name = "artist_year"
max_block_size = 200
fields = [
  { column = "artist", normalizer = "ascii_fold", prefix_len = 8 },
  { column = "year", normalizer = "lower_trim" },
]

[[blocking]]
kind = "equi"
name = "album_number"
max_block_size = 200
fields = [
  { column = "album", normalizer = "ascii_fold", prefix_len = 8 },
  { column = "number", normalizer = "lower_trim" },
]

[[comparisons]]
name = "title"
column = "title"
normalizer = "ascii_fold"
comparator = "jaro_winkler"
[[comparisons.levels]]
label = "exact"
threshold = 0.99
m = 0.68
u = 0.00005
tf_adjustment = true
tf_weight = 0.7
[[comparisons.levels]]
label = "high_jw"
threshold = 0.85
m = 0.24
u = 0.002
[[comparisons.levels]]
label = "else"
m = 0.08
u = 0.99795

[[comparisons]]
name = "artist"
column = "artist"
normalizer = "ascii_fold"
comparator = "jaro_winkler"
[[comparisons.levels]]
label = "exact"
threshold = 0.99
m = 0.72
u = 0.0005
tf_adjustment = true
tf_weight = 0.6
[[comparisons.levels]]
label = "high_jw"
threshold = 0.85
m = 0.18
u = 0.005
[[comparisons.levels]]
label = "else"
m = 0.10
u = 0.9945

[[comparisons]]
name = "album"
column = "album"
normalizer = "ascii_fold"
comparator = "jaro_winkler"
[[comparisons.levels]]
label = "exact"
threshold = 0.99
m = 0.65
u = 0.0005
[[comparisons.levels]]
label = "high_jw"
threshold = 0.85
m = 0.20
u = 0.005
[[comparisons.levels]]
label = "else"
m = 0.15
u = 0.9945

[[comparisons]]
name = "number"
column = "number"
normalizer = "lower_trim"
comparator = "exact"
[[comparisons.levels]]
label = "exact"
threshold = 1.0
m = 0.78
u = 0.06
[[comparisons.levels]]
label = "else"
m = 0.22
u = 0.94

[[comparisons]]
name = "year"
column = "year"
normalizer = "lower_trim"
comparator = "exact"
[[comparisons.levels]]
label = "exact"
threshold = 1.0
m = 0.80
u = 0.05
[[comparisons.levels]]
label = "else"
m = 0.20
u = 0.95

[[comparisons]]
name = "length"
column = "length"
normalizer = "lower_trim"
comparator = "exact"
[[comparisons.levels]]
label = "exact"
threshold = 1.0
m = 0.60
u = 0.005
[[comparisons.levels]]
label = "else"
m = 0.40
u = 0.995
"""


def _prepare_musicbrainz_parquet(dapo_path: Path, out_pq: Path, out_gt_pq: Path) -> int:
    if out_pq.exists() and out_gt_pq.exists():
        return int(duckdb.sql(f"SELECT COUNT(*) FROM read_parquet('{_sql_path(out_pq)}')").fetchall()[0][0])
    con = duckdb.connect()
    # Read with DuckDB auto CSV (handles quotes, empty fields, UTF-8 cleanly and fast!)
    con.execute(
        f"""
        COPY (
            SELECT
                CAST(TID AS VARCHAR) AS TID,
                COALESCE(CAST(number AS VARCHAR), '') AS number,
                COALESCE(CAST(title AS VARCHAR), '') AS title,
                COALESCE(CAST(length AS VARCHAR), '') AS length,
                COALESCE(CAST(artist AS VARCHAR), '') AS artist,
                COALESCE(CAST(album AS VARCHAR), '') AS album,
                COALESCE(CAST(year AS VARCHAR), '') AS year,
                COALESCE(CAST(language AS VARCHAR), '') AS language
            FROM read_csv('{_sql_path(dapo_path)}', header=true, all_varchar=true, ignore_errors=true)
            WHERE TID IS NOT NULL
        ) TO '{_sql_path(out_pq)}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT CAST(TID AS VARCHAR) AS TID, CAST(CID AS VARCHAR) AS CID
            FROM read_csv('{_sql_path(dapo_path)}', header=true, all_varchar=true, ignore_errors=true)
            WHERE TID IS NOT NULL
        ) TO '{_sql_path(out_gt_pq)}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )
    return int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{_sql_path(out_pq)}')").fetchall()[0][0])


def run_suite_4(rmatch_bin: Path, ffi_lib: Path, data_dir: Path) -> dict[str, Any]:
    print("\n=== Suite 4: Leipzig MusicBrainz 200K & 2M (Multi-Source Dedupe + Spill + RMATCH01 Online Match) ===")
    results: dict[str, Any] = {}

    for tag, dapo_name in [("musicbrainz_200k", "musicbrainz-200-A01.csv.dapo"), ("musicbrainz_2m", "musicbrainz-2000-A01.csv.dapo")]:
        dapo_p = data_dir / dapo_name
        clean_pq = data_dir / f"_{tag}_clean.parquet"
        gt_pq = data_dir / f"_{tag}_gt.parquet"
        n_rows = _prepare_musicbrainz_parquet(dapo_p, clean_pq, gt_pq)
        gt_df = pd.read_parquet(gt_pq)
        truth_ids = gt_df["CID"].tolist()
        tids = gt_df["TID"].tolist()
        true_clusters = int(gt_df["CID"].nunique())

        with tempfile.TemporaryDirectory(prefix=f"rmatch_s4_{tag}_") as td:
            td_p = Path(td)
            model_p = td_p / "mb.toml"
            model_p.write_text(MUSICBRAINZ_MODEL_TOML, encoding="utf-8")
            out_cl = td_p / "clusters.parquet"
            out_idx = td_p / f"{tag}.rmatch"

            # 4A: rmatch in-memory (with full memory stats including private heap)
            rm_sec, rm_rss, rm_priv, _, _ = run_with_mem_stats([
                str(rmatch_bin), "dedupe",
                "--input", str(clean_pq),
                "--model", str(model_p),
                "--out-clusters", str(out_cl),
                "--train-em",
            ])
            cl_df = pd.read_parquet(out_cl)
            pred_map = dict(zip(cl_df["record_key"].astype(str), cl_df["cluster_id"].astype(int)))
            rm_acc = cluster_f1_contingency(truth_ids, [pred_map[k] for k in tids])

            # 4A-spill: Verify --force-spill parity on 200K
            spill_parity_ok: bool | None = None
            if tag == "musicbrainz_200k":
                out_cl_spill = td_p / "clusters_spill.parquet"
                run_with_mem_stats([
                    str(rmatch_bin), "dedupe",
                    "--input", str(clean_pq),
                    "--model", str(model_p),
                    "--out-clusters", str(out_cl_spill),
                    "--train-em",
                    "--force-spill",
                    "--memory-budget-mb", "16",
                ])
                cl_sp_df = pd.read_parquet(out_cl_spill)
                pred_sp_map = dict(zip(cl_sp_df["record_key"].astype(str), cl_sp_df["cluster_id"].astype(int)))
                sp_parity_acc = cluster_f1_contingency(truth_ids, [pred_sp_map[k] for k in tids])
                spill_parity_ok = (sp_parity_acc["f1"] == rm_acc["f1"] and sp_parity_acc["tp"] == rm_acc["tp"])

            # Train EM model once on a representative sample so --external uses calibrated m/u probabilities
            trained_model_p = td_p / "mb_trained.toml"
            train_sample_pq = clean_pq
            if n_rows > 200_000:
                train_sample_pq = td_p / "train_sample.parquet"
                duckdb.sql(
                    f"COPY (SELECT * FROM read_parquet('{_sql_path(clean_pq)}') USING SAMPLE 100000 ROWS (reservoir, 42)) "
                    f"TO '{_sql_path(train_sample_pq)}' (FORMAT PARQUET);"
                )
            train_sec, _, _, _, _ = run_with_mem_stats([
                str(rmatch_bin), "train",
                "--input", str(train_sample_pq),
                "--model", str(model_p),
                "--out", str(trained_model_p),
            ])

            # 4B: rmatch --external (disk-backed bounded RAM pipeline using EM-trained model)
            out_cl_ext = td_p / "clusters_external.parquet"
            ext_budget = "64" if tag == "musicbrainz_200k" else "128"
            ext_sec, ext_rss, ext_priv, _, _ = run_with_mem_stats([
                str(rmatch_bin), "dedupe",
                "--external",
                "--input", str(clean_pq),
                "--model", str(trained_model_p),
                "--out-clusters", str(out_cl_ext),
                "--memory-budget-mb", ext_budget,
            ])
            cl_ext_df = pd.read_parquet(out_cl_ext)
            pred_ext_map = dict(zip(cl_ext_df["record_key"].astype(str), cl_ext_df["cluster_id"].astype(int)))
            rm_ext_acc = cluster_f1_contingency(truth_ids, [pred_ext_map[k] for k in tids])

            # 4C: Build real RMATCH01 index (streaming --external with explicit budget) & measure mmap open + warm_hybrid + online match
            idx_sec, idx_rss, idx_priv, _, _ = run_with_mem_stats([
                str(rmatch_bin), "build-index",
                "--external",
                "--input", str(clean_pq),
                "--model", str(trained_model_p),
                "--out", str(out_idx),
                "--dataset", tag,
                "--memory-budget-mb", ext_budget,
            ])
            sample_df = duckdb.sql(
                f"SELECT title, artist, album, number, year, length FROM read_parquet('{_sql_path(clean_pq)}') USING SAMPLE 220 ROWS (reservoir, 42)"
            ).df()
            sample_queries = [
                {k: str(v) for k, v in row.items() if v}
                for row in sample_df.to_dict(orient="records")
            ]
            miss_queries = [
                {"title": f"Unmatched Track Zyxwvu {i}", "artist": f"Unknown Artist {i}", "album": "NoSuchAlbum", "year": "1901"}
                for i in range(60)
            ]
            online_stats = bench_rmatch_online_ffi(ffi_lib, out_idx, sample_queries, miss_queries=miss_queries)
            online_stats["build_s"] = round(idx_sec, 3)
            online_stats["build_peak_rss_mib"] = round(idx_rss, 1)
            online_stats["build_peak_private_mib"] = round(idx_priv, 1)

            # 4D: Splink 5.0 (DuckDB)
            splink_s4_script = """
import json, sys, time, duckdb, pandas as pd
from splink import Linker, SettingsCreator, DuckDBAPI, block_on
import splink.comparison_library as cl

cfg = json.loads(open(sys.argv[1]).read())
t0 = time.perf_counter()
con = duckdb.connect()
# Fair apples-to-apples SQL skew guard matching rmatch's built-in max_block_size=200
# (without manual SQL skew filtering, DuckDB equi-join on title_p8 explodes >14 GiB RSS on 2M rows)
con.execute(f'''
    CREATE TABLE mb_raw AS
    SELECT
        TID,
        NULLIF(lower(trim(title)), '') AS title,
        NULLIF(lower(trim(artist)), '') AS artist,
        NULLIF(lower(trim(album)), '') AS album,
        NULLIF(trim(number), '') AS number,
        NULLIF(trim(year), '') AS year,
        NULLIF(trim(length), '') AS length,
        NULLIF(substr(regexp_replace(lower(title), '[^a-z0-9 ]', ' ', 'g'), 1, 8), '') AS title_p8,
        NULLIF(substr(regexp_replace(lower(artist), '[^a-z0-9 ]', ' ', 'g'), 1, 8), '') AS artist_p8,
        NULLIF(substr(regexp_replace(lower(album), '[^a-z0-9 ]', ' ', 'g'), 1, 8), '') AS album_p8
    FROM read_parquet('{cfg["parquet"]}')
''')
con.execute('''
    CREATE TABLE mb AS
    WITH
      t_cnt AS (SELECT title_p8, COUNT(*) AS c FROM mb_raw WHERE title_p8 IS NOT NULL GROUP BY 1),
      a_cnt AS (SELECT artist_p8, year, COUNT(*) AS c FROM mb_raw WHERE artist_p8 IS NOT NULL AND year IS NOT NULL GROUP BY 1, 2),
      b_cnt AS (SELECT album_p8, number, COUNT(*) AS c FROM mb_raw WHERE album_p8 IS NOT NULL AND number IS NOT NULL GROUP BY 1, 2)
    SELECT
        r.TID, r.title, r.artist, r.album, r.number, r.year, r.length,
        CASE WHEN tc.c <= 200 THEN r.title_p8 ELSE NULL END AS title_p8,
        CASE WHEN ac.c <= 200 THEN r.artist_p8 ELSE NULL END AS artist_p8,
        CASE WHEN ac.c <= 200 THEN r.year ELSE NULL END AS year_blk,
        CASE WHEN bc.c <= 200 THEN r.album_p8 ELSE NULL END AS album_p8,
        CASE WHEN bc.c <= 200 THEN r.number ELSE NULL END AS number_blk
    FROM mb_raw r
    LEFT JOIN t_cnt tc ON r.title_p8 = tc.title_p8
    LEFT JOIN a_cnt ac ON r.artist_p8 = ac.artist_p8 AND r.year = ac.year
    LEFT JOIN b_cnt bc ON r.album_p8 = bc.album_p8 AND r.number = bc.number
''')
settings = SettingsCreator(
    link_type="dedupe_only",
    unique_id_column_name="TID",
    blocking_rules_to_generate_predictions=[
        block_on("title_p8"),
        block_on("artist_p8", "year_blk"),
        block_on("album_p8", "number_blk"),
    ],
    comparisons=[
        cl.JaroWinklerAtThresholds("title", [0.85]).configure(term_frequency_adjustments=True),
        cl.JaroWinklerAtThresholds("artist", [0.85]).configure(term_frequency_adjustments=True),
        cl.JaroWinklerAtThresholds("album", [0.85]),
        cl.ExactMatch("number"),
        cl.ExactMatch("year"),
        cl.ExactMatch("length"),
    ],
)
api = DuckDBAPI(con)
linker = Linker(api.table_to_splink_dataframe("mb", "mb"), settings, log_level="ERROR")
linker.training.estimate_u_using_random_sampling(max_pairs=2e5, seed=42)
for br in (block_on("artist_p8", "year_blk"), block_on("album_p8", "number_blk")):
    try:
        linker.training.estimate_parameters_using_expectation_maximisation(br)
    except ValueError:
        pass
preds = linker.inference.predict(threshold_match_probability=0.50)
clusters = linker.clustering.cluster_pairwise_predictions_at_threshold(preds, threshold_match_probability=0.85)
clusters.to_parquet(cfg["out_clusters"], overwrite=True)
elapsed = time.perf_counter() - t0
open(sys.argv[2], "w").write(json.dumps({"elapsed_s": elapsed}))
"""
            sp_cl_pq = td_p / "splink_clusters.parquet"
            sp_wall, sp_rss, sp_out = run_splink_isolated(
                splink_s4_script, {"parquet": str(clean_pq), "out_clusters": str(sp_cl_pq)}
            )
            sp_cl_df = pd.read_parquet(sp_cl_pq, columns=["TID", "cluster_id"])
            sp_pred_map = dict(zip(sp_cl_df["TID"].astype(str), sp_cl_df["cluster_id"].astype(str)))
            sp_acc = cluster_f1_contingency(truth_ids, [sp_pred_map[k] for k in tids])

        results[tag] = {
            "rows": n_rows,
            "true_clusters": true_clusters,
            "rmatch": {
                "time_s": round(rm_sec, 3),
                "rec_per_sec": round(n_rows / rm_sec, 1),
                "peak_rss_mib": round(rm_rss, 1),
                "peak_private_mib": round(rm_priv, 1),
                "force_spill_parity_ok": spill_parity_ok,
                **rm_acc,
            },
            "rmatch_external": {
                "time_s": round(ext_sec, 3),
                "train_sample_s": round(train_sec, 3),
                "rec_per_sec": round(n_rows / ext_sec, 1),
                "peak_rss_mib": round(ext_rss, 1),
                "peak_private_mib": round(ext_priv, 1),
                "memory_budget_mb": int(ext_budget),
                **rm_ext_acc,
            },
            "splink": {
                "time_s": round(sp_out["elapsed_s"], 3),
                "wall_s": round(sp_wall, 3),
                "rec_per_sec": round(n_rows / sp_out["elapsed_s"], 1),
                "peak_rss_mib": round(sp_rss, 1),
                "peak_private_mib": sp_out.get("peak_private_mib", round(sp_rss, 1)),
                **sp_acc,
            },
            "rmatch01_online": online_stats,
        }
        print(f"  {tag:16s} | rmatch       : {rm_sec:6.2f}s ({n_rows/rm_sec:9,.0f} rec/s), Priv={rm_priv:5.0f} / RSS={rm_rss:6.0f} MiB, F1={rm_acc['f1']:.4f} (P={rm_acc['precision']:.4f} R={rm_acc['recall']:.4f}) spill_parity={spill_parity_ok}")
        print(f"  {tag:16s} | rmatch --ext : {ext_sec:6.2f}s (+{train_sec:.2f}s train, {n_rows/ext_sec:9,.0f} rec/s), Priv={ext_priv:5.0f} / RSS={ext_rss:6.0f} MiB, F1={rm_ext_acc['f1']:.4f} (P={rm_ext_acc['precision']:.4f} R={rm_ext_acc['recall']:.4f})")
        print(f"  {tag:16s} | Splink 5.0   : {sp_out['elapsed_s']:6.2f}s (wall {sp_wall:.2f}s, {n_rows/sp_out['elapsed_s']:9,.0f} rec/s), Priv={sp_out.get('peak_private_mib', sp_rss):5.0f} / RSS={sp_rss:6.0f} MiB, F1={sp_acc['f1']:.4f} (P={sp_acc['precision']:.4f} R={sp_acc['recall']:.4f})")
        print(f"  {tag:16s} | RMATCH01     : {online_stats['index_mib']:.1f} MiB (build {idx_sec:.2f}s), open={online_stats['mmap_open_ms']:.3f} ms, warm_hybrid={online_stats['warm_hybrid_ms']:.2f} ms, match p50={online_stats['p50_us']:.1f} µs / p99={online_stats['p99_us']:.1f} µs")

    return results


# ---------------------------------------------------------------------------
# Suite 5: Synthetic 2M & 5M Scale Head-to-Head (rmatch --external vs Splink 5.0)
# ---------------------------------------------------------------------------

SYNTH_SCALE_MODEL_TOML = """
name = "synth_scale_person"
link_mode = "dedupe"
id_column = "id"
display_column = "full_name"
prior_lambda = 0.00001
match_threshold = 0.85
review_threshold = 0.50
anti_chaining = true
anti_chaining_cut_threshold = 0.65
anti_chaining_missing_edge_penalty = 0.10

[[blocking]]
kind = "equi"
name = "phone_dob"
max_block_size = 200
fields = [
  { column = "phone", normalizer = "phone", suffix_len = 10 },
  { column = "dob", normalizer = "date" },
]

[[blocking]]
kind = "equi"
name = "name_dob"
max_block_size = 200
fields = [
  { column = "full_name", normalizer = "kz_ru_lat", prefix_len = 8 },
  { column = "dob", normalizer = "date" },
]

[[comparisons]]
name = "full_name"
column = "full_name"
normalizer = "kz_ru_lat"
comparator = "jaro_winkler"
[[comparisons.levels]]
label = "exact"
threshold = 0.99
m = 0.72
u = 0.00005
tf_adjustment = true
tf_weight = 0.7
[[comparisons.levels]]
label = "high_jw"
threshold = 0.85
m = 0.22
u = 0.002
[[comparisons.levels]]
label = "else"
m = 0.06
u = 0.99795

[[comparisons]]
name = "dob"
column = "dob"
normalizer = "date"
comparator = "exact"
[[comparisons.levels]]
label = "exact"
threshold = 1.0
m = 0.94
u = 0.0005
[[comparisons.levels]]
label = "else"
m = 0.06
u = 0.9995

[[comparisons]]
name = "phone"
column = "phone"
normalizer = "phone"
comparator = "exact"
[[comparisons.levels]]
label = "exact"
threshold = 1.0
m = 0.82
u = 0.00005
[[comparisons.levels]]
label = "else"
m = 0.18
u = 0.99995

[[comparisons]]
name = "city"
column = "city"
normalizer = "kz_ru_lat"
comparator = "exact"
[[comparisons.levels]]
label = "exact"
threshold = 1.0
m = 0.88
u = 0.12
[[comparisons.levels]]
label = "else"
m = 0.12
u = 0.88
"""


def _generate_synthetic_scale_parquet(n_rows: int, out_pq: Path, out_gt_pq: Path) -> None:
    """Generate deterministic realistic noisy cross-script (Cyrillic/Latin) person dataset via DuckDB."""
    if out_pq.exists() and out_gt_pq.exists():
        cur = int(duckdb.sql(f"SELECT COUNT(*) FROM read_parquet('{_sql_path(out_pq)}')").fetchall()[0][0])
        if cur == n_rows:
            return
    con = duckdb.connect()
    # ~44% singletons, ~56% in 2-record duplicate clusters with independent hashed names, patronymics, DOB, phone & city
    # (20*20*20*100 = 800,000 full names x 55*12*28 = 18,480 independent DOBs -> 14.78B distinct (name, dob) combos)
    n_entities = int(n_rows * 0.72)
    con.execute(
        f"""
        CREATE TEMP TABLE raw_gen AS
        WITH base AS (
            SELECT
                i AS row_idx,
                CASE
                    WHEN i < {n_entities} THEN i
                    ELSE (i - {n_entities})
                END AS ent_id,
                CASE WHEN i >= {n_entities} THEN 1 ELSE 0 END AS is_dup
            FROM range({n_rows}) t(i)
        ),
        hashed AS (
            SELECT
                row_idx,
                ent_id,
                is_dup,
                CAST(hash(ent_id * 1000003 + 11) % 20 AS BIGINT) AS h_fn,
                CAST(hash(ent_id * 1000033 + 23) % 20 AS BIGINT) AS h_sn,
                CAST(hash(ent_id * 1000037 + 37) % 20 AS BIGINT) AS h_pat,
                CAST(hash(ent_id * 1000039 + 53) % 100 AS BIGINT) AS h_sfx,
                CAST(hash(ent_id * 1000081 + 71) % 55 AS BIGINT) AS h_yr,
                CAST(hash(ent_id * 1000099 + 89) % 12 AS BIGINT) AS h_mo,
                CAST(hash(ent_id * 1000117 + 97) % 28 AS BIGINT) AS h_dy,
                CAST(hash(ent_id * 1000121 + 113) % 10000000 AS BIGINT) AS h_ph,
                CAST(hash(ent_id * 1000133 + 131) % 8 AS BIGINT) AS h_ct
            FROM base
        ),
        vocab AS (
            SELECT
                ['Нұрлан','Айгүл','Ерлан','Динара','Бауыржан','Салтанат','Тимур','Мәдина','Асқар','Жанна',
                 'Данияр','Әсел','Руслан','Қарлығаш','Серік','Гүлнар','Марат','Алия','Арман','Лаура'] AS fn_cyr,
                ['Nurlan','Aigul','Yerlan','Dinara','Bauyrzhan','Saltanat','Timur','Madina','Askar','Zhanna',
                 'Daniyar','Asel','Ruslan','Karlygash','Serik','Gulnar','Marat','Aliya','Arman','Laura'] AS fn_lat,
                ['Ахметов','Сүлейменов','Қасымов','Омаров','Нұрғалиев','Байжанов','Жұмабаев','Серікбаев','Төлегенов','Исмаилов',
                 'Мұратов','Садықов','Әбдірахманов','Кенжебаев','Досмағамбетов','Бекмұратов','Қалиев','Ермеков','Тұрсынов','Алпысбаев'] AS sn_cyr,
                ['Akhmetov','Suleimenov','Kasymov','Omarov','Nurgaliev','Baizhanov','Zhumabaev','Serikbaev','Tolegenov','Ismailov',
                 'Muratov','Sadykov','Abdirakhmanov','Kenzhebaev','Dosmagambetov','Bekmuratov','Kaliev','Yermekov','Tursynov','Alpysbaev'] AS sn_lat,
                ['Серікұлы','Маратұлы','Болатұлы','Ержанұлы','Қайратұлы','Талғатұлы','Асхатұлы','Берікұлы','Нұрланұлы','Арманұлы',
                 'Азаматұлы','Дәуренұлы','Русланұлы','Сәкенұлы','Бақытұлы','Жасұланұлы','Ғалымұлы','Өмірзақұлы','Мұратұлы','Ерболұлы'] AS pat_cyr,
                ['Serikuly','Maratuly','Bolatuly','Yerzhanuly','Kairatuly','Talgatuly','Askhatuly','Berikuly','Nurlanuly','Armanuly',
                 'Azamatuly','Daurenuly','Ruslanuly','Sakenuly','Bakytuly','Zhasulanuly','Galymuly','Omirzakuly','Muratuly','Yerboluly'] AS pat_lat,
                ['Астана','Алматы','Шымкент','Қарағанды','Ақтөбе','Тараз','Павлодар','Өскемен'] AS city_cyr,
                ['Astana','Almaty','Shymkent','Karagandy','Aktobe','Taraz','Pavlodar','Oskemen'] AS city_lat
        )
        SELECT
            'r_' || CAST(h.row_idx AS VARCHAR) AS id,
            'e_' || CAST(h.ent_id AS VARCHAR) AS true_entity_id,
            CASE
                WHEN h.is_dup = 1 AND (h.row_idx % 2 = 0) THEN
                    v.fn_lat[1 + h.h_fn] || ' ' || v.sn_lat[1 + h.h_sn] || ' ' || v.pat_lat[1 + h.h_pat] || '-' || CAST(h.h_sfx AS VARCHAR)
                ELSE
                    v.fn_cyr[1 + h.h_fn] || ' ' || v.sn_cyr[1 + h.h_sn] || ' ' || v.pat_cyr[1 + h.h_pat] || '-' || CAST(h.h_sfx AS VARCHAR)
            END AS full_name,
            CAST(1955 + h.h_yr AS VARCHAR) || '-' ||
                LPAD(CAST(1 + h.h_mo AS VARCHAR), 2, '0') || '-' ||
                LPAD(CAST(1 + h.h_dy AS VARCHAR), 2, '0') AS dob,
            CASE
                WHEN h.is_dup = 1 AND (h.row_idx % 5 = 0) THEN ''
                WHEN h.is_dup = 1 THEN '8 (701) ' || LPAD(CAST(h.h_ph AS VARCHAR), 7, '0')
                ELSE '+7701' || LPAD(CAST(h.h_ph AS VARCHAR), 7, '0')
            END AS phone,
            CASE
                WHEN h.is_dup = 1 AND (h.row_idx % 2 = 0) THEN v.city_lat[1 + h.h_ct]
                ELSE v.city_cyr[1 + h.h_ct]
            END AS city
        FROM hashed h CROSS JOIN vocab v;
        """
    )
    con.execute(
        f"COPY (SELECT id, full_name, dob, phone, city FROM raw_gen) TO '{_sql_path(out_pq)}' (FORMAT PARQUET, COMPRESSION ZSTD);"
    )
    con.execute(
        f"COPY (SELECT id, true_entity_id FROM raw_gen) TO '{_sql_path(out_gt_pq)}' (FORMAT PARQUET, COMPRESSION ZSTD);"
    )


def run_suite_5(rmatch_bin: Path, ffi_lib: Path, data_dir: Path) -> dict[str, Any]:
    print("\n=== Suite 5: Synthetic 2M & 5M Head-to-Head Scale (rmatch --external vs Splink 5.0) ===")
    results: dict[str, Any] = {}
    splink_s5_script = """
import json, re, sys, time, duckdb
from splink import Linker, SettingsCreator, DuckDBAPI, block_on
import splink.comparison_library as cl

cfg = json.loads(open(sys.argv[1]).read())
t0 = time.perf_counter()
con = duckdb.connect()

def sql_translit(col: str) -> str:
    expr = f"lower(trim({col}))"
    for src, dst in (("ж","zh"),("ч","ch"),("ш","sh"),("щ","sh"),("ю","yu"),("я","ya"),("ц","ts")):
        expr = f"replace({expr}, '{src}', '{dst}')"
    return (
        f"translate({expr}, "
        "'аәбвгғдеёзиійкқлмнңоөпрстуұүфхһыьъэ', "
        "'aabvggdeeziikklmnnooprstuuufhhie')"
    )

# Real DuckDB SQL Cyrillic->Latin transliteration + phone-10 normalization + skew guard so Splink gets a fair apples-to-apples baseline
pq_sql = cfg["parquet"].replace("'", "''")
con.execute(f'''
    CREATE TABLE recs_raw AS
    WITH folded AS (
        SELECT
            id,
            {sql_translit("full_name")} AS full_name,
            dob,
            CASE WHEN length(regexp_replace(phone, '[^0-9]', '', 'g')) >= 10
                 THEN right(regexp_replace(phone, '[^0-9]', '', 'g'), 10)
                 ELSE NULL END AS phone10,
            {sql_translit("city")} AS city
        FROM read_parquet('{pq_sql}')
    )
    SELECT id, full_name, dob, phone10, city, substr(full_name, 1, 8) AS name_p8 FROM folded
''')
con.execute('''
    CREATE TABLE recs AS
    WITH
      p_cnt AS (SELECT phone10, dob, COUNT(*) AS c FROM recs_raw WHERE phone10 IS NOT NULL GROUP BY 1, 2),
      n_cnt AS (SELECT name_p8, dob, COUNT(*) AS c FROM recs_raw WHERE name_p8 IS NOT NULL GROUP BY 1, 2)
    SELECT
        r.id, r.full_name, r.dob, r.phone10, r.city,
        CASE WHEN pc.c <= 200 THEN r.phone10 ELSE NULL END AS phone_blk,
        CASE WHEN nc.c <= 200 THEN r.name_p8 ELSE NULL END AS name_blk
    FROM recs_raw r
    LEFT JOIN p_cnt pc ON r.phone10 = pc.phone10 AND r.dob = pc.dob
    LEFT JOIN n_cnt nc ON r.name_p8 = nc.name_p8 AND r.dob = nc.dob
''')
settings = SettingsCreator(
    link_type="dedupe_only",
    unique_id_column_name="id",
    blocking_rules_to_generate_predictions=[
        block_on("phone_blk", "dob"),
        block_on("name_blk", "dob"),
    ],
    comparisons=[
        cl.JaroWinklerAtThresholds("full_name", [0.95, 0.85]).configure(term_frequency_adjustments=True),
        cl.ExactMatch("dob"),
        cl.ExactMatch("phone10"),
        cl.ExactMatch("city"),
    ],
)
api = DuckDBAPI(con)
linker = Linker(api.table_to_splink_dataframe("recs", "recs"), settings, log_level="ERROR")
linker.training.estimate_u_using_random_sampling(max_pairs=2e5, seed=42)
for br in (block_on("phone_blk", "dob"), block_on("name_blk", "dob")):
    try:
        linker.training.estimate_parameters_using_expectation_maximisation(br)
    except ValueError:
        pass
preds = linker.inference.predict(threshold_match_probability=0.50)
clusters = linker.clustering.cluster_pairwise_predictions_at_threshold(preds, threshold_match_probability=0.85)
clusters.to_parquet(cfg["out_clusters"], overwrite=True)
elapsed = time.perf_counter() - t0
open(sys.argv[2], "w").write(json.dumps({"elapsed_s": elapsed}))
"""

    for tag, n_rows, budget_mb in [("synth_2m", 2_000_000, 256), ("synth_5m", 5_000_000, 512)]:
        in_pq = data_dir / f"_{tag}_input.parquet"
        gt_pq = data_dir / f"_{tag}_gt.parquet"
        print(f"  Generating/loading {tag} ({n_rows:,} rows) ...")
        _generate_synthetic_scale_parquet(n_rows, in_pq, gt_pq)
        gt_df = pd.read_parquet(gt_pq)
        truth_ids = gt_df["true_entity_id"].tolist()
        rids = gt_df["id"].tolist()

        with tempfile.TemporaryDirectory(prefix=f"rmatch_s5_{tag}_") as td:
            td_p = Path(td)
            model_p = td_p / "synth.toml"
            model_p.write_text(SYNTH_SCALE_MODEL_TOML, encoding="utf-8")
            out_cl_ext = td_p / "rmatch_ext_clusters.parquet"
            out_idx = td_p / f"{tag}.rmatch"
            out_cl_sp = td_p / "splink_clusters.parquet"

            # 5A: rmatch dedupe --external
            ext_sec, ext_rss, ext_priv, _, _ = run_with_mem_stats([
                str(rmatch_bin), "dedupe",
                "--external",
                "--input", str(in_pq),
                "--model", str(model_p),
                "--out-clusters", str(out_cl_ext),
                "--memory-budget-mb", str(budget_mb),
            ])
            cl_df = pd.read_parquet(out_cl_ext)
            pred_map = dict(zip(cl_df["record_key"].astype(str), cl_df["cluster_id"].astype(int)))
            rm_acc = cluster_f1_contingency(truth_ids, [pred_map[k] for k in rids])

            # 5B: Streaming RMATCH01 index + HeaderOnly mmap open + warm_hybrid + online FFI match
            idx_sec, idx_rss, idx_priv, _, _ = run_with_mem_stats([
                str(rmatch_bin), "build-index",
                "--external",
                "--input", str(in_pq),
                "--model", str(model_p),
                "--out", str(out_idx),
                "--dataset", tag,
                "--memory-budget-mb", str(budget_mb),
            ])
            sample_df = duckdb.sql(
                f"SELECT full_name, dob, phone, city FROM read_parquet('{_sql_path(in_pq)}') USING SAMPLE 220 ROWS (reservoir, 42)"
            ).df()
            sample_queries = [
                {k: str(v) for k, v in row.items() if v}
                for row in sample_df.to_dict(orient="records")
            ]
            miss_queries = [
                {"full_name": f"Unmatched QueryPerson{i} Zyxwvu", "dob": "1941-01-01", "phone": f"+7799{1000000 + i}", "city": "Kokshetau"}
                for i in range(60)
            ]
            online_stats = bench_rmatch_online_ffi(ffi_lib, out_idx, sample_queries, miss_queries=miss_queries)
            online_stats["build_s"] = round(idx_sec, 3)
            online_stats["build_peak_rss_mib"] = round(idx_rss, 1)
            online_stats["build_peak_private_mib"] = round(idx_priv, 1)

            # 5C: Splink 5.0 (DuckDB) on the exact same Parquet
            try:
                sp_wall, sp_rss, sp_out = run_splink_isolated(
                    splink_s5_script,
                    {"parquet": str(in_pq), "out_clusters": str(out_cl_sp)},
                    timeout=900,
                )
                sp_df = pd.read_parquet(out_cl_sp, columns=["id", "cluster_id"])
                sp_map = dict(zip(sp_df["id"].astype(str), sp_df["cluster_id"].astype(str)))
                sp_acc = cluster_f1_contingency(truth_ids, [sp_map[k] for k in rids])
                sp_res: dict[str, Any] = {
                    "time_s": round(sp_out["elapsed_s"], 3),
                    "wall_s": round(sp_wall, 3),
                    "rec_per_sec": round(n_rows / sp_out["elapsed_s"], 1),
                    "peak_rss_mib": round(sp_rss, 1),
                    "peak_private_mib": sp_out.get("peak_private_mib", round(sp_rss, 1)),
                    **sp_acc,
                }
            except Exception as exc:
                sp_res = {"error": str(exc)[:300]}

        results[tag] = {
            "rows": n_rows,
            "rmatch_external": {
                "time_s": round(ext_sec, 3),
                "rec_per_sec": round(n_rows / ext_sec, 1),
                "peak_rss_mib": round(ext_rss, 1),
                "peak_private_mib": round(ext_priv, 1),
                "memory_budget_mb": budget_mb,
                **rm_acc,
            },
            "splink": sp_res,
            "rmatch01_online": online_stats,
        }
        print(f"  {tag:10s} | rmatch --ext : {ext_sec:6.2f}s ({n_rows/ext_sec:9,.0f} rec/s), Priv={ext_priv:6.1f} MiB / RSS={ext_rss:6.1f} MiB, F1={rm_acc['f1']:.4f} (P={rm_acc['precision']:.4f} R={rm_acc['recall']:.4f})")
        if "error" in sp_res:
            print(f"  {tag:10s} | Splink 5.0   : ERROR — {sp_res['error']}")
        else:
            print(f"  {tag:10s} | Splink 5.0   : {sp_res['time_s']:6.2f}s ({sp_res['rec_per_sec']:9,.0f} rec/s), Priv={sp_res['peak_private_mib']:6.1f} MiB / RSS={sp_res['peak_rss_mib']:6.1f} MiB, F1={sp_res['f1']:.4f} (P={sp_res['precision']:.4f} R={sp_res['recall']:.4f})")
        print(f"  {tag:10s} | RMATCH01     : {online_stats['index_mib']:.1f} MiB (build {idx_sec:.2f}s), mmap open={online_stats['mmap_open_ms']:.3f} ms, match p50={online_stats['p50_us']:.1f} µs / p99={online_stats['p99_us']:.1f} µs")

    return results


def download_datasets(data_dir: Path, suites: set[int]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    needed: list[str] = []
    if 1 in suites:
        needed += ["historical_50k.parquet", "febrl4a.csv", "febrl4b.csv"]
    if 2 in suites:
        needed += ["DBLP-ACM.zip", "DBLP-Scholar.zip", "Amazon-GoogleProducts.zip"]
    if 3 in suites:
        needed += ["pairs-20251209.json.gz"]
    if 4 in suites:
        needed += ["musicbrainz-200-A01.csv.dapo", "musicbrainz-2000-A01.csv.dapo"]
    curl_bin = "curl.exe" if sys.platform == "win32" else "curl"
    for fname in needed:
        dest = data_dir / fname
        if dest.exists() and dest.stat().st_size > 1000:
            continue
        url = DATASET_URLS[fname]
        print(f"Downloading {fname} from {url} ...")
        tmp_dest = dest.with_suffix(dest.suffix + ".part")
        try:
            subprocess.check_call([curl_bin, "-fsSL", "-o", str(tmp_dest), url])
            tmp_dest.replace(dest)
        except Exception:
            tmp_dest.unlink(missing_ok=True)
            raise


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description="Open-dataset Entity Resolution benchmark: rmatch vs Splink 5.0 (DuckDB)")
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory holding downloaded open datasets")
    ap.add_argument("--suites", type=str, default="1,2,3,4,5", help="Comma-separated suites to run (1,2,3,4,5)")
    ap.add_argument("--download", action="store_true", help="Download missing datasets via curl")
    ap.add_argument("--rmatch-bin", type=Path, default=None, help="Path to rmatch release CLI binary")
    ap.add_argument("--ffi-lib", type=Path, default=None, help="Path to rmatch_ffi shared library")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to write full JSON results")
    args = ap.parse_args()

    suites = {int(x.strip()) for x in args.suites.split(",") if x.strip()}
    if args.download:
        download_datasets(args.data_dir, suites)

    root = Path(__file__).resolve().parent.parent
    exe = "rmatch.exe" if sys.platform == "win32" else "rmatch"
    ffi_name = "rmatch_ffi.dll" if sys.platform == "win32" else ("librmatch_ffi.dylib" if sys.platform == "darwin" else "librmatch_ffi.so")
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", root / "target"))
    rmatch_bin = args.rmatch_bin or (target_dir / "release" / exe)
    ffi_lib = args.ffi_lib or (target_dir / "release" / ffi_name)
    if not rmatch_bin.exists():
        print(f"ERROR: {rmatch_bin} not found. Run `cargo build --release -p rmatch-cli -p rmatch-ffi`.", file=sys.stderr)
        return 1
    if (4 in suites or 5 in suites) and not ffi_lib.exists():
        print(f"ERROR: {ffi_lib} not found. Run `cargo build --release -p rmatch-cli -p rmatch-ffi`.", file=sys.stderr)
        return 1

    import splink
    report: dict[str, Any] = {
        "environment": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "cpu_logical": os.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / (1024**3), 1),
            "python": platform.python_version(),
            "splink": splink.__version__,
            "duckdb": duckdb.__version__,
        },
        "suites": {},
    }

    if 1 in suites:
        report["suites"]["suite1_person"] = run_suite_1(rmatch_bin, args.data_dir)
    if 2 in suites:
        report["suites"]["suite2_linkage"] = run_suite_2(rmatch_bin, args.data_dir)
    if 3 in suites:
        report["suites"]["suite3_opensanctions_cross_script"] = run_suite_3(rmatch_bin, args.data_dir)
    if 4 in suites:
        report["suites"]["suite4_musicbrainz_scale"] = run_suite_4(rmatch_bin, ffi_lib, args.data_dir)
    if 5 in suites:
        report["suites"]["suite5_synthetic_scale_head_to_head"] = run_suite_5(rmatch_bin, ffi_lib, args.data_dir)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote benchmark JSON -> {args.out_json}")
    else:
        print("\n" + json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
