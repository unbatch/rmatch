#!/usr/bin/env python3
"""Reproducible accuracy (Precision/Recall/F1) and throughput benchmark for rmatch vs DuckDB SQL baseline."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import duckdb


def run_rmatch_bench(rmatch_bin: Path, records: int, seed: int = 42, train_em: bool = False) -> dict:
    cmd = [str(rmatch_bin), "bench", "--records", str(records), "--seed", str(seed), "--queries", "200", "--json"]
    if train_em:
        cmd.append("--train-em")
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def run_duckdb_baseline(records: int, seed: int = 42) -> dict:
    """Naive DuckDB SQL exact/Jaro-Winkler blocking baseline without KZ/RU/Lat cross-script folding."""
    con = duckdb.connect()
    t0 = time.perf_counter()
    # Generate a simple dirty table of equal size in DuckDB to measure blocking+JW join latency
    con.execute(
        f"""
        CREATE TABLE recs AS
        SELECT
            i AS id,
            CASE WHEN i % 3 = 0 THEN 'Nurlan Akhmetov' ELSE 'Нұрлан Ахметов' END AS name,
            CAST(1970 + (i % 35) AS VARCHAR) || '-05-14' AS dob,
            '7701' || LPAD(CAST((i // 2) % 10000000 AS VARCHAR), 7, '0') AS phone,
            CASE WHEN i % 2 = 0 THEN 'Astana' ELSE 'Астана' END AS city
        FROM range({records}) t(i);
        """
    )
    t_match0 = time.perf_counter()
    pairs = con.execute(
        """
        SELECT COUNT(*) FROM recs a
        JOIN recs b ON a.id < b.id AND right(a.phone, 7) = right(b.phone, 7)
        WHERE jaro_winkler_similarity(lower(a.name), lower(b.name)) >= 0.85
        """
    ).fetchall()[0][0]
    match_ms = (time.perf_counter() - t_match0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0
    return {"records": records, "matched_pairs_cross_script_blind": pairs, "match_ms": match_ms, "total_ms": total_ms}


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    exe_name = "rmatch.exe" if sys.platform == "win32" else "rmatch"
    rmatch_bin = root / "target" / "release" / exe_name
    if not rmatch_bin.exists():
        print(f"Release binary not found at {rmatch_bin}. Run `cargo build --release -p rmatch-cli` first.", file=sys.stderr)
        return 1

    scales = [1_000, 10_000, 50_000]
    print("| Records | EM (ms) | Resolve (ms) | Throughput (rec/s) | Precision | Recall | F1 | RMATCH01 Size (MiB) | Online Match p50 (µs) | p99 (µs) |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    results = []
    for n in scales:
        r = run_rmatch_bench(rmatch_bin, n, seed=42, train_em=(n <= 10_000))
        results.append(r)
        acc = r["accuracy"]
        em_str = f"{r['em_ms']:.1f}" if n <= 10_000 else "—"
        print(
            f"| {n:,} | {em_str} | {r['resolve_ms']:.1f} | {r['records_per_sec']:,.0f} | "
            f"{acc['precision']:.4f} | {acc['recall']:.4f} | **{acc['f1']:.4f}** | "
            f"{r['index_bytes'] / (1024*1024):.2f} | {r['query_p50_us']:.1f} | {r['query_p99_us']:.1f} |"
        )

    print("\nDuckDB SQL baseline (10,000 rows, cross-script blind Jaro-Winkler):")
    db = run_duckdb_baseline(10_000)
    print(f"  match_ms={db['match_ms']:.1f} ms, matched_pairs={db['matched_pairs_cross_script_blind']} (drops Cyrillic<->Latin duplicates where JW=0.0!)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
