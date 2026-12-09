#!/usr/bin/env python3
"""Reproducible accuracy (Precision/Recall/F1), throughput, spill parity, and DuckDB SQL baseline benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import duckdb
import psutil


def _run_with_rss(cmd: list[str]) -> tuple[float, float, str]:
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak_rss = 0
    stop = threading.Event()

    def monitor() -> None:
        nonlocal peak_rss
        try:
            p = psutil.Process(proc.pid)
        except psutil.Error:
            return
        while not stop.is_set():
            try:
                mi = p.memory_info()
                peak_rss = max(peak_rss, mi.rss, getattr(mi, "peak_wset", mi.rss))
            except psutil.Error:
                break
            time.sleep(0.005)

    th = threading.Thread(target=monitor, daemon=True)
    th.start()
    stdout, stderr = proc.communicate()
    stop.set()
    th.join(timeout=1.0)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{stderr}")
    return elapsed, peak_rss / (1024 * 1024), stdout


def run_rmatch_bench(
    rmatch_bin: Path,
    records: int,
    seed: int = 42,
    train_em: bool = True,
    force_spill: bool = False,
    external: bool = False,
) -> tuple[dict, float]:
    cmd = [str(rmatch_bin), "bench", "--records", str(records), "--seed", str(seed), "--queries", "200", "--json"]
    if external:
        cmd += ["--external", "--memory-budget-mb", "64"]
    else:
        if train_em:
            cmd.append("--train-em")
        if force_spill:
            cmd += ["--force-spill", "--memory-budget-mb", "16"]
    _elapsed, peak_rss_mib, out = _run_with_rss(cmd)
    return json.loads(out), peak_rss_mib


def _write_shared_kz_dataset(csv_path: Path, truth_path: Path, records: int, seed: int = 42) -> None:
    """Deterministic noisy KZ/RU/Latin cross-script person dataset shared identically by rmatch and DuckDB SQL."""
    first_cyr = ["Нұрлан", "Әлібек", "Асқар", "Ержан", "Дәурен", "Бауыржан", "Тимур", "Марат", "Серік", "Қайрат"]
    first_lat = ["Nurlan", "Alibek", "Askar", "Yerzhan", "Dauren", "Bauyrzhan", "Timur", "Marat", "Serik", "Kairat"]
    last_cyr = ["Ахметов", "Сериков", "Сүлейменов", "Қасымов", "Нұрғалиев", "Төлегенов", "Омаров", "Жұмабаев", "Мұратов", "Байжанов"]
    last_lat = ["Akhmetov", "Serikov", "Suleimenov", "Kasymov", "Nurgaliev", "Tolegenov", "Omarov", "Zhumabaev", "Muratov", "Baizhanov"]
    cities = [("Астана", "Astana"), ("Алматы", "Almaty"), ("Шымкент", "Shymkent"), ("Қарағанды", "Karaganda")]

    state = (seed + 0x1234_5678) & 0xFFFF_FFFF_FFFF_FFFF

    def next_u64() -> int:
        nonlocal state
        state = (state + 0x9E37_79B9_7F4A_7C15) & 0xFFFF_FFFF_FFFF_FFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & 0xFFFF_FFFF_FFFF_FFFF
        z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & 0xFFFF_FFFF_FFFF_FFFF
        return z ^ (z >> 31)

    with csv_path.open("w", encoding="utf-8", newline="") as f_in, truth_path.open("w", encoding="utf-8", newline="") as f_gt:
        w_in = csv.writer(f_in)
        w_gt = csv.writer(f_gt)
        w_in.writerow(["id", "name", "dob", "phone", "city"])
        w_gt.writerow(["id", "entity_id"])
        rec_idx = 0
        ent_id = 0
        while rec_idx < records:
            fi = next_u64() % len(first_cyr)
            li = next_u64() % len(last_cyr)
            ci = next_u64() % len(cities)
            r = next_u64()
            yr = 1965 + (r % 38)
            mo = 1 + ((r >> 8) % 12)
            dy = 1 + ((r >> 16) % 28)
            op = [701, 702, 705, 707, 747, 777][ent_id % 6]
            mid = 100 + (ent_id * 37) % 899
            lo = 1000 + (ent_id * 113) % 8999
            dob_iso = f"{yr:04d}-{mo:02d}-{dy:02d}"
            phone_std = f"+7 ({op}) {mid}-{lo}"
            w_in.writerow([f"r_{rec_idx}", f"{last_cyr[li]} {first_cyr[fi]}", dob_iso, phone_std, cities[ci][0]])
            w_gt.writerow([f"r_{rec_idx}", f"e_{ent_id}"])
            rec_idx += 1

            dup_roll = next_u64() % 100
            dup_count = 1 if dup_roll < 30 else (2 if dup_roll < 42 else 0)
            for d in range(dup_count):
                if rec_idx >= records:
                    break
                r2 = next_u64()
                v = r2 % 3
                if v == 0:
                    dup_name = f"{first_lat[fi]} {last_lat[li]}"
                elif v == 1:
                    dup_name = f"{last_cyr[li]} {first_cyr[fi]} Қайратұлы"
                else:
                    dup_name = f"{last_lat[li].upper()} {first_lat[fi].upper()}"
                dup_dob = f"{dy:02d}.{mo:02d}.{yr:04d}" if d == 0 else dob_iso
                dup_phone = "" if ((r2 >> 6) % 3 == 0) else f"8{op}{mid}{lo}"
                dup_city = cities[ci][1] if ((r2 >> 8) % 2 == 0) else cities[ci][0]
                w_in.writerow([f"r_{rec_idx}", dup_name, dup_dob, dup_phone, dup_city])
                w_gt.writerow([f"r_{rec_idx}", f"e_{ent_id}"])
                rec_idx += 1
            ent_id += 1


def run_shared_head_to_head(rmatch_bin: Path, records: int = 10_000, seed: int = 42) -> dict:
    """Compare rmatch vs DuckDB SQL Jaro-Winkler (raw & SQL-transliterated) on the IDENTICAL CSV."""
    with tempfile.TemporaryDirectory(prefix="rmatch_shared_cmp_") as td:
        td_p = Path(td)
        csv_p = td_p / "shared.csv"
        gt_p = td_p / "truth.csv"
        cl_p = td_p / "clusters.csv"
        _write_shared_kz_dataset(csv_p, gt_p, records, seed)

        rm_sec, rm_rss, _ = _run_with_rss(
            [str(rmatch_bin), "dedupe", "--input", str(csv_p), "--out-clusters", str(cl_p), "--train-em"]
        )
        _ev_sec, _ev_rss, ev_out = _run_with_rss(
            [str(rmatch_bin), "eval", "--clusters", str(cl_p), "--truth", str(gt_p), "--json"]
        )
        rm_eval = json.loads(ev_out)

        # DuckDB SQL baseline on the exact same CSV (raw vs SQL transliterated)
        csv_sql = str(csv_p).replace("'", "''")
        gt_sql = str(gt_p).replace("'", "''")
        con = duckdb.connect()
        con.execute(f"CREATE TABLE recs AS SELECT * FROM read_csv('{csv_sql}', header=true, all_varchar=true);")
        con.execute(f"CREATE TABLE truth AS SELECT * FROM read_csv('{gt_sql}', header=true, all_varchar=true);")
        true_pairs = con.execute(
            "SELECT SUM(c * (c - 1) / 2) FROM (SELECT entity_id, COUNT(*) AS c FROM truth GROUP BY 1)"
        ).fetchall()[0][0]

        def eval_duckdb(translit: bool) -> dict:
            t0 = time.perf_counter()
            if translit:
                name_expr = (
                    "translate("
                    "replace(replace(replace(replace(replace(replace(lower(name),"
                    "'ж','zh'),'ч','ch'),'ш','sh'),'щ','sh'),'ю','yu'),'я','ya'),"
                    "'аәбвгғдеёзиійкқлмнңоөпрстуұүфхһцыьъэ',"
                    "'aabvggdeeziikklmnnooprstuuufhhcy   e')"
                )
            else:
                name_expr = "lower(name)"
            q = f"""
            WITH norm AS (
                SELECT
                    r.id,
                    t.entity_id,
                    {name_expr} AS n_name,
                    CASE WHEN length(regexp_replace(r.phone, '[^0-9]', '', 'g')) >= 10
                         THEN right(regexp_replace(r.phone, '[^0-9]', '', 'g'), 10)
                         ELSE NULL END AS phone10
                FROM recs r JOIN truth t ON r.id = t.id
            ),
            pred AS (
                SELECT a.id AS l, b.id AS r, (a.entity_id = b.entity_id) AS is_tp
                FROM norm a JOIN norm b
                  ON a.id < b.id AND a.phone10 IS NOT NULL AND a.phone10 = b.phone10
                WHERE jaro_winkler_similarity(a.n_name, b.n_name) >= 0.85
            )
            SELECT COUNT(*) AS pred_n, COALESCE(SUM(CASE WHEN is_tp THEN 1 ELSE 0 END), 0) AS tp FROM pred;
            """
            pred_n, tp = con.execute(q).fetchall()[0]
            ms = (time.perf_counter() - t0) * 1000.0
            fp = pred_n - tp
            fn = int(true_pairs) - tp
            prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            return {"ms": round(ms, 1), "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "tp": int(tp), "fp": int(fp), "fn": int(fn)}

        db_raw = eval_duckdb(translit=False)
        db_tr = eval_duckdb(translit=True)
        return {
            "records": records,
            "true_pairs": int(true_pairs),
            "rmatch": {
                "ms": round(rm_sec * 1000.0, 1),
                "peak_rss_mib": round(rm_rss, 1),
                "precision": round(rm_eval["pairwise"]["precision"], 4),
                "recall": round(rm_eval["pairwise"]["recall"], 4),
                "f1": round(rm_eval["pairwise"]["f1"], 4),
            },
            "duckdb_raw": db_raw,
            "duckdb_sql_translit": db_tr,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Synthetic KZ/RU/Lat accuracy, spill parity & DuckDB baseline benchmark")
    ap.add_argument("--rmatch-bin", type=Path, default=None, help="Path to rmatch release binary")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    exe_name = "rmatch.exe" if sys.platform == "win32" else "rmatch"
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", root / "target"))
    rmatch_bin = args.rmatch_bin or (target_dir / "release" / exe_name)
    if not rmatch_bin.exists():
        print(f"Release binary not found at {rmatch_bin}. Run `cargo build --release -p rmatch-cli` first.", file=sys.stderr)
        return 1

    scales = [1_000, 10_000, 50_000]
    print("| Records | EM (ms) | Resolve (ms) | Throughput (rec/s) | Peak RSS (MiB) | Precision | Recall | F1 | RMATCH01 Size (MiB) | Online Match p50 (µs) | p99 (µs) |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    scale_results = []
    for n in scales:
        r, rss_mib = run_rmatch_bench(rmatch_bin, n, seed=42, train_em=True)
        r["peak_rss_mib"] = round(rss_mib, 1)
        scale_results.append(r)
        acc = r["accuracy"]
        print(
            f"| {n:,} | {r['em_ms']:.1f} | {r['resolve_ms']:.1f} | {r['records_per_sec']:,.0f} | "
            f"{rss_mib:.1f} | {acc['precision']:.4f} | {acc['recall']:.4f} | **{acc['f1']:.4f}** | "
            f"{r['index_bytes'] / (1024*1024):.2f} | {r['query_p50_us']:.1f} | {r['query_p99_us']:.1f} |"
        )

    # Parity check: in-memory vs --force-spill vs --external at 10,000 rows (un-trained baseline model)
    base_mem, _ = run_rmatch_bench(rmatch_bin, 10_000, seed=42, train_em=False, force_spill=False)
    base_spill, _ = run_rmatch_bench(rmatch_bin, 10_000, seed=42, train_em=False, force_spill=True)
    base_ext, ext_rss = run_rmatch_bench(rmatch_bin, 10_000, seed=42, train_em=False, external=True)
    assert base_mem["accuracy"] == base_spill["accuracy"], (
        f"Spill parity mismatch! in_mem={base_mem['accuracy']} vs force_spill={base_spill['accuracy']}"
    )
    print(
        f"\nParity (10k rows, baseline model): in-memory F1={base_mem['accuracy']['f1']:.4f} == "
        f"--force-spill F1={base_spill['accuracy']['f1']:.4f} (exact match); "
        f"--external F1={base_ext['accuracy']['f1']:.4f} (RSS={ext_rss:.1f} MiB)"
    )

    # Shared-dataset head-to-head: rmatch vs DuckDB SQL (raw & SQL-transliterated)
    h2h = run_shared_head_to_head(rmatch_bin, records=10_000, seed=42)
    print("\nIdentical 10,000-row dirty KZ/RU/Lat dataset head-to-head:")
    print(
        f"  rmatch (dedupe --train-em): {h2h['rmatch']['ms']:.1f} ms, RSS={h2h['rmatch']['peak_rss_mib']:.1f} MiB, "
        f"P={h2h['rmatch']['precision']:.4f} R={h2h['rmatch']['recall']:.4f} F1={h2h['rmatch']['f1']:.4f}"
    )
    print(
        f"  DuckDB SQL (raw JW)       : {h2h['duckdb_raw']['ms']:.1f} ms, "
        f"P={h2h['duckdb_raw']['precision']:.4f} R={h2h['duckdb_raw']['recall']:.4f} F1={h2h['duckdb_raw']['f1']:.4f}"
    )
    print(
        f"  DuckDB SQL (+SQL translit): {h2h['duckdb_sql_translit']['ms']:.1f} ms, "
        f"P={h2h['duckdb_sql_translit']['precision']:.4f} R={h2h['duckdb_sql_translit']['recall']:.4f} F1={h2h['duckdb_sql_translit']['f1']:.4f}"
    )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "scales": scale_results,
            "parity_10k": {
                "in_memory": base_mem["accuracy"],
                "force_spill": base_spill["accuracy"],
                "external": base_ext["accuracy"],
            },
            "shared_head_to_head_10k": h2h,
        }
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote JSON -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
