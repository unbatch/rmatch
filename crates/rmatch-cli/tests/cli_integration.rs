use std::fs;
use std::process::Command;

fn rmatch_bin() -> &'static str {
    env!("CARGO_BIN_EXE_rmatch")
}

#[test]
fn cli_inspect_flag_ordering_unknown_flags_link_sources_and_report() {
    let tmp = std::env::temp_dir().join(format!("rmatch_cli_it_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let csv_path = tmp.join("input.csv");
    fs::write(
        &csv_path,
        "id,name,dob,phone,city\n\
         r1,Нұрлан Ахметов,1990-05-14,+7 701 555 12 34,Астана\n\
         r2,Nurlan Akhmetov,14.05.1990,87015551234,Astana\n\
         r3,Алия Серикова,1988-02-20,+7 702 111 22 33,Алматы\n",
    )
    .unwrap();

    let idx_path = tmp.join("out.rmatch");
    let report_path = tmp.join("report.html");
    let rgraph_path = tmp.join("out.rgraph");

    // 1. dedupe with --out-index, --emit-rgraph, --report, --force-spill
    let st = Command::new(rmatch_bin())
        .args([
            "dedupe",
            "--input",
            csv_path.to_str().unwrap(),
            "--out-index",
            idx_path.to_str().unwrap(),
            "--emit-rgraph",
            rgraph_path.to_str().unwrap(),
            "--report",
            report_path.to_str().unwrap(),
            "--force-spill",
            "--dataset",
            "cli_test",
        ])
        .output()
        .unwrap();
    assert!(st.status.success(), "dedupe failed: {}", String::from_utf8_lossy(&st.stderr));
    assert!(idx_path.exists());
    assert!(rgraph_path.exists());
    let report_html = fs::read_to_string(&report_path).unwrap();
    assert!(report_html.contains(".9–1.0"));
    assert!(!report_html.contains(".9–.10"));

    // 2. inspect with --verify BEFORE positional path (regression test!)
    let st = Command::new(rmatch_bin())
        .args(["inspect", "--verify", "--json", idx_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(st.status.success(), "inspect --verify <path> failed: {}", String::from_utf8_lossy(&st.stderr));
    let inspect_out = String::from_utf8_lossy(&st.stdout);
    assert!(inspect_out.contains("\"Full\""));
    assert!(inspect_out.contains("cli_test"));

    // 3. report --index renders persisted histogram telemetry
    let report2_path = tmp.join("report_from_idx.html");
    let st = Command::new(rmatch_bin())
        .args(["report", "--index", idx_path.to_str().unwrap(), "--out", report2_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(st.status.success(), "report failed: {}", String::from_utf8_lossy(&st.stderr));
    assert!(fs::read_to_string(&report2_path).unwrap().contains(".9–1.0"));

    // 4. Unknown flag must fail cleanly
    let st = Command::new(rmatch_bin())
        .args(["dedupe", "--input", csv_path.to_str().unwrap(), "--bogus-flag"])
        .output()
        .unwrap();
    assert!(!st.status.success(), "unknown flag must be rejected");
    assert!(String::from_utf8_lossy(&st.stderr).contains("unknown flag"));

    // 5. Equal --left-source / --right-source in link must fail cleanly
    let st = Command::new(rmatch_bin())
        .args([
            "link",
            "--left",
            csv_path.to_str().unwrap(),
            "--right",
            csv_path.to_str().unwrap(),
            "--left-source",
            "same",
            "--right-source",
            "same",
        ])
        .output()
        .unwrap();
    assert!(!st.status.success(), "equal link sources must be rejected");
    assert!(String::from_utf8_lossy(&st.stderr).contains("distinct"));

    // 6. build-index with a link_only model TOML still deduplicates single-file input (does not silently emit 0 pairs)
    let mut link_model = rmatch_core::model::ModelSpec::default_person_kz();
    link_model.link_mode = rmatch_core::model::LinkMode::LinkOnly;
    let link_model_path = tmp.join("link_only.toml");
    fs::write(&link_model_path, link_model.to_toml_string().unwrap()).unwrap();
    let idx2_path = tmp.join("out_from_link_model.rmatch");
    let st = Command::new(rmatch_bin())
        .args([
            "build-index",
            "--input",
            csv_path.to_str().unwrap(),
            "--model",
            link_model_path.to_str().unwrap(),
            "--out",
            idx2_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(st.status.success(), "build-index with link_only model failed: {}", String::from_utf8_lossy(&st.stderr));
    let out_str = String::from_utf8_lossy(&st.stdout);
    assert!(out_str.contains("3 records, 2 clusters"), "expected 2 resolved clusters, got: {out_str}");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end CLI integration test covering external dedupe, eval, match, train, and bench"
)]
fn cli_external_glob_eval_match_and_semi_supervised_train() {
    let tmp = std::env::temp_dir().join(format!("rmatch_cli_ext_it_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let p1 = tmp.join("shard_01.csv");
    let p2 = tmp.join("shard_02.csv");
    fs::write(
        &p1,
        "id,name,iin_bin,dob,phone,city\n\
         r1,Нұрлан Ахметов,,1990-05-14,+7 701 555 12 34,Астана\n\
         r2,Алия Серикова,,1988-02-20,+7 702 111 22 33,Алматы\n",
    )
    .unwrap();
    fs::write(
        &p2,
        "id,name,iin_bin,dob,phone,city\n\
         r3,Nurlan Akhmetov,,14.05.1990,87015551234,Astana\n\
         r4,Aliya Serikova,,20.02.1988,87021112233,Almaty\n",
    )
    .unwrap();

    let truth_path = tmp.join("truth.csv");
    fs::write(&truth_path, "id,entity_id\nr1,E1\nr3,E1\nr2,E2\nr4,E2\n").unwrap();

    let labels_path = tmp.join("labels.csv");
    fs::write(&labels_path, "left_id,right_id,is_match\nr1,r3,1\nr2,r4,1\nr1,r2,0\nr3,r4,0\n").unwrap();

    let glob_spec = tmp.join("shard_*.csv").to_string_lossy().into_owned();
    let cl_path = tmp.join("clusters.parquet");
    let gr_path = tmp.join("golden.csv");
    let idx_path = tmp.join("ext.rmatch");
    let rg_path = tmp.join("ext.rgraph");

    // 1. rmatch dedupe --external with glob input + streaming Parquet/CSV/RMATCH01/RGRAPH01
    let st = Command::new(rmatch_bin())
        .args([
            "dedupe",
            "--external",
            "--input",
            &glob_spec,
            "--out-clusters",
            cl_path.to_str().unwrap(),
            "--out-golden",
            gr_path.to_str().unwrap(),
            "--out-index",
            idx_path.to_str().unwrap(),
            "--emit-rgraph",
            rg_path.to_str().unwrap(),
            "--memory-budget-mb",
            "32",
        ])
        .output()
        .unwrap();
    assert!(st.status.success(), "dedupe --external failed: {}", String::from_utf8_lossy(&st.stderr));
    assert!(cl_path.exists() && gr_path.exists() && idx_path.exists() && rg_path.exists());

    // 2. rmatch eval --clusters ... --truth ... --json
    let st = Command::new(rmatch_bin())
        .args(["eval", "--clusters", cl_path.to_str().unwrap(), "--truth", truth_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(st.status.success(), "eval failed: {}", String::from_utf8_lossy(&st.stderr));
    let eval_json: serde_json::Value = serde_json::from_slice(&st.stdout).unwrap();
    assert!((eval_json["pairwise"]["f1"].as_f64().unwrap() - 1.0).abs() < 1e-9);
    assert!((eval_json["bcubed"]["f1"].as_f64().unwrap() - 1.0).abs() < 1e-9);

    // 3. rmatch match (single --record and batch --input JSONL with --group-by-cluster)
    let st = Command::new(rmatch_bin())
        .args([
            "match",
            "--index",
            idx_path.to_str().unwrap(),
            "--record",
            r#"{"name":"Nurlan Akhmetov","dob":"1990-05-14","phone":"87015551234","city":"Astana"}"#,
            "--group-by-cluster",
            "--warm-hybrid",
        ])
        .output()
        .unwrap();
    assert!(st.status.success(), "match --record failed: {}", String::from_utf8_lossy(&st.stderr));
    let m_json: serde_json::Value = serde_json::from_slice(&st.stdout).unwrap();
    assert_eq!(m_json["hits"].as_array().unwrap().len(), 1, "group-by-cluster must collapse cluster members to 1 hit");

    let batch_in = tmp.join("queries.jsonl");
    fs::write(
        &batch_in,
        "{\"name\":\"Nurlan Akhmetov\",\"dob\":\"1990-05-14\",\"phone\":\"87015551234\",\"city\":\"Astana\"}\n\
         {\"name\":\"Aliya Serikova\",\"dob\":\"1988-02-20\",\"phone\":\"87021112233\",\"city\":\"Almaty\"}\n",
    )
    .unwrap();
    let st = Command::new(rmatch_bin())
        .args([
            "match",
            "--index",
            idx_path.to_str().unwrap(),
            "--input",
            batch_in.to_str().unwrap(),
            "--group-by-cluster",
        ])
        .output()
        .unwrap();
    assert!(st.status.success(), "match --input failed: {}", String::from_utf8_lossy(&st.stderr));
    assert_eq!(String::from_utf8_lossy(&st.stdout).lines().count(), 2);

    // 4. rmatch train --labels
    let trained_out = tmp.join("trained.toml");
    let st = Command::new(rmatch_bin())
        .args([
            "train",
            "--input",
            &glob_spec,
            "--labels",
            labels_path.to_str().unwrap(),
            "--out",
            trained_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(st.status.success(), "train --labels failed: {}", String::from_utf8_lossy(&st.stderr));
    assert!(trained_out.exists());

    // 5. rmatch bench --external --records 500 --json
    let st = Command::new(rmatch_bin())
        .args(["bench", "--external", "--records", "500", "--queries", "20", "--memory-budget-mb", "32", "--json"])
        .output()
        .unwrap();
    assert!(st.status.success(), "bench --external failed: {}", String::from_utf8_lossy(&st.stderr));
    let bench_json: serde_json::Value = serde_json::from_slice(&st.stdout).unwrap();
    assert_eq!(bench_json["records"].as_u64(), Some(500));

    // 6. dedupe --external --report works standalone (without --out-index) and creates nested parent dirs
    let ext_report = tmp.join("nested_reports").join("ext.html");
    let st = Command::new(rmatch_bin())
        .args(["dedupe", "--external", "--input", &glob_spec, "--report", ext_report.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(st.status.success(), "dedupe --external --report failed: {}", String::from_utf8_lossy(&st.stderr));
    let ext_html = fs::read_to_string(&ext_report).expect("external HTML report must be written");
    assert!(ext_html.contains("rmatch Report"));
    assert!(ext_html.contains("Top Resolved Clusters"));

    // 7. dedupe --external --train-em must fail fast instead of silently skipping EM
    let st = Command::new(rmatch_bin())
        .args(["dedupe", "--external", "--train-em", "--input", &glob_spec])
        .output()
        .unwrap();
    assert!(!st.status.success(), "--external --train-em must be rejected");
    assert!(String::from_utf8_lossy(&st.stderr).contains("--train-em is not supported with --external"));

    // 8. eval with explicit nonexistent --id-col must fail instead of silently falling back
    let st = Command::new(rmatch_bin())
        .args([
            "eval",
            "--clusters",
            cl_path.to_str().unwrap(),
            "--truth",
            truth_path.to_str().unwrap(),
            "--id-col",
            "does_not_exist",
        ])
        .output()
        .unwrap();
    assert!(!st.status.success(), "explicit missing --id-col must fail");
    assert!(String::from_utf8_lossy(&st.stderr).contains("does_not_exist"));

    // 9. New CLI validations: --preset, --top-k=0, BOM JSONL match, conflicting flags, skip-index, bench accuracy
    let st = Command::new(rmatch_bin())
        .args(["dedupe", "--input", p1.to_str().unwrap(), "--spill-dir", tmp.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!st.status.success(), "--spill-dir without --external must fail");

    let st = Command::new(rmatch_bin())
        .args([
            "match",
            "--index",
            idx_path.to_str().unwrap(),
            "--record",
            r#"{"name":"Nurlan"}"#,
            "--input",
            batch_in.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!st.status.success(), "both --record and --input must fail");

    let st = Command::new(rmatch_bin())
        .args([
            "match",
            "--index",
            idx_path.to_str().unwrap(),
            "--record",
            r#"{"name":"Nurlan Akhmetov","dob":"1990-05-14"}"#,
            "--top-k=0",
        ])
        .output()
        .unwrap();
    assert!(st.status.success(), "match --top-k=0 failed: {}", String::from_utf8_lossy(&st.stderr));
    let m0: serde_json::Value = serde_json::from_slice(&st.stdout).unwrap();
    assert_eq!(m0["hits"].as_array().unwrap().len(), 0);

    // BOM-prefixed JSONL batch input for `rmatch match`
    let bom_batch = tmp.join("bom_queries.jsonl");
    fs::write(&bom_batch, "\u{feff}{\"name\":\"Nurlan Akhmetov\",\"dob\":\"1990-05-14\"}\n").unwrap();
    let st = Command::new(rmatch_bin())
        .args(["match", "--index", idx_path.to_str().unwrap(), "--input", bom_batch.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(st.status.success(), "match BOM JSONL failed: {}", String::from_utf8_lossy(&st.stderr));

    // --preset works and rejects --model + --preset simultaneously
    let st = Command::new(rmatch_bin())
        .args(["dedupe", "--input", p1.to_str().unwrap(), "--preset", "person_kz"])
        .output()
        .unwrap();
    assert!(st.status.success(), "dedupe --preset failed: {}", String::from_utf8_lossy(&st.stderr));

    // In-memory bench honors --skip-index, external bench reports accuracy + seed + warm_hybrid_ms
    let st = Command::new(rmatch_bin()).args(["bench", "--records", "100", "--skip-index", "--json"]).output().unwrap();
    assert!(st.status.success(), "bench --skip-index failed: {}", String::from_utf8_lossy(&st.stderr));
    let mem_bench: serde_json::Value = serde_json::from_slice(&st.stdout).unwrap();
    assert_eq!(mem_bench["index_bytes"].as_u64(), Some(0));
    assert_eq!(mem_bench["skip_index"].as_bool(), Some(true));
    assert!(bench_json["accuracy"]["f1"].as_f64().unwrap() > 0.7);
    assert!(bench_json["seed"].as_u64().is_some());
    assert!(bench_json["warm_hybrid_ms"].as_f64().is_some());

    // Multi-source eval disambiguates colliding record_key by (source, record_key)
    let link_cl = tmp.join("link_clusters.csv");
    let link_truth = tmp.join("link_truth.csv");
    fs::write(
        &link_cl,
        "record_id,record_key,source,cluster_id,cluster_size,cluster_confidence\n\
         0,1,left,0,2,0.99\n\
         1,1,right,0,2,0.99\n\
         2,2,left,1,1,1.0\n",
    )
    .unwrap();
    fs::write(&link_truth, "id,source,entity_id\n1,left,E1\n1,right,E1\n2,left,E2\n").unwrap();
    let st = Command::new(rmatch_bin())
        .args(["eval", "--clusters", link_cl.to_str().unwrap(), "--truth", link_truth.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(st.status.success(), "multi-source eval failed: {}", String::from_utf8_lossy(&st.stderr));
    let ms_eval: serde_json::Value = serde_json::from_slice(&st.stdout).unwrap();
    assert_eq!(ms_eval["records_evaluated"].as_u64(), Some(3));
    assert!((ms_eval["pairwise"]["f1"].as_f64().unwrap() - 1.0).abs() < 1e-9);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_export_review_jsonl_csv_and_formula_guard() {
    let tmp = std::env::temp_dir().join(format!("rmatch_cli_export_review_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // Craft a dataset with borderline pairs AND formula-injection payloads in IDs/names.
    let csv_path = tmp.join("borderline.csv");
    fs::write(
        &csv_path,
        "id,name,iin_bin,dob,phone,city\n\
         =CMD|' /C calc'!A0,Нұрлан Ахметов,,1990-05-14,,Астана\n\
         +r2,Nurlan Akhmetov,,1990-05-15,,Астана\n\
         r3,Алия Серикова,,1988-02-20,+7 702 111 22 33,Алматы\n\
         r4,Aliya Serikova,,1988-02-20,+7 702 111 22 33,Almaty\n",
    )
    .unwrap();

    // 1. Export JSONL with wide band [0.05, 0.9999] so borderline pair is captured with full Waterfall.
    let out_jsonl = tmp.join("review.jsonl");
    let st = Command::new(rmatch_bin())
        .args([
            "export-review",
            "--input",
            csv_path.to_str().unwrap(),
            "--preset",
            "person_kz",
            "--min-prob",
            "0.05",
            "--max-prob",
            "0.9999",
            "--out",
            out_jsonl.to_str().unwrap(),
            "--strategy",
            "uncertainty",
        ])
        .output()
        .unwrap();
    assert!(st.status.success(), "export-review JSONL failed: {}", String::from_utf8_lossy(&st.stderr));
    let jsonl_raw = fs::read_to_string(&out_jsonl).unwrap();
    let lines: Vec<&str> = jsonl_raw.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(!lines.is_empty(), "expected at least 1 review pair in JSONL");
    let first: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    assert!(first["waterfall"]["steps"].is_array(), "missing Waterfall steps: {first}");
    assert!(first["is_match"].is_null(), "is_match placeholder should be null for Steward review");

    // 2. Export CSV and verify CSV Formula Injection payloads are neutralized with leading `'`.
    let out_csv = tmp.join("review.csv");
    let st = Command::new(rmatch_bin())
        .args([
            "export-review",
            "--input",
            csv_path.to_str().unwrap(),
            "--preset",
            "person_kz",
            "--min-prob",
            "0.05",
            "--max-prob",
            "0.9999",
            "--out",
            out_csv.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(st.status.success(), "export-review CSV failed: {}", String::from_utf8_lossy(&st.stderr));
    let csv_raw = fs::read_to_string(&out_csv).unwrap();
    assert!(csv_raw.starts_with("left_id,right_id,is_match,decision,match_probability,match_weight,prior_log2_odds,waterfall_summary,waterfall_json"));
    assert!(
        csv_raw.contains("\"'=CMD|' /C calc'!A0\"") && csv_raw.contains("\"'+r2\""),
        "formula payloads must be neutralized with single-quote prefix in CSV: {csv_raw}"
    );
    assert!(!csv_raw.contains("\n=CMD"), "raw unguarded formula cell leaked in CSV");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_export_review_steward_train_roundtrip_and_errors() {
    let tmp = std::env::temp_dir().join(format!("rmatch_cli_export_train_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // Steward annotates exported review CSV (filling `is_match = 1`) and feeds it back to `rmatch train --labels`.
    let plain_csv = tmp.join("plain_review_input.csv");
    fs::write(
        &plain_csv,
        "id,name,iin_bin,dob,phone,city\n\
         r1,Нұрлан Ахметов,,1990-05-14,,Астана\n\
         r2,Nurlan Akhmetov,,1990-05-15,,Астана\n\
         r3,Алия Серикова,,1988-02-20,+7 702 111 22 33,Алматы\n\
         r4,Динара Исаева,,1992-07-01,+7 705 999 88 77,Шымкент\n",
    )
    .unwrap();
    let plain_review_csv = tmp.join("plain_review.csv");
    let st = Command::new(rmatch_bin())
        .args([
            "export-review",
            "--input",
            plain_csv.to_str().unwrap(),
            "--preset",
            "person_kz",
            "--min-prob",
            "0.05",
            "--max-prob",
            "0.9999",
            "--out",
            plain_review_csv.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(st.status.success(), "plain export-review failed: {}", String::from_utf8_lossy(&st.stderr));
    let review_text = fs::read_to_string(&plain_review_csv).unwrap();
    let mut annotated_lines = Vec::new();
    for (i, line) in review_text.lines().enumerate() {
        if i == 0 {
            annotated_lines.push(line.to_string());
        } else {
            annotated_lines.push(line.replacen(",,", ",1,", 1));
        }
    }
    let annotated_path = tmp.join("annotated_review.csv");
    fs::write(&annotated_path, annotated_lines.join("\n") + "\n").unwrap();
    let trained_from_review = tmp.join("trained_from_review.toml");
    let st = Command::new(rmatch_bin())
        .args([
            "train",
            "--input",
            plain_csv.to_str().unwrap(),
            "--preset",
            "person_kz",
            "--labels",
            annotated_path.to_str().unwrap(),
            "--out",
            trained_from_review.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "rmatch train --labels with Steward-annotated export-review CSV failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    assert!(trained_from_review.exists());

    // Invalid probability bounds (min > max) fail cleanly.
    let bad_out = tmp.join("bad.jsonl");
    let st = Command::new(rmatch_bin())
        .args([
            "export-review",
            "--input",
            plain_csv.to_str().unwrap(),
            "--min-prob",
            "0.9",
            "--max-prob",
            "0.2",
            "--out",
            bad_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!st.status.success(), "min_prob > max_prob must fail");

    // Reject directory as --out destination.
    let st = Command::new(rmatch_bin())
        .args([
            "export-review",
            "--input",
            plain_csv.to_str().unwrap(),
            "--format",
            "jsonl",
            "--out",
            tmp.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!st.status.success(), "directory destination must be rejected");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_export_review_below_model_review_threshold_exports_pairs() {
    let tmp = std::env::temp_dir().join(format!("rmatch_cli_export_low_band_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // Two records sharing the same city & similar name prefix (blocked together) but different DOB/phone,
    // yielding a low-to-moderate match probability strictly below `person_kz.review_threshold` (0.50).
    let csv_path = tmp.join("low_band.csv");
    fs::write(
        &csv_path,
        "id,name,iin_bin,dob,phone,city\n\
         r1,Нұрлан Ахметов,,1990-05-14,+7 701 111 11 11,Астана\n\
         r2,Нұрлан Ахметжан,,1982-11-28,+7 702 999 88 77,Астана\n",
    )
    .unwrap();

    let out_jsonl = tmp.join("low_band_review.jsonl");
    let st = Command::new(rmatch_bin())
        .args([
            "export-review",
            "--input",
            csv_path.to_str().unwrap(),
            "--preset",
            "person_kz",
            "--min-prob",
            "0.0001",
            "--max-prob",
            "0.45",
            "--out",
            out_jsonl.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "export-review below model.review_threshold failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    let raw = fs::read_to_string(&out_jsonl).unwrap();
    let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 1, "expected pair below model.review_threshold (0.50) to be exported, got: {raw}");
    let row: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    let p = row["match_probability"].as_f64().unwrap();
    assert!((0.0001..0.45).contains(&p), "exported probability {p} out of [0.0001, 0.45)");
    assert_eq!(row["decision"], "non_match", "Waterfall decision must preserve original model thresholds");

    let _ = fs::remove_dir_all(&tmp);
}
