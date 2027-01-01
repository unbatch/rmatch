//! `rmatch` CLI: train, dedupe, link, build-index, match, eval, inspect, explain, report, export-review, bench.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::env;
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use rmatch_core::external::{
    ExternalClusterResult, ExternalRecordStoreBuilder, ExternalRunOptions, TempWorkDir, run_external_resolution,
    write_rmatch01_streaming,
};
use rmatch_core::hash::{FastMap, splitmix64};
use rmatch_core::index::{RmatchIndex, VerifyMode};
use rmatch_core::model::{LinkMode, ModelSpec};
use rmatch_core::normalize::compute_iin_bin_check_digit;
use rmatch_core::pipeline::{
    AccuracyMetrics, RunOptions, evaluate_cluster_accuracy, generate_synthetic_kz_dataset, render_html_report,
    render_html_report_from_external, render_html_report_from_index, run_resolution_with_norm, top_clusters_from_table,
};
use rmatch_core::rgraph_export::{write_rgraph01_external_with_entity_ids, write_rgraph01_with_entity_ids};
use rmatch_core::scoring::{
    EmConfig, NormalizedColumns, explain_record_maps, parse_record_json_map, train_em, train_em_with_norm,
};
use rmatch_core::storage::{RecordId, RecordTable};
use rmatch_io::{
    expand_input_paths, ingest_paths_to_external, peek_union_schema_columns, read_table, write_clusters,
    write_clusters_external, write_golden_records, write_golden_records_external, write_pairs, write_pairs_external,
};

const MAX_MATCH_JSONL_LINE_BYTES: usize = 16 * 1024 * 1024;

const USAGE: &str = "\
rmatch — High-Performance Rust Entity Resolution Engine

USAGE:
  rmatch <COMMAND> [OPTIONS]

COMMANDS:
  train        Estimate Fellegi-Sunter m/u probabilities via Multi-Pass EM (optional --labels semi-supervised)
  dedupe       Deduplicate records (CSV/TSV/JSONL/Parquet, globs, --external billion-row mode), export RGRAPH01/RMATCH01
  link         Link records strictly across two datasets (--left and --right)
  build-index  Build a single-file mmap RMATCH01 real-time matching index
  match        Query an RMATCH01 index with a single --record JSON or streaming JSONL batch (stdin/--input)
  eval         Compute O(N) Pairwise & B-cubed Precision/Recall/F1 comparing predicted clusters against ground truth
  inspect      Inspect an RMATCH01 index header, sections, and optional CRC32C verification
  explain        Print Waterfall JSON explanation for two indexed records or two inline JSON records
  report         Generate a self-contained air-gapped HTML report from an RMATCH01 index
  export-review  Export borderline POSSIBLE_MATCH pairs with Waterfall weights (JSONL/CSV) for Steward active learning
  bench          Run reproducible synthetic KZ/RU/Lat accuracy (F1) + throughput + RMATCH01 benchmark (optional --external)

OPTIONS:
  -h, --help     Print help
  -V, --version  Print version

Run `rmatch <COMMAND> --help` for command-specific flags.
";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    if args.len() == 1 && matches!(args[0].as_str(), "-V" | "--version") {
        println!("rmatch {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    let res = match args[0].as_str() {
        "train" => cmd_train(&args[1..]),
        "dedupe" => cmd_dedupe(&args[1..]),
        "link" => cmd_link(&args[1..]),
        "build-index" => cmd_build_index(&args[1..]),
        "match" => cmd_match(&args[1..]),
        "eval" => cmd_eval(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "explain" => cmd_explain(&args[1..]),
        "report" => cmd_report(&args[1..]),
        "export-review" => cmd_export_review(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        other => {
            Err(io::Error::new(ErrorKind::InvalidInput, format!("unknown subcommand '{other}'. Run `rmatch --help`.")))
        }
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

struct ParsedArgs<'a> {
    values: HashMap<&'a str, &'a str>,
    bools: HashSet<&'a str>,
    positionals: Vec<&'a str>,
}

impl<'a> ParsedArgs<'a> {
    fn opt(&self, name: &str) -> Option<&'a str> {
        self.values.get(name).copied()
    }

    fn req(&self, name: &str) -> io::Result<&'a str> {
        self.opt(name).ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, format!("missing required flag {name}")))
    }

    fn has(&self, name: &str) -> bool {
        self.bools.contains(name)
    }

    fn parse_usize(&self, name: &str, default: usize) -> io::Result<usize> {
        match self.opt(name) {
            None => Ok(default),
            Some(v) => v
                .parse::<usize>()
                .map_err(|_| io::Error::new(ErrorKind::InvalidInput, format!("invalid integer for {name}: '{v}'"))),
        }
    }

    fn parse_opt_usize(&self, name: &str) -> io::Result<Option<usize>> {
        self.opt(name)
            .map(|v| {
                v.parse::<usize>()
                    .map_err(|_| io::Error::new(ErrorKind::InvalidInput, format!("invalid integer for {name}: '{v}'")))
            })
            .transpose()
    }

    fn parse_u64(&self, name: &str, default: u64) -> io::Result<u64> {
        match self.opt(name) {
            None => Ok(default),
            Some(v) => v
                .parse::<u64>()
                .map_err(|_| io::Error::new(ErrorKind::InvalidInput, format!("invalid u64 for {name}: '{v}'"))),
        }
    }

    fn parse_f64(&self, name: &str, default: f64) -> io::Result<f64> {
        match self.opt(name) {
            None => Ok(default),
            Some(v) => {
                let parsed = v
                    .parse::<f64>()
                    .map_err(|_| io::Error::new(ErrorKind::InvalidInput, format!("invalid float for {name}: '{v}'")))?;
                if !parsed.is_finite() {
                    return Err(io::Error::new(ErrorKind::InvalidInput, format!("{name} must be finite")));
                }
                Ok(parsed)
            }
        }
    }
}

/// Returns `true` when `-h` / `--help` appears in flag position (ignoring values of known value flags).
fn wants_help(args: &[String], value_flags: &[&str]) -> bool {
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "-h" || arg == "--help" {
            return true;
        }
        if value_flags.contains(&arg) {
            i += 2;
            continue;
        }
        i += 1;
    }
    false
}

fn parse_args<'a>(
    args: &'a [String],
    value_flags: &[&'static str],
    bool_flags: &[&'static str],
    max_positionals: usize,
) -> io::Result<ParsedArgs<'a>> {
    let mut values: HashMap<&'a str, &'a str> = HashMap::new();
    let mut bools: HashSet<&'a str> = HashSet::new();
    let mut positionals: Vec<&'a str> = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if let Some((flag, val)) = arg.split_once('=')
            && arg.starts_with('-')
        {
            if let Some(&canonical) = value_flags.iter().find(|&&f| f == flag) {
                values.insert(canonical, val);
                i += 1;
                continue;
            }
            return Err(io::Error::new(ErrorKind::InvalidInput, format!("unknown or invalid flag '{arg}'")));
        }
        if let Some(&canonical) = value_flags.iter().find(|&&f| f == arg) {
            if i + 1 >= args.len() {
                return Err(io::Error::new(ErrorKind::InvalidInput, format!("flag '{arg}' requires a value")));
            }
            values.insert(canonical, args[i + 1].as_str());
            i += 2;
            continue;
        }
        if let Some(&canonical) = bool_flags.iter().find(|&&f| f == arg) {
            bools.insert(canonical);
            i += 1;
            continue;
        }
        if arg.starts_with('-') {
            return Err(io::Error::new(ErrorKind::InvalidInput, format!("unknown flag '{arg}'")));
        }
        positionals.push(arg);
        if positionals.len() > max_positionals {
            return Err(io::Error::new(ErrorKind::InvalidInput, format!("unexpected positional argument '{arg}'")));
        }
        i += 1;
    }
    Ok(ParsedArgs { values, bools, positionals })
}

fn parse_preset_model(name: &str) -> io::Result<ModelSpec> {
    match name.trim().to_ascii_lowercase().as_str() {
        "person_global" | "person" => Ok(ModelSpec::default_person_global()),
        "person_kz" | "kz" => Ok(ModelSpec::default_person_kz()),
        "company" | "org" | "organization" => Ok(ModelSpec::default_company()),
        "product" | "catalog" => Ok(ModelSpec::default_product()),
        other => Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!("unknown --preset '{other}' (expected: person_global, person_kz, company, product)"),
        )),
    }
}

fn parse_optional_model_or_preset(model_path: Option<&Path>, preset: Option<&str>) -> io::Result<Option<ModelSpec>> {
    if model_path.is_some() && preset.is_some() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "cannot specify both --model and --preset"));
    }
    if let Some(p) = model_path {
        let raw = fs::read_to_string(p)?;
        return Ok(Some(ModelSpec::from_toml_str(&raw)?));
    }
    if let Some(pr) = preset {
        return Ok(Some(parse_preset_model(pr)?));
    }
    Ok(None)
}

fn print_model_diagnostics(model: &ModelSpec) {
    for w in model.diagnostics() {
        eprintln!("warning(model): {w}");
    }
}

fn read_tables_from_spec(spec: &str, source_name: &str, id_column: Option<&str>) -> io::Result<RecordTable> {
    let paths = expand_input_paths(spec)?;
    let mut table = read_table(&paths[0], source_name, id_column)?;
    for p in &paths[1..] {
        let next = read_table(p, source_name, id_column)?;
        table.append_table(&next, source_name);
    }
    Ok(table)
}

#[expect(clippy::cast_possible_truncation, reason = "RecordTable row indices fit in u32 RecordId")]
fn load_labeled_pairs(path: &Path, table: &RecordTable) -> io::Result<Vec<(RecordId, RecordId, bool)>> {
    let labels_tbl = read_table(path, "labels", None)?;
    let mut key_to_rid: HashMap<&str, RecordId> = HashMap::with_capacity(table.len());
    for r in 0..table.len() {
        let rid = RecordId(r as u32);
        key_to_rid.insert(table.record_key(rid), rid);
    }

    let left_col = ["left_id", "left_key", "id_a", "a"]
        .iter()
        .find_map(|c| labels_tbl.column_index(c))
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "labels file missing left_id/left_key column"))?;
    let right_col = ["right_id", "right_key", "id_b", "b"]
        .iter()
        .find_map(|c| labels_tbl.column_index(c))
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "labels file missing right_id/right_key column"))?;
    let label_col = ["is_match", "match", "label", "y"]
        .iter()
        .find_map(|c| labels_tbl.column_index(c))
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "labels file missing is_match/label column"))?;

    let resolve = |s: &str| -> Option<RecordId> {
        let trimmed = s.trim();
        if let Some(&rid) = key_to_rid.get(trimmed) {
            return Some(rid);
        }
        trimmed.parse::<u32>().ok().filter(|&id| (id as usize) < table.len()).map(RecordId)
    };

    let mut pairs = Vec::with_capacity(labels_tbl.len());
    let mut unresolved = 0usize;
    for r in 0..labels_tbl.len() {
        let row = RecordId(r as u32);
        let l_str = labels_tbl.get(row, left_col);
        let r_str = labels_tbl.get(row, right_col);
        let y_str = labels_tbl.get(row, label_col).trim().to_ascii_lowercase();
        let is_match = matches!(y_str.as_str(), "1" | "true" | "yes" | "match" | "t" | "y");
        if let (Some(la), Some(rb)) = (resolve(l_str), resolve(r_str)) {
            if la != rb {
                pairs.push((la, rb, is_match));
            }
        } else {
            unresolved += 1;
        }
    }
    if !labels_tbl.is_empty() && pairs.is_empty() {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!(
                "none of the {} labeled pairs in '{}' matched any record IDs in the input table",
                labels_tbl.len(),
                path.display()
            ),
        ));
    }
    if unresolved > 0 {
        eprintln!(
            "warning(labels): skipped {unresolved} of {} labeled pairs whose record keys were not found",
            labels_tbl.len()
        );
    }
    Ok(pairs)
}

fn read_bounded_line<R: BufRead + ?Sized>(reader: &mut R, buf: &mut Vec<u8>, max_bytes: usize) -> io::Result<bool> {
    buf.clear();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok(!buf.is_empty());
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            if buf.len().saturating_add(pos) > max_bytes {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!("JSONL line exceeds maximum size ({max_bytes} bytes)"),
                ));
            }
            buf.extend_from_slice(&available[..pos]);
            reader.consume(pos + 1);
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            return Ok(true);
        }
        let len = available.len();
        if buf.len().saturating_add(len) > max_bytes {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("JSONL line exceeds maximum size ({max_bytes} bytes)"),
            ));
        }
        buf.extend_from_slice(available);
        reader.consume(len);
    }
}

fn cmd_train(args: &[String]) -> io::Result<()> {
    const VALUE_FLAGS: &[&str] =
        &["--input", "--out", "--model", "--preset", "--labels", "--em-iters", "--sample-pairs", "--memory-budget-mb"];
    if wants_help(args, VALUE_FLAGS) {
        println!(
            "USAGE: rmatch train --input <FILE_OR_GLOB> [--model <MODEL.toml> | --preset <person_global|person_kz|company|product>] --out <TRAINED.toml> [--labels <PAIRS.csv>] [--em-iters 25] [--sample-pairs 20000] [--memory-budget-mb 512]"
        );
        return Ok(());
    }
    let parsed = parse_args(args, VALUE_FLAGS, &[], 0)?;
    let input_spec = parsed.req("--input")?;
    let out = PathBuf::from(parsed.req("--out")?);
    let model_path = parsed.opt("--model").map(PathBuf::from);
    let preset = parsed.opt("--preset");
    let labels_path = parsed.opt("--labels").map(PathBuf::from);
    let max_iters = parsed.parse_usize("--em-iters", 25)?;
    let sample_pairs = parsed.parse_usize("--sample-pairs", 20_000)?;
    let mem_mb = parsed.parse_usize("--memory-budget-mb", 512)?;

    let t0 = Instant::now();
    let parsed_model = parse_optional_model_or_preset(model_path.as_deref(), preset)?;
    let pre_id_col = parsed_model.as_ref().and_then(|m| m.id_column.as_deref());
    let table = read_tables_from_spec(input_spec, "input", pre_id_col)?;
    let mut base_model = parsed_model.unwrap_or_else(|| ModelSpec::auto_from_columns(table.column_names()));
    base_model.link_mode = LinkMode::Dedupe;
    print_model_diagnostics(&base_model);

    let labeled_pairs = match labels_path {
        Some(ref p) => load_labeled_pairs(p, &table)?,
        None => Vec::new(),
    };
    let n_labeled = labeled_pairs.len();

    let cfg = EmConfig {
        max_iters,
        u_sample_pairs: sample_pairs,
        memory_budget_mb: mem_mb,
        labeled_pairs,
        ..EmConfig::default()
    };
    let report = train_em(&table, &base_model, &cfg)?;
    let toml_out = report.trained_model.to_toml_string()?;
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out, toml_out)?;

    println!(
        "trained '{}' on {} records in {:.1} ms (u_sampled={}, labeled_pairs={}, prior_lambda={:.6})",
        report.trained_model.name,
        table.len(),
        t0.elapsed().as_secs_f64() * 1000.0,
        report.u_pairs_sampled,
        n_labeled,
        report.trained_model.prior_lambda
    );
    if let (Some(f1), Some(th)) = (report.validation_f1, report.calibrated_threshold) {
        println!("  semi-supervised calibration: validation_f1={f1:.4}, calibrated_threshold={th:.2}");
    }
    for p in &report.passes {
        println!(
            "  pass {:<24} pairs={:<8} iters={:<3} match_mass={:.1} delta={:.2e}",
            p.pass_name, p.pairs_used, p.iterations, p.estimated_match_mass, p.final_delta
        );
    }
    println!("wrote trained model -> {}", out.display());
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "resolution CLI helper handles EM, resolution, golden, index, rgraph, and HTML report outputs"
)]
fn execute_resolution_command(
    table: &RecordTable,
    dataset_tag: &str,
    mut model: ModelSpec,
    parsed: &ParsedArgs<'_>,
) -> io::Result<()> {
    let mem_mb = parsed.parse_usize("--memory-budget-mb", 512)?;
    let train_flag = parsed.has("--train-em");
    let labels_path = parsed.opt("--labels").map(PathBuf::from);
    if labels_path.is_some() && !train_flag {
        return Err(io::Error::new(ErrorKind::InvalidInput, "--labels requires --train-em"));
    }
    let force_spill = parsed.has("--force-spill");

    let t0 = Instant::now();
    model.validate()?;
    print_model_diagnostics(&model);
    let norm_cols = NormalizedColumns::build(table, &model);
    if train_flag {
        let labeled_pairs = match labels_path {
            Some(ref p) => load_labeled_pairs(p, table)?,
            None => Vec::new(),
        };
        let tr = train_em_with_norm(
            table,
            &model,
            &norm_cols,
            &EmConfig { memory_budget_mb: mem_mb, labeled_pairs, ..EmConfig::default() },
        )?;
        model = tr.trained_model;
    }

    let need_golden = parsed.opt("--out-golden").is_some() || parsed.opt("--emit-rgraph").is_some();
    let need_report = parsed.opt("--report").is_some();
    let opts = RunOptions {
        memory_budget_mb: mem_mb,
        force_external_spill: force_spill,
        build_golden: need_golden,
        max_report_waterfalls: if need_report { 25 } else { 0 },
    };
    let out = run_resolution_with_norm(table, &model, &norm_cols, &opts)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    for w in &out.blocking_stats.warnings {
        eprintln!("warning(blocking): {w}");
    }

    let delta_res = if let Some(prev_p) = parsed.opt("--previous-index") {
        let prev = RmatchIndex::open(Path::new(prev_p), VerifyMode::Structural)?;
        let rec = rmatch_core::delta::reconcile_clusters_with_table(
            &prev,
            prev.cluster_entity_ids(),
            prev.next_entity_id(),
            &out.clusters,
            table,
            false,
        );
        if let Some(dp) = parsed.opt("--out-delta") {
            rmatch_io::write_delta_events(Path::new(dp), &rec.events)?;
            println!(
                "wrote delta events ({} events: new={}, unchanged={}, merges={}, splits={}, retired={}) -> {dp}",
                rec.events.len(),
                rec.summary.new_entities,
                rec.summary.unchanged_entities,
                rec.summary.merged_entities,
                rec.summary.split_entities,
                rec.summary.retired_entities,
            );
        }
        Some(rec)
    } else if parsed.opt("--out-delta").is_some() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "--out-delta requires --previous-index <OLD.rmatch>"));
    } else {
        None
    };

    if let Some(p) = parsed.opt("--out-clusters") {
        write_clusters(Path::new(p), table, &out.clusters)?;
        println!("wrote clusters -> {p}");
    }
    if let Some(p) = parsed.opt("--out-pairs") {
        write_pairs(Path::new(p), table, &out.scored_pairs)?;
        println!("wrote pairs ({}) -> {p}", out.scored_pairs.len());
    }
    if let Some(p) = parsed.opt("--out-golden") {
        write_golden_records(Path::new(p), table.column_names(), &out.golden_records)?;
        println!("wrote golden records ({}) -> {p}", out.golden_records.len());
    }

    if let Some(p) = parsed.opt("--out-index") {
        let mut idx = RmatchIndex::build_with_parts(
            dataset_tag,
            table,
            &model,
            &norm_cols,
            out.tf_table,
            &out.clusters,
            out.blocking_stats.clone(),
            &out.scored_pairs,
        );
        if let Some(ref rec) = delta_res {
            idx.set_persistent_entity_ids(rec.cluster_entity_ids.clone(), rec.next_entity_id)?;
        }
        let bytes = idx.write_to_path(Path::new(p))?;
        println!("wrote RMATCH01 index ({bytes} bytes) -> {p}");
    }
    drop(norm_cols);

    if let Some(p) = parsed.opt("--emit-rgraph") {
        let gstats = write_rgraph01_with_entity_ids(
            Path::new(p),
            dataset_tag,
            table,
            &model,
            &out.clusters,
            &out.golden_records,
            &out.scored_pairs,
            delta_res.as_ref().map(|r| r.cluster_entity_ids.as_slice()),
        )?;
        println!(
            "emitted RGRAPH01 snapshot -> {p} (nodes={}, edges={}, golden={}, attrs={}, {} bytes)",
            gstats.nodes, gstats.edges, gstats.golden_entities, gstats.attribute_nodes, gstats.bytes_written
        );
    }

    if let Some(p) = parsed.opt("--report") {
        let top = top_clusters_from_table(table, &out.clusters, 25, 2);
        let html = render_html_report(
            dataset_tag,
            &model,
            &out.blocking_stats,
            &out.clusters.summary,
            &out.scored_pairs,
            &out.sample_waterfalls,
            &top,
        );
        if let Some(parent) = Path::new(p).parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(p, html)?;
        println!("wrote HTML report -> {p}");
    }

    println!(
        "done in {elapsed_ms:.1} ms | records={} clusters={} multi={} max_cluster={} anti_chain_splits={} candidates={} scored_kept={}",
        out.clusters.summary.record_count,
        out.clusters.summary.cluster_count,
        out.clusters.summary.multi_record_clusters,
        out.clusters.summary.max_cluster_size,
        out.clusters.summary.anti_chaining_splits,
        out.blocking_stats.total_pairs_emitted,
        out.scored_pairs.len(),
    );
    Ok(())
}

#[expect(clippy::too_many_lines, reason = "dedupe subcommand orchestrates external and in-memory execution paths")]
fn cmd_dedupe(args: &[String]) -> io::Result<()> {
    const VALUE_FLAGS: &[&str] = &[
        "--input",
        "--model",
        "--preset",
        "--labels",
        "--dataset",
        "--spill-dir",
        "--threads",
        "--out-clusters",
        "--out-pairs",
        "--out-golden",
        "--out-index",
        "--previous-index",
        "--out-delta",
        "--emit-rgraph",
        "--report",
        "--memory-budget-mb",
    ];
    if wants_help(args, VALUE_FLAGS) {
        println!(
            "USAGE: rmatch dedupe --input <FILE_OR_GLOB> [--model <MODEL.toml> | --preset <person_global|person_kz|company|product>] [--dataset <TAG>] [--external] [--spill-dir <DIR>] [--threads <N>] [--out-clusters <PATH>] [--out-pairs <PATH>] [--out-golden <PATH>] [--out-index <PATH.rmatch>] [--previous-index <OLD.rmatch>] [--out-delta <PATH.jsonl|parquet>] [--emit-rgraph <PATH.rgraph>] [--report <PATH.html>] [--memory-budget-mb 512] [--force-spill] [--train-em [--labels <PAIRS.csv>]]"
        );
        return Ok(());
    }
    let parsed = parse_args(args, VALUE_FLAGS, &["--external", "--train-em", "--force-spill"], 0)?;
    let input_spec = parsed.req("--input")?;
    let model_path = parsed.opt("--model").map(PathBuf::from);
    let preset = parsed.opt("--preset");
    let parsed_model = parse_optional_model_or_preset(model_path.as_deref(), preset)?;
    let paths = expand_input_paths(input_spec)?;
    let default_tag = paths[0].file_stem().and_then(|s| s.to_str()).unwrap_or("dataset");
    let tag = parsed.opt("--dataset").unwrap_or(default_tag);

    if parsed.has("--external") {
        if parsed.has("--train-em") {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "--train-em is not supported with --external (run `rmatch train` on a representative sample first, then pass `--model <TRAINED.toml>` to `dedupe --external`)",
            ));
        }
        if parsed.opt("--labels").is_some() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "--labels is not supported with --external (pass --labels to `rmatch train` first)",
            ));
        }
        if parsed.has("--force-spill") {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "--force-spill only applies to in-memory mode (--external always streams out-of-core)",
            ));
        }
        let t0 = Instant::now();
        let mem_mb = parsed.parse_usize("--memory-budget-mb", 512)?;
        let spill_dir = parsed.opt("--spill-dir").map(PathBuf::from);
        let threads = parsed.parse_opt_usize("--threads")?;

        let mut model = if let Some(m) = parsed_model {
            m
        } else {
            let cols = peek_union_schema_columns(&paths)?;
            ModelSpec::auto_from_columns(&cols)
        };
        model.link_mode = LinkMode::Dedupe;
        model.validate()?;
        print_model_diagnostics(&model);

        let store = ingest_paths_to_external(&paths, "dedupe", &model, spill_dir.as_deref())?;
        let ingest_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t_res = Instant::now();
        let out = run_external_resolution(
            &store,
            &model,
            &ExternalRunOptions {
                memory_budget_mb: mem_mb,
                spill_dir: spill_dir.clone(),
                threads,
                force_sharded_cluster: false,
            },
        )?;
        let res_ms = t_res.elapsed().as_secs_f64() * 1000.0;

        for w in &out.blocking_stats.warnings {
            eprintln!("warning(blocking): {w}");
        }
        let delta_res = if let Some(prev_p) = parsed.opt("--previous-index") {
            let prev = RmatchIndex::open(Path::new(prev_p), VerifyMode::Structural)?;
            let c_cnt = out.clusters.cluster_count();
            let rec = rmatch_core::delta::reconcile_clusters_from_iter(
                &prev,
                prev.cluster_entity_ids(),
                prev.next_entity_id(),
                (0..c_cnt).map(|cid| {
                    let s = out.clusters.cluster_off[cid] as usize;
                    let e = out.clusters.cluster_off[cid + 1] as usize;
                    out.clusters.cluster_members[s..e].iter().map(|&r| RecordId(r))
                }),
                |rid| (store.source_name(store.source_id(rid)), store.record_key(rid)),
                false,
            );
            if let Some(dp) = parsed.opt("--out-delta") {
                rmatch_io::write_delta_events(Path::new(dp), &rec.events)?;
                println!(
                    "wrote delta events ({} events: new={}, unchanged={}, merges={}, splits={}, retired={}) -> {dp}",
                    rec.events.len(),
                    rec.summary.new_entities,
                    rec.summary.unchanged_entities,
                    rec.summary.merged_entities,
                    rec.summary.split_entities,
                    rec.summary.retired_entities,
                );
            }
            Some(rec)
        } else if parsed.opt("--out-delta").is_some() {
            return Err(io::Error::new(ErrorKind::InvalidInput, "--out-delta requires --previous-index <OLD.rmatch>"));
        } else {
            None
        };
        if let Some(p) = parsed.opt("--out-clusters") {
            write_clusters_external(Path::new(p), &store, &out.clusters)?;
            println!("wrote clusters (external) -> {p}");
        }
        if let Some(p) = parsed.opt("--out-pairs") {
            write_pairs_external(Path::new(p), &store, &out.scored_pairs)?;
            println!("wrote pairs ({}) (external) -> {p}", out.scored_pairs.len());
        }
        if let Some(p) = parsed.opt("--out-golden") {
            write_golden_records_external(Path::new(p), &store, &out.clusters, &model.survivorship)?;
            println!("wrote golden records ({}) (external) -> {p}", out.clusters.cluster_count());
        }
        if let Some(p) = parsed.opt("--out-index") {
            let bytes = rmatch_core::external::write_rmatch01_streaming_with_entity_ids(
                Path::new(p),
                tag,
                &store,
                &model,
                &out,
                mem_mb,
                spill_dir.as_deref(),
                delta_res.as_ref().map(|r| (r.cluster_entity_ids.as_slice(), r.next_entity_id)),
            )?;
            println!("wrote RMATCH01 index (streaming, {bytes} bytes) -> {p}");
        }
        if let Some(p) = parsed.opt("--emit-rgraph") {
            let gstats = write_rgraph01_external_with_entity_ids(
                Path::new(p),
                tag,
                &store,
                &model,
                &out,
                delta_res.as_ref().map(|r| r.cluster_entity_ids.as_slice()),
            )?;
            println!(
                "emitted RGRAPH01 snapshot (external) -> {p} (nodes={}, edges={}, golden={}, attrs={}, {} bytes)",
                gstats.nodes, gstats.edges, gstats.golden_entities, gstats.attribute_nodes, gstats.bytes_written
            );
        }
        if let Some(p) = parsed.opt("--report") {
            let report_path = Path::new(p);
            if let Some(parent) = report_path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let html = render_html_report_from_external(tag, &store, &model, &out);
            fs::write(report_path, html)?;
            println!("wrote HTML report (external) -> {p}");
        }
        println!(
            "done (external) in {:.1} ms (ingest={ingest_ms:.1} ms, resolve={res_ms:.1} ms) | files={} records={} clusters={} multi={} max_cluster={} anti_chain_splits={} candidates={} scored_kept={}",
            t0.elapsed().as_secs_f64() * 1000.0,
            paths.len(),
            out.clusters.summary.record_count,
            out.clusters.summary.cluster_count,
            out.clusters.summary.multi_record_clusters,
            out.clusters.summary.max_cluster_size,
            out.clusters.summary.anti_chaining_splits,
            out.blocking_stats.total_pairs_emitted,
            out.scored_pairs.len(),
        );
        return Ok(());
    }

    if parsed.opt("--spill-dir").is_some() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "--spill-dir requires --external on `rmatch dedupe`"));
    }
    if parsed.opt("--threads").is_some() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "--threads requires --external on `rmatch dedupe`"));
    }

    let pre_id_col = parsed_model.as_ref().and_then(|m| m.id_column.as_deref());
    let table = read_tables_from_spec(input_spec, "dedupe", pre_id_col)?;
    let mut model = parsed_model.unwrap_or_else(|| ModelSpec::auto_from_columns(table.column_names()));
    model.link_mode = LinkMode::Dedupe;
    execute_resolution_command(&table, tag, model, &parsed)
}

fn cmd_link(args: &[String]) -> io::Result<()> {
    const VALUE_FLAGS: &[&str] = &[
        "--left",
        "--right",
        "--left-source",
        "--right-source",
        "--model",
        "--preset",
        "--labels",
        "--dataset",
        "--out-pairs",
        "--out-clusters",
        "--out-golden",
        "--out-index",
        "--emit-rgraph",
        "--report",
        "--memory-budget-mb",
    ];
    if wants_help(args, VALUE_FLAGS) {
        println!(
            "USAGE: rmatch link --left <FILE> --right <FILE> [--left-source <NAME>] [--right-source <NAME>] [--model <MODEL.toml> | --preset <person_global|person_kz|company|product>] [--dataset <TAG>] [--out-pairs <PATH>] [--out-clusters <PATH>] [--out-golden <PATH>] [--out-index <PATH.rmatch>] [--emit-rgraph <PATH.rgraph>] [--report <PATH.html>] [--memory-budget-mb 512] [--force-spill] [--train-em [--labels <PAIRS.csv>]]"
        );
        return Ok(());
    }
    let parsed = parse_args(args, VALUE_FLAGS, &["--train-em", "--force-spill"], 0)?;
    let left_spec = parsed.req("--left")?;
    let right_spec = parsed.req("--right")?;
    let model_path = parsed.opt("--model").map(PathBuf::from);
    let preset = parsed.opt("--preset");
    let parsed_model = parse_optional_model_or_preset(model_path.as_deref(), preset)?;
    let pre_id_col = parsed_model.as_ref().and_then(|m| m.id_column.as_deref());

    let left_name = parsed.opt("--left-source").unwrap_or("left");
    let right_name = parsed.opt("--right-source").unwrap_or("right");
    if left_name == right_name {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!("--left-source and --right-source must be distinct (both were '{left_name}')"),
        ));
    }
    let mut table = read_tables_from_spec(left_spec, left_name, pre_id_col)?;
    let right = read_tables_from_spec(right_spec, right_name, pre_id_col)?;
    table.append_table(&right, right_name);

    let mut model = parsed_model.unwrap_or_else(|| ModelSpec::auto_from_columns(table.column_names()));
    model.link_mode = LinkMode::LinkOnly;
    let tag = parsed.opt("--dataset").unwrap_or("linked");
    execute_resolution_command(&table, tag, model, &parsed)
}

#[expect(clippy::too_many_lines, reason = "build-index subcommand orchestrates external and in-memory index builds")]
fn cmd_build_index(args: &[String]) -> io::Result<()> {
    const VALUE_FLAGS: &[&str] = &[
        "--input",
        "--model",
        "--preset",
        "--labels",
        "--out",
        "--previous-index",
        "--out-delta",
        "--dataset",
        "--spill-dir",
        "--threads",
        "--memory-budget-mb",
    ];
    if wants_help(args, VALUE_FLAGS) {
        println!(
            "USAGE: rmatch build-index --input <FILE_OR_GLOB> [--model <MODEL.toml> | --preset <person_global|person_kz|company|product>] --out <INDEX.rmatch> [--previous-index <OLD.rmatch>] [--out-delta <PATH.jsonl|parquet>] [--dataset <TAG>] [--external] [--spill-dir <DIR>] [--threads <N>] [--memory-budget-mb 512] [--force-spill] [--train-em [--labels <PAIRS.csv>]]"
        );
        return Ok(());
    }
    let parsed = parse_args(args, VALUE_FLAGS, &["--external", "--train-em", "--force-spill"], 0)?;
    let input_spec = parsed.req("--input")?;
    let out_path = PathBuf::from(parsed.req("--out")?);
    let model_path = parsed.opt("--model").map(PathBuf::from);
    let preset = parsed.opt("--preset");
    let mem_mb = parsed.parse_usize("--memory-budget-mb", 512)?;
    let train_flag = parsed.has("--train-em");
    let labels_path = parsed.opt("--labels").map(PathBuf::from);
    let force_spill = parsed.has("--force-spill");

    let paths = expand_input_paths(input_spec)?;
    let default_tag = paths[0].file_stem().and_then(|s| s.to_str()).unwrap_or("dataset");
    let tag = parsed.opt("--dataset").unwrap_or(default_tag);
    let parsed_model = parse_optional_model_or_preset(model_path.as_deref(), preset)?;

    if parsed.has("--external") {
        if train_flag {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "--train-em is not supported with --external (run `rmatch train` first, then pass `--model <TRAINED.toml>` to `build-index --external`)",
            ));
        }
        if labels_path.is_some() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "--labels is not supported with --external (pass --labels to `rmatch train` first)",
            ));
        }
        if force_spill {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "--force-spill only applies to in-memory mode (--external always streams out-of-core)",
            ));
        }
        let t0 = Instant::now();
        let spill_dir = parsed.opt("--spill-dir").map(PathBuf::from);
        let threads = parsed.parse_opt_usize("--threads")?;
        let mut model = match parsed_model {
            Some(m) => m,
            None => ModelSpec::auto_from_columns(&peek_union_schema_columns(&paths)?),
        };
        model.link_mode = LinkMode::Dedupe;
        model.validate()?;
        print_model_diagnostics(&model);
        let store = ingest_paths_to_external(&paths, "primary", &model, spill_dir.as_deref())?;
        let res = run_external_resolution(
            &store,
            &model,
            &ExternalRunOptions {
                memory_budget_mb: mem_mb,
                spill_dir: spill_dir.clone(),
                threads,
                force_sharded_cluster: false,
            },
        )?;
        for w in &res.blocking_stats.warnings {
            eprintln!("warning(blocking): {w}");
        }
        let delta_res = if let Some(prev_p) = parsed.opt("--previous-index") {
            let prev = RmatchIndex::open(Path::new(prev_p), VerifyMode::Structural)?;
            let c_cnt = res.clusters.cluster_count();
            let rec = rmatch_core::delta::reconcile_clusters_from_iter(
                &prev,
                prev.cluster_entity_ids(),
                prev.next_entity_id(),
                (0..c_cnt).map(|cid| {
                    let s = res.clusters.cluster_off[cid] as usize;
                    let e = res.clusters.cluster_off[cid + 1] as usize;
                    res.clusters.cluster_members[s..e].iter().map(|&r| RecordId(r))
                }),
                |rid| (store.source_name(store.source_id(rid)), store.record_key(rid)),
                false,
            );
            if let Some(dp) = parsed.opt("--out-delta") {
                rmatch_io::write_delta_events(Path::new(dp), &rec.events)?;
                println!("wrote delta events ({} events) -> {dp}", rec.events.len());
            }
            Some(rec)
        } else if parsed.opt("--out-delta").is_some() {
            return Err(io::Error::new(ErrorKind::InvalidInput, "--out-delta requires --previous-index <OLD.rmatch>"));
        } else {
            None
        };
        let bytes = rmatch_core::external::write_rmatch01_streaming_with_entity_ids(
            &out_path,
            tag,
            &store,
            &model,
            &res,
            mem_mb,
            spill_dir.as_deref(),
            delta_res.as_ref().map(|r| (r.cluster_entity_ids.as_slice(), r.next_entity_id)),
        )?;
        println!(
            "built RMATCH01 index (external streaming) -> {} ({bytes} bytes, {} records, {} clusters) in {:.1} ms",
            out_path.display(),
            store.len(),
            res.clusters.cluster_count(),
            t0.elapsed().as_secs_f64() * 1000.0,
        );
        return Ok(());
    }

    if parsed.opt("--spill-dir").is_some() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "--spill-dir requires --external on `rmatch build-index`"));
    }
    if parsed.opt("--threads").is_some() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "--threads requires --external on `rmatch build-index`"));
    }
    if labels_path.is_some() && !train_flag {
        return Err(io::Error::new(ErrorKind::InvalidInput, "--labels requires --train-em"));
    }

    let pre_id_col = parsed_model.as_ref().and_then(|m| m.id_column.as_deref());
    let table = read_tables_from_spec(input_spec, "primary", pre_id_col)?;
    let mut model = parsed_model.unwrap_or_else(|| ModelSpec::auto_from_columns(table.column_names()));
    model.link_mode = LinkMode::Dedupe;

    let t0 = Instant::now();
    model.validate()?;
    print_model_diagnostics(&model);
    let norm_cols = NormalizedColumns::build(&table, &model);
    if train_flag {
        let labeled_pairs = match labels_path {
            Some(ref p) => load_labeled_pairs(p, &table)?,
            None => Vec::new(),
        };
        model = train_em_with_norm(
            &table,
            &model,
            &norm_cols,
            &EmConfig { memory_budget_mb: mem_mb, labeled_pairs, ..EmConfig::default() },
        )?
        .trained_model;
    }
    let res = run_resolution_with_norm(
        &table,
        &model,
        &norm_cols,
        &RunOptions {
            memory_budget_mb: mem_mb,
            force_external_spill: force_spill,
            build_golden: false,
            max_report_waterfalls: 0,
        },
    )?;
    for w in &res.blocking_stats.warnings {
        eprintln!("warning(blocking): {w}");
    }
    let mut idx = RmatchIndex::build_with_parts(
        tag,
        &table,
        &model,
        &norm_cols,
        res.tf_table,
        &res.clusters,
        res.blocking_stats,
        &res.scored_pairs,
    );
    if let Some(prev_p) = parsed.opt("--previous-index") {
        let prev = RmatchIndex::open(Path::new(prev_p), VerifyMode::Structural)?;
        let rec = rmatch_core::delta::reconcile_clusters_with_table(
            &prev,
            prev.cluster_entity_ids(),
            prev.next_entity_id(),
            &res.clusters,
            &table,
            false,
        );
        if let Some(dp) = parsed.opt("--out-delta") {
            rmatch_io::write_delta_events(Path::new(dp), &rec.events)?;
            println!("wrote delta events ({} events) -> {dp}", rec.events.len());
        }
        idx.set_persistent_entity_ids(rec.cluster_entity_ids, rec.next_entity_id)?;
    } else if parsed.opt("--out-delta").is_some() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "--out-delta requires --previous-index <OLD.rmatch>"));
    }
    let bytes = idx.write_to_path(&out_path)?;
    println!(
        "built RMATCH01 index -> {} ({bytes} bytes, {} records, {} clusters, {} blocking keys, {} page-fences) in {:.1} ms",
        out_path.display(),
        idx.record_count(),
        idx.cluster_count(),
        idx.provenance.blocking_keys_total,
        idx.provenance.fence_entries_total,
        t0.elapsed().as_secs_f64() * 1000.0,
    );
    Ok(())
}

fn cmd_match(args: &[String]) -> io::Result<()> {
    const VALUE_FLAGS: &[&str] = &["--index", "--record", "--input", "--top-k", "--min-prob"];
    if wants_help(args, VALUE_FLAGS) {
        println!(
            "USAGE: rmatch match --index <INDEX.rmatch> [--record '<JSON>' | --input <JSONL>] [--top-k 10] [--min-prob 0.5] [--group-by-cluster] [--warm-hybrid | --warm] [--trusted-open]"
        );
        return Ok(());
    }
    let parsed =
        parse_args(args, VALUE_FLAGS, &["--group-by-cluster", "--warm-hybrid", "--warm", "--trusted-open"], 0)?;
    if parsed.opt("--record").is_some() && parsed.opt("--input").is_some() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "cannot specify both --record and --input"));
    }
    let idx_path = PathBuf::from(parsed.req("--index")?);
    let top_k = parsed.parse_usize("--top-k", 10)?.min(10_000);
    let min_prob = parsed.parse_f64("--min-prob", 0.5)?.clamp(0.0, 1.0);
    let group_by_cluster = parsed.has("--group-by-cluster");
    let verify = if parsed.has("--trusted-open") { VerifyMode::HeaderOnly } else { VerifyMode::Structural };

    let idx = RmatchIndex::open(&idx_path, verify)?;
    if parsed.has("--warm") {
        idx.warm();
    } else if parsed.has("--warm-hybrid") {
        idx.warm_hybrid();
    }

    if let Some(rec_json) = parsed.opt("--record") {
        let qmap = parse_record_json_map(rec_json)
            .map_err(|e| io::Error::new(ErrorKind::InvalidInput, format!("invalid --record JSON: {e}")))?;
        let resp = idx.match_record_grouped(&qmap, top_k, min_prob, group_by_cluster);
        let json = serde_json::to_string_pretty(&resp).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
        println!("{json}");
        return Ok(());
    }

    // Batch JSONL streaming from --input file or stdin (BOM-aware and bounded line size)
    let mut reader: Box<dyn BufRead> = match parsed.opt("--input") {
        Some(p) => Box::new(BufReader::new(File::open(p)?)),
        None => Box::new(BufReader::new(io::stdin())),
    };
    let mut line_buf = Vec::with_capacity(1024);
    let mut line_no = 0usize;
    while read_bounded_line(&mut *reader, &mut line_buf, MAX_MATCH_JSONL_LINE_BYTES)? {
        line_no += 1;
        let s = std::str::from_utf8(&line_buf)
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("line {line_no}: invalid UTF-8: {e}")))?;
        let cleaned = if line_no == 1 { s.strip_prefix('\u{feff}').unwrap_or(s) } else { s };
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            continue;
        }
        let qmap = parse_record_json_map(trimmed)
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("line {line_no}: invalid JSON record: {e}")))?;
        let resp = idx.match_record_grouped(&qmap, top_k, min_prob, group_by_cluster);
        let json = serde_json::to_string(&resp).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
        println!("{json}");
    }
    Ok(())
}

#[expect(clippy::too_many_lines, reason = "eval subcommand computes pairwise and B-cubed precision/recall/F1 metrics")]
#[expect(clippy::cast_possible_truncation, reason = "RecordTable row counts and interned cluster IDs fit in u32")]
#[expect(
    clippy::cast_precision_loss,
    reason = "pairwise and B-cubed evaluation metrics intentionally convert integer counts to f64"
)]
fn cmd_eval(args: &[String]) -> io::Result<()> {
    const VALUE_FLAGS: &[&str] = &[
        "--clusters",
        "--truth",
        "--id-col",
        "--cluster-col",
        "--source-col",
        "--truth-id-col",
        "--truth-entity-col",
        "--truth-source-col",
    ];
    if wants_help(args, VALUE_FLAGS) {
        println!(
            "USAGE: rmatch eval --clusters <CLUSTERS.csv|parquet|jsonl> --truth <TRUTH.csv|parquet|jsonl> [--id-col record_key] [--cluster-col cluster_id] [--source-col source] [--truth-id-col id] [--truth-entity-col entity_id] [--truth-source-col source] [--json]"
        );
        return Ok(());
    }
    let parsed = parse_args(args, VALUE_FLAGS, &["--json"], 0)?;
    let clusters_path = PathBuf::from(parsed.req("--clusters")?);
    let truth_path = PathBuf::from(parsed.req("--truth")?);

    let pred_tbl = read_table(&clusters_path, "pred", None)?;
    let truth_tbl = read_table(&truth_path, "truth", None)?;

    let resolve_col = |tbl: &RecordTable, flag: &str, fallbacks: &[&str], label: &str| -> io::Result<usize> {
        if let Some(explicit) = parsed.opt(flag) {
            tbl.column_index(explicit).ok_or_else(|| {
                io::Error::new(
                    ErrorKind::InvalidInput,
                    format!("{label} file missing explicit {flag} column '{explicit}'"),
                )
            })
        } else {
            fallbacks.iter().find_map(|c| tbl.column_index(c)).ok_or_else(|| {
                io::Error::new(ErrorKind::InvalidData, format!("{label} file missing {} column", fallbacks.join("/")))
            })
        }
    };

    let pred_id_col = resolve_col(&pred_tbl, "--id-col", &["record_key", "id", "record_id", "rec_id"], "clusters")?;
    let pred_cl_col = resolve_col(&pred_tbl, "--cluster-col", &["cluster_id", "cluster", "pred_cluster"], "clusters")?;
    let truth_id_col =
        resolve_col(&truth_tbl, "--truth-id-col", &["record_key", "id", "record_id", "rec_id"], "truth")?;
    let truth_ent_col = resolve_col(
        &truth_tbl,
        "--truth-entity-col",
        &["entity_id", "truth_id", "cluster_id", "group_id", "label"],
        "truth",
    )?;

    let pred_src_col = match parsed.opt("--source-col") {
        Some(c) => Some(pred_tbl.column_index(c).ok_or_else(|| {
            io::Error::new(ErrorKind::InvalidInput, format!("clusters file missing explicit --source-col '{c}'"))
        })?),
        None => pred_tbl.column_index("source"),
    };
    let truth_src_col = match parsed.opt("--truth-source-col") {
        Some(c) => Some(truth_tbl.column_index(c).ok_or_else(|| {
            io::Error::new(ErrorKind::InvalidInput, format!("truth file missing explicit --truth-source-col '{c}'"))
        })?),
        None => truth_tbl.column_index("source"),
    };
    let source_cols = pred_src_col.zip(truth_src_col);

    let mut pred_map: HashMap<(&str, &str), &str> = HashMap::with_capacity(pred_tbl.len());
    for r in 0..pred_tbl.len() {
        let rid = RecordId(r as u32);
        let src_val = source_cols.map_or("", |(pcol, _)| pred_tbl.get(rid, pcol));
        let key_val = pred_tbl.get(rid, pred_id_col);
        let cl_val = pred_tbl.get(rid, pred_cl_col);
        if let Some(prev_cl) = pred_map.insert((src_val, key_val), cl_val)
            && prev_cl != cl_val
        {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!(
                    "duplicate record key '{key_val}' in --clusters mapped to multiple clusters ('{prev_cl}' vs '{cl_val}'); include a 'source' column in both --clusters and --truth to disambiguate multi-source link keys"
                ),
            ));
        }
    }

    // Exact O(N) contingency table for BOTH Pairwise and B-cubed Precision / Recall / F1
    let mut truth_intern: HashMap<&str, u32> = HashMap::new();
    let mut pred_intern: HashMap<&str, u32> = HashMap::new();
    let mut seen_truth_keys: HashSet<(&str, &str)> = HashSet::with_capacity(truth_tbl.len());
    let mut truth_counts: FastMap<u32, u64> = FastMap::default();
    let mut pred_counts: FastMap<u32, u64> = FastMap::default();
    let mut pair_counts: FastMap<(u32, u32), u64> = FastMap::default();
    let mut matched_records = 0u64;

    for r in 0..truth_tbl.len() {
        let rid = RecordId(r as u32);
        let src_val = source_cols.map_or("", |(_, tcol)| truth_tbl.get(rid, tcol));
        let key = truth_tbl.get(rid, truth_id_col);
        if !seen_truth_keys.insert((src_val, key)) {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("duplicate record key '{key}' found in --truth"),
            ));
        }
        let Some(&p_str) = pred_map.get(&(src_val, key)) else {
            continue;
        };
        let t_str = truth_tbl.get(rid, truth_ent_col);
        let next_t = truth_intern.len() as u32;
        let tid = *truth_intern.entry(t_str).or_insert(next_t);
        let next_p = pred_intern.len() as u32;
        let pid = *pred_intern.entry(p_str).or_insert(next_p);
        *truth_counts.entry(tid).or_insert(0) += 1;
        *pred_counts.entry(pid).or_insert(0) += 1;
        *pair_counts.entry((tid, pid)).or_insert(0) += 1;
        matched_records += 1;
    }

    if matched_records == 0 {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "no overlapping record IDs found between --clusters and --truth",
        ));
    }

    let c2 = |k: u64| k.saturating_mul(k.saturating_sub(1)) / 2;
    let total_true: u64 = truth_counts.values().copied().map(c2).sum();
    let total_pred: u64 = pred_counts.values().copied().map(c2).sum();
    let tp: u64 = pair_counts.values().copied().map(c2).sum();
    let fp = total_pred.saturating_sub(tp);
    let fn_cnt = total_true.saturating_sub(tp);
    let pw_p = if tp + fp == 0 { 1.0 } else { tp as f64 / (tp + fp) as f64 };
    let pw_r = if tp + fn_cnt == 0 { 1.0 } else { tp as f64 / (tp + fn_cnt) as f64 };
    let pw_f1 = if pw_p + pw_r == 0.0 { 0.0 } else { 2.0 * pw_p * pw_r / (pw_p + pw_r) };

    // B-cubed Precision & Recall in O(N):
    // bcubed_precision = (1/N) * sum_{(t,p)} n_{t,p}^2 / |pred(p)|
    // bcubed_recall    = (1/N) * sum_{(t,p)} n_{t,p}^2 / |truth(t)|
    let mut precision_sum = 0.0f64;
    let mut recall_sum = 0.0f64;
    for (&(tid, pid), &cnt) in &pair_counts {
        let sq = (cnt as f64) * (cnt as f64);
        precision_sum += sq / pred_counts[&pid] as f64;
        recall_sum += sq / truth_counts[&tid] as f64;
    }
    let b3_p = precision_sum / matched_records as f64;
    let b3_r = recall_sum / matched_records as f64;
    let b3_f1 = if b3_p + b3_r == 0.0 { 0.0 } else { 2.0 * b3_p * b3_r / (b3_p + b3_r) };

    if parsed.has("--json") {
        let obj = serde_json::json!({
            "records_evaluated": matched_records,
            "truth_entities": truth_counts.len(),
            "predicted_clusters": pred_counts.len(),
            "pairwise": {
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn_cnt,
                "precision": pw_p,
                "recall": pw_r,
                "f1": pw_f1,
            },
            "bcubed": {
                "precision": b3_p,
                "recall": b3_r,
                "f1": b3_f1,
            }
        });
        let json = serde_json::to_string_pretty(&obj).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
        println!("{json}");
    } else {
        println!(
            "rmatch eval | records={matched_records} truth_entities={} predicted_clusters={}",
            truth_counts.len(),
            pred_counts.len()
        );
        println!("  Pairwise: Precision={pw_p:.4}  Recall={pw_r:.4}  F1={pw_f1:.4}  (TP={tp} FP={fp} FN={fn_cnt})");
        println!("  B-cubed:  Precision={b3_p:.4}  Recall={b3_r:.4}  F1={b3_f1:.4}");
    }
    Ok(())
}

fn cmd_inspect(args: &[String]) -> io::Result<()> {
    if args.is_empty() || wants_help(args, &[]) {
        println!("USAGE: rmatch inspect <INDEX.rmatch> [--verify | --trusted-open] [--json]");
        return Ok(());
    }
    let parsed = parse_args(args, &[], &["--verify", "--trusted-open", "--json"], 1)?;
    let Some(&raw_path) = parsed.positionals.first() else {
        return Err(io::Error::new(ErrorKind::InvalidInput, "missing required <INDEX.rmatch> path"));
    };
    let path = PathBuf::from(raw_path);
    let verify = if parsed.has("--verify") {
        VerifyMode::Full
    } else if parsed.has("--trusted-open") {
        VerifyMode::HeaderOnly
    } else {
        VerifyMode::Structural
    };
    let t0 = Instant::now();
    let idx = RmatchIndex::open(&path, verify)?;
    let open_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if parsed.has("--json") {
        let obj = serde_json::json!({
            "path": path.display().to_string(),
            "verify": format!("{verify:?}"),
            "open_ms": open_ms,
            "provenance": idx.provenance,
            "model_name": idx.model.name,
            "columns": idx.column_names,
            "sources": idx.source_names,
            "cluster_summary": idx.metadata.cluster_summary,
        });
        let json = serde_json::to_string_pretty(&obj).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
        println!("{json}");
    } else {
        println!("RMATCH01 Index: {}", path.display());
        println!("  Dataset:         {}", idx.provenance.dataset);
        println!("  Records:         {}", idx.provenance.record_count);
        println!("  Clusters:        {}", idx.provenance.cluster_count);
        println!("  File bytes:      {}", idx.provenance.mapped_bytes);
        println!(
            "  Blocking keys:   {} ({} postings, {} 4KiB fences)",
            idx.provenance.blocking_keys_total,
            idx.provenance.blocking_postings_total,
            idx.provenance.fence_entries_total,
        );
        println!(
            "  Model:           {} (λ={:.6}, match≥{:.2}, review≥{:.2})",
            idx.model.name, idx.model.prior_lambda, idx.model.match_threshold, idx.model.review_threshold
        );
        println!("  Verify:          {verify:?} (opened in {open_ms:.3} ms)");
    }
    Ok(())
}

fn cmd_explain(args: &[String]) -> io::Result<()> {
    const VALUE_FLAGS: &[&str] = &["--index", "--left", "--right", "--model", "--preset", "--record-a", "--record-b"];
    if wants_help(args, VALUE_FLAGS) {
        println!(
            "USAGE:\n  rmatch explain --index <INDEX.rmatch> --left <KEY_OR_ID> --right <KEY_OR_ID> [--trusted-open]\n  rmatch explain [--model <MODEL.toml> | --preset <person_global|person_kz|company|product>] --record-a '<JSON>' --record-b '<JSON>'"
        );
        return Ok(());
    }
    let parsed = parse_args(args, VALUE_FLAGS, &["--trusted-open"], 0)?;
    if let Some(idx_path) = parsed.opt("--index") {
        if parsed.opt("--model").is_some()
            || parsed.opt("--preset").is_some()
            || parsed.opt("--record-a").is_some()
            || parsed.opt("--record-b").is_some()
        {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "--index cannot be combined with --model, --preset, --record-a, or --record-b",
            ));
        }
        let verify = if parsed.has("--trusted-open") { VerifyMode::HeaderOnly } else { VerifyMode::Structural };
        let idx = RmatchIndex::open(Path::new(idx_path), verify)?;
        let left_key = parsed.req("--left")?;
        let right_key = parsed.req("--right")?;
        let l_id = idx
            .resolve_key(left_key)
            .ok_or_else(|| io::Error::new(ErrorKind::NotFound, format!("record '{left_key}' not found")))?;
        let r_id = idx
            .resolve_key(right_key)
            .ok_or_else(|| io::Error::new(ErrorKind::NotFound, format!("record '{right_key}' not found")))?;
        let expl = idx
            .explain_ids(l_id, r_id)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "record id out of range"))?;
        println!("{}", expl.to_json_pretty()?);
        return Ok(());
    }

    if parsed.opt("--left").is_some() || parsed.opt("--right").is_some() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "--left and --right require --index"));
    }
    let model = parse_optional_model_or_preset(parsed.opt("--model").map(Path::new), parsed.opt("--preset"))?
        .unwrap_or_else(ModelSpec::default_person_kz);
    let rec_a = parse_record_json_map(parsed.req("--record-a")?)
        .map_err(|e| io::Error::new(ErrorKind::InvalidInput, format!("invalid --record-a JSON: {e}")))?;
    let rec_b = parse_record_json_map(parsed.req("--record-b")?)
        .map_err(|e| io::Error::new(ErrorKind::InvalidInput, format!("invalid --record-b JSON: {e}")))?;
    let expl = explain_record_maps(&model, None, "record_a", &rec_a, "record_b", &rec_b);
    println!("{}", expl.to_json_pretty()?);
    Ok(())
}

fn cmd_report(args: &[String]) -> io::Result<()> {
    const VALUE_FLAGS: &[&str] = &["--index", "--out"];
    if wants_help(args, VALUE_FLAGS) {
        println!("USAGE: rmatch report --index <INDEX.rmatch> --out <REPORT.html> [--trusted-open]");
        return Ok(());
    }
    let parsed = parse_args(args, VALUE_FLAGS, &["--trusted-open"], 0)?;
    let idx_path = PathBuf::from(parsed.req("--index")?);
    let out_path = PathBuf::from(parsed.req("--out")?);
    let verify = if parsed.has("--trusted-open") { VerifyMode::HeaderOnly } else { VerifyMode::Structural };
    let idx = RmatchIndex::open(&idx_path, verify)?;
    let html = render_html_report_from_index(&idx);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, html)?;
    println!("wrote self-contained HTML report -> {}", out_path.display());
    Ok(())
}

static REVIEW_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct ReviewTempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl ReviewTempFileGuard {
    const fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ReviewTempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Escape a user-derived CSV cell while neutralizing CSV Formula Injection (DDE / spreadsheet
/// formulas starting with `=`, `+`, `-`, `@`, `\t`, `\r`, or whitespace-padded equivalents).
fn csv_formula_safe_cell(val: &str) -> String {
    let trimmed_start = val.trim_start_matches(|c: char| c.is_whitespace() || c.is_control());
    let needs_formula_guard =
        val.starts_with(['=', '+', '-', '@', '\t', '\r', '\n']) || trimmed_start.starts_with(['=', '+', '-', '@']);
    let neutralized: std::borrow::Cow<'_, str> =
        if needs_formula_guard { std::borrow::Cow::Owned(format!("'{val}")) } else { std::borrow::Cow::Borrowed(val) };
    if needs_formula_guard || neutralized.contains([',', '"', '\n', '\r']) {
        let mut out = String::with_capacity(neutralized.len() + 2);
        out.push('"');
        for ch in neutralized.chars() {
            if ch == '"' {
                out.push('"');
            }
            out.push(ch);
        }
        out.push('"');
        out
    } else {
        neutralized.into_owned()
    }
}

fn check_non_symlink_destination(out_path: &Path) -> io::Result<()> {
    let raw = out_path.as_os_str();
    if raw.is_empty() || raw.to_string_lossy().contains('\0') {
        return Err(io::Error::new(ErrorKind::InvalidInput, "output path must be non-empty without NUL bytes"));
    }
    if out_path.file_name().is_none() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "output path must name a file"));
    }
    match fs::symlink_metadata(out_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(io::Error::new(
                    ErrorKind::PermissionDenied,
                    format!("refusing to write to symlink destination '{}'", out_path.display()),
                ));
            }
            if meta.is_dir() {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    format!("output path '{}' is a directory", out_path.display()),
                ));
            }
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    Ok(())
}

/// Write `out_path` atomically via a `create_new` temporary file inside the canonical parent
/// directory with RAII cleanup on error and pre-/post-write symlink rejection.
fn atomic_write_review_file<F>(out_path: &Path, write_fn: F) -> io::Result<()>
where
    F: FnOnce(&mut BufWriter<File>) -> io::Result<()>,
{
    check_non_symlink_destination(out_path)?;

    let parent = match out_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)?;
    let canon_parent = fs::canonicalize(parent)?;
    let file_name =
        out_path.file_name().ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "output path must name a file"))?;
    let final_path = canon_parent.join(file_name);
    check_non_symlink_destination(&final_path)?;

    let pid = std::process::id();
    let seq = REVIEW_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = canon_parent.join(format!(".rmatch-review-{pid}-{seq}.tmp"));

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let file = opts.open(&tmp_path)?;
    let mut guard = ReviewTempFileGuard::new(tmp_path.clone());

    {
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        write_fn(&mut writer)?;
        let inner = writer.into_inner().map_err(io::IntoInnerError::into_error)?;
        inner.sync_all()?;
    }

    // Re-check destination immediately before atomic rename to block symlink placement races.
    check_non_symlink_destination(&final_path)?;
    #[cfg(windows)]
    {
        if final_path.exists() {
            fs::remove_file(&final_path)?;
        }
    }
    fs::rename(&tmp_path, &final_path)?;
    guard.disarm();
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReviewExportFormat {
    Jsonl,
    Csv,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReviewRankStrategy {
    Uncertainty,
    Desc,
    Asc,
}

fn format_waterfall_summary(expl: &rmatch_core::scoring::MatchExplanation) -> String {
    let mut out = String::new();
    for (i, step) in expl.steps.iter().enumerate() {
        if i > 0 {
            out.push_str("; ");
        }
        let _ = write!(
            out,
            "{}:{}({:+.2}{})",
            step.comparison,
            step.level_label,
            step.bayes_factor_log2,
            if step.tf_adjustment_log2.abs() > 1e-6 {
                format!(",tf={:+.2}", step.tf_adjustment_log2)
            } else {
                String::new()
            }
        );
    }
    out
}

#[expect(
    clippy::too_many_lines,
    reason = "export-review subcommand handles argument validation, scoring, active-learning ranking, Waterfall explainability, and atomic JSONL/CSV export"
)]
fn cmd_export_review(args: &[String]) -> io::Result<()> {
    const VALUE_FLAGS: &[&str] = &[
        "--input",
        "--out",
        "--model",
        "--preset",
        "--min-prob",
        "--max-prob",
        "--limit",
        "--format",
        "--strategy",
        "--memory-budget-mb",
    ];
    if wants_help(args, VALUE_FLAGS) {
        println!(
            "USAGE: rmatch export-review --input <FILE_OR_GLOB> --out <REVIEW.jsonl|REVIEW.csv> [--model <MODEL.toml> | --preset <person_global|person_kz|company|product>] [--min-prob <FLOAT>] [--max-prob <FLOAT>] [--limit 1000] [--format jsonl|csv] [--strategy uncertainty|desc|asc] [--include-vetoed] [--memory-budget-mb 512]"
        );
        return Ok(());
    }
    let parsed = parse_args(args, VALUE_FLAGS, &["--include-vetoed"], 0)?;
    let input_spec = parsed.req("--input")?;
    let out_path = PathBuf::from(parsed.req("--out")?);
    let model_path = parsed.opt("--model").map(PathBuf::from);
    let preset = parsed.opt("--preset");
    let limit = parsed.parse_usize("--limit", 1_000)?;
    let mem_mb = parsed.parse_usize("--memory-budget-mb", 512)?;
    let include_vetoed = parsed.has("--include-vetoed");

    let format = match parsed.opt("--format") {
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "jsonl" | "ndjson" => ReviewExportFormat::Jsonl,
            "csv" => ReviewExportFormat::Csv,
            other => {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    format!("unsupported --format '{other}' (expected 'jsonl' or 'csv')"),
                ));
            }
        },
        None => match out_path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
            Some("csv") => ReviewExportFormat::Csv,
            Some("jsonl" | "ndjson" | "json") => ReviewExportFormat::Jsonl,
            _ => {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    "cannot infer review format from --out extension; use .jsonl/.csv or pass --format jsonl|csv",
                ));
            }
        },
    };

    let strategy = match parsed.opt("--strategy").unwrap_or("uncertainty").trim().to_ascii_lowercase().as_str() {
        "uncertainty" | "borderline" => ReviewRankStrategy::Uncertainty,
        "desc" => ReviewRankStrategy::Desc,
        "asc" => ReviewRankStrategy::Asc,
        other => {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("unsupported --strategy '{other}' (expected 'uncertainty', 'desc', or 'asc')"),
            ));
        }
    };

    // Fail fast on bad/symlink destination before doing heavy scoring work.
    check_non_symlink_destination(&out_path)?;

    let t0 = Instant::now();
    let parsed_model = parse_optional_model_or_preset(model_path.as_deref(), preset)?;
    let pre_id_col = parsed_model.as_ref().and_then(|m| m.id_column.as_deref());
    let table = read_tables_from_spec(input_spec, "review", pre_id_col)?;
    let mut model = parsed_model.unwrap_or_else(|| ModelSpec::auto_from_columns(table.column_names()));
    model.link_mode = LinkMode::Dedupe;
    model.validate()?;
    print_model_diagnostics(&model);

    let min_prob = parsed.parse_f64("--min-prob", model.review_threshold)?;
    let max_prob = parsed.parse_f64("--max-prob", model.match_threshold)?;
    if !(0.0..=1.0).contains(&min_prob) || !(0.0..=1.0).contains(&max_prob) || min_prob > max_prob {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!("invalid probability band [{min_prob}, {max_prob}]: require 0.0 <= min_prob <= max_prob <= 1.0"),
        ));
    }

    let norm_cols = NormalizedColumns::build(&table, &model);
    let tf_table = rmatch_core::scoring::TfTable::build(&norm_cols, &model);
    let mut bcfg = rmatch_core::blocking::BlockingConfig::default().with_memory_budget_mb(mem_mb);
    bcfg.link_mode = model.link_mode;

    let mut scoring_model = model.clone();
    scoring_model.review_threshold = if include_vetoed { 0.0 } else { min_prob.min(model.review_threshold) };
    scoring_model.match_threshold = scoring_model.match_threshold.max(scoring_model.review_threshold);

    #[expect(
        clippy::cast_possible_truncation,
        reason = "validated min_prob in [0.0, 1.0] fits in f32 threshold filter"
    )]
    let floor_f32 = if include_vetoed { 0.0f32 } else { min_prob as f32 };
    let (blocking_stats, scored_pairs) = rmatch_core::blocking::score_candidate_pairs_parallel(
        &table,
        &scoring_model,
        &norm_cols,
        &tf_table,
        &bcfg,
        floor_f32,
    )?;
    for w in &blocking_stats.warnings {
        eprintln!("warning(blocking): {w}");
    }

    let mut review_pairs: Vec<rmatch_core::scoring::ScoredPair> = scored_pairs
        .into_iter()
        .filter(|sp| {
            if sp.vetoed {
                return include_vetoed;
            }
            let p = f64::from(sp.probability);
            if (max_prob - min_prob).abs() <= f64::EPSILON {
                (p - min_prob).abs() <= 1e-6
            } else if max_prob >= 1.0 {
                p >= min_prob && p <= 1.0
            } else {
                p >= min_prob && p < max_prob
            }
        })
        .collect();

    let midpoint = f64::midpoint(min_prob, max_prob);
    review_pairs.sort_by(|a, b| {
        let pa = f64::from(a.probability);
        let pb = f64::from(b.probability);
        let primary = match strategy {
            ReviewRankStrategy::Uncertainty => (pa - midpoint).abs().total_cmp(&(pb - midpoint).abs()),
            ReviewRankStrategy::Desc => pb.total_cmp(&pa),
            ReviewRankStrategy::Asc => pa.total_cmp(&pb),
        };
        primary
            .then_with(|| table.record_key(a.left).cmp(table.record_key(b.left)))
            .then_with(|| table.record_key(a.right).cmp(table.record_key(b.right)))
    });
    if limit > 0 && review_pairs.len() > limit {
        review_pairs.truncate(limit);
    }

    let col_indices: Vec<Option<usize>> = model.comparisons.iter().map(|c| table.column_index(&c.column)).collect();
    let n_comp = model.comparisons.len();
    let tf_refs: Vec<Option<rmatch_core::scoring::TfColRef<'_>>> =
        (0..n_comp).map(|c| tf_table.per_comparison.get(c).map(rmatch_core::scoring::TfColRef::Map)).collect();

    let exported_count = review_pairs.len();
    atomic_write_review_file(&out_path, |w| {
        if format == ReviewExportFormat::Csv {
            writeln!(
                w,
                "left_id,right_id,is_match,decision,match_probability,match_weight,prior_log2_odds,waterfall_summary,waterfall_json"
            )?;
        }
        let mut ln = Vec::with_capacity(n_comp);
        let mut rn = Vec::with_capacity(n_comp);
        let mut lr = Vec::with_capacity(n_comp);
        let mut rr = Vec::with_capacity(n_comp);
        let mut ls = Vec::with_capacity(n_comp);
        let mut rs = Vec::with_capacity(n_comp);

        for sp in &review_pairs {
            ln.clear();
            rn.clear();
            lr.clear();
            rr.clear();
            ls.clear();
            rs.clear();
            for (c_idx, &ci_opt) in col_indices.iter().enumerate() {
                ln.push(norm_cols.get(c_idx, sp.left));
                rn.push(norm_cols.get(c_idx, sp.right));
                ls.push(norm_cols.get_swap(c_idx, sp.left));
                rs.push(norm_cols.get_swap(c_idx, sp.right));
                if let Some(ci) = ci_opt {
                    lr.push(table.get(sp.left, ci));
                    rr.push(table.get(sp.right, ci));
                } else {
                    lr.push(norm_cols.get(c_idx, sp.left));
                    rr.push(norm_cols.get(c_idx, sp.right));
                }
            }
            let left_key = table.record_key(sp.left);
            let right_key = table.record_key(sp.right);
            let expl = rmatch_core::scoring::explain_pair_slices_ext(
                &model, &tf_refs, left_key, right_key, &ln, &rn, &lr, &rr, &ls, &rs,
            );
            let decision_str = match expl.decision {
                rmatch_core::scoring::MatchDecision::Match => "match",
                rmatch_core::scoring::MatchDecision::PossibleMatch => "possible_match",
                rmatch_core::scoring::MatchDecision::NonMatch => "non_match",
                rmatch_core::scoring::MatchDecision::Vetoed => "vetoed",
            };
            match format {
                ReviewExportFormat::Jsonl => {
                    let obj = serde_json::json!({
                        "left_id": left_key,
                        "right_id": right_key,
                        "is_match": serde_json::Value::Null,
                        "decision": decision_str,
                        "match_probability": expl.match_probability,
                        "match_weight": expl.match_weight,
                        "prior_log2_odds": expl.prior_log2_odds,
                        "left_record": table.row_map(sp.left),
                        "right_record": table.row_map(sp.right),
                        "waterfall": expl,
                    });
                    let line = serde_json::to_string(&obj).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
                    writeln!(w, "{line}")?;
                }
                ReviewExportFormat::Csv => {
                    let wf_summary = format_waterfall_summary(&expl);
                    let wf_json =
                        serde_json::to_string(&expl.steps).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
                    writeln!(
                        w,
                        "{},{},,{},{:.6},{:.4},{:.4},{},{}",
                        csv_formula_safe_cell(left_key),
                        csv_formula_safe_cell(right_key),
                        decision_str,
                        expl.match_probability,
                        expl.match_weight,
                        expl.prior_log2_odds,
                        csv_formula_safe_cell(&wf_summary),
                        csv_formula_safe_cell(&wf_json),
                    )?;
                }
            }
        }
        Ok(())
    })?;

    println!(
        "exported {exported_count} review pair(s) in [{min_prob:.2}, {max_prob:.2}) ({format:?}, strategy={strategy:?}) -> {} in {:.1} ms",
        out_path.display(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

fn build_bench_miss_query(q: usize) -> HashMap<String, String> {
    let mut m = HashMap::with_capacity(5);
    m.insert("name".into(), format!("Unmatched QueryEntity{q} Zyxwvut"));
    m.insert("dob".into(), format!("{:04}-{:02}-{:02}", 1940 + (q % 20), 1 + (q % 12), 1 + (q % 28)));
    m.insert("phone".into(), format!("+7799{:07}", 1_000_000 + (q * 17) % 8_999_999));
    m.insert("city".into(), "Kokshetau".into());
    m
}

/// Exact O(N) streaming Pairwise accuracy over contiguous entity runs encoded in a 1-bit/record bitset.
#[expect(clippy::cast_precision_loss, reason = "precision and recall ratios intentionally convert pair counts to f64")]
fn evaluate_external_contiguous_accuracy(
    records: usize,
    entity_starts: &[u64],
    clusters: &ExternalClusterResult,
) -> AccuracyMetrics {
    let c2 = |k: u64| k.saturating_mul(k.saturating_sub(1)) / 2;
    let mut total_true = 0u64;
    let mut tp = 0u64;

    let is_start = |r: usize| -> bool { ((entity_starts[r >> 6] >> (r & 63)) & 1) != 0 };
    let mut start = 0usize;
    while start < records {
        let mut end = start + 1;
        while end < records && !is_start(end) {
            end += 1;
        }
        let k = (end - start) as u64;
        if k >= 2 {
            total_true += c2(k);
            for i in start..end {
                let ci = clusters.record_to_cluster[i];
                for j in (i + 1)..end {
                    if clusters.record_to_cluster[j] == ci {
                        tp += 1;
                    }
                }
            }
        }
        start = end;
    }

    let mut total_pred = 0u64;
    let n_clusters = clusters.cluster_count();
    for cid in 0..n_clusters {
        let sz = u64::from(clusters.cluster_off[cid + 1] - clusters.cluster_off[cid]);
        if sz >= 2 {
            total_pred += c2(sz);
        }
    }

    let fp = total_pred.saturating_sub(tp);
    let fn_cnt = total_true.saturating_sub(tp);
    let precision = if tp + fp == 0 { 1.0 } else { tp as f64 / (tp + fp) as f64 };
    let recall = if tp + fn_cnt == 0 { 1.0 } else { tp as f64 / (tp + fn_cnt) as f64 };
    let f1 = if precision + recall == 0.0 { 0.0 } else { 2.0 * precision * recall / (precision + recall) };
    AccuracyMetrics { true_positives: tp, false_positives: fp, false_negatives: fn_cnt, precision, recall, f1 }
}

#[expect(
    clippy::too_many_lines,
    reason = "bench subcommand runs synthetic dataset resolution, indexing, and query latency benchmarks"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "benchmark record indices and clamped percentile indices fit in u32/usize"
)]
#[expect(
    clippy::cast_precision_loss,
    reason = "benchmark throughput, MiB sizing, and latency percentiles intentionally use f64"
)]
fn cmd_bench(args: &[String]) -> io::Result<()> {
    const VALUE_FLAGS: &[&str] =
        &["--records", "--seed", "--queries", "--memory-budget-mb", "--spill-dir", "--threads"];
    if wants_help(args, VALUE_FLAGS) {
        println!(
            "USAGE: rmatch bench [--records 10000] [--seed 42] [--queries 200] [--memory-budget-mb 512] [--external] [--spill-dir <DIR>] [--threads <N>] [--skip-index] [--force-spill] [--train-em] [--json]"
        );
        return Ok(());
    }
    let parsed =
        parse_args(args, VALUE_FLAGS, &["--external", "--skip-index", "--train-em", "--force-spill", "--json"], 0)?;
    let records = parsed.parse_usize("--records", 10_000)?;
    let seed = parsed.parse_u64("--seed", 42)?;
    let queries = parsed.parse_usize("--queries", 200)?;
    let mem_mb = parsed.parse_usize("--memory-budget-mb", 512)?;
    let do_em = parsed.has("--train-em");
    let force_spill = parsed.has("--force-spill");
    let spill_dir = parsed.opt("--spill-dir").map(PathBuf::from);
    let threads = parsed.parse_opt_usize("--threads")?;
    let skip_index = parsed.has("--skip-index");

    if parsed.has("--external") {
        if do_em {
            return Err(io::Error::new(ErrorKind::InvalidInput, "--train-em is not supported with `bench --external`"));
        }
        if force_spill {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "--force-spill only applies to in-memory `bench` (--external always streams out-of-core)",
            ));
        }
        return run_external_bench(
            records,
            seed,
            queries,
            mem_mb,
            spill_dir.as_deref(),
            threads,
            skip_index,
            parsed.has("--json"),
        );
    }

    if spill_dir.is_some() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "--spill-dir requires --external on `rmatch bench`"));
    }
    if threads.is_some() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "--threads requires --external on `rmatch bench`"));
    }

    let t_gen = Instant::now();
    let (table, truth) = generate_synthetic_kz_dataset(records, seed);
    let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;

    let mut model = ModelSpec::default_person_kz();
    let t_norm = Instant::now();
    let norm_cols = NormalizedColumns::build(&table, &model);
    let norm_ms = t_norm.elapsed().as_secs_f64() * 1000.0;

    let t_em = Instant::now();
    if do_em {
        model = train_em_with_norm(
            &table,
            &model,
            &norm_cols,
            &EmConfig { memory_budget_mb: mem_mb, seed, ..EmConfig::default() },
        )?
        .trained_model;
    }
    let em_ms = t_em.elapsed().as_secs_f64() * 1000.0;

    let t_res = Instant::now();
    let res = run_resolution_with_norm(
        &table,
        &model,
        &norm_cols,
        &RunOptions {
            memory_budget_mb: mem_mb,
            force_external_spill: force_spill,
            build_golden: true,
            max_report_waterfalls: 0,
        },
    )?;
    let res_ms = norm_ms + t_res.elapsed().as_secs_f64() * 1000.0;
    let acc = evaluate_cluster_accuracy(&res.clusters, &truth);

    let mut idx_bytes_len = 0usize;
    let mut idx_build_ms = 0.0f64;
    let mut idx_open_ms = 0.0f64;
    let mut latencies_us = Vec::new();

    if !skip_index {
        let t_idx = Instant::now();
        let idx = RmatchIndex::build_with_parts(
            "bench",
            &table,
            &model,
            &norm_cols,
            res.tf_table,
            &res.clusters,
            res.blocking_stats.clone(),
            &res.scored_pairs,
        );
        let idx_bytes = idx.to_bytes()?;
        idx_bytes_len = idx_bytes.len();
        idx_build_ms = t_idx.elapsed().as_secs_f64() * 1000.0;

        let t_open = Instant::now();
        let opened = RmatchIndex::open_bytes(&idx_bytes, VerifyMode::Full)?;
        idx_open_ms = t_open.elapsed().as_secs_f64() * 1000.0;

        if records > 0 && queries > 0 {
            let warmup = queries.min(20);
            for w in 0..warmup {
                let rid = RecordId(((w * 97) % records) as u32);
                let qmap = table.row_map(rid);
                let _ = opened.match_record_grouped(&qmap, 5, 0.5, true);
            }
            latencies_us.reserve(queries);
            let step = (records / queries.max(1)).max(1);
            for q in 0..queries {
                let qmap = if q % 4 == 3 {
                    build_bench_miss_query(q)
                } else {
                    let rid = RecordId(((q * step) % records) as u32);
                    let mut m = table.row_map(rid);
                    if q % 4 == 1 {
                        m.remove("iin_bin");
                    }
                    m
                };
                let tq = Instant::now();
                let _ = opened.match_record_grouped(&qmap, 5, 0.5, true);
                latencies_us.push(tq.elapsed().as_secs_f64() * 1_000_000.0);
            }
            latencies_us.sort_by(f64::total_cmp);
        }
    }

    let pct = |p: f64| -> f64 {
        if latencies_us.is_empty() {
            0.0
        } else {
            #[expect(clippy::cast_sign_loss, reason = "percentile p is clamped to [0.0, 1.0]")]
            let idx = ((latencies_us.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
            latencies_us[idx]
        }
    };
    let recs_per_sec = if res_ms > 0.0 { records as f64 / (res_ms / 1000.0) } else { 0.0 };

    if parsed.has("--json") {
        let obj = serde_json::json!({
            "mode": "in_memory",
            "records": records,
            "seed": seed,
            "table_heap_bytes": table.heap_bytes(),
            "gen_ms": gen_ms,
            "em_ms": em_ms,
            "resolve_ms": res_ms,
            "records_per_sec": recs_per_sec,
            "candidate_pairs": res.blocking_stats.total_pairs_emitted,
            "clusters": res.clusters.cluster_count(),
            "accuracy": acc,
            "skip_index": skip_index,
            "index_bytes": idx_bytes_len,
            "index_build_ms": idx_build_ms,
            "index_open_verify_ms": idx_open_ms,
            "query_p50_us": pct(0.50),
            "query_p95_us": pct(0.95),
            "query_p99_us": pct(0.99),
        });
        let json = serde_json::to_string_pretty(&obj).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
        println!("{json}");
    } else {
        println!("rmatch benchmark ({records} synthetic KZ/RU/Lat records, seed={seed})");
        println!("  Table heap:      {:.2} MiB", table.heap_bytes() as f64 / (1024.0 * 1024.0));
        if do_em {
            println!("  EM training:     {em_ms:.1} ms");
        }
        println!(
            "  Resolution:      {res_ms:.1} ms ({recs_per_sec:.0} records/sec, {} candidates)",
            res.blocking_stats.total_pairs_emitted
        );
        println!(
            "  Accuracy:        Precision={:.4}  Recall={:.4}  F1={:.4} (TP={} FP={} FN={})",
            acc.precision, acc.recall, acc.f1, acc.true_positives, acc.false_positives, acc.false_negatives
        );
        if !skip_index {
            println!(
                "  RMATCH01 index:  {:.2} MiB (build={idx_build_ms:.1} ms, open+CRC32C={idx_open_ms:.2} ms)",
                idx_bytes_len as f64 / (1024.0 * 1024.0)
            );
            println!(
                "  Online match:    p50={:.1} µs  p95={:.1} µs  p99={:.1} µs ({queries} mixed hit/miss queries)",
                pct(0.50),
                pct(0.95),
                pct(0.99)
            );
        }
    }
    Ok(())
}

/// Streaming external-memory billion-row-capable synthetic benchmark (zero full-table RAM allocation!).
#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "external benchmark orchestrates disk ingest, resolution, streaming index build, and query timing"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "synthetic RNG indexing, bounded RecordId indices, and clamped percentile indices fit target integers"
)]
#[expect(
    clippy::cast_precision_loss,
    reason = "benchmark throughput, MiB sizing, and latency percentiles intentionally use f64"
)]
fn run_external_bench(
    records: usize,
    seed: u64,
    queries: usize,
    mem_mb: usize,
    spill_dir: Option<&Path>,
    threads: Option<usize>,
    skip_index: bool,
    as_json: bool,
) -> io::Result<()> {
    const FIRST_CYR: &[&str] = &[
        "Нұрлан",
        "Әлібек",
        "Асқар",
        "Ержан",
        "Дәурен",
        "Бауыржан",
        "Тимур",
        "Марат",
        "Серік",
        "Қайрат",
        "Әлия",
        "Айгүл",
        "Динара",
        "Мадина",
        "Жанар",
        "Салтанат",
        "Аружан",
        "Гүлнар",
        "Әсем",
        "Қарлығаш",
    ];
    const FIRST_LAT: &[&str] = &[
        "Nurlan",
        "Alibek",
        "Askar",
        "Yerzhan",
        "Dauren",
        "Bauyrzhan",
        "Timur",
        "Marat",
        "Serik",
        "Kairat",
        "Aliya",
        "Aigul",
        "Dinara",
        "Madina",
        "Zhanar",
        "Saltanat",
        "Aruzhan",
        "Gulnar",
        "Asem",
        "Karlygash",
    ];
    const LAST_CYR: &[&str] = &[
        "Ахметов",
        "Сериков",
        "Сүлейменов",
        "Бекмұхамбетов",
        "Қасымов",
        "Нұрғалиев",
        "Төлегенов",
        "Омаров",
        "Жұмабаев",
        "Әбдірахманов",
        "Мұратов",
        "Байжанов",
        "Есенғалиев",
        "Сатыбалдиев",
        "Құрманғалиев",
        "Ибрагимов",
        "Досмұхамедов",
        "Тасмағамбетов",
        "Шаймерденов",
        "Кенжебаев",
    ];
    const LAST_LAT: &[&str] = &[
        "Akhmetov",
        "Serikov",
        "Suleimenov",
        "Bekmukhambetov",
        "Kasymov",
        "Nurgaliev",
        "Tolegenov",
        "Omarov",
        "Zhumabaev",
        "Abdrakhmanov",
        "Muratov",
        "Baizhanov",
        "Esengaliev",
        "Satybaldiev",
        "Kurmangaliev",
        "Ibragimov",
        "Dosmukhamedov",
        "Tasmagambetov",
        "Shaimerdenov",
        "Kenzhebaev",
    ];
    const CITIES: &[(&str, &str)] = &[
        ("Астана", "Astana"),
        ("Алматы", "Almaty"),
        ("Шымкент", "Shymkent"),
        ("Қарағанды", "Karaganda"),
        ("Атырау", "Atyrau"),
        ("Ақтөбе", "Aktobe"),
        ("Павлодар", "Pavlodar"),
        ("Өскемен", "Oskemen"),
    ];

    let model = ModelSpec::default_person_kz();
    let t_ingest = Instant::now();
    let mut builder = ExternalRecordStoreBuilder::create(
        vec!["name".into(), "iin_bin".into(), "dob".into(), "phone".into(), "city".into()],
        &model,
        spill_dir,
    )?;
    let s_crm = builder.intern_source("crm");
    let s_erp = builder.intern_source("erp");
    let mut entity_starts = vec![0u64; records.div_ceil(64)];

    let mut rng = seed.wrapping_add(0x1234_5678);
    let mut entity_id = 0u32;
    while builder.len() < records {
        rng = splitmix64(rng);
        let fi = (rng as usize) % FIRST_CYR.len();
        rng = splitmix64(rng);
        let li = (rng as usize) % LAST_CYR.len();
        rng = splitmix64(rng);
        let ci = (rng as usize) % CITIES.len();
        rng = splitmix64(rng);
        let year = 1965 + (rng % 38) as i32;
        let month = 1 + ((rng >> 8) as u8 % 12);
        let day = 1 + ((rng >> 16) as u8 % 28);
        let gender_digit = if fi < 10 {
            if year >= 2000 { 5 } else { 3 }
        } else if year >= 2000 {
            6
        } else {
            4
        };
        let seq = (entity_id % 9999) + 1;
        let prefix11 = format!("{:02}{:02}{:02}{}{:04}", year % 100, month, day, gender_digit, seq);
        let iin = compute_iin_bin_check_digit(&prefix11).map_or_else(String::new, |cd| format!("{prefix11}{cd}"));

        let op_code = [701u32, 702, 705, 707, 747, 777][(entity_id as usize) % 6];
        let p_mid = 100 + (entity_id * 37) % 899;
        let p_lo = 1000 + (entity_id * 113) % 8999;
        let phone_std = format!("+7 ({op_code}) {p_mid}-{p_lo}");
        let dob_iso = format!("{year:04}-{month:02}-{day:02}");
        // Add entity cohort token to avoid unrealistic 400-name collision blocks at multi-million scale
        let cohort = entity_id / 10;
        let name_cyr = format!("{} {} {cohort}", LAST_CYR[li], FIRST_CYR[fi]);

        let rec_idx = builder.len();
        entity_starts[rec_idx >> 6] |= 1u64 << (rec_idx & 63);
        builder.push_row(&format!("rec_{rec_idx}"), s_crm, &[&name_cyr, &iin, &dob_iso, &phone_std, CITIES[ci].0])?;

        rng = splitmix64(rng);
        let dup_roll = rng % 100;
        let dup_count = if dup_roll < 30 {
            1
        } else if dup_roll < 42 {
            2
        } else {
            0
        };
        for d in 0..dup_count {
            if builder.len() >= records {
                break;
            }
            rng = splitmix64(rng);
            let dup_name = match (rng % 4) as u8 {
                0 => format!("{} {} {cohort}", FIRST_LAT[fi], LAST_LAT[li]),
                1 => format!("{} {} Қайратұлы {cohort}", LAST_CYR[li], FIRST_CYR[fi]),
                2 => format!("{} {} {cohort}", LAST_LAT[li].to_uppercase(), FIRST_LAT[fi].to_uppercase()),
                _ => {
                    let mut chars: Vec<char> = LAST_LAT[li].chars().collect();
                    if chars.len() > 4 {
                        chars.swap(2, 3);
                    }
                    let typo_last: String = chars.into_iter().collect();
                    format!("{} {typo_last} {cohort}", FIRST_LAT[fi])
                }
            };
            let dup_iin = if (rng >> 4).is_multiple_of(2) { "" } else { iin.as_str() };
            let dup_dob = if d == 0 { format!("{day:02}.{month:02}.{year:04}") } else { dob_iso.clone() };
            let dup_phone =
                if (rng >> 6).is_multiple_of(3) { String::new() } else { format!("8{op_code}{p_mid}{p_lo}") };
            let dup_city = if (rng >> 8).is_multiple_of(2) { CITIES[ci].1 } else { CITIES[ci].0 };
            let r_id = builder.len();
            builder.push_row(
                &format!("rec_{r_id}"),
                if d == 0 { s_erp } else { s_crm },
                &[&dup_name, dup_iin, &dup_dob, &dup_phone, dup_city],
            )?;
        }
        entity_id += 1;
    }
    let store = builder.finish()?;
    let ingest_ms = t_ingest.elapsed().as_secs_f64() * 1000.0;

    let t_res = Instant::now();
    let res = run_external_resolution(
        &store,
        &model,
        &ExternalRunOptions {
            memory_budget_mb: mem_mb,
            spill_dir: spill_dir.map(Path::to_path_buf),
            threads,
            force_sharded_cluster: false,
        },
    )?;
    let res_ms = t_res.elapsed().as_secs_f64() * 1000.0;
    let acc = evaluate_external_contiguous_accuracy(records, &entity_starts, &res.clusters);

    let mut idx_bytes = 0u64;
    let mut idx_build_ms = 0.0f64;
    let mut idx_open_header_ms = 0.0f64;
    let mut warm_hybrid_ms = 0.0f64;
    let mut latencies_us = Vec::new();

    if !skip_index {
        let bench_tmp = TempWorkDir::create("extbench", spill_dir)?;
        let idx_path = bench_tmp.path.join("bench_ext.rmatch");
        let t_idx = Instant::now();
        idx_bytes = write_rmatch01_streaming(&idx_path, "ext_bench", &store, &model, &res, mem_mb, spill_dir)?;
        idx_build_ms = t_idx.elapsed().as_secs_f64() * 1000.0;

        let t_open = Instant::now();
        let opened = RmatchIndex::open(&idx_path, VerifyMode::HeaderOnly)?;
        idx_open_header_ms = t_open.elapsed().as_secs_f64() * 1000.0;

        let t_warm = Instant::now();
        opened.warm_hybrid();
        warm_hybrid_ms = t_warm.elapsed().as_secs_f64() * 1000.0;

        if records > 0 && queries > 0 {
            let load_qmap = |rid: RecordId| -> HashMap<String, String> {
                let mut qmap = HashMap::with_capacity(5);
                for (ci, name) in store.column_names().iter().enumerate() {
                    let v = store.raw(rid, ci);
                    if !v.is_empty() {
                        qmap.insert(name.clone(), v.to_string());
                    }
                }
                qmap
            };
            let warmup = queries.min(20);
            for w in 0..warmup {
                let rid = RecordId(((w * 97) % records) as u32);
                let qmap = load_qmap(rid);
                let _ = opened.match_record_grouped(&qmap, 5, 0.5, true);
            }
            latencies_us.reserve(queries);
            let step = (records / queries.max(1)).max(1);
            for q in 0..queries {
                let qmap = if q % 4 == 3 {
                    build_bench_miss_query(q)
                } else {
                    let rid = RecordId(((q * step) % records) as u32);
                    let mut m = load_qmap(rid);
                    if q % 4 == 1 {
                        m.remove("iin_bin");
                    }
                    m
                };
                let tq = Instant::now();
                let _ = opened.match_record_grouped(&qmap, 5, 0.5, true);
                latencies_us.push(tq.elapsed().as_secs_f64() * 1_000_000.0);
            }
            latencies_us.sort_by(f64::total_cmp);
        }
    }

    let pct = |p: f64| -> f64 {
        if latencies_us.is_empty() {
            0.0
        } else {
            #[expect(clippy::cast_sign_loss, reason = "percentile p is clamped to [0.0, 1.0]")]
            let i = ((latencies_us.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
            latencies_us[i]
        }
    };
    let recs_per_sec = if res_ms > 0.0 { records as f64 / (res_ms / 1000.0) } else { 0.0 };

    if as_json {
        let obj = serde_json::json!({
            "mode": "external",
            "records": records,
            "seed": seed,
            "memory_budget_mb": mem_mb,
            "ingest_ms": ingest_ms,
            "resolve_ms": res_ms,
            "records_per_sec": recs_per_sec,
            "candidate_pairs": res.blocking_stats.total_pairs_emitted,
            "scored_kept": res.scored_pairs.len(),
            "clusters": res.clusters.cluster_count(),
            "multi_record_clusters": res.clusters.summary.multi_record_clusters,
            "accuracy": acc,
            "skip_index": skip_index,
            "index_bytes": idx_bytes,
            "index_build_ms": idx_build_ms,
            "index_open_header_ms": idx_open_header_ms,
            "warm_hybrid_ms": warm_hybrid_ms,
            "query_p50_us": pct(0.50),
            "query_p95_us": pct(0.95),
            "query_p99_us": pct(0.99),
        });
        let json = serde_json::to_string_pretty(&obj).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
        println!("{json}");
    } else {
        println!("rmatch EXTERNAL benchmark ({records} synthetic records, budget={mem_mb} MiB, seed={seed})");
        println!(
            "  Disk ingest:     {ingest_ms:.1} ms ({:.0} records/sec)",
            records as f64 / (ingest_ms / 1000.0).max(1e-6)
        );
        println!(
            "  Resolution:      {res_ms:.1} ms ({recs_per_sec:.0} records/sec, {} candidates, {} scored)",
            res.blocking_stats.total_pairs_emitted,
            res.scored_pairs.len()
        );
        println!(
            "  Accuracy:        Precision={:.4}  Recall={:.4}  F1={:.4} (TP={} FP={} FN={})",
            acc.precision, acc.recall, acc.f1, acc.true_positives, acc.false_positives, acc.false_negatives
        );
        println!(
            "  Clusters:        {} total ({} multi-record, max={})",
            res.clusters.cluster_count(),
            res.clusters.summary.multi_record_clusters,
            res.clusters.summary.max_cluster_size
        );
        if !skip_index {
            println!(
                "  RMATCH01 index:  {:.2} MiB (streaming build={idx_build_ms:.1} ms, HeaderOnly open={idx_open_header_ms:.3} ms, warm_hybrid={warm_hybrid_ms:.2} ms)",
                idx_bytes as f64 / (1024.0 * 1024.0)
            );
            println!(
                "  Online match:    p50={:.1} µs  p95={:.1} µs  p99={:.1} µs ({queries} mixed hit/miss grouped queries)",
                pct(0.50),
                pct(0.95),
                pct(0.99)
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_formula_safe_cell_neutralizes_dde_and_preserves_regular_text() {
        assert_eq!(csv_formula_safe_cell("plain_id"), "plain_id");
        assert_eq!(csv_formula_safe_cell("Нұрлан Ахметов"), "Нұрлан Ахметов");
        assert_eq!(csv_formula_safe_cell("a,b"), "\"a,b\"");
        assert_eq!(csv_formula_safe_cell("=CMD|' /C calc'!A0"), "\"'=CMD|' /C calc'!A0\"");
        assert_eq!(csv_formula_safe_cell("+1+1"), "\"'+1+1\"");
        assert_eq!(csv_formula_safe_cell("-2+3"), "\"'-2+3\"");
        assert_eq!(csv_formula_safe_cell("@SUM(1+1)"), "\"'@SUM(1+1)\"");
        assert_eq!(csv_formula_safe_cell("\t=1+1"), "\"'\t=1+1\"");
        assert_eq!(csv_formula_safe_cell("\r=1+1"), "\"'\r=1+1\"");
        assert_eq!(csv_formula_safe_cell("  =HYPERLINK(\"http://evil\")"), "\"'  =HYPERLINK(\"\"http://evil\"\")\"");
    }

    #[test]
    fn atomic_write_cleans_up_temp_on_error_and_writes_atomically() {
        let dir = std::env::temp_dir().join(format!("rmatch_review_atomic_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let target = dir.join("review.jsonl");

        // Error inside closure leaves no target file and no stray `.tmp` files
        let err = atomic_write_review_file(&target, |w| {
            writeln!(w, "partial")?;
            Err(io::Error::other("simulated failure"))
        });
        assert!(err.is_err());
        assert!(!target.exists());
        let entries: Vec<_> = fs::read_dir(&dir).expect("readdir").collect();
        assert!(entries.is_empty(), "temp file leaked after failed atomic write");

        // Successful write creates target cleanly and overwrites atomically
        atomic_write_review_file(&target, |w| writeln!(w, "{{\"ok\":1}}")).expect("write 1");
        assert_eq!(fs::read_to_string(&target).expect("read 1").trim(), "{\"ok\":1}");
        atomic_write_review_file(&target, |w| writeln!(w, "{{\"ok\":2}}")).expect("write 2");
        assert_eq!(fs::read_to_string(&target).expect("read 2").trim(), "{\"ok\":2}");

        let _ = fs::remove_dir_all(&dir);
    }
}
