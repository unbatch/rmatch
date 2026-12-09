//! `rmatch` CLI: train, dedupe, link, build-index, match, eval, inspect, explain, report, bench.

use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, ErrorKind};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use rmatch_core::external::{
    ExternalRecordStoreBuilder, ExternalRunOptions, TempWorkDir, run_external_resolution, write_rmatch01_streaming,
};
use rmatch_core::hash::{FastMap, splitmix64};
use rmatch_core::index::{RmatchIndex, VerifyMode};
use rmatch_core::model::{LinkMode, ModelSpec};
use rmatch_core::normalize::compute_iin_bin_check_digit;
use rmatch_core::pipeline::{
    RunOptions, evaluate_cluster_accuracy, generate_synthetic_kz_dataset, render_html_report,
    render_html_report_from_external, render_html_report_from_index, run_resolution_with_norm, top_clusters_from_table,
};
use rmatch_core::rgraph_export::{write_rgraph01, write_rgraph01_external};
use rmatch_core::scoring::{
    EmConfig, NormalizedColumns, explain_record_maps, parse_record_json_map, train_em, train_em_with_norm,
};
use rmatch_core::storage::{RecordId, RecordTable};
use rmatch_io::{
    expand_input_paths, ingest_paths_to_external, peek_schema_columns, read_table, write_clusters,
    write_clusters_external, write_golden_records, write_golden_records_external, write_pairs, write_pairs_external,
};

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
  explain      Print Waterfall JSON explanation for two indexed records or two inline JSON records
  report       Generate a self-contained air-gapped HTML report from an RMATCH01 index
  bench        Run reproducible synthetic KZ/RU/Lat accuracy (F1) + throughput + RMATCH01 benchmark (optional --external)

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

fn parse_optional_model(model_path: Option<&Path>) -> io::Result<Option<ModelSpec>> {
    match model_path {
        Some(p) => {
            let raw = fs::read_to_string(p)?;
            Ok(Some(ModelSpec::from_toml_str(&raw)?))
        }
        None => Ok(None),
    }
}

fn print_model_diagnostics(model: &ModelSpec) {
    for w in model.diagnostics() {
        eprintln!("warning(model): {w}");
    }
}

fn req_flag<'a>(args: &'a [String], name: &str) -> io::Result<&'a str> {
    opt_flag(args, name).ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, format!("missing required flag {name}")))
}

fn opt_flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    for i in 0..args.len() {
        if args[i] == name {
            return args.get(i + 1).map(String::as_str);
        }
        if let Some(rest) = args[i].strip_prefix(name).and_then(|s| s.strip_prefix('=')) {
            return Some(rest);
        }
    }
    None
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn validate_args<'a>(
    args: &'a [String],
    value_flags: &[&str],
    bool_flags: &[&str],
    max_positionals: usize,
) -> io::Result<Vec<&'a str>> {
    let mut positionals = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if let Some((flag, _val)) = arg.split_once('=')
            && arg.starts_with('-')
        {
            if value_flags.contains(&flag) {
                i += 1;
                continue;
            }
            return Err(io::Error::new(ErrorKind::InvalidInput, format!("unknown or invalid flag '{arg}'")));
        }
        if value_flags.contains(&arg) {
            if i + 1 >= args.len() {
                return Err(io::Error::new(ErrorKind::InvalidInput, format!("flag '{arg}' requires a value")));
            }
            i += 2;
            continue;
        }
        if bool_flags.contains(&arg) {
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
    Ok(positionals)
}

fn parse_usize_flag(args: &[String], name: &str, default: usize) -> io::Result<usize> {
    match opt_flag(args, name) {
        None => Ok(default),
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| io::Error::new(ErrorKind::InvalidInput, format!("invalid integer for {name}: '{v}'"))),
    }
}

fn parse_u64_flag(args: &[String], name: &str, default: u64) -> io::Result<u64> {
    match opt_flag(args, name) {
        None => Ok(default),
        Some(v) => v
            .parse::<u64>()
            .map_err(|_| io::Error::new(ErrorKind::InvalidInput, format!("invalid u64 for {name}: '{v}'"))),
    }
}

fn parse_f64_flag(args: &[String], name: &str, default: f64) -> io::Result<f64> {
    match opt_flag(args, name) {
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

fn read_tables_from_spec(spec: &str, source_name: &str, id_column: Option<&str>) -> io::Result<RecordTable> {
    let paths = expand_input_paths(spec)?;
    let mut table = read_table(&paths[0], source_name, id_column)?;
    for p in &paths[1..] {
        let next = read_table(p, source_name, id_column)?;
        table.append_table(&next, source_name);
    }
    Ok(table)
}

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
        if let Some(&rid) = key_to_rid.get(s) {
            return Some(rid);
        }
        s.parse::<u32>().ok().filter(|&id| (id as usize) < table.len()).map(RecordId)
    };

    let mut pairs = Vec::with_capacity(labels_tbl.len());
    for r in 0..labels_tbl.len() {
        let row = RecordId(r as u32);
        let l_str = labels_tbl.get(row, left_col);
        let r_str = labels_tbl.get(row, right_col);
        let y_str = labels_tbl.get(row, label_col).trim().to_ascii_lowercase();
        let is_match = matches!(y_str.as_str(), "1" | "true" | "yes" | "match" | "t" | "y");
        if let (Some(la), Some(rb)) = (resolve(l_str), resolve(r_str))
            && la != rb
        {
            pairs.push((la, rb, is_match));
        }
    }
    Ok(pairs)
}

fn cmd_train(args: &[String]) -> io::Result<()> {
    if has_flag(args, "--help") || has_flag(args, "-h") {
        println!(
            "USAGE: rmatch train --input <FILE_OR_GLOB> [--model <MODEL.toml>] --out <TRAINED.toml> [--labels <PAIRS.csv>] [--em-iters 25] [--sample-pairs 20000] [--memory-budget-mb 512]"
        );
        return Ok(());
    }
    validate_args(
        args,
        &["--input", "--out", "--model", "--labels", "--em-iters", "--sample-pairs", "--memory-budget-mb"],
        &[],
        0,
    )?;
    let input_spec = req_flag(args, "--input")?;
    let out = PathBuf::from(req_flag(args, "--out")?);
    let model_path = opt_flag(args, "--model").map(PathBuf::from);
    let labels_path = opt_flag(args, "--labels").map(PathBuf::from);
    let max_iters = parse_usize_flag(args, "--em-iters", 25)?;
    let sample_pairs = parse_usize_flag(args, "--sample-pairs", 20_000)?;
    let mem_mb = parse_usize_flag(args, "--memory-budget-mb", 512)?;

    let t0 = Instant::now();
    let parsed_model = parse_optional_model(model_path.as_deref())?;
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

#[allow(clippy::too_many_lines)]
fn execute_resolution_command(
    table: &RecordTable,
    dataset_tag: &str,
    mut model: ModelSpec,
    args: &[String],
) -> io::Result<()> {
    let mem_mb = parse_usize_flag(args, "--memory-budget-mb", 512)?;
    let train_flag = has_flag(args, "--train-em");
    let force_spill = has_flag(args, "--force-spill");

    let t0 = Instant::now();
    model.validate()?;
    print_model_diagnostics(&model);
    let norm_cols = NormalizedColumns::build(table, &model);
    if train_flag {
        let tr = train_em_with_norm(
            table,
            &model,
            &norm_cols,
            &EmConfig { memory_budget_mb: mem_mb, ..EmConfig::default() },
        )?;
        model = tr.trained_model;
    }

    let need_golden = opt_flag(args, "--out-golden").is_some() || opt_flag(args, "--emit-rgraph").is_some();
    let need_report = opt_flag(args, "--report").is_some();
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

    if let Some(p) = opt_flag(args, "--out-clusters") {
        write_clusters(Path::new(p), table, &out.clusters)?;
        println!("wrote clusters -> {p}");
    }
    if let Some(p) = opt_flag(args, "--out-pairs") {
        write_pairs(Path::new(p), table, &out.scored_pairs)?;
        println!("wrote pairs ({}) -> {p}", out.scored_pairs.len());
    }
    if let Some(p) = opt_flag(args, "--out-golden") {
        write_golden_records(Path::new(p), table.column_names(), &out.golden_records)?;
        println!("wrote golden records ({}) -> {p}", out.golden_records.len());
    }

    if let Some(p) = opt_flag(args, "--out-index") {
        let idx = RmatchIndex::build_with_parts(
            dataset_tag,
            table,
            &model,
            &norm_cols,
            out.tf_table,
            &out.clusters,
            out.blocking_stats.clone(),
            &out.scored_pairs,
        );
        let bytes = idx.write_to_path(Path::new(p))?;
        println!("wrote RMATCH01 index ({bytes} bytes) -> {p}");
    }
    drop(norm_cols);

    if let Some(p) = opt_flag(args, "--emit-rgraph") {
        let gstats = write_rgraph01(
            Path::new(p),
            dataset_tag,
            table,
            &model,
            &out.clusters,
            &out.golden_records,
            &out.scored_pairs,
        )?;
        println!(
            "emitted RGRAPH01 snapshot -> {p} (nodes={}, edges={}, golden={}, attrs={}, {} bytes)",
            gstats.nodes, gstats.edges, gstats.golden_entities, gstats.attribute_nodes, gstats.bytes_written
        );
    }

    if let Some(p) = opt_flag(args, "--report") {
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

#[allow(clippy::too_many_lines)]
fn cmd_dedupe(args: &[String]) -> io::Result<()> {
    if has_flag(args, "--help") || has_flag(args, "-h") {
        println!(
            "USAGE: rmatch dedupe --input <FILE_OR_GLOB> [--model <MODEL.toml>] [--dataset <TAG>] [--external] [--spill-dir <DIR>] [--threads <N>] [--out-clusters <PATH>] [--out-pairs <PATH>] [--out-golden <PATH>] [--out-index <PATH.rmatch>] [--emit-rgraph <PATH.rgraph>] [--report <PATH.html>] [--memory-budget-mb 512] [--force-spill] [--train-em]"
        );
        return Ok(());
    }
    validate_args(
        args,
        &[
            "--input",
            "--model",
            "--dataset",
            "--spill-dir",
            "--threads",
            "--out-clusters",
            "--out-pairs",
            "--out-golden",
            "--out-index",
            "--emit-rgraph",
            "--report",
            "--memory-budget-mb",
        ],
        &["--external", "--train-em", "--force-spill"],
        0,
    )?;
    let input_spec = req_flag(args, "--input")?;
    let model_path = opt_flag(args, "--model").map(PathBuf::from);
    let parsed_model = parse_optional_model(model_path.as_deref())?;
    let paths = expand_input_paths(input_spec)?;
    let default_tag = paths[0].file_stem().and_then(|s| s.to_str()).unwrap_or("dataset");
    let tag = opt_flag(args, "--dataset").unwrap_or(default_tag);

    if has_flag(args, "--external") {
        if has_flag(args, "--train-em") {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "--train-em is not supported with --external (run `rmatch train` on a representative sample first, then pass `--model <TRAINED.toml>` to `dedupe --external`)",
            ));
        }
        let t0 = Instant::now();
        let mem_mb = parse_usize_flag(args, "--memory-budget-mb", 512)?;
        let spill_dir = opt_flag(args, "--spill-dir").map(PathBuf::from);
        let threads = opt_flag(args, "--threads")
            .map(|v| {
                v.parse::<usize>()
                    .map_err(|_| io::Error::new(ErrorKind::InvalidInput, format!("invalid --threads '{v}'")))
            })
            .transpose()?;

        let mut model = if let Some(m) = parsed_model {
            m
        } else {
            let cols = peek_schema_columns(&paths[0])?;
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
            &ExternalRunOptions { memory_budget_mb: mem_mb, spill_dir: spill_dir.clone(), threads },
        )?;
        let res_ms = t_res.elapsed().as_secs_f64() * 1000.0;

        for w in &out.blocking_stats.warnings {
            eprintln!("warning(blocking): {w}");
        }
        if let Some(p) = opt_flag(args, "--out-clusters") {
            write_clusters_external(Path::new(p), &store, &out.clusters)?;
            println!("wrote clusters (external) -> {p}");
        }
        if let Some(p) = opt_flag(args, "--out-pairs") {
            write_pairs_external(Path::new(p), &store, &out.scored_pairs)?;
            println!("wrote pairs ({}) (external) -> {p}", out.scored_pairs.len());
        }
        if let Some(p) = opt_flag(args, "--out-golden") {
            write_golden_records_external(Path::new(p), &store, &out.clusters, &model.survivorship)?;
            println!("wrote golden records ({}) (external) -> {p}", out.clusters.cluster_count());
        }
        if let Some(p) = opt_flag(args, "--out-index") {
            let bytes =
                write_rmatch01_streaming(Path::new(p), tag, &store, &model, &out, mem_mb, spill_dir.as_deref())?;
            println!("wrote RMATCH01 index (streaming, {bytes} bytes) -> {p}");
        }
        if let Some(p) = opt_flag(args, "--emit-rgraph") {
            let gstats = write_rgraph01_external(Path::new(p), tag, &store, &model, &out)?;
            println!(
                "emitted RGRAPH01 snapshot (external) -> {p} (nodes={}, edges={}, golden={}, attrs={}, {} bytes)",
                gstats.nodes, gstats.edges, gstats.golden_entities, gstats.attribute_nodes, gstats.bytes_written
            );
        }
        if let Some(p) = opt_flag(args, "--report") {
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

    let pre_id_col = parsed_model.as_ref().and_then(|m| m.id_column.as_deref());
    let table = read_tables_from_spec(input_spec, "dedupe", pre_id_col)?;
    let mut model = parsed_model.unwrap_or_else(|| ModelSpec::auto_from_columns(table.column_names()));
    model.link_mode = LinkMode::Dedupe;
    execute_resolution_command(&table, tag, model, args)
}

fn cmd_link(args: &[String]) -> io::Result<()> {
    if has_flag(args, "--help") || has_flag(args, "-h") {
        println!(
            "USAGE: rmatch link --left <FILE> --right <FILE> [--left-source <NAME>] [--right-source <NAME>] [--model <MODEL.toml>] [--dataset <TAG>] [--out-pairs <PATH>] [--out-clusters <PATH>] [--out-golden <PATH>] [--out-index <PATH.rmatch>] [--emit-rgraph <PATH.rgraph>] [--report <PATH.html>] [--memory-budget-mb 512] [--force-spill] [--train-em]"
        );
        return Ok(());
    }
    validate_args(
        args,
        &[
            "--left",
            "--right",
            "--left-source",
            "--right-source",
            "--model",
            "--dataset",
            "--out-pairs",
            "--out-clusters",
            "--out-golden",
            "--out-index",
            "--emit-rgraph",
            "--report",
            "--memory-budget-mb",
        ],
        &["--train-em", "--force-spill"],
        0,
    )?;
    let left_spec = req_flag(args, "--left")?;
    let right_spec = req_flag(args, "--right")?;
    let model_path = opt_flag(args, "--model").map(PathBuf::from);
    let parsed_model = parse_optional_model(model_path.as_deref())?;
    let pre_id_col = parsed_model.as_ref().and_then(|m| m.id_column.as_deref());

    let left_name = opt_flag(args, "--left-source").unwrap_or("left");
    let right_name = opt_flag(args, "--right-source").unwrap_or("right");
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
    let tag = opt_flag(args, "--dataset").unwrap_or("linked");
    execute_resolution_command(&table, tag, model, args)
}

fn cmd_build_index(args: &[String]) -> io::Result<()> {
    if has_flag(args, "--help") || has_flag(args, "-h") {
        println!(
            "USAGE: rmatch build-index --input <FILE_OR_GLOB> [--model <MODEL.toml>] --out <INDEX.rmatch> [--dataset <TAG>] [--external] [--spill-dir <DIR>] [--memory-budget-mb 512] [--force-spill] [--train-em]"
        );
        return Ok(());
    }
    validate_args(
        args,
        &["--input", "--model", "--out", "--dataset", "--spill-dir", "--memory-budget-mb"],
        &["--external", "--train-em", "--force-spill"],
        0,
    )?;
    let input_spec = req_flag(args, "--input")?;
    let out_path = PathBuf::from(req_flag(args, "--out")?);
    let model_path = opt_flag(args, "--model").map(PathBuf::from);
    let mem_mb = parse_usize_flag(args, "--memory-budget-mb", 512)?;
    let train_flag = has_flag(args, "--train-em");
    let force_spill = has_flag(args, "--force-spill");

    let paths = expand_input_paths(input_spec)?;
    let default_tag = paths[0].file_stem().and_then(|s| s.to_str()).unwrap_or("dataset");
    let tag = opt_flag(args, "--dataset").unwrap_or(default_tag);
    let parsed_model = parse_optional_model(model_path.as_deref())?;

    if has_flag(args, "--external") {
        if train_flag {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "--train-em is not supported with --external (run `rmatch train` first, then pass `--model <TRAINED.toml>` to `build-index --external`)",
            ));
        }
        let t0 = Instant::now();
        let spill_dir = opt_flag(args, "--spill-dir").map(PathBuf::from);
        let mut model = match parsed_model {
            Some(m) => m,
            None => ModelSpec::auto_from_columns(&peek_schema_columns(&paths[0])?),
        };
        model.link_mode = LinkMode::Dedupe;
        model.validate()?;
        let store = ingest_paths_to_external(&paths, "primary", &model, spill_dir.as_deref())?;
        let res = run_external_resolution(
            &store,
            &model,
            &ExternalRunOptions { memory_budget_mb: mem_mb, spill_dir: spill_dir.clone(), threads: None },
        )?;
        let bytes = write_rmatch01_streaming(&out_path, tag, &store, &model, &res, mem_mb, spill_dir.as_deref())?;
        println!(
            "built RMATCH01 index (external streaming) -> {} ({bytes} bytes, {} records, {} clusters) in {:.1} ms",
            out_path.display(),
            store.len(),
            res.clusters.cluster_count(),
            t0.elapsed().as_secs_f64() * 1000.0,
        );
        return Ok(());
    }

    let pre_id_col = parsed_model.as_ref().and_then(|m| m.id_column.as_deref());
    let table = read_tables_from_spec(input_spec, "primary", pre_id_col)?;
    let mut model = parsed_model.unwrap_or_else(|| ModelSpec::auto_from_columns(table.column_names()));
    model.link_mode = LinkMode::Dedupe;

    let t0 = Instant::now();
    model.validate()?;
    let norm_cols = NormalizedColumns::build(&table, &model);
    if train_flag {
        model = train_em_with_norm(
            &table,
            &model,
            &norm_cols,
            &EmConfig { memory_budget_mb: mem_mb, ..EmConfig::default() },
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
    let idx = RmatchIndex::build_with_parts(
        tag,
        &table,
        &model,
        &norm_cols,
        res.tf_table,
        &res.clusters,
        res.blocking_stats,
        &res.scored_pairs,
    );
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
    if has_flag(args, "--help") || has_flag(args, "-h") {
        println!(
            "USAGE: rmatch match --index <INDEX.rmatch> [--record '<JSON>' | --input <JSONL>] [--top-k 10] [--min-prob 0.5] [--group-by-cluster] [--warm-hybrid | --warm] [--trusted-open]"
        );
        return Ok(());
    }
    validate_args(
        args,
        &["--index", "--record", "--input", "--top-k", "--min-prob"],
        &["--group-by-cluster", "--warm-hybrid", "--warm", "--trusted-open"],
        0,
    )?;
    let idx_path = PathBuf::from(req_flag(args, "--index")?);
    let top_k = parse_usize_flag(args, "--top-k", 10)?.clamp(1, 10_000);
    let min_prob = parse_f64_flag(args, "--min-prob", 0.5)?.clamp(0.0, 1.0);
    let group_by_cluster = has_flag(args, "--group-by-cluster");
    let verify = if has_flag(args, "--trusted-open") { VerifyMode::HeaderOnly } else { VerifyMode::Structural };

    let idx = RmatchIndex::open(&idx_path, verify)?;
    if has_flag(args, "--warm") {
        idx.warm();
    } else if has_flag(args, "--warm-hybrid") {
        idx.warm_hybrid();
    }

    if let Some(rec_json) = opt_flag(args, "--record") {
        let qmap = parse_record_json_map(rec_json)
            .map_err(|e| io::Error::new(ErrorKind::InvalidInput, format!("invalid --record JSON: {e}")))?;
        let resp = idx.match_record_grouped(&qmap, top_k, min_prob, group_by_cluster);
        println!("{}", serde_json::to_string_pretty(&resp).unwrap());
        return Ok(());
    }

    // Batch JSONL streaming from --input file or stdin
    let reader: Box<dyn BufRead> = match opt_flag(args, "--input") {
        Some(p) => Box::new(BufReader::new(File::open(p)?)),
        None => Box::new(BufReader::new(io::stdin())),
    };
    for (idx_line, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let line_no = idx_line + 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let qmap = parse_record_json_map(trimmed)
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("line {line_no}: invalid JSON record: {e}")))?;
        let resp = idx.match_record_grouped(&qmap, top_k, min_prob, group_by_cluster);
        println!("{}", serde_json::to_string(&resp).unwrap());
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn cmd_eval(args: &[String]) -> io::Result<()> {
    if has_flag(args, "--help") || has_flag(args, "-h") {
        println!(
            "USAGE: rmatch eval --clusters <CLUSTERS.csv|parquet|jsonl> --truth <TRUTH.csv|parquet|jsonl> [--id-col record_key] [--cluster-col cluster_id] [--truth-id-col id] [--truth-entity-col entity_id] [--json]"
        );
        return Ok(());
    }
    validate_args(
        args,
        &["--clusters", "--truth", "--id-col", "--cluster-col", "--truth-id-col", "--truth-entity-col"],
        &["--json"],
        0,
    )?;
    let clusters_path = PathBuf::from(req_flag(args, "--clusters")?);
    let truth_path = PathBuf::from(req_flag(args, "--truth")?);

    let pred_tbl = read_table(&clusters_path, "pred", None)?;
    let truth_tbl = read_table(&truth_path, "truth", None)?;

    let resolve_col = |tbl: &RecordTable, flag: &str, fallbacks: &[&str], label: &str| -> io::Result<usize> {
        if let Some(explicit) = opt_flag(args, flag) {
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

    let mut pred_map: HashMap<&str, &str> = HashMap::with_capacity(pred_tbl.len());
    for r in 0..pred_tbl.len() {
        let rid = RecordId(r as u32);
        pred_map.insert(pred_tbl.get(rid, pred_id_col), pred_tbl.get(rid, pred_cl_col));
    }

    // Exact O(N) contingency table for BOTH Pairwise and B-cubed Precision / Recall / F1
    let mut truth_intern: HashMap<&str, u32> = HashMap::new();
    let mut pred_intern: HashMap<&str, u32> = HashMap::new();
    let mut truth_counts: FastMap<u32, u64> = FastMap::default();
    let mut pred_counts: FastMap<u32, u64> = FastMap::default();
    let mut pair_counts: FastMap<(u32, u32), u64> = FastMap::default();
    let mut matched_records = 0u64;

    for r in 0..truth_tbl.len() {
        let rid = RecordId(r as u32);
        let key = truth_tbl.get(rid, truth_id_col);
        let Some(&p_str) = pred_map.get(key) else {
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

    if has_flag(args, "--json") {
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
        println!("{}", serde_json::to_string_pretty(&obj).unwrap());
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
    if args.is_empty() || has_flag(args, "--help") || has_flag(args, "-h") {
        println!("USAGE: rmatch inspect <INDEX.rmatch> [--verify | --trusted-open] [--json]");
        return Ok(());
    }
    let pos = validate_args(args, &[], &["--verify", "--trusted-open", "--json"], 1)?;
    let Some(&raw_path) = pos.first() else {
        return Err(io::Error::new(ErrorKind::InvalidInput, "missing required <INDEX.rmatch> path"));
    };
    let path = PathBuf::from(raw_path);
    let verify = if has_flag(args, "--verify") {
        VerifyMode::Full
    } else if has_flag(args, "--trusted-open") {
        VerifyMode::HeaderOnly
    } else {
        VerifyMode::Structural
    };
    let t0 = Instant::now();
    let idx = RmatchIndex::open(&path, verify)?;
    let open_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if has_flag(args, "--json") {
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
        println!("{}", serde_json::to_string_pretty(&obj).unwrap());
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
    if has_flag(args, "--help") || has_flag(args, "-h") {
        println!(
            "USAGE:\n  rmatch explain --index <INDEX.rmatch> --left <KEY_OR_ID> --right <KEY_OR_ID> [--trusted-open]\n  rmatch explain [--model <MODEL.toml>] --record-a '<JSON>' --record-b '<JSON>'"
        );
        return Ok(());
    }
    validate_args(
        args,
        &["--index", "--left", "--right", "--model", "--record-a", "--record-b"],
        &["--trusted-open"],
        0,
    )?;
    if let Some(idx_path) = opt_flag(args, "--index") {
        let verify = if has_flag(args, "--trusted-open") { VerifyMode::HeaderOnly } else { VerifyMode::Structural };
        let idx = RmatchIndex::open(Path::new(idx_path), verify)?;
        let left_key = req_flag(args, "--left")?;
        let right_key = req_flag(args, "--right")?;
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

    let model = match opt_flag(args, "--model") {
        Some(p) => ModelSpec::from_toml_str(&fs::read_to_string(p)?)?,
        None => ModelSpec::default_person_kz(),
    };
    let rec_a = parse_record_json_map(req_flag(args, "--record-a")?)
        .map_err(|e| io::Error::new(ErrorKind::InvalidInput, format!("invalid --record-a JSON: {e}")))?;
    let rec_b = parse_record_json_map(req_flag(args, "--record-b")?)
        .map_err(|e| io::Error::new(ErrorKind::InvalidInput, format!("invalid --record-b JSON: {e}")))?;
    let expl = explain_record_maps(&model, None, "record_a", &rec_a, "record_b", &rec_b);
    println!("{}", expl.to_json_pretty()?);
    Ok(())
}

fn cmd_report(args: &[String]) -> io::Result<()> {
    if has_flag(args, "--help") || has_flag(args, "-h") {
        println!("USAGE: rmatch report --index <INDEX.rmatch> --out <REPORT.html> [--trusted-open]");
        return Ok(());
    }
    validate_args(args, &["--index", "--out"], &["--trusted-open"], 0)?;
    let idx_path = PathBuf::from(req_flag(args, "--index")?);
    let out_path = PathBuf::from(req_flag(args, "--out")?);
    let verify = if has_flag(args, "--trusted-open") { VerifyMode::HeaderOnly } else { VerifyMode::Structural };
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

#[allow(clippy::too_many_lines)]
fn cmd_bench(args: &[String]) -> io::Result<()> {
    if has_flag(args, "--help") || has_flag(args, "-h") {
        println!(
            "USAGE: rmatch bench [--records 10000] [--seed 42] [--queries 200] [--memory-budget-mb 512] [--external] [--spill-dir <DIR>] [--skip-index] [--force-spill] [--train-em] [--json]"
        );
        return Ok(());
    }
    validate_args(
        args,
        &["--records", "--seed", "--queries", "--memory-budget-mb", "--spill-dir"],
        &["--external", "--skip-index", "--train-em", "--force-spill", "--json"],
        0,
    )?;
    let records = parse_usize_flag(args, "--records", 10_000)?;
    let seed = parse_u64_flag(args, "--seed", 42)?;
    let queries = parse_usize_flag(args, "--queries", 200)?;
    let mem_mb = parse_usize_flag(args, "--memory-budget-mb", 512)?;
    let do_em = has_flag(args, "--train-em");
    let force_spill = has_flag(args, "--force-spill");
    let spill_dir = opt_flag(args, "--spill-dir").map(PathBuf::from);
    let skip_index = has_flag(args, "--skip-index");

    if has_flag(args, "--external") {
        if do_em {
            return Err(io::Error::new(ErrorKind::InvalidInput, "--train-em is not supported with `bench --external`"));
        }
        return run_external_bench(
            records,
            seed,
            queries,
            mem_mb,
            spill_dir.as_deref(),
            skip_index,
            has_flag(args, "--json"),
        );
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
    let idx_build_ms = t_idx.elapsed().as_secs_f64() * 1000.0;

    let t_open = Instant::now();
    let opened = RmatchIndex::open_bytes(&idx_bytes, VerifyMode::Full)?;
    let idx_open_ms = t_open.elapsed().as_secs_f64() * 1000.0;

    let mut latencies_us = Vec::with_capacity(queries);
    if records > 0 && queries > 0 {
        let step = (records / queries.max(1)).max(1);
        for q in 0..queries {
            let rid = RecordId(((q * step) % records) as u32);
            let qmap = table.row_map(rid);
            let tq = Instant::now();
            let _ = opened.match_record(&qmap, 5, 0.5);
            latencies_us.push(tq.elapsed().as_secs_f64() * 1_000_000.0);
        }
    }
    latencies_us.sort_by(f64::total_cmp);
    let pct = |p: f64| -> f64 {
        if latencies_us.is_empty() {
            0.0
        } else {
            let idx = ((latencies_us.len() - 1) as f64 * p).round() as usize;
            latencies_us[idx]
        }
    };
    let recs_per_sec = if res_ms > 0.0 { records as f64 / (res_ms / 1000.0) } else { 0.0 };

    if has_flag(args, "--json") {
        let obj = serde_json::json!({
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
            "index_bytes": idx_bytes.len(),
            "index_build_ms": idx_build_ms,
            "index_open_verify_ms": idx_open_ms,
            "query_p50_us": pct(0.50),
            "query_p95_us": pct(0.95),
            "query_p99_us": pct(0.99),
        });
        println!("{}", serde_json::to_string_pretty(&obj).unwrap());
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
        println!(
            "  RMATCH01 index:  {:.2} MiB (build={idx_build_ms:.1} ms, open+CRC32C={idx_open_ms:.2} ms)",
            idx_bytes.len() as f64 / (1024.0 * 1024.0)
        );
        println!(
            "  Online match:    p50={:.1} µs  p95={:.1} µs  p99={:.1} µs ({queries} queries)",
            pct(0.50),
            pct(0.95),
            pct(0.99)
        );
    }
    Ok(())
}

/// Streaming external-memory billion-row-capable synthetic benchmark (zero full-table RAM allocation!).
#[allow(clippy::too_many_lines)]
fn run_external_bench(
    records: usize,
    seed: u64,
    queries: usize,
    mem_mb: usize,
    spill_dir: Option<&Path>,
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
        let year = 1965 + ((rng as i32).abs() % 38);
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
        // Add entity suffix to avoid unrealistic 400-name collision blocks at multi-million scale
        let name_cyr = format!("{} {} {}", LAST_CYR[li], FIRST_CYR[fi], entity_id / 10);

        let rec_idx = builder.len();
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
            let dup_name = format!("{} {} {}", FIRST_LAT[fi], LAST_LAT[li], entity_id / 10);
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
        &ExternalRunOptions { memory_budget_mb: mem_mb, spill_dir: spill_dir.map(Path::to_path_buf), threads: None },
    )?;
    let res_ms = t_res.elapsed().as_secs_f64() * 1000.0;

    let mut idx_bytes = 0u64;
    let mut idx_build_ms = 0.0f64;
    let mut idx_open_header_ms = 0.0f64;
    let mut latencies_us = Vec::new();
    let bench_tmp = TempWorkDir::create("extbench", spill_dir)?;

    if !skip_index {
        let idx_path = bench_tmp.path.join("bench_ext.rmatch");
        let t_idx = Instant::now();
        idx_bytes = write_rmatch01_streaming(&idx_path, "ext_bench", &store, &model, &res, mem_mb, spill_dir)?;
        idx_build_ms = t_idx.elapsed().as_secs_f64() * 1000.0;

        let t_open = Instant::now();
        let opened = RmatchIndex::open(&idx_path, VerifyMode::HeaderOnly)?;
        idx_open_header_ms = t_open.elapsed().as_secs_f64() * 1000.0;
        opened.warm_hybrid();

        if records > 0 && queries > 0 {
            let step = (records / queries.max(1)).max(1);
            for q in 0..queries {
                let rid = RecordId(((q * step) % records) as u32);
                let mut qmap = HashMap::with_capacity(5);
                for (ci, name) in store.column_names().iter().enumerate() {
                    let v = store.raw(rid, ci);
                    if !v.is_empty() {
                        qmap.insert(name.clone(), v.to_string());
                    }
                }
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
            let i = ((latencies_us.len() - 1) as f64 * p).round() as usize;
            latencies_us[i]
        }
    };
    let recs_per_sec = if res_ms > 0.0 { records as f64 / (res_ms / 1000.0) } else { 0.0 };

    if as_json {
        let obj = serde_json::json!({
            "mode": "external",
            "records": records,
            "memory_budget_mb": mem_mb,
            "ingest_ms": ingest_ms,
            "resolve_ms": res_ms,
            "records_per_sec": recs_per_sec,
            "candidate_pairs": res.blocking_stats.total_pairs_emitted,
            "scored_kept": res.scored_pairs.len(),
            "clusters": res.clusters.cluster_count(),
            "multi_record_clusters": res.clusters.summary.multi_record_clusters,
            "index_bytes": idx_bytes,
            "index_build_ms": idx_build_ms,
            "index_open_header_ms": idx_open_header_ms,
            "query_p50_us": pct(0.50),
            "query_p95_us": pct(0.95),
            "query_p99_us": pct(0.99),
        });
        println!("{}", serde_json::to_string_pretty(&obj).unwrap());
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
            "  Clusters:        {} total ({} multi-record, max={})",
            res.clusters.cluster_count(),
            res.clusters.summary.multi_record_clusters,
            res.clusters.summary.max_cluster_size
        );
        if !skip_index {
            println!(
                "  RMATCH01 index:  {:.2} MiB (streaming build={idx_build_ms:.1} ms, HeaderOnly open={idx_open_header_ms:.3} ms)",
                idx_bytes as f64 / (1024.0 * 1024.0)
            );
            println!(
                "  Online match:    p50={:.1} µs  p95={:.1} µs  p99={:.1} µs ({queries} grouped queries)",
                pct(0.50),
                pct(0.95),
                pct(0.99)
            );
        }
    }
    Ok(())
}
