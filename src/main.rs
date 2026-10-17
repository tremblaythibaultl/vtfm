//! Command-line tools of zktfm. At M1: `check-export` and `check-model`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Context;
use clap::{Parser, Subcommand};
use zktfm::model::export::{default_export_dir, run_files};
use zktfm::model::tensor::{signed_bits, unsigned_bits};
use zktfm::model::{Params, Run, SiteStats, check_one_shot, check_rows, check_run};

#[derive(Parser)]
#[command(name = "zktfm", about = "Proofs of integer TabPFN v2 inference")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Load the parameter and run files of an export directory and check them.
    CheckExport {
        /// Directory of the exports (default: $ZKTFM_EXPORT_DIR or ../quantization_experiments/exports).
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// Run the integer model on exported runs and check it against their traces,
    /// caches, logits and probabilities; report the widest value of every site.
    CheckModel {
        /// Directory of the exports (default: $ZKTFM_EXPORT_DIR or ../quantization_experiments/exports).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Name of a run (`run_<name>.safetensors`), repeatable; default: every run.
        #[arg(long)]
        run: Vec<String>,
        /// Write the table of widest values per site class as CSV.
        #[arg(long)]
        widths: Option<PathBuf>,
    },
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::CheckExport { dir } => check_export(dir.unwrap_or_else(default_export_dir)),
        Command::CheckModel { dir, run, widths } => {
            check_model(dir.unwrap_or_else(default_export_dir), run, widths)
        }
    }
}

/// The run files of a directory, sorted, or the named ones.
fn run_paths(dir: &Path, names: &[String]) -> anyhow::Result<Vec<PathBuf>> {
    if names.is_empty() {
        return Ok(run_files(dir)?.into_iter().map(|(_, path)| path).collect());
    }
    Ok(names
        .iter()
        .map(|n| dir.join(format!("run_{n}.safetensors")))
        .collect())
}

fn check_export(dir: PathBuf) -> anyhow::Result<()> {
    let params = Params::load(&dir.join("params.safetensors"))?;
    println!(
        "params: {} ({}), checkpoint {} sha256 {}..., {} layers, {} values, widest weight {} bits, shifts {}..{}",
        params.config_name,
        params.config_hash,
        params.checkpoint,
        params
            .checkpoint_sha256
            .get(..12)
            .unwrap_or(&params.checkpoint_sha256),
        params.layers.len(),
        params.n_values(),
        params
            .layers
            .values()
            .map(|l| l.weight_bits)
            .max()
            .unwrap_or(0),
        params.layers.values().map(|l| l.shift).min().unwrap_or(0),
        params.layers.values().map(|l| l.shift).max().unwrap_or(0),
    );
    for path in run_paths(&dir, &[])? {
        let run = Run::load(&path)?;
        run.check_against(&params)?;
        let checked = run.check_trace_digests()?;
        println!(
            "run {}: N={} M={} G={} classes={}, cache {} values ({} bits), logits {} bits, {} + {} traced ops, {} tensors stored and verified",
            run.name,
            run.dims.N,
            run.dims.M,
            run.dims.G,
            run.dims.n_classes,
            run.cache_size(),
            run.cache_keys
                .iter()
                .chain(&run.cache_values)
                .map(|t| t.signed_bits())
                .max()
                .unwrap_or(0),
            run.logits.signed_bits(),
            run.trace_a.len(),
            run.trace_b.len(),
            checked,
        );
    }
    Ok(())
}

/// Below this many training rows the one-shot pass and the per-row check are run too.
const CHEAP_N: usize = 128;

fn check_model(dir: PathBuf, names: Vec<String>, widths: Option<PathBuf>) -> anyhow::Result<()> {
    let params = Params::load(&dir.join("params.safetensors"))?;
    let mut stats: BTreeMap<String, SiteStats> = BTreeMap::new();
    for path in run_paths(&dir, &names)? {
        let run = Run::load(&path).with_context(|| path.display().to_string())?;
        check_one(&params, &run, &mut stats)?;
    }
    let table = classes(&stats);
    print_table(&table);
    if let Some(path) = widths {
        write_csv(&path, &table)?;
        println!("widths written to {}", path.display());
    }
    Ok(())
}

fn merge_stats(into: &mut BTreeMap<String, SiteStats>, from: &BTreeMap<String, SiteStats>) {
    for (key, stat) in from {
        into.entry(key.clone()).or_default().merge(stat);
    }
}

fn check_one(
    params: &Params,
    run: &Run,
    stats: &mut BTreeMap<String, SiteStats>,
) -> anyhow::Result<()> {
    let d = &run.dims;
    print!(
        "run {}: N={} M={} C={} classes={}: ",
        run.name, d.N, d.M, d.C, d.n_classes
    );
    let check = check_run(params, run).with_context(|| format!("run {}", run.name))?;
    merge_stats(stats, &check.stats);
    let (a, b) = (&check.phase_a, &check.phase_b);
    print!(
        "phase A {} ops in {:.1?} (digests {:.1?}), phase B {} ops in {:.1?} (digests {:.1?}), cache, logits and proba equal",
        a.ops, a.time, a.digests, b.ops, b.time, b.digests
    );

    if d.N > CHEAP_N {
        println!("; one-shot and per-row checks skipped at N > {CHEAP_N}");
        return Ok(());
    }
    let time_one_shot = check_one_shot(params, run, &check.logits)?;
    let rows: Vec<usize> = if d.M <= 16 {
        (0..d.M).collect()
    } else {
        vec![0, d.M / 2, d.M - 1]
    };
    check_rows(params, run, &check.cache, &check.logits, &rows)?;
    println!(
        "; one-shot equal in {time_one_shot:.1?}; {} test rows alone equal their batch row",
        rows.len()
    );
    Ok(())
}

/// One row of the widths table: a site class, i.e. a site with its block index
/// collapsed, with the widest values over its sites.
struct ClassRow {
    class: String,
    count: usize,
    max_abs: i64,
    bits: u32,
    clamp_min: Option<u32>,
    clamp_max: Option<u32>,
    /// Smallest `clamp − bits` over the sites of the class.
    margin: Option<i64>,
    clips: usize,
    extra: BTreeMap<&'static str, i64>,
}

fn class_of(key: &str) -> String {
    match key.strip_prefix("block") {
        Some(rest) => format!(
            "block*{}",
            rest.trim_start_matches(|c: char| c.is_ascii_digit())
        ),
        None => key.to_string(),
    }
}

fn classes(stats: &BTreeMap<String, SiteStats>) -> Vec<ClassRow> {
    let mut rows: BTreeMap<String, ClassRow> = BTreeMap::new();
    for (key, stat) in stats {
        let row = rows.entry(class_of(key)).or_insert_with(|| ClassRow {
            class: class_of(key),
            count: 0,
            max_abs: 0,
            bits: 0,
            clamp_min: None,
            clamp_max: None,
            margin: None,
            clips: 0,
            extra: BTreeMap::new(),
        });
        row.count += stat.count;
        row.max_abs = row.max_abs.max(stat.max_abs);
        row.bits = row.bits.max(stat.bits());
        row.clips += stat.clips;
        if let Some(c) = stat.clamp_bits {
            row.clamp_min = Some(row.clamp_min.map_or(c, |m| m.min(c)));
            row.clamp_max = Some(row.clamp_max.map_or(c, |m| m.max(c)));
            let margin = c as i64 - stat.bits() as i64;
            row.margin = Some(row.margin.map_or(margin, |m| m.min(margin)));
        }
        for (&name, &value) in &stat.extra {
            let entry = row.extra.entry(name).or_insert(value);
            *entry = if name == "variance_min" {
                (*entry).min(value)
            } else {
                (*entry).max(value)
            };
        }
    }
    rows.into_values().collect()
}

/// The intermediate values of a class in the convention of Table 4 of the semantics
/// note: max − score and the variance as values, the softmax row sum and the sum of
/// squares as unsigned bit lengths, the accumulators and the product as signed bits.
fn extras(row: &ClassRow) -> String {
    row.extra
        .iter()
        .map(|(name, &value)| match *name {
            "neg" | "variance_min" | "variance_max" => format!("{name} {value}"),
            "sum" | "square_sum" => format!("{name} {} bits", unsigned_bits(value)),
            _ => format!("{name} {} bits", signed_bits(value)),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn print_table(table: &[ClassRow]) {
    println!();
    println!(
        "{:<36} {:>12} {:>14} {:>4} {:>7} {:>6} {:>6}  intermediate values",
        "site class", "values", "max |value|", "bits", "clamp", "margin", "clips"
    );
    for row in table {
        let clamp = match (row.clamp_min, row.clamp_max) {
            (Some(a), Some(b)) if a == b => a.to_string(),
            (Some(a), Some(b)) => format!("{a}..{b}"),
            _ => "-".into(),
        };
        println!(
            "{:<36} {:>12} {:>14} {:>4} {:>7} {:>6} {:>6}  {}",
            row.class,
            row.count,
            row.max_abs,
            row.bits,
            clamp,
            row.margin.map_or("-".into(), |m| m.to_string()),
            row.clips,
            extras(row)
        );
    }
}

fn write_csv(path: &Path, table: &[ClassRow]) -> anyhow::Result<()> {
    let names = [
        "acc",
        "neg",
        "sum",
        "square_sum",
        "variance_min",
        "variance_max",
        "product",
    ];
    let mut out = String::from("class,values,max_abs,bits,clamp_min,clamp_max,margin,clips");
    for name in names {
        out.push(',');
        out.push_str(name);
    }
    out.push('\n');
    fn opt<T: ToString>(v: Option<T>) -> String {
        v.map_or(String::new(), |v| v.to_string())
    }
    for row in table {
        out.push_str(&format!(
            "{},{},{},{},{},{},{},{}",
            row.class,
            row.count,
            row.max_abs,
            row.bits,
            opt(row.clamp_min),
            opt(row.clamp_max),
            opt(row.margin),
            row.clips
        ));
        for name in names {
            out.push(',');
            out.push_str(&opt(row.extra.get(name)));
        }
        out.push('\n');
    }
    std::fs::write(path, out)?;
    Ok(())
}
