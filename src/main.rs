//! Command-line tools of zktfm. At M0 only `check-export` exists.

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use zktfm::model::export::default_export_dir;
use zktfm::model::{Params, Run};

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
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::CheckExport { dir } => check_export(dir.unwrap_or_else(default_export_dir)),
    }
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
    let mut runs: Vec<_> = std::fs::read_dir(&dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with("run_"))
        })
        .collect();
    runs.sort();
    for path in runs {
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
