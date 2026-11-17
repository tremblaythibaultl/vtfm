//! Command-line tools of zktfm: `check-export`, `check-model`, `bench`, `prove-toy`,
//! `commit-params`, `prove-online`, `prove-prep` and `prove-offline`, the last five under
//! the trivial commitment or WHIR (`--pcs`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Context;
use clap::{Parser, Subcommand};
use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use zktfm::gkr::toy::{Toy, ToyDims};
use zktfm::gkr::{self, CommitPolicy, CostSheet};
use zktfm::logup::{self, Grouping, LogupShape, LookupShape, Table};
use zktfm::model::export::{default_export_dir, run_files};
use zktfm::model::tensor::{signed_bits, unsigned_bits};
use zktfm::model::{Params, Run, SiteStats, check_one_shot, check_rows, check_run};
use zktfm::pcs::{Member, Opened, Pcs, TrivialPcs, WhirPcs};
use zktfm::poly::{EF, F, Layout, Tensor, embed};
use zktfm::sumcheck::matmul::{self, MatmulShape, Operand, Restricted};
use zktfm::sumcheck::zerocheck::{self, ZeroCheckShape};
use zktfm::sumcheck::{Claim, new_transcript};
use zktfm::tabpfn::chunk::{Chunk, Cut, plan as offline_plan};
use zktfm::tabpfn::chunk_advice::train_dims;
use zktfm::tabpfn::offline::{self, Offline, TrustedTraining};
use zktfm::tabpfn::prep;
use zktfm::tabpfn::{self, Settings};

/// The allocator of the binary, mimalloc under the default feature: the system's
/// returns the large buffers of a proof to the kernel and faults them in again, two
/// thirds of a chunk's system time (`speed.md`).
#[cfg(feature = "mimalloc")]
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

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
    /// Time the sumcheck drivers at 2^n terms: the zero-check of a rescale, the
    /// batched matrix product (its restriction and its sumcheck) and the sumcheck
    /// step alone, in the base field with extension challenges; and LogUp-GKR on
    /// 2^n lookups into the range, a pair and a small table, on a table of 2^n rows
    /// alone, and on 16 sites under the three groupings.
    Bench {
        /// log2 of the sizes, comma-separated.
        #[arg(long, value_delimiter = ',', default_values_t = vec![20u32, 23, 26])]
        sizes: Vec<u32>,
        /// Benchmarks to run among zerocheck, matmul, matmul-sumcheck, logup-range,
        /// logup-pair, logup-small, logup-table, logup-per-table, logup-per-chunk,
        /// logup-per-site; default all.
        #[arg(long, value_delimiter = ',')]
        only: Vec<String>,
        /// Write the table as CSV.
        #[arg(long)]
        csv: Option<PathBuf>,
    },
    /// Prove and verify the toy model of M4, one block of v2 in miniature, and
    /// print the prover's cost per node type and per category.
    ProveToy {
        /// Groups of tokens, each a separate attention.
        #[arg(long, default_value_t = 64)]
        groups: usize,
        /// Tokens per group.
        #[arg(long, default_value_t = 64)]
        tokens: usize,
        #[arg(long, default_value_t = 32)]
        lanes: usize,
        #[arg(long, default_value_t = 64)]
        hidden: usize,
        /// log2 of the entries of the exponential table.
        #[arg(long, default_value_t = 12)]
        exp_bits: u32,
        /// The commit policy: `default` (every quotient committed), `reduced`
        /// (quotients reduced through) or `cut` (the residual stream committed too).
        #[arg(long, default_value = "default")]
        policy: String,
        /// The grouping of the lookups: `per-table`, `per-site` or `per-chunk`.
        #[arg(long, default_value = "per-table")]
        grouping: String,
        #[arg(long, default_value_t = logup::DEFAULT_LIMB_BITS)]
        limb_bits: u32,
        /// Write the cost sheet as CSV, in the columns of `gkr::cost`.
        #[arg(long)]
        csv: Option<PathBuf>,
        /// The commitment: `whir` or `trivial`.
        #[arg(long, default_value = "whir")]
        pcs: String,
    },
    /// Commit to the parameters and the large tables of an export (`com_W`) and
    /// print or write the commitments and their digest. A TACO export (T2), whose
    /// directory holds `params_g.safetensors` and `params_f.safetensors`, gives
    /// `com_Wg` and `com_Wf` under one checkpoint digest.
    CommitParams {
        /// The export directory (default: the v2 exports, or the TACO exports under
        /// `--taco`).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// The TACO exports (T2): `$ZKTFM_EXPORT_DIR_TACO`, else `taco` in the export
        /// directory.
        #[arg(long)]
        taco: bool,
        /// TACO's compression rate in percent, which the checkpoint digest binds
        /// (default: the parameter files').
        #[arg(long)]
        rate: Option<f64>,
        /// TACO's largest shard, which the checkpoint digest binds (default: the
        /// parameter files').
        #[arg(long)]
        n_max: Option<usize>,
        /// Write the commitments as JSON.
        #[arg(long)]
        out: Option<PathBuf>,
        /// The commitment: `whir` or `trivial`.
        #[arg(long, default_value = "whir")]
        pcs: String,
    },
    /// Prove and verify a query: test row `row` of a run against `com_W` and the
    /// cache of its training set (`com_KV`), and print the times, sizes and costs. A
    /// run of a TACO export (T2) is proven against `com_Wf` and the exported cache of
    /// its predictor, of `K_tot` keys, and from its raw row against `com_Sq`.
    ProveOnline {
        /// The export directory (default: the v2 exports, the v2p exports under
        /// `--raw`, or the TACO exports under `--taco`).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// The TACO exports (T2): `$ZKTFM_EXPORT_DIR_TACO`, else `taco` in the export
        /// directory. A directory with `params_f.safetensors` is TACO's in any case.
        #[arg(long)]
        taco: bool,
        /// The run, e.g. `cmc_s0_N128`.
        #[arg(long)]
        run: String,
        #[arg(long, default_value_t = 0)]
        row: usize,
        /// The commit policy: `default`, `reduced` or `cut`.
        #[arg(long, default_value = "default")]
        policy: String,
        /// The grouping of the lookups: `per-table`, `per-site` or `per-chunk`.
        #[arg(long, default_value = "per-table")]
        grouping: String,
        /// The limbs of the range checks, in bits. 18 by default; wider limbs, e.g.
        /// 20 or 22, suit the queries of larger training sets.
        #[arg(long, default_value_t = Settings::QUERY_LIMB_BITS)]
        limb_bits: u32,
        /// Write the cost sheet as CSV, in the columns of `gkr::cost`.
        #[arg(long)]
        csv: Option<PathBuf>,
        /// The commitment: `whir` or `trivial`.
        #[arg(long, default_value = "whir")]
        pcs: String,
        /// Also open `com_KV` alone at this many random points in one opening, for
        /// each count, comma-separated, e.g. `1,16`: the opening of the cache for one
        /// query and for a batch of queries.
        #[arg(long, value_delimiter = ',')]
        cache_openings: Vec<usize>,
        /// Prove this many test rows, from `row` on, in one proof, which opens
        /// `com_W` and `com_KV` once for all of them.
        #[arg(long, default_value_t = 1)]
        batch: usize,
        /// Prove the rows from their raw rows (M9), against the statistics of the
        /// training set under `com_S`; the run must carry its raw rows (the v2p
        /// exports).
        #[arg(long)]
        raw: bool,
        /// Under TACO (T3), the digest of `com_KV` which `verify-offline` returned:
        /// the queries are proven and verified against that cache, and refused if the
        /// run's cache commits to another.
        #[arg(long)]
        trust_com_kv: Option<String>,
        /// With `--raw`, the digest of the statistics which the verifier of the
        /// training set returned: of `com_S` from `prove-prep`, or under TACO of
        /// `com_S_0` from `verify-offline`, from which the verifier derives `com_Sq`
        /// itself. Without it, the export's statistics are trusted as committed.
        #[arg(long)]
        trust_com_s: Option<String>,
    },
    /// Prove and verify the preprocessing of a run (M9): that the model inputs of its
    /// training rows (`com_X`) and its statistics (`com_S`) are those of its raw rows
    /// and labels (`com_R`); print the times, sizes and costs.
    ProvePrep {
        /// The export directory (default: the v2p exports).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// The run, e.g. `cmc_s0_N128`.
        #[arg(long)]
        run: String,
        /// The commitment: `whir` or `trivial`.
        #[arg(long, default_value = "whir")]
        pcs: String,
    },
    /// Prove phase A of a run, `KV = PhaseA(W, X)`, under a cut: commit to the
    /// training rows (`com_X`), run the model once for the cache and the boundaries,
    /// then prove and verify each chunk in turn, or one chunk; print the times, sizes
    /// and costs of each.
    ProveOffline {
        /// The export directory (default: the v2 exports, or the TACO exports under
        /// `--taco`).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// The TACO exports (T3): the one-time phase of a run of one shard, the
        /// preprocessing of the shard, phase A of the compressor, its test rows and
        /// phase A of the predictor under one statement. A directory with
        /// `params_f.safetensors` is TACO's in any case.
        #[arg(long)]
        taco: bool,
        /// The run, e.g. `cmc_s0_N128`.
        #[arg(long)]
        run: String,
        /// The cut: `block` (one proof per block), `column` (the item attention of
        /// each column apart too) or `none` (one proof); under TACO, the compressor's.
        #[arg(long, default_value = "block")]
        cut: String,
        /// Under TACO, the predictor's cut: by default one chunk for `K_tot` ≤ 256
        /// and by blocks above (Decision 9 of `taco.md`).
        #[arg(long)]
        cut_f: Option<String>,
        /// Prove only the chunks of these indices in the cut's order, comma-separated,
        /// e.g. the share of one task of a job array; `--list` prints the chunks.
        #[arg(long, value_delimiter = ',')]
        chunk: Vec<usize>,
        /// Print the chunks of the cut and stop.
        #[arg(long)]
        list: bool,
        /// The commit policy: `default`, `reduced` or `cut`, then `+wide<w>` for the
        /// exponential of the softmax in a wide table at the sites of indices of at
        /// most `w` bits whose pairs fill it.
        #[arg(long, default_value = ONE_TIME_POLICY)]
        policy: String,
        /// The grouping of the lookups: `per-table`, `per-site` or `per-chunk`.
        #[arg(long, default_value = "per-table")]
        grouping: String,
        /// The limbs of the range checks, in bits.
        #[arg(long, default_value_t = Settings::ONE_TIME_LIMB_BITS)]
        limb_bits: u32,
        /// Write one row per chunk as CSV.
        #[arg(long)]
        csv: Option<PathBuf>,
        /// Write the cost sheet of the chunks, summed, as CSV, in the columns of
        /// `gkr::cost`.
        #[arg(long)]
        cost_csv: Option<PathBuf>,
        /// Write the proof of each chunk to `chunk-<index>.json` in this directory,
        /// with the statement it is proven against, for `verify-offline`; the
        /// chunks of one cut may be proven by as many processes (`--chunk`).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Make the pass of phase A and the commitments, write the statement and the
        /// values of the cache and of the boundaries to this directory, and stop: what
        /// the processes of `--prepared` share. Under TACO, the statement holds the
        /// preprocessing proof and the commitments of both networks, and the values are
        /// the two caches, `Z` and the boundaries of both cuts.
        #[arg(long, conflicts_with_all = ["prepared", "chunk", "out"])]
        prepare: Option<PathBuf>,
        /// Prove the chunks against the statement `--prepare` wrote to this directory,
        /// without the pass of phase A: the process reads the cache and the boundaries
        /// its chunks read, and commits to those again. Under TACO, without the
        /// preprocessing proof and the passes either: the process remakes `com_X_0` and
        /// `com_S_0` from the run, reads `Z` and the caches and boundaries its chunks
        /// read, and commits to those again.
        #[arg(long)]
        prepared: Option<PathBuf>,
        /// Do not verify each chunk after proving it; `verify-offline` then does.
        #[arg(long)]
        no_verify: bool,
        /// Keep the codeword and the Merkle tree of every stack of the commitment to a
        /// chunk's advice to its opening. By default, on an advice of at least 2^26
        /// entries (`whir::RECOMMIT_MIN`), the prover keeps the roots alone and commits
        /// each stack again when it opens it: the same proofs, the peak of a block
        /// chunk at N = 2048 0.58 of this one's for 2.5% more prover time
        /// (`docs/memory.md`).
        #[arg(long)]
        keep_trees: bool,
        /// The commitment: `whir` or `trivial`.
        #[arg(long, default_value = "whir")]
        pcs: String,
    },
    /// Verify phase A from the chunk proofs `prove-offline --out` wrote, by one
    /// process or several: they must share one statement and cover the cut, each
    /// chunk once, against `com_W` and `com_X` remade from the export.
    VerifyOffline {
        /// The export directory (default: the v2 exports, or the TACO exports under
        /// `--taco`).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// The TACO exports (T3); a directory with `params_f.safetensors` is TACO's in
        /// any case.
        #[arg(long)]
        taco: bool,
        /// The run, e.g. `cmc_s0_N128`.
        #[arg(long)]
        run: String,
        /// The directory of the files `chunk-<index>.json`.
        #[arg(long)]
        proofs: PathBuf,
        /// The settings of the provers: `--policy`, `--grouping`, `--limb-bits`, with
        /// the defaults of `prove-offline`.
        #[arg(long, default_value = ONE_TIME_POLICY)]
        policy: String,
        #[arg(long, default_value = "per-table")]
        grouping: String,
        #[arg(long, default_value_t = Settings::ONE_TIME_LIMB_BITS)]
        limb_bits: u32,
        /// The commitment: `whir` or `trivial`.
        #[arg(long, default_value = "whir")]
        pcs: String,
    },
}

/// Run `$f` with the commitment named `$name`.
macro_rules! with_pcs {
    ($name:expr, |$p:ident| $body:expr) => {
        with_pcs!($name, false, |$p| $body)
    };
    // Under WHIR, `recommit` keeps the roots of the advice alone and commits each
    // stack again at its opening (`WhirPcs::recommit`): the same proofs.
    ($name:expr, $recommit:expr, |$p:ident| $body:expr) => {
        match $name.as_str() {
            "trivial" => {
                let $p = &TrivialPcs;
                $body
            }
            "whir" => {
                let $p = &WhirPcs::default().with_recommit($recommit);
                $body
            }
            other => anyhow::bail!("unknown commitment {other}"),
        }
    };
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::CheckExport { dir } => check_export(dir.unwrap_or_else(default_export_dir)),
        Command::CheckModel { dir, run, widths } => {
            check_model(dir.unwrap_or_else(default_export_dir), run, widths)
        }
        Command::Bench { sizes, only, csv } => bench(&sizes, &only, csv),
        Command::ProveToy {
            groups,
            tokens,
            lanes,
            hidden,
            exp_bits,
            policy,
            grouping,
            limb_bits,
            csv,
            pcs,
        } => {
            let dims = ToyDims {
                groups,
                tokens,
                lanes,
                hidden,
                exp_bits,
                seed: 7,
            };
            with_pcs!(pcs, |p| prove_toy(
                p, dims, &policy, &grouping, limb_bits, csv
            ))
        }
        Command::CommitParams {
            dir,
            taco,
            rate,
            n_max,
            out,
            pcs,
        } => {
            let dir = dir.unwrap_or_else(if taco {
                zktfm::model::export::export_dir_taco
            } else {
                zktfm::model::export::export_dir_v2
            });
            if taco || is_taco(&dir) {
                with_pcs!(pcs, |p| commit_taco_params(p, dir, out, rate, n_max))
            } else {
                with_pcs!(pcs, |p| commit_params(p, dir, out))
            }
        }
        Command::ProveOnline {
            dir,
            taco,
            run,
            row,
            policy,
            grouping,
            limb_bits,
            csv,
            pcs,
            cache_openings,
            batch,
            raw,
            trust_com_kv,
            trust_com_s,
        } => {
            let settings = Settings {
                policy: parse_policy(&policy)?,
                limb_bits,
                grouping: parse_grouping(&grouping)?,
            };
            let dir = dir.unwrap_or_else(if taco {
                zktfm::model::export::export_dir_taco
            } else if raw {
                zktfm::model::export::export_dir_v2p
            } else {
                zktfm::model::export::export_dir_v2
            });
            with_pcs!(pcs, |p| prove_online(
                p,
                dir,
                &run,
                row..row + batch,
                &settings,
                csv,
                &cache_openings,
                raw,
                trust_com_kv.as_deref(),
                trust_com_s.as_deref(),
            ))
        }
        Command::ProvePrep { dir, run, pcs } => {
            let dir = dir.unwrap_or_else(zktfm::model::export::export_dir_v2p);
            with_pcs!(pcs, |p| prove_prep(p, dir, &run))
        }
        Command::ProveOffline {
            dir,
            taco,
            run,
            cut,
            cut_f,
            chunk,
            list,
            policy,
            grouping,
            limb_bits,
            csv,
            cost_csv,
            out,
            prepare,
            prepared,
            no_verify,
            keep_trees,
            pcs,
        } => {
            let recommit = !keep_trees;
            let settings = Settings {
                policy: parse_policy(&policy)?,
                limb_bits,
                grouping: parse_grouping(&grouping)?,
            };
            let cut = parse_cut(&cut)?;
            let dir = dir.unwrap_or_else(if taco {
                zktfm::model::export::export_dir_taco
            } else {
                zktfm::model::export::export_dir_v2
            });
            if taco || is_taco(&dir) {
                let cut_f = cut_f.as_deref().map(parse_cut).transpose()?;
                let result = with_pcs!(pcs, recommit, |p| prove_offline_taco(
                    p,
                    dir,
                    &run,
                    (cut, cut_f),
                    chunk,
                    list,
                    &settings,
                    (csv, cost_csv, out.as_deref()),
                    (prepare.as_deref(), prepared.as_deref(), !no_verify),
                ));
                zktfm::profile::stage("drop: the statement, the run and the parameters");
                return result;
            }
            anyhow::ensure!(cut_f.is_none(), "--cut-f is TACO's");
            let result = with_pcs!(pcs, recommit, |p| prove_offline(
                p,
                dir,
                &run,
                cut,
                chunk,
                list,
                &settings,
                (csv, cost_csv, out.as_deref()),
                (prepare.as_deref(), prepared.as_deref(), !no_verify),
            ));
            zktfm::profile::stage("drop: the statement, the run and the parameters");
            result
        }
        Command::VerifyOffline {
            dir,
            taco,
            run,
            proofs,
            policy,
            grouping,
            limb_bits,
            pcs,
        } => {
            let settings = Settings {
                policy: parse_policy(&policy)?,
                limb_bits,
                grouping: parse_grouping(&grouping)?,
            };
            let dir = dir.unwrap_or_else(if taco {
                zktfm::model::export::export_dir_taco
            } else {
                zktfm::model::export::export_dir_v2
            });
            if taco || is_taco(&dir) {
                return with_pcs!(pcs, |p| verify_offline_taco(
                    p, dir, &run, &proofs, &settings
                ));
            }
            with_pcs!(pcs, |p| verify_offline(p, dir, &run, &proofs, &settings))
        }
    }
}

fn parse_cut(cut: &str) -> anyhow::Result<Cut> {
    Ok(match cut {
        "block" => Cut::Block,
        "column" => Cut::Column,
        "none" => Cut::None,
        other => anyhow::bail!("unknown cut {other}"),
    })
}

/// The policy of `prove-offline` and `verify-offline` by default, that of
/// `Settings::one_time`.
const ONE_TIME_POLICY: &str = "reduced+wide26";

/// A commit policy: `default`, `reduced` or `cut`, then `+wide<w>` for the
/// exponential of a softmax in one table over every index of its site, at the sites
/// of indices of at most `w` bits and of at least a quarter as many pairs as the
/// table has rows, e.g. `reduced+wide26`.
fn parse_policy(policy: &str) -> anyhow::Result<CommitPolicy> {
    let (base, wide) = match policy.split_once("+wide") {
        Some((base, w)) => (base, Some(w.parse::<u32>()?)),
        None => (policy, None),
    };
    let base = match base {
        "default" => CommitPolicy::default(),
        "reduced" => CommitPolicy::reduced_quotients(),
        "cut" => CommitPolicy::default().with_cut("stream"),
        other => anyhow::bail!("unknown policy {other}"),
    };
    Ok(match wide {
        Some(w) => base.with_wide_exp(w, zktfm::gkr::WideExp::FILL),
        None => base,
    })
}

fn parse_grouping(grouping: &str) -> anyhow::Result<Grouping> {
    Ok(match grouping {
        "per-table" => Grouping::PerTable,
        "per-site" => Grouping::PerSite,
        "per-chunk" => Grouping::PerChunk,
        other => anyhow::bail!("unknown grouping {other}"),
    })
}

fn commit_params<P: Pcs<F, EF>>(pcs: &P, dir: PathBuf, out: Option<PathBuf>) -> anyhow::Result<()> {
    let start = Instant::now();
    let params = Params::load(&dir.join("params.safetensors"))?;
    let load = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let com_w = tabpfn::commit_params(pcs, &params)?;
    let commit = start.elapsed().as_secs_f64();
    let layouts = com_w.layouts();
    let entries: usize = layouts.values().map(Layout::len).sum();
    println!(
        "com_W of {} ({}) under {}: {} tensors, {entries} padded entries, digest {}",
        params.config_name,
        params.config_hash,
        pcs.name(),
        layouts.len(),
        com_w.hex_digest()
    );
    println!("time: load {load:.3} s, commit {commit:.3} s");
    let start = Instant::now();
    let views = tabpfn::prove_views(pcs, &params, &com_w)?;
    let prove = start.elapsed().as_secs_f64();
    let start = Instant::now();
    tabpfn::ComW::verified(pcs, &params, com_w.commitments(), com_w.digest(), &views)?;
    let verify = start.elapsed().as_secs_f64();
    let bytes: usize = views
        .openings
        .iter()
        .map(|o| pcs.opening_bytes(o))
        .sum::<usize>()
        + 16 * views.values.len();
    println!(
        "views proof, that the whole and the parts commit to the same tensors: prove {prove:.3} s, verify {verify:.3} s, {bytes} B"
    );
    if let Some(path) = out {
        let json = serde_json::json!({
            "config_name": params.config_name,
            "config_hash": params.config_hash,
            "pcs": pcs.name(),
            "digest": com_w.hex_digest(),
            "commitments": com_w.commitments(),
            "tensors": layouts.keys().collect::<Vec<_>>(),
        });
        std::fs::write(&path, serde_json::to_string_pretty(&json)?)
            .with_context(|| format!("writing {}", path.display()))?;
        println!("wrote {}", path.display());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prove_online<P: Pcs<F, EF>>(
    pcs: &P,
    dir: PathBuf,
    name: &str,
    rows: std::ops::Range<usize>,
    settings: &Settings,
    csv: Option<PathBuf>,
    cache_openings: &[usize],
    raw: bool,
    trust_com_kv: Option<&str>,
    trust_com_s: Option<&str>,
) -> anyhow::Result<()> {
    let taco = is_taco(&dir);
    anyhow::ensure!(
        taco || trust_com_kv.is_none(),
        "--trust-com-kv is TACO's (T3)"
    );
    anyhow::ensure!(raw || trust_com_s.is_none(), "--trust-com-s is for --raw");
    let start = Instant::now();
    let (params, run, checkpoint) = if taco {
        // TACO (T2): the predictor's file, and the run of the queries in the layout of
        // a v2 run, its every model input remade from its raw rows first.
        let tp = zktfm::model::TacoParams::load(&dir)?;
        let tr = zktfm::model::TacoRun::load(&dir.join(format!("run_{name}.safetensors")))?;
        tr.check_against(&tp)?;
        let q = tabpfn::taco::check_inputs(&tp, &tr)?;
        let run = tabpfn::taco::query_run(&tr, &q)?;
        // The statistics in the clear which com_S_0 commits to: shard 0's, its target
        // the M9 test target, at the shard's sizes as the one-time verifier derives them.
        let sizes = tabpfn::taco_offline::Sizes::of(
            tabpfn::QueryDims {
                n: tr.dims.N,
                g: tr.dims.G,
            },
            tr.dims.r,
            tr.dims.N_max,
        )?;
        let shard0 = prep::Stats {
            test_target: tr.shards[0].prep.test_target,
            ..q.stats.clone()
        };
        let rate = zktfm::model::taco_export::Defaults {
            r: tr.dims.r,
            n_max: tr.dims.N_max,
        };
        println!(
            "TACO run {name}: N = {}, {} shards, K_tot = {}, r = {}%, N_max = {}; inputs remade from the raw rows in {:.3} s",
            tr.dims.N,
            tr.dims.shards,
            tr.dims.K_tot,
            rate.r,
            rate.n_max,
            start.elapsed().as_secs_f64()
        );
        (tp.f.clone(), run, Some((tp, rate, q, sizes, shard0)))
    } else {
        let params = Params::load(&dir.join("params.safetensors"))?;
        let run = Run::load(&dir.join(format!("run_{name}.safetensors")))?;
        run.check_against(&params)?;
        (params, run, None)
    };
    let start = Instant::now();
    let (com_w, checkpoint) = match checkpoint {
        Some((tp, rate, q, sizes, shard0)) => {
            let c = tabpfn::taco::commit_checkpoint(pcs, &tp, &rate)?;
            let trusted = tabpfn::taco::TrustedCheckpoint::of(&c);
            println!(
                "checkpoint digest {}, com_Wg {}, com_Wf {}",
                hex(&c.digest),
                c.com_wg.hex_digest(),
                c.com_wf.hex_digest()
            );
            (c.com_wf, Some((trusted, q, sizes, shard0)))
        }
        None => (tabpfn::commit_params(pcs, &params)?, None),
    };
    let commit_w = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let cache = tabpfn::cache_tensor(&run.cache_keys, &run.cache_values, run.dims.C)?;
    let com_kv = tabpfn::commit_cache(pcs, cache.clone())?;
    let commit_kv = start.elapsed().as_secs_f64();
    // The cache of the one-time phase (T3): the verifier of queries trusts the digest
    // which the verifier of the one-time phase returned.
    if let Some(want) = trust_com_kv {
        anyhow::ensure!(
            com_kv.hex_digest() == want,
            "the run's cache commits to com_KV {}, not to the proven {want}",
            com_kv.hex_digest()
        );
        println!("com_KV {want}: the cache of the proven one-time phase");
    }
    let mut tp = pcs.transcript(b"zktfm-query");
    let (row, batch) = (rows.start, rows.len());
    let rows: Vec<usize> = rows.collect();
    // The prover's statistics: com_S, committed from the export's statistics, or under
    // TACO com_Sq, those of shard 0 with the target of a query. The verifier below
    // checks com_S, or com_S_0 from which it derives com_Sq, against --trust-com-s.
    let stats = match (raw, &checkpoint) {
        (false, _) => None,
        (true, Some((_, q, _, _))) => Some((
            tabpfn::taco::commit_query_stats(pcs, &run, q)?,
            q.schema.clone(),
        )),
        (true, None) => {
            let schema = prep::Schema::of_run(&params, &run)?;
            let dims = tabpfn::QueryDims {
                n: run.dims.N,
                g: run.dims.G,
            };
            let com_s = prep::commit_stats(pcs, &schema, dims, &prep::Stats::of_run(&run)?)?;
            Some((com_s, schema))
        }
    };
    let (queries, proof, report) = match (&stats, &checkpoint) {
        (_, Some(_)) => tabpfn::taco::prove_queries(
            pcs,
            &params,
            &com_w,
            &com_kv,
            stats.as_ref().map(|(c, _)| c),
            &run,
            &rows,
            settings,
            &mut tp,
        )?,
        (Some((com_s, _)), None) => tabpfn::prove_raw_rows(
            pcs, &params, &com_w, &com_kv, com_s, &run, &rows, settings, &mut tp,
        )?,
        (None, None) => tabpfn::prove_rows(
            pcs, &params, &com_w, &com_kv, &run, &rows, settings, &mut tp,
        )?,
    };
    let trusted = tabpfn::Trusted::of(&com_w, &com_kv)?;
    let start = Instant::now();
    let mut tv = pcs.transcript(b"zktfm-query");
    // The statistics the verifier trusts: com_S, or under TACO com_Sq derived from
    // com_S_0, refused unless the digest is the one --trust-com-s gives.
    let trust = |what: &str, digest: String| -> anyhow::Result<()> {
        match trust_com_s {
            Some(want) => {
                anyhow::ensure!(
                    digest == want,
                    "the run's statistics commit to {what} {digest}, not to the proven {want}"
                );
                println!("{what} {want}: the statistics of the proven training set");
            }
            None => println!("{what} {digest}: the export's statistics, trusted as committed"),
        }
        Ok(())
    };
    let query_stats = match (&stats, &checkpoint) {
        (Some((_, schema)), Some((_, _, sizes, shard0))) => {
            let com_s0 = prep::commit_stats(pcs, schema, sizes.shard, shard0)?;
            trust("com_S_0", com_s0.hex_digest())?;
            let com_s0 = prep::TrustedStats::of(&com_s0, schema.clone());
            Some(tabpfn::taco::TrustedQueryStats::derive(
                pcs,
                &com_s0,
                sizes.shard,
                sizes.k,
                shard0,
            )?)
        }
        (Some((com_s, _)), None) => {
            trust("com_S", com_s.hex_digest())?;
            None
        }
        (None, _) => None,
    };
    match (&stats, &checkpoint) {
        // TACO (T2): one entry point, which binds com_W to the checkpoint first.
        (_, Some((c, _, _, _))) => tabpfn::taco::verify_queries(
            pcs,
            &params,
            c,
            &trusted,
            query_stats.as_ref(),
            &queries,
            settings,
            &proof,
            &mut tv,
        )?,
        (Some((com_s, schema)), None) => {
            let s = prep::TrustedStats::of(com_s, schema.clone());
            tabpfn::verify_raw_rows(
                pcs, &params, &trusted, &s, &queries, settings, &proof, &mut tv,
            )?
        }
        (None, None) => {
            tabpfn::verify_rows(pcs, &params, &trusted, &queries, settings, &proof, &mut tv)?
        }
    }
    let verifier = start.elapsed().as_secs_f64();
    let graph = tabpfn::graph_from(&params, queries[0].dims, raw, settings)?;
    let pairs: usize = batch
        * graph
            .sites
            .iter()
            .filter(|s| s.shape.table().starts_with("exp"))
            .map(|s| s.shape.layout().real_sizes().iter().product::<usize>())
            .sum::<usize>();
    let size = proof.size(pcs);
    let prover = report.prove.as_secs_f64();
    let rows_name = if batch == 1 {
        format!("row {row}")
    } else {
        format!("rows {row} to {} in one proof", row + batch - 1)
    };
    println!(
        "query under {}: {name} {rows_name}{}, N = {}, G = {}, C = {}, {pairs} attention pairs, logits {:?}, policy {}, {:?}, limbs of {}",
        pcs.name(),
        if raw { " from its raw row" } else { "" },
        run.dims.N,
        run.dims.G,
        run.dims.C,
        queries[0].logits.data,
        settings.policy.describe(),
        settings.grouping,
        settings.limb_bits
    );
    println!(
        "graph: {} nodes, {} constraints, {} lookup sites in {} instances, {} openings, {} committed entries",
        graph.nodes.len(),
        graph.constraints.len(),
        graph.sites.len(),
        graph.logup.instances().len(),
        proof.openings.len(),
        report.committed_entries
    );
    println!(
        "time: com_W {commit_w:.3} s and com_KV {commit_kv:.3} s once; graph {:.3} s, advice {:.3} s, limbs and multiplicities {:.3} s, prover {prover:.3} s, verifier {verifier:.3} s",
        report.graph.as_secs_f64(),
        report.advice.as_secs_f64(),
        report.complete.as_secs_f64()
    );
    println!("per pair: prover {:.0} ns", 1e9 * prover / pairs as f64);
    if batch > 1 {
        println!(
            "per query: prover {:.3} s, verifier {:.3} s, proof {} B",
            prover / batch as f64,
            verifier / batch as f64,
            size.total() / batch
        );
    }
    println!(
        "proof: {} steps, messages {} B, commitments {} B, openings {} B, total {} B",
        proof.steps.len(),
        size.messages,
        size.commitments,
        size.openings,
        size.total()
    );
    print_messages(&proof.messages_by_kind());
    if let Some(mb) = peak_rss_mb() {
        println!("peak RSS {mb:.0} MB");
    }
    print_commitment_share(&report.sheet, prover);
    print_sheet("prover, node type", &report.sheet.by_kind());
    print_sheet("prover, category", &report.sheet.by_category());
    if let Some(path) = csv {
        std::fs::write(&path, report.sheet.to_csv())
            .with_context(|| format!("writing {}", path.display()))?;
        println!("\nwrote {}", path.display());
    }
    for &k in cache_openings {
        open_cache(pcs, &com_kv, &cache, k)?;
    }
    Ok(())
}

/// Whether an export directory is TACO's (T2): it holds the predictor's file.
fn is_taco(dir: &Path) -> bool {
    dir.join("params_f.safetensors").exists()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// `com_Wg` and `com_Wf` of a TACO export under one checkpoint digest, at the rate and
/// `N_max` given or the files' defaults, each with its views proof verified.
fn commit_taco_params<P: Pcs<F, EF>>(
    pcs: &P,
    dir: PathBuf,
    out: Option<PathBuf>,
    rate: Option<f64>,
    n_max: Option<usize>,
) -> anyhow::Result<()>
where
    P::Commitment: PartialEq,
{
    let start = Instant::now();
    let params = zktfm::model::TacoParams::load(&dir)?;
    let load = start.elapsed().as_secs_f64();
    let rate = zktfm::model::taco_export::Defaults {
        r: rate.unwrap_or(params.defaults.r),
        n_max: n_max.unwrap_or(params.defaults.n_max),
    };
    let start = Instant::now();
    let c = tabpfn::taco::commit_checkpoint(pcs, &params, &rate)?;
    let commit = start.elapsed().as_secs_f64();
    let t = params.f.taco.as_ref().expect("a TACO part");
    println!(
        "TACO checkpoint {} (sha256 {}...), r = {}%, N_max = {} under {}: digest {}",
        t.checkpoint,
        &t.checkpoint_sha256[..12],
        rate.r,
        rate.n_max,
        pcs.name(),
        hex(&c.digest)
    );
    let mut parts = Vec::new();
    for (name, p, com) in [
        ("com_Wg", &params.g, &c.com_wg),
        ("com_Wf", &params.f, &c.com_wf),
    ] {
        let layouts = com.layouts();
        let entries: usize = layouts.values().map(Layout::len).sum();
        let start = Instant::now();
        let views = tabpfn::prove_views(pcs, p, com)?;
        let prove = start.elapsed().as_secs_f64();
        let start = Instant::now();
        tabpfn::ComW::verified(pcs, p, com.commitments(), com.digest(), &views)?;
        let verify = start.elapsed().as_secs_f64();
        println!(
            "{name} of {} ({}): {} tensors, {entries} padded entries, digest {}; views proof {prove:.3} s, verified in {verify:.3} s",
            p.config_name,
            p.config_hash,
            layouts.len(),
            com.hex_digest()
        );
        parts.push(serde_json::json!({
            "name": name,
            "config_name": p.config_name,
            "config_hash": p.config_hash,
            "digest": com.hex_digest(),
            "commitments": com.commitments(),
            "tensors": layouts.keys().collect::<Vec<_>>(),
        }));
    }
    println!("time: load {load:.3} s, commit both {commit:.3} s");
    if let Some(path) = out {
        let json = serde_json::json!({
            "model": "taco",
            "checkpoint": t.checkpoint,
            "checkpoint_sha256": t.checkpoint_sha256,
            "r": rate.r,
            "n_max": rate.n_max,
            "pcs": pcs.name(),
            "digest": hex(&c.digest),
            "parts": parts,
        });
        std::fs::write(&path, serde_json::to_string_pretty(&json)?)
            .with_context(|| format!("writing {}", path.display()))?;
        println!("wrote {}", path.display());
    }
    Ok(())
}

/// The preprocessing proof of a run: commit to its raw rows, then prove and verify.
fn prove_prep<P: Pcs<F, EF>>(pcs: &P, dir: PathBuf, name: &str) -> anyhow::Result<()> {
    let params = Params::load(&dir.join("params.safetensors"))?;
    let run = Run::load(&dir.join(format!("run_{name}.safetensors")))?;
    run.check_against(&params)?;
    let settings = Settings::default();
    let start = Instant::now();
    let com_r = prep::commit_raw(pcs, &params, &run)?;
    let commit_r = start.elapsed().as_secs_f64();
    let (proof, com, report) = prep::prove(pcs, &params, &com_r, &run, &settings)?;
    let schema = prep::Schema::of_run(&params, &run)?;
    let dims = tabpfn::QueryDims {
        n: run.dims.N,
        g: run.dims.G,
    };
    let trusted = prep::TrustedRaw::of(&com_r, dims, schema);
    let start = Instant::now();
    let accepted = prep::verify(pcs, &params, &trusted, &settings, &proof)?;
    let verifier = start.elapsed().as_secs_f64();
    anyhow::ensure!(accepted.com_x_digest == com.com_x.digest());
    println!(
        "com_S digest {}, which prove-online --raw --trust-com-s takes",
        hex(&accepted.stats.digest)
    );
    let size = prep::proof_size(pcs, &proof);
    let prover = report.prove.as_secs_f64();
    println!(
        "preprocessing under {}: {name}, N = {}, G = {}, {} features, {} nodes, {} committed entries",
        pcs.name(),
        run.dims.N,
        run.dims.G,
        trusted.schema.features(),
        report.nodes,
        report.committed_entries
    );
    println!(
        "time: com_R {commit_r:.3} s once; graph {:.3} s, com_X and com_S {:.3} s, witness {:.3} s, prover {prover:.3} s, verifier {verifier:.3} s",
        report.graph.as_secs_f64(),
        report.commit.as_secs_f64(),
        report.complete.as_secs_f64()
    );
    println!(
        "proof: {} steps, messages {} B, commitments {} B, openings {} B, total {} B",
        proof.proof.steps.len(),
        size.messages,
        size.commitments,
        size.openings,
        size.total()
    );
    if let Some(mb) = peak_rss_mb() {
        println!("peak RSS {mb:.0} MB");
    }
    print_commitment_share(&report.sheet, prover);
    print_sheet("prover, node type", &report.sheet.by_kind());
    Ok(())
}

/// The sumcheck messages of a proof per kind of step.
fn print_messages(kinds: &BTreeMap<&'static str, (usize, usize)>) {
    let parts: Vec<String> = kinds
        .iter()
        .map(|(k, (n, b))| format!("{k} {n} steps {b} B"))
        .collect();
    println!("messages: {}", parts.join(", "));
}

/// The commitments' and openings' share of a prover's time.
fn print_commitment_share(sheet: &CostSheet, prover: f64) {
    let kinds = sheet.by_kind();
    let of = |k: &str| kinds.get(k).map_or(0.0, |c| c.seconds);
    let (commit, open) = (of("commit"), of("open"));
    println!(
        "commitment: commit {commit:.3} s, open {open:.3} s, {:.1}% of the prover",
        100.0 * (commit + open) / prover
    );
}

/// The opening of `com_KV` alone at `k` random points, the claims of `k` queries
/// against one cache, in one opening: its time, its size and its verifier.
fn open_cache<P: Pcs<F, EF>>(
    pcs: &P,
    com_kv: &tabpfn::Commitments<P>,
    cache: &Tensor<F>,
    k: usize,
) -> anyhow::Result<()> {
    let mut rng = SmallRng::seed_from_u64(k as u64);
    let claims: Vec<Claim<EF>> = (0..k)
        .map(|_| {
            let point: Vec<EF> = (0..cache.num_variables())
                .map(|_| EF::from_basis_coefficients_fn(|_| rng.random::<F>()))
                .collect();
            let value = cache.eval(&point);
            Claim::new("cache", point, value)
        })
        .collect();
    let members = vec![Member::new(cache.layout().clone(), true)];
    let known = &com_kv.groups()[0];
    let opened: Vec<Opened<'_, F, EF>> = claims
        .iter()
        .map(|c| Opened {
            member: 0,
            claim: c,
            tensor: cache,
        })
        .collect();
    let start = Instant::now();
    let opening = pcs.open(
        &known.data,
        &members,
        &opened,
        &mut pcs.transcript(b"zktfm-cache"),
    )?;
    let open = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let refs: Vec<(usize, &Claim<EF>)> = claims.iter().map(|c| (0, c)).collect();
    let mut tv = pcs.transcript(b"zktfm-cache");
    pcs.verify(&members, com_kv.commitment(), &refs, &opening, &mut tv)?;
    let verify = start.elapsed().as_secs_f64();
    println!(
        "cache opening at {k} points: open {open:.3} s, verify {verify:.4} s, {} B",
        pcs.opening_bytes(&opening)
    );
    Ok(())
}

/// The proof of a chunk of phase A as `prove-offline --out` writes it: the
/// statement it is proven against, the commitments to the cache and to the
/// boundaries included, then the chunk and its proof.
#[derive(serde::Serialize, serde::Deserialize)]
struct ChunkFile<S, C, B, P> {
    run: S,
    statement: String,
    cut: Cut,
    com_kv: C,
    boundaries: B,
    chunk: Chunk,
    proof: P,
}

/// A chunk file as `verify-offline` reads it.
type ChunkFileOf<P> = ChunkFile<
    String,
    <P as Pcs<F, EF>>::Commitment,
    BTreeMap<String, <P as Pcs<F, EF>>::Commitment>,
    gkr::ProofOf<P>,
>;

/// `verify-offline`: the chunk files of `proofs`, one statement, every chunk of its
/// cut once, accepted by `offline::verify` against `com_W` and `com_X` remade from
/// the export, the commitments the verifier trusts.
fn verify_offline<P: Pcs<F, EF>>(
    pcs: &P,
    dir: PathBuf,
    name: &str,
    proofs: &Path,
    settings: &Settings,
) -> anyhow::Result<()> {
    let params = Params::load(&dir.join("params.safetensors"))?;
    let run = Run::load(&dir.join(format!("run_{name}.safetensors")))?;
    run.check_against(&params)?;
    let dims = train_dims(&run);
    let start = Instant::now();
    let com_w = tabpfn::commit_params(pcs, &params)?;
    let com_x = offline::commit_inputs(pcs, &run)?;
    let trust = start.elapsed().as_secs_f64();
    let trusted = TrustedTraining::of(&com_w, &com_x, dims);

    let start = Instant::now();
    let mut paths: Vec<PathBuf> = std::fs::read_dir(proofs)
        .with_context(|| format!("reading {}", proofs.display()))?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    paths.retain(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("chunk-") && n.ends_with(".json"))
    });
    paths.sort();
    let mut files: Vec<ChunkFileOf<P>> = Vec::with_capacity(paths.len());
    let mut bytes = 0;
    for path in &paths {
        let text = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        bytes += text.len();
        let file: ChunkFileOf<P> =
            serde_json::from_slice(&text).with_context(|| format!("parsing {}", path.display()))?;
        files.push(file);
    }
    let read = start.elapsed().as_secs_f64();
    let Some(first) = files.first() else {
        anyhow::bail!("no chunk-*.json in {}", proofs.display());
    };
    let (cut, com_kv, boundaries) = (first.cut, first.com_kv.clone(), first.boundaries.clone());
    for (path, f) in paths.iter().zip(&files) {
        if f.run != name
            || f.statement != first.statement
            || f.cut != cut
            || f.com_kv != com_kv
            || f.boundaries != boundaries
        {
            anyhow::bail!(
                "{} is proven against another statement than {}",
                path.display(),
                paths[0].display()
            );
        }
    }
    // The chunks in the order of the cut; `offline::verify` refuses a missing one,
    // and a chunk given twice is refused here.
    let mut chunks: Vec<(Chunk, gkr::ProofOf<P>)> = Vec::with_capacity(files.len());
    let mut size = 0;
    for chunk in offline_plan(&params, dims, cut) {
        let mut given = files.iter().filter(|f| f.chunk == chunk);
        if let Some(f) = given.next() {
            if given.next().is_some() {
                anyhow::bail!("{} given twice", chunk.label());
            }
            size += f.proof.size(pcs).total();
            chunks.push((chunk, f.proof.clone()));
        }
    }
    if chunks.len() != files.len() {
        anyhow::bail!("a chunk file of no chunk of the cut by {}", cut.name());
    }
    let proof = offline::OfflineProof {
        cut,
        com_kv,
        boundaries,
        chunks,
    };
    let start = Instant::now();
    let digest = offline::verify(pcs, &params, &trusted, settings, Some(cut), &proof)?;
    let verify = start.elapsed().as_secs_f64();
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    println!(
        "phase A of {name} under {}, cut by {}: {} chunks accepted, statement {}",
        pcs.name(),
        cut.name(),
        proof.chunks.len(),
        first.statement
    );
    println!(
        "com_W and com_X {trust:.3} s, reading {} files of {bytes} B {read:.3} s, verifier {verify:.3} s, proofs {size} B; com_KV digest {hex}",
        paths.len()
    );
    Ok(())
}

const OFFLINE_CSV: &str = "run,cut,chunk,nodes,pairs,committed_entries,graph_s,advice_s,complete_s,prover_s,verifier_s,messages_bytes,commitment_bytes,opening_bytes";

#[allow(clippy::too_many_arguments)]
fn prove_offline<P: Pcs<F, EF>>(
    pcs: &P,
    dir: PathBuf,
    name: &str,
    cut: Cut,
    only: Vec<usize>,
    list: bool,
    settings: &Settings,
    (csv, cost_csv, out): (Option<PathBuf>, Option<PathBuf>, Option<&Path>),
    (prepare, prepared, verify): (Option<&Path>, Option<&Path>, bool),
) -> anyhow::Result<()> {
    zktfm::profile::stage("start");
    let params = Params::load(&dir.join("params.safetensors"))?;
    zktfm::profile::stage("load: the parameters");
    let run = Run::load(&dir.join(format!("run_{name}.safetensors")))?;
    run.check_against(&params)?;
    zktfm::profile::stage("load: the run");
    let dims = train_dims(&run);
    let chunks = offline_plan(&params, dims, cut);
    if list {
        for (i, c) in chunks.iter().enumerate() {
            println!("{i} {}", c.label());
        }
        return Ok(());
    }
    let selected: Vec<Chunk> = if only.is_empty() {
        chunks.clone()
    } else {
        only.iter()
            .map(|&i| {
                chunks
                    .get(i)
                    .copied()
                    .with_context(|| format!("chunk {i} of {}", chunks.len()))
            })
            .collect::<anyhow::Result<_>>()?
    };
    let start = Instant::now();
    let com_w = tabpfn::commit_params(pcs, &params)?;
    zktfm::profile!("setup com_w s={:.6}", start.elapsed().as_secs_f64());
    let x0 = Instant::now();
    let com_x = offline::commit_inputs(pcs, &run)?;
    zktfm::profile!("setup com_x s={:.6}", x0.elapsed().as_secs_f64());
    let commit_wx = start.elapsed().as_secs_f64();
    zktfm::profile::stage("com_W and com_X");
    if let Some(dir) = prepare {
        let off = Offline::new(pcs, &params, &com_w, &com_x, &run, cut)?;
        let start = Instant::now();
        off.save(dir, &com_w, &com_x)?;
        zktfm::profile::stage("the statement written");
        println!(
            "prepared {}: {name}, N = {}, cut by {}, com_W and com_X {commit_wx:.3} s, the pass of phase A {:.3} s, com_KV and {} boundaries {:.3} s, written in {:.3} s",
            dir.display(),
            dims.n,
            cut.name(),
            off.pass.as_secs_f64(),
            off.committed.len(),
            off.commit.as_secs_f64(),
            start.elapsed().as_secs_f64()
        );
        println!("statement digest {}", off.hex_statement());
        println!("com_KV digest {}", off.com_kv.hex_digest());
        return Ok(());
    }
    let graphs: Vec<gkr::Graph> = selected
        .iter()
        .map(|&c| offline::chunk_graph(&params, dims, cut, c, settings))
        .collect::<Result<_, _>>()?;
    let read: Vec<&gkr::Graph> = graphs.iter().collect();
    zktfm::profile::stage("the graphs of the chunks");
    let off = match prepared {
        Some(dir) => Offline::load(pcs, &params, &com_w, &com_x, &run, cut, dir, &read)?,
        None => {
            let mut off = Offline::new(pcs, &params, &com_w, &com_x, &run, cut)?;
            off.keep_for(&read);
            off
        }
    };
    drop(graphs);
    zktfm::profile::stage("the boundaries the chunks read kept");
    println!(
        "phase A under {}: {name}, N = {}, G = {}, C = {}, cut by {}, {} chunks, policy {}, {:?}, limbs of {}",
        pcs.name(),
        dims.n,
        dims.g,
        dims.columns(),
        cut.name(),
        chunks.len(),
        settings.policy.describe(),
        settings.grouping,
        settings.limb_bits
    );
    let cache_checked = if off.cache_checked {
        "the cache is the export's"
    } else {
        "the run has no exported cache"
    };
    match prepared {
        Some(dir) => println!(
            "prepared: com_W and com_X {commit_wx:.3} s, the statement of {} read, com_KV and {} of its {} boundaries committed again {:.3} s; {cache_checked}",
            dir.display(),
            off.boundaries.groups().len(),
            off.committed.len(),
            off.commit.as_secs_f64(),
        ),
        None => println!(
            "setup: com_W and com_X {commit_wx:.3} s, the pass of phase A {:.3} s, com_KV and {} boundaries {:.3} s; {cache_checked}",
            off.pass.as_secs_f64(),
            off.committed.len(),
            off.commit.as_secs_f64(),
        ),
    }
    println!("statement digest {}", off.hex_statement());
    println!("com_KV digest {}", off.com_kv.hex_digest());
    let trusted = TrustedTraining::of(&com_w, &com_x, dims);
    let statement = offline::Statement::new(
        pcs,
        &params,
        &trusted,
        cut,
        off.com_kv.commitment(),
        &off.committed,
    )?;
    zktfm::profile::stage("the verifier's statement");
    if let Some(out) = out {
        std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    }
    let mut rows = vec![OFFLINE_CSV.to_string()];
    let mut sheet = CostSheet::default();
    let (mut total_prove, mut total_verify, mut total_pairs, mut total_bytes) = (0.0, 0.0, 0, 0);
    for chunk in selected {
        let (proof, report) =
            offline::prove_chunk(pcs, &params, &com_w, &com_x, &off, &run, chunk, settings)?;
        let start = Instant::now();
        if verify {
            statement.verify_chunk(pcs, &params, settings, chunk, &proof)?;
        }
        let verifier = start.elapsed().as_secs_f64();
        zktfm::profile::stage("verify");
        if let Some(out) = out {
            let index = chunks
                .iter()
                .position(|&c| c == chunk)
                .expect("a chunk of the cut");
            let path = out.join(format!("chunk-{index:02}.json"));
            let file = ChunkFile {
                run: name,
                statement: off.hex_statement(),
                cut,
                com_kv: off.com_kv.commitment(),
                boundaries: &off.committed,
                chunk,
                proof: &proof,
            };
            // In one write: the directory may be on a network file system, where
            // each small write waits.
            std::fs::write(&path, serde_json::to_vec(&file)?)
                .with_context(|| format!("writing {}", path.display()))?;
            println!("wrote {}", path.display());
            zktfm::profile::stage("the proof written");
        }
        let size = proof.size(pcs);
        let prover = report.prove.as_secs_f64();
        println!(
            "{:<14} {:>5} nodes {:>4} constraints {:>4} sites in {:>2} instances {:>11} pairs {:>11} committed  advice {:.3} s  limbs {:.3} s  prover {prover:.3} s  verifier {verifier:.3} s  proof {} B{}",
            chunk.label(),
            report.nodes,
            report.constraints,
            report.sites,
            report.instances,
            report.pairs,
            report.committed_entries,
            report.advice.as_secs_f64(),
            report.complete.as_secs_f64(),
            size.total(),
            if report.pairs > 0 {
                format!("  {:.0} ns per pair", 1e9 * prover / report.pairs as f64)
            } else {
                String::new()
            }
        );
        rows.push(format!(
            "{name},{},{},{},{},{},{:.6},{:.6},{:.6},{prover:.6},{verifier:.6},{},{},{}",
            cut.name(),
            chunk.label(),
            report.nodes,
            report.pairs,
            report.committed_entries,
            report.graph.as_secs_f64(),
            report.advice.as_secs_f64(),
            report.complete.as_secs_f64(),
            size.messages,
            size.commitments,
            size.openings
        ));
        sheet.merge(&report.sheet);
        total_prove += prover;
        total_verify += verifier;
        total_pairs += report.pairs;
        total_bytes += size.total();
    }
    println!(
        "total: prover {total_prove:.3} s, verifier {total_verify:.3} s, {total_pairs} pairs, proofs {total_bytes} B; {}",
        if verify {
            "every chunk verified"
        } else {
            "no chunk verified here"
        }
    );
    print_commitment_share(&sheet, total_prove);
    if let Some(mb) = peak_rss_mb() {
        println!("peak RSS {mb:.0} MB");
    }
    print_sheet("prover, node type", &sheet.by_kind());
    print_sheet("prover, category", &sheet.by_category());
    if let Some(path) = csv {
        std::fs::write(&path, rows.join("\n") + "\n")
            .with_context(|| format!("writing {}", path.display()))?;
        println!("\nwrote {}", path.display());
    }
    if let Some(path) = cost_csv {
        std::fs::write(&path, sheet.to_csv())
            .with_context(|| format!("writing {}", path.display()))?;
        println!("wrote {}", path.display());
    }
    zktfm::profile::stage("the reports");
    Ok(())
}

fn print_sheet(title: &str, rows: &BTreeMap<String, gkr::Cost>) {
    println!(
        "\n{title:<20} {:>9} {:>12} {:>10} {:>10} {:>10} {:>12} {:>10} {:>9}",
        "seconds",
        "terms",
        "restricted",
        "committed",
        "lookups",
        "range limbs",
        "elementwise",
        "share"
    );
    let total: f64 = rows.values().map(|c| c.seconds).sum();
    for (k, c) in rows {
        println!(
            "{k:<20} {:>9.4} {:>12} {:>10} {:>10} {:>10} {:>12} {:>10} {:>8.1}%",
            c.seconds,
            c.sumcheck_terms,
            c.restricted_entries,
            c.committed_entries,
            c.lookups,
            c.range_limbs,
            c.mults_elementwise,
            100.0 * c.seconds / total
        );
    }
}

fn prove_toy<P: Pcs<F, EF>>(
    pcs: &P,
    dims: ToyDims,
    policy: &str,
    grouping: &str,
    limb_bits: u32,
    csv: Option<PathBuf>,
) -> anyhow::Result<()> {
    let policy = parse_policy(policy)?;
    let grouping = parse_grouping(grouping)?;
    let start = Instant::now();
    let toy = Toy::new(dims)?;
    let graph = toy.graph(policy.clone(), limb_bits, grouping)?;
    let setup = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let given = toy.witness(&policy)?;
    let mut sheet = CostSheet::default();
    let witness = gkr::complete(&graph, &given, &mut sheet)?;
    let advice = start.elapsed().as_secs_f64();
    let public = gkr::statement(&graph, pcs, &witness)?;
    let start = Instant::now();
    let (proof, prover_sheet) =
        gkr::prove(&graph, pcs, &witness, &mut pcs.transcript(b"zktfm-toy"))?;
    let prover = start.elapsed().as_secs_f64();
    let start = Instant::now();
    gkr::verify(
        &graph,
        pcs,
        &public,
        &proof,
        &mut pcs.transcript(b"zktfm-toy"),
    )?;
    let verifier = start.elapsed().as_secs_f64();
    let advice_sheet = sheet.clone();
    sheet.merge(&prover_sheet);
    let size = proof.size(pcs);
    let committed: usize = graph
        .nodes
        .iter()
        .filter(|n| n.kind.is_advice())
        .map(|n| n.layout.len())
        .sum();
    println!(
        "toy under {}: {} groups of {} tokens, {} lanes, {} hidden, {} pairs ({} beyond the table of 2^{}), policy {}, {grouping:?}, limbs of {limb_bits}",
        pcs.name(),
        dims.groups,
        dims.tokens,
        dims.lanes,
        dims.hidden,
        dims.pairs(),
        toy.pairs_beyond()?,
        dims.exp_bits,
        policy.describe()
    );
    println!(
        "graph: {} nodes, {} constraints, {} lookup sites in {} instances, {} openings, {} committed entries",
        graph.nodes.len(),
        graph.constraints.len(),
        graph.sites.len(),
        graph.logup.instances().len(),
        proof.openings.len(),
        committed
    );
    println!(
        "time: setup {setup:.3} s, advice {advice:.3} s, prover {prover:.3} s, verifier {verifier:.3} s"
    );
    println!(
        "proof: {} steps, messages {} B, commitments {} B, openings {} B, total {} B",
        proof.steps.len(),
        size.messages,
        size.commitments,
        size.openings,
        size.total()
    );
    if let Some(mb) = peak_rss_mb() {
        println!("peak RSS {mb:.0} MB");
    }
    print_commitment_share(&prover_sheet, prover);
    print_sheet("advice", &advice_sheet.by_kind());
    print_sheet("prover, node type", &prover_sheet.by_kind());
    print_sheet("prover, category", &prover_sheet.by_category());
    if let Some(path) = csv {
        std::fs::write(&path, sheet.to_csv())
            .with_context(|| format!("writing {}", path.display()))?;
        println!("\nwrote {}", path.display());
    }
    Ok(())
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

/// One benchmark run.
struct BenchRow {
    bench: &'static str,
    log_size: u32,
    /// Terms of the sumcheck: hypercube points of the zero-check, (instance, k)
    /// pairs of the matrix product.
    terms: usize,
    /// Entries of A and B the restriction touches, for the matrix product; padded
    /// table rows over the instances, for a lookup.
    entries: usize,
    /// The restriction of the matrix product, the multiplicities of a lookup.
    prep_s: f64,
    /// The time charged per entry: the restriction, or the prover of a table alone.
    entry_s: f64,
    prove_s: f64,
    verify_s: f64,
    /// Extension elements of the proof.
    proof_len: usize,
}

impl BenchRow {
    /// None for the table alone, whose 16 lookups are not what it times.
    fn ns_per_term(&self) -> Option<f64> {
        (self.bench != "logup-table").then(|| self.prove_s * 1e9 / self.terms as f64)
    }

    fn ns_per_entry(&self) -> Option<f64> {
        (self.entry_s > 0.0).then(|| self.entry_s * 1e9 / self.entries as f64)
    }
}

fn ext(rng: &mut SmallRng) -> EF {
    EF::from_basis_coefficients_fn(|_| rng.random::<F>())
}

fn point(rng: &mut SmallRng, n: usize) -> Vec<EF> {
    (0..n).map(|_| ext(rng)).collect()
}

/// Peak resident set size in MB, from `/proc` where there is one.
fn peak_rss_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024.0)
}

/// The zero-check of `acc − 2^12 q − r` on 2^n values.
fn bench_zerocheck(rng: &mut SmallRng, n: u32) -> anyhow::Result<BenchRow> {
    let len = 1usize << n;
    let layout = Layout::new(&[("x", len)])?;
    let q: Vec<F> = (0..len)
        .map(|_| embed(rng.random_range(-(1i64 << 20)..1 << 20)))
        .collect();
    let r: Vec<F> = (0..len)
        .map(|_| embed(rng.random_range(0..1i64 << 12)))
        .collect();
    let acc: Vec<F> = q
        .iter()
        .zip(&r)
        .map(|(&q, &r)| q * F::from_u64(1 << 12) + r)
        .collect();
    let acc = Tensor::new(layout.clone(), acc)?;
    let q = Tensor::new(layout.clone(), q)?;
    let r = Tensor::new(layout.clone(), r)?;
    let shape = ZeroCheckShape::new(
        &layout,
        &[
            ("acc", F::ONE),
            ("q", -F::from_u64(1 << 12)),
            ("r", F::NEG_ONE),
        ],
    )?;
    let mut tp = new_transcript(b"bench");
    let start = Instant::now();
    let (proof, claims) = zerocheck::prove::<F, EF, _>(&shape, &[&acc, &q, &r], &mut tp)?;
    let prove_s = start.elapsed().as_secs_f64();
    let mut tv = new_transcript(b"bench");
    let start = Instant::now();
    let verified = zerocheck::verify(&shape, &proof, &mut tv)?;
    let verify_s = start.elapsed().as_secs_f64();
    anyhow::ensure!(verified == claims, "the verifier returned other claims");
    Ok(BenchRow {
        bench: "zerocheck",
        log_size: n,
        terms: len,
        entries: 0,
        prep_s: 0.0,
        entry_s: 0.0,
        prove_s,
        verify_s,
        proof_len: proof.len(),
    })
}

/// The batched product `A · Bᵀ` of 8 instances with `|A| + |B| = 2^n`: `A` and `B`
/// are `(8, t, k)` with `t · k = 2^(n − 4)`, `k ≥ t`.
fn bench_matmul(rng: &mut SmallRng, n: u32) -> anyhow::Result<BenchRow> {
    let log_t = (n - 4) / 2;
    let log_k = n - 4 - log_t;
    let (t, k) = (1usize << log_t, 1usize << log_k);
    let layout = Layout::new(&[("head", 8), ("t", t), ("k", k)])?;
    let random = |rng: &mut SmallRng| -> Vec<F> {
        (0..8 * t * k)
            .map(|_| embed(rng.random_range(-(1i64 << 20)..1 << 20)))
            .collect()
    };
    let a = Tensor::new(layout.clone(), random(rng))?;
    let b = Tensor::new(layout.rename_axis("t", "m")?, random(rng))?;
    let out = Layout::new(&[("head", 8), ("t", t), ("m", t)])?;
    let shape = MatmulShape::new(
        a.layout(),
        Operand::new("A", Some("head"), "t", "k"),
        b.layout(),
        Operand::new("B", Some("head"), "m", "k"),
        &out,
    )?;
    let p = point(rng, out.num_variables());
    let placeholder = Claim::new("C", p.clone(), EF::ZERO);
    let start = Instant::now();
    let restricted = matmul::restrict(&shape, &a, &b, &placeholder)?;
    let restrict_s = start.elapsed().as_secs_f64();
    let claim = Claim::new("C", p, restricted.sum());
    let terms = restricted.a.len();
    let mut tp = new_transcript(b"bench");
    let start = Instant::now();
    let (proof, claims) =
        matmul::prove_restricted::<F, EF, _>(&shape, restricted, &claim, &mut tp)?;
    let prove_s = start.elapsed().as_secs_f64();
    let mut tv = new_transcript(b"bench");
    let start = Instant::now();
    let verified = matmul::verify(&shape, &claim, &proof, &mut tv)?;
    let verify_s = start.elapsed().as_secs_f64();
    anyhow::ensure!(verified == claims, "the verifier returned other claims");
    Ok(BenchRow {
        bench: "matmul",
        log_size: n,
        terms,
        entries: 2 * a.evals().len(),
        prep_s: restrict_s,
        entry_s: restrict_s,
        prove_s,
        verify_s,
        proof_len: proof.len(),
    })
}

/// The sumcheck step of the batched product alone, on restricted tables of
/// 8 instances and 2^(n − 3) contraction entries: 2^n terms.
fn bench_matmul_sumcheck(rng: &mut SmallRng, n: u32) -> anyhow::Result<BenchRow> {
    let k = 1usize << (n - 3);
    let a_layout = Layout::new(&[("head", 8), ("t", 2), ("k", k)])?;
    let b_layout = Layout::new(&[("head", 8), ("m", 2), ("k", k)])?;
    let out = Layout::new(&[("head", 8), ("t", 2), ("m", 2)])?;
    let shape = MatmulShape::new(
        &a_layout,
        Operand::new("A", Some("head"), "t", "k"),
        &b_layout,
        Operand::new("B", Some("head"), "m", "k"),
        &out,
    )?;
    let random = |rng: &mut SmallRng| -> Vec<EF> { (0..8 * k).map(|_| ext(rng)).collect() };
    let restricted = Restricted {
        a: random(rng),
        b: random(rng),
        r_i: point(rng, 3),
        r_t: point(rng, 1),
        r_m: point(rng, 1),
    };
    let mut p = restricted.r_i.clone();
    p.extend(&restricted.r_t);
    p.extend(&restricted.r_m);
    let claim = Claim::new("C", p, restricted.sum());
    let mut tp = new_transcript(b"bench");
    let start = Instant::now();
    let (proof, claims) =
        matmul::prove_restricted::<F, EF, _>(&shape, restricted, &claim, &mut tp)?;
    let prove_s = start.elapsed().as_secs_f64();
    let mut tv = new_transcript(b"bench");
    let start = Instant::now();
    let verified = matmul::verify(&shape, &claim, &proof, &mut tv)?;
    let verify_s = start.elapsed().as_secs_f64();
    anyhow::ensure!(verified == claims, "the verifier returned other claims");
    Ok(BenchRow {
        bench: "matmul-sumcheck",
        log_size: n,
        terms: 8 * k,
        entries: 0,
        prep_s: 0.0,
        entry_s: 0.0,
        prove_s,
        verify_s,
        proof_len: proof.len(),
    })
}

/// `sites` sites of 2^n / sites lookups each into `table`, in four chunks, grouped
/// by `grouping`: random rows of the table, their index and value columns.
fn bench_logup(
    rng: &mut SmallRng,
    bench: &'static str,
    n: u32,
    table: &Table<F>,
    sites: usize,
    grouping: Grouping,
) -> anyhow::Result<BenchRow> {
    let per_site = (1usize << n) / sites;
    let layout = Layout::new(&[("x", per_site)])?;
    let shape = table.shape();
    let index = shape.index_table::<F>();
    let mut lookups = Vec::with_capacity(sites);
    let mut data = Vec::with_capacity(sites);
    for s in 0..sites {
        let rows: Vec<usize> = (0..per_site)
            .map(|_| rng.random_range(0..shape.size()))
            .collect();
        let mut columns = vec![Tensor::new(
            layout.clone(),
            rows.iter().map(|&j| index[j]).collect(),
        )?];
        for c in 0..shape.width() - 1 {
            let col = table.column(c);
            columns.push(Tensor::new(
                layout.clone(),
                rows.iter().map(|&j| col[j]).collect(),
            )?);
        }
        let names: Vec<String> = (0..shape.width()).map(|c| format!("s{s}.c{c}")).collect();
        let cols: Vec<(&str, F)> = names.iter().map(|n| (n.as_str(), F::ONE)).collect();
        lookups.push(
            LookupShape::new(&format!("s{s}"), shape.name(), &layout, &cols)
                .in_chunk(s * 4 / sites),
        );
        data.push(columns);
    }
    let columns: Vec<Vec<&Tensor<F>>> = data.iter().map(|d| d.iter().collect()).collect();
    let logup_shape = LogupShape::new(&[shape], &lookups, grouping)?;
    let start = Instant::now();
    let mult = logup::multiplicities(&logup_shape, &[table], &columns)?;
    let prep_s = start.elapsed().as_secs_f64();
    let mut tp = new_transcript(b"bench");
    let start = Instant::now();
    let (proof, claims) =
        logup::prove::<F, EF, _>(&logup_shape, &[table], &columns, &mult, &mut tp)?;
    let prove_s = start.elapsed().as_secs_f64();
    let mut tv = new_transcript(b"bench");
    let start = Instant::now();
    let verified = logup::verify(&logup_shape, &proof, &mut tv)?;
    let verify_s = start.elapsed().as_secs_f64();
    anyhow::ensure!(verified == claims, "the verifier returned other claims");
    let entries = logup_shape.num_table_rows();
    Ok(BenchRow {
        bench,
        log_size: n,
        terms: logup_shape.num_lookups(),
        entries,
        prep_s,
        entry_s: if bench == "logup-table" { prove_s } else { 0.0 },
        prove_s,
        verify_s,
        proof_len: proof.len(),
    })
}

/// A pair table of 2^20 random 16-bit values.
fn pair_table(rng: &mut SmallRng) -> anyhow::Result<Table<F>> {
    let values: Vec<i64> = (0..1 << 20).map(|_| rng.random_range(0..1 << 16)).collect();
    Ok(Table::new("pair", 1 << 20, 0, &[("out", &values)])?)
}

fn bench(sizes: &[u32], only: &[String], csv: Option<PathBuf>) -> anyhow::Result<()> {
    let threads = rayon::current_num_threads();
    let wanted = |name: &str| only.is_empty() || only.iter().any(|o| o == name);
    let mut rng = SmallRng::seed_from_u64(2);
    let mut rows = Vec::new();
    println!("threads {threads}");
    println!(
        "{:<16} {:>4} {:>12} {:>12} {:>10} {:>10} {:>10} {:>10} {:>12} {:>8} {:>8}",
        "bench",
        "log",
        "terms",
        "entries",
        "prep s",
        "prove s",
        "verify s",
        "ns/term",
        "ns/entry",
        "proof",
        "peak MB"
    );
    for &n in sizes {
        anyhow::ensure!((4..=40).contains(&n), "size 2^{n}");
        for name in [
            "zerocheck",
            "matmul",
            "matmul-sumcheck",
            "logup-range",
            "logup-pair",
            "logup-small",
            "logup-table",
            "logup-per-table",
            "logup-per-chunk",
            "logup-per-site",
        ] {
            if !wanted(name) {
                continue;
            }
            let range = || Table::range(logup::DEFAULT_LIMB_BITS);
            let row = match name {
                "zerocheck" => bench_zerocheck(&mut rng, n)?,
                "matmul" => bench_matmul(&mut rng, n)?,
                "matmul-sumcheck" => bench_matmul_sumcheck(&mut rng, n)?,
                "logup-range" => bench_logup(&mut rng, name, n, &range(), 1, Grouping::PerTable)?,
                "logup-pair" => {
                    let pair = pair_table(&mut rng)?;
                    bench_logup(&mut rng, name, n, &pair, 1, Grouping::PerTable)?
                }
                "logup-small" => {
                    let small = Table::interval("small", 192);
                    bench_logup(&mut rng, name, n, &small, 1, Grouping::PerTable)?
                }
                "logup-table" => {
                    // 16 lookups into a range table of 2^n rows: the table side alone.
                    let table = Table::range(n);
                    let mut row = bench_logup(&mut rng, name, 4, &table, 1, Grouping::PerTable)?;
                    row.log_size = n;
                    row
                }
                "logup-per-table" => {
                    bench_logup(&mut rng, name, n, &range(), 16, Grouping::PerTable)?
                }
                "logup-per-chunk" => {
                    bench_logup(&mut rng, name, n, &range(), 16, Grouping::PerChunk)?
                }
                _ => bench_logup(&mut rng, name, n, &range(), 16, Grouping::PerSite)?,
            };
            let peak = peak_rss_mb().map_or("-".to_string(), |m| format!("{m:.0}"));
            println!(
                "{:<16} {:>4} {:>12} {:>12} {:>10.4} {:>10.4} {:>10.5} {:>10} {:>12} {:>8} {:>8}",
                row.bench,
                row.log_size,
                row.terms,
                row.entries,
                row.prep_s,
                row.prove_s,
                row.verify_s,
                row.ns_per_term()
                    .map_or("-".to_string(), |v| format!("{v:.2}")),
                row.ns_per_entry()
                    .map_or("-".to_string(), |v| format!("{v:.2}")),
                row.proof_len,
                peak
            );
            rows.push((row, peak));
        }
    }
    if let Some(path) = csv {
        let mut out = String::from(
            "bench,log_size,terms,entries,prep_s,prove_s,verify_s,ns_per_term,ns_per_entry,proof_len,threads,peak_mb\n",
        );
        for (row, peak) in &rows {
            out.push_str(&format!(
                "{},{},{},{},{:.4},{:.4},{:.5},{},{},{},{},{}\n",
                row.bench,
                row.log_size,
                row.terms,
                row.entries,
                row.prep_s,
                row.prove_s,
                row.verify_s,
                row.ns_per_term()
                    .map_or(String::new(), |v| format!("{v:.2}")),
                row.ns_per_entry()
                    .map_or(String::new(), |v| format!("{v:.2}")),
                row.proof_len,
                threads,
                if peak == "-" {
                    String::new()
                } else {
                    peak.clone()
                }
            ));
        }
        std::fs::write(&path, out)?;
        println!("benchmarks written to {}", path.display());
    }
    Ok(())
}

/// The proof of a chunk of TACO's one-time phase as `prove-offline --taco --out`
/// writes it: the statement it is proven against, i.e. the proof of the statement
/// without its chunks, the preprocessing proof and every commitment included, then
/// the chunk and its proof.
#[derive(serde::Serialize, serde::Deserialize)]
struct TacoChunkFile<S, T, C, P> {
    run: S,
    statement: String,
    skeleton: T,
    chunk: C,
    proof: P,
}

type TacoChunkFileOf<P> = TacoChunkFile<
    String,
    tabpfn::taco_offline::OneTimeProofOf<P>,
    tabpfn::taco_offline::TacoChunk,
    gkr::ProofOf<P>,
>;

/// What a verifier of TACO's one-time phase trusts, remade from the export: the
/// checkpoint at the run's rate and `com_R` of the run's raw rows, with the run.
#[allow(clippy::type_complexity)]
fn taco_one_time<P: Pcs<F, EF>>(
    pcs: &P,
    dir: &Path,
    name: &str,
) -> anyhow::Result<(
    zktfm::model::TacoParams,
    zktfm::model::TacoRun,
    tabpfn::taco::Checkpoint<P>,
    tabpfn::Commitments<P>,
    tabpfn::taco_offline::TrustedOneTime<P::Commitment>,
)> {
    let tp = zktfm::model::TacoParams::load(dir)?;
    let tr = zktfm::model::TacoRun::load(&dir.join(format!("run_{name}.safetensors")))?;
    tr.check_against(&tp)?;
    anyhow::ensure!(
        tr.dims.shards == 1,
        "{name} has {} shards, and T3 proves the one-time phase of one",
        tr.dims.shards
    );
    tabpfn::taco::check_inputs(&tp, &tr)?;
    let rate = zktfm::model::taco_export::Defaults {
        r: tr.dims.r,
        n_max: tr.dims.N_max,
    };
    let checkpoint = tabpfn::taco::commit_checkpoint(pcs, &tp, &rate)?;
    let view = tabpfn::taco_offline::shard_run(&tr, 0)?;
    let com_r = prep::commit_raw(pcs, &tp.g, &view)?;
    let schema = prep::Schema::of_run(&tp.g, &view)?;
    let dims = train_dims(&view);
    let trusted = tabpfn::taco_offline::TrustedOneTime::of(&checkpoint, &com_r, dims, schema);
    Ok((tp, tr, checkpoint, com_r, trusted))
}

/// `prove-offline --taco`: the one-time phase of a TACO run of one shard (T3), its
/// statement made once, then each chunk, or the chunks selected, proven and verified
/// in turn.
#[allow(clippy::too_many_arguments)]
fn prove_offline_taco<P: Pcs<F, EF>>(
    pcs: &P,
    dir: PathBuf,
    name: &str,
    (cut_g, cut_f): (Cut, Option<Cut>),
    only: Vec<usize>,
    list: bool,
    settings: &Settings,
    (csv, cost_csv, out): (Option<PathBuf>, Option<PathBuf>, Option<&Path>),
    (prepare, prepared, verify): (Option<&Path>, Option<&Path>, bool),
) -> anyhow::Result<()> {
    use tabpfn::chunk::Net;
    use tabpfn::taco_offline::{self as one_time, Cuts, OneTime, OneTimeStatement};
    zktfm::profile::stage("start");
    let start = Instant::now();
    let (tp, tr, checkpoint, com_r, trusted) = taco_one_time(pcs, &dir, name)?;
    let setup = start.elapsed().as_secs_f64();
    zktfm::profile::stage("load: the checkpoint, com_R and the run");
    let cuts = Cuts {
        g: cut_g,
        f: cut_f.unwrap_or_else(|| one_time::predictor_cut(tr.dims.K_tot)),
    };
    let sizes = one_time::Sizes::of(trusted.raw.dims, tr.dims.r, tr.dims.N_max)?;
    let chunks = one_time::chunks(&tp, sizes, cuts);
    if list {
        for (i, c) in chunks.iter().enumerate() {
            println!("{i} {}", c.label());
        }
        return Ok(());
    }
    let selected: Vec<one_time::TacoChunk> = if only.is_empty() {
        chunks.clone()
    } else {
        only.iter()
            .map(|&i| {
                chunks
                    .get(i)
                    .copied()
                    .with_context(|| format!("chunk {i} of {}", chunks.len()))
            })
            .collect::<anyhow::Result<_>>()?
    };
    let one = match prepared {
        Some(dir) => {
            let graphs: Vec<gkr::Graph> = selected
                .iter()
                .map(|&c| one_time::chunk_graph(&tp, sizes, cuts, c, settings))
                .collect::<Result<_, _>>()?;
            let read: Vec<(Net, &gkr::Graph)> =
                selected.iter().map(|c| c.net).zip(&graphs).collect();
            OneTime::load(pcs, &tp, &checkpoint, &com_r, &tr, cuts, dir, &read)?
        }
        None => OneTime::new(pcs, &tp, &checkpoint, &com_r, &tr, cuts, settings)?,
    };
    zktfm::profile::stage(if prepared.is_some() {
        "the statement read, what the chunks read committed again"
    } else {
        "the statement: the preprocessing, the passes and the commitments"
    });
    if let Some(dir) = prepare {
        let start = Instant::now();
        one.save(dir, &checkpoint, &com_r)?;
        zktfm::profile::stage("the statement written");
        let r = one.prep_report.as_ref().expect("the statement made here");
        println!(
            "prepared {}: {name}, N = {}, K = {}, compressor cut by {}, predictor by {}, {} chunks; setup {setup:.3} s, preprocessing proof (M9) {:.3} s, the passes {:.3} s, the commitments {:.3} s, written in {:.3} s",
            dir.display(),
            sizes.shard.n,
            sizes.k,
            cuts.g.name(),
            cuts.f.name(),
            chunks.len(),
            r.prove.as_secs_f64(),
            one.pass.as_secs_f64(),
            one.commit.as_secs_f64(),
            start.elapsed().as_secs_f64()
        );
        println!("statement digest {}", one.hex_statement());
        println!("com_KV digest {}", one.com_kv.hex_digest());
        if let Some(mb) = peak_rss_mb() {
            println!("peak RSS {mb:.0} MB");
        }
        return Ok(());
    }
    println!(
        "TACO one-time phase under {}: {name}, N = {}, G = {}, C = {}, r = {}%, N_max = {}, one shard of K = {}, compressor cut by {}, predictor by {}, {} chunks, policy {}, {:?}, limbs of {}",
        pcs.name(),
        sizes.shard.n,
        sizes.shard.g,
        sizes.shard.columns(),
        tr.dims.r,
        tr.dims.N_max,
        sizes.k,
        cuts.g.name(),
        cuts.f.name(),
        chunks.len(),
        settings.policy.describe(),
        settings.grouping,
        settings.limb_bits
    );
    if let Some(dir) = prepared {
        println!(
            "prepared: checkpoint, com_R and the inputs remade from the raw rows {setup:.3} s; the statement of {} read, com_X_0, com_S_0, Z, {} cache(s) and {} of its {} boundaries committed again {:.3} s",
            dir.display(),
            [&one.com_kvg, &one.com_kv]
                .iter()
                .filter(|c| !c.groups().is_empty())
                .count(),
            one.com_bounds_g.groups().len() + one.com_bounds_f.groups().len(),
            one.published.bounds_g.len() + one.published.bounds_f.len(),
            one.commit.as_secs_f64()
        );
    } else {
        let r = one.prep_report.as_ref().expect("the statement made here");
        println!(
            "setup: checkpoint, com_R and the inputs remade from the raw rows {setup:.3} s; preprocessing proof (M9) {:.3} s, advice {:.3} s, limbs {:.3} s, {} committed; the passes {:.3} s, the commitments {:.3} s",
            r.prove.as_secs_f64(),
            r.advice.as_secs_f64(),
            r.complete.as_secs_f64(),
            r.committed_entries,
            one.pass.as_secs_f64(),
            one.commit.as_secs_f64()
        );
    }
    println!(
        "exported and equal{}: compressor's cache {}, Z {}, context {}, predictor's cache {}",
        if prepared.is_some() {
            " (as prepared)"
        } else {
            ""
        },
        one.exported.compressor_cache,
        one.exported.z,
        one.exported.context,
        one.exported.cache
    );
    println!("statement digest {}", one.hex_statement());
    println!("com_KV digest {}", one.com_kv.hex_digest());
    let skeleton = one.proof_of(Vec::new());
    let start = Instant::now();
    let statement = OneTimeStatement::new(pcs, &tp, &trusted, settings, &skeleton)?;
    println!(
        "the verifier's statement {}, the preprocessing proof accepted in {:.3} s",
        statement.hex_digest(),
        start.elapsed().as_secs_f64()
    );
    anyhow::ensure!(
        statement.hex_digest() == one.hex_statement(),
        "the verifier's statement differs from the prover's"
    );
    zktfm::profile::stage("the verifier's statement");
    if let Some(out) = out {
        std::fs::create_dir_all(out).with_context(|| format!("writing {}", out.display()))?;
    }
    let mut rows = vec![OFFLINE_CSV.to_string()];
    let mut sheet = CostSheet::default();
    let (mut total_prove, mut total_verify, mut total_pairs, mut total_bytes) = (0.0, 0.0, 0, 0);
    for c in selected {
        let (proof, report) = one.prove_chunk(pcs, &tp, &checkpoint, c, settings)?;
        let start = Instant::now();
        if verify {
            statement.verify_chunk(pcs, &tp, settings, c, &proof)?;
        }
        let verifier = start.elapsed().as_secs_f64();
        zktfm::profile::stage("verify");
        let index = chunks.iter().position(|&x| x == c).expect("a chunk");
        if let Some(out) = out {
            let path = out.join(format!("chunk-{index:02}.json"));
            let file = TacoChunkFile {
                run: name,
                statement: one.hex_statement(),
                skeleton: &skeleton,
                chunk: c,
                proof: &proof,
            };
            // In one write, as `prove-offline` of TabPFN v2 writes its chunks.
            std::fs::write(&path, serde_json::to_vec(&file)?)
                .with_context(|| format!("writing {}", path.display()))?;
            println!("wrote {}", path.display());
            zktfm::profile::stage("the proof written");
        }
        let size = proof.size(pcs);
        let prover = report.prove.as_secs_f64();
        println!(
            "{:<14} {:>5} nodes {:>4} constraints {:>4} sites in {:>2} instances {:>11} pairs {:>11} committed  advice {:.3} s  limbs {:.3} s  prover {prover:.3} s  verifier {verifier:.3} s  proof {} B{}",
            c.label(),
            report.nodes,
            report.constraints,
            report.sites,
            report.instances,
            report.pairs,
            report.committed_entries,
            report.advice.as_secs_f64(),
            report.complete.as_secs_f64(),
            size.total(),
            if report.pairs > 0 {
                format!("  {:.0} ns per pair", 1e9 * prover / report.pairs as f64)
            } else {
                String::new()
            }
        );
        rows.push(format!(
            "{name},{}/{},{},{},{},{},{:.6},{:.6},{:.6},{prover:.6},{verifier:.6},{},{},{}",
            cuts.g.name(),
            cuts.f.name(),
            c.label(),
            report.nodes,
            report.pairs,
            report.committed_entries,
            report.graph.as_secs_f64(),
            report.advice.as_secs_f64(),
            report.complete.as_secs_f64(),
            size.messages,
            size.commitments,
            size.openings
        ));
        sheet.merge(&report.sheet);
        total_prove += prover;
        total_verify += verifier;
        total_pairs += report.pairs;
        total_bytes += size.total();
    }
    println!(
        "total: prover {total_prove:.3} s, verifier {total_verify:.3} s, {total_pairs} pairs, proofs {total_bytes} B; {}",
        if verify {
            "every chunk verified"
        } else {
            "no chunk verified here"
        }
    );
    print_commitment_share(&sheet, total_prove);
    if let Some(mb) = peak_rss_mb() {
        println!("peak RSS {mb:.0} MB");
    }
    print_sheet("prover, node type", &sheet.by_kind());
    print_sheet("prover, category", &sheet.by_category());
    if let Some(path) = csv {
        std::fs::write(&path, rows.join("\n") + "\n")
            .with_context(|| format!("writing {}", path.display()))?;
        println!("\nwrote {}", path.display());
    }
    if let Some(path) = cost_csv {
        std::fs::write(&path, sheet.to_csv())
            .with_context(|| format!("writing {}", path.display()))?;
        println!("wrote {}", path.display());
    }
    Ok(())
}

/// `verify-offline --taco`: the chunk files of `proofs`, one statement, every chunk
/// of it once, accepted by `taco_offline::verify` against the checkpoint and `com_R`
/// remade from the export, which the verifier trusts. Prints the digests of `com_KV`
/// and `com_S_0` it returns, which `prove-online --taco --trust-com-kv` and
/// `--raw --trust-com-s` take.
fn verify_offline_taco<P>(
    pcs: &P,
    dir: PathBuf,
    name: &str,
    proofs: &Path,
    settings: &Settings,
) -> anyhow::Result<()>
where
    P: Pcs<F, EF> + Sync,
    P::Commitment: PartialEq + Send + Sync,
    P::Opening: Sync,
{
    let start = Instant::now();
    let (tp, _, _, _, trusted) = taco_one_time(pcs, &dir, name)?;
    let trust = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut paths: Vec<PathBuf> = std::fs::read_dir(proofs)
        .with_context(|| format!("reading {}", proofs.display()))?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    paths.retain(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("chunk-") && n.ends_with(".json"))
    });
    paths.sort();
    let mut files: Vec<TacoChunkFileOf<P>> = Vec::with_capacity(paths.len());
    let mut bytes = 0;
    for path in &paths {
        let text = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        bytes += text.len();
        files.push(
            serde_json::from_slice(&text).with_context(|| format!("parsing {}", path.display()))?,
        );
    }
    let read = start.elapsed().as_secs_f64();
    let Some(first) = files.first() else {
        anyhow::bail!("no chunk-*.json in {}", proofs.display());
    };
    let skeleton_json = serde_json::to_vec(&first.skeleton)?;
    for (path, f) in paths.iter().zip(&files) {
        if f.run != name
            || f.statement != first.statement
            || serde_json::to_vec(&f.skeleton)? != skeleton_json
        {
            anyhow::bail!(
                "{} is proven against another statement than {}",
                path.display(),
                paths[0].display()
            );
        }
    }
    let mut proof = first.skeleton.clone();
    let sizes = tabpfn::taco_offline::Sizes::of(
        trusted.raw.dims,
        trusted.checkpoint.rate.r,
        trusted.checkpoint.rate.n_max,
    )?;
    let mut size = 0;
    for c in tabpfn::taco_offline::chunks(&tp, sizes, proof.cuts) {
        let mut given = files.iter().filter(|f| f.chunk == c);
        if let Some(f) = given.next() {
            anyhow::ensure!(given.next().is_none(), "{} given twice", c.label());
            size += f.proof.size(pcs).total();
            proof.chunks.push((c, f.proof.clone()));
        }
    }
    anyhow::ensure!(
        proof.chunks.len() == files.len(),
        "a chunk file of no chunk of the statement"
    );
    let start = Instant::now();
    let accepted = tabpfn::taco_offline::verify(pcs, &tp, &trusted, settings, None, &proof)?;
    let verify = start.elapsed().as_secs_f64();
    // The digest the verifier recomputed, which the chunks were accepted under; the
    // files' own claim must be it.
    let statement = hex(&accepted.statement);
    anyhow::ensure!(
        statement == first.statement,
        "the chunk files claim the statement {}, and the verifier recomputed {statement}",
        first.statement
    );
    println!(
        "the one-time phase of {name} under {}, compressor cut by {}, predictor by {}: the preprocessing and {} chunks accepted, statement {statement} (recomputed by the verifier)",
        pcs.name(),
        proof.cuts.g.name(),
        proof.cuts.f.name(),
        proof.chunks.len(),
    );
    println!(
        "checkpoint and com_R {trust:.3} s, reading {} files of {bytes} B {read:.3} s, verifier {verify:.3} s, chunk proofs {size} B; com_KV digest {}, com_S_0 digest {}",
        paths.len(),
        hex(&accepted.com_kv_digest),
        hex(&accepted.stats.digest)
    );
    Ok(())
}

#[cfg(test)]
mod defaults {
    use super::*;

    /// The policy `prove-offline` and `verify-offline` default to is that of
    /// `Settings::one_time`.
    #[test]
    fn one_time_policy_is_the_library_s() {
        assert_eq!(
            parse_policy(ONE_TIME_POLICY).unwrap(),
            Settings::one_time().policy
        );
    }
}
