//! The TACO files written by `export_taco.py` (T0, `docs/taco.md`): the two parameter
//! files `params_g.safetensors` (the compressor g and the MLP) and
//! `params_f.safetensors` (the predictor f), and one `run_*.safetensors` per run, with
//! per shard the compressor's inputs, its cache and `Z`, then the context, the
//! predictor's cache and the query. The format is `zktfm-export-1`, as for TabPFN v2;
//! the per-operation traces of a run are not read.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

use super::export::{ExportError, File, Params, Prep, PrepMeta, Result, take};
use super::tensor::IntTensor;

/// The configuration names of the compressor's file this crate implements:
/// `zktfm-v2` with the queries and keys at 10 fractional bits, the scores at 20 and
/// the exponential table indexed by the score shifted right by 11 (`t0.md`,
/// Decision 9).
const G_CONFIG_NAMES: [&str; 1] = ["taco-qk10"];
/// The sites of the MLP between the compressor and the predictor, in `params_g`.
pub const MLP_IN: &str = "z_to_pred.in";
pub const MLP_OUT: &str = "z_to_pred.out";
/// The GELU and the residual sum of the MLP.
pub const MLP_SITE: &str = "z_to_pred";
pub const MLP_RESIDUAL: &str = "z_to_pred.residual";

fn invalid(message: String) -> ExportError {
    ExportError::Invalid(message)
}

fn expect_shape(name: &str, got: &[usize], want: &[usize]) -> Result<()> {
    if got != want {
        return Err(invalid(format!("{name}: shape {got:?}, expected {want:?}")));
    }
    Ok(())
}

// -------------------------------------------------------------------------------------
// parameters
// -------------------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize)]
struct TacoMeta {
    defaults: Defaults,
    #[serde(default)]
    mlp_hidden: Option<usize>,
}

/// The public parameters of TACO which the parameter files carry as defaults: the
/// compression rate r in percent and the largest shard `N_max`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Defaults {
    pub r: f64,
    pub n_max: usize,
}

/// The two parameter files of a TACO checkpoint.
#[derive(Clone, Debug)]
pub struct TacoParams {
    /// The compressor and the MLP. The compressor's head is never applied: the file
    /// has no head layers and its head exponential is empty.
    pub g: Params,
    /// The predictor, a TabPFN v2 parameter file which `Params::load` reads unchanged.
    pub f: Params,
    pub defaults: Defaults,
    /// The width of the MLP's hidden layer, 384.
    pub mlp_hidden: usize,
    /// The SHA-256 of each file, which every run of these parameters names.
    pub sha256_g: String,
    pub sha256_f: String,
}

/// The `stream` and `gelu` sections of two configurations must agree for the MLP to
/// run on the compressor's file: its linear layers carry their own shifts and clamps,
/// but it reads the file's GELU table and stream format.
fn same_section(a: &serde_json::Value, b: &serde_json::Value, section: &str) -> Result<()> {
    if a[section] != b[section] {
        return Err(invalid(format!(
            "the MLP's {section} differs from the compressor's: {} against {}",
            b[section], a[section]
        )));
    }
    Ok(())
}

impl TacoParams {
    /// `params_g.safetensors` and `params_f.safetensors` of an export directory.
    pub fn load(dir: &Path) -> Result<Self> {
        let file_g = File::open(&dir.join("params_g.safetensors"))?;
        let file_f = File::open(&dir.join("params_f.safetensors"))?;
        for (file, part) in [(&file_g, "g"), (&file_f, "f")] {
            if file.string("model")? != "taco" || file.string("part")? != part {
                return Err(invalid(format!("params_{part} is not part {part} of TACO")));
            }
        }
        let name = file_g.string("config_name")?;
        if !G_CONFIG_NAMES.contains(&name) {
            return Err(invalid(format!(
                "compressor configuration {name} is not one of {G_CONFIG_NAMES:?}"
            )));
        }
        let meta_g: TacoMeta = file_g.json("taco")?;
        let meta_f: TacoMeta = file_f.json("taco")?;
        if meta_g.defaults != meta_f.defaults {
            return Err(invalid("the two files have different defaults".into()));
        }
        let mlp_config: serde_json::Value = file_g.json("config_mlp")?;
        let (sha256_g, sha256_f) = (file_g.sha256(), file_f.sha256());
        let g = Params::from_file(file_g, false)?;
        // The predictor is a TabPFN v2 parameter file: the loader of `Params::load`.
        let mut f = Params::from_v2_file(file_f)?;
        // Both parts of one checkpoint, which the digest of each `com_W` binds.
        let (Some(tg), Some(tf)) = (&g.taco, &f.taco) else {
            return Err(invalid("a TACO file without its part".into()));
        };
        if (&tg.checkpoint, &tg.checkpoint_sha256) != (&tf.checkpoint, &tf.checkpoint_sha256) {
            return Err(invalid(format!(
                "the parts are of two checkpoints, {} and {}",
                tg.checkpoint, tf.checkpoint
            )));
        }
        for section in ["stream", "gelu", "layernorm"] {
            same_section(&g.config, &mlp_config, section)?;
        }
        let (a, b) = (&g.arch, &f.arch);
        if (a.E, a.H, a.D, a.L, a.max_groups) != (b.E, b.H, b.D, b.L, b.max_groups) {
            return Err(invalid(format!(
                "the compressor {a:?} and the predictor {b:?} differ"
            )));
        }
        if g.layers.keys().any(|site| site.starts_with("head.")) {
            return Err(invalid("the compressor's file has head layers".into()));
        }
        let mlp_hidden = meta_g
            .mlp_hidden
            .ok_or_else(|| ExportError::MissingMeta("taco.mlp_hidden".into()))?;
        for (site, shape) in [(MLP_IN, [mlp_hidden, a.E]), (MLP_OUT, [a.E, mlp_hidden])] {
            let layer = g
                .layers
                .get(site)
                .ok_or_else(|| ExportError::MissingTensor(format!("weight/{site}")))?;
            expect_shape(site, &layer.weight.shape, &shape)?;
            if layer.bias.is_none() {
                return Err(invalid(format!("{site} has no bias")));
            }
        }
        let residual = format!("{MLP_RESIDUAL}:add");
        let Some(&context) = g.clamp_bits.get(&residual) else {
            return Err(invalid(format!("no clamp width for {residual}")));
        };
        // Block 0 of the predictor reads the context in the one-time phase and the
        // embedding in a query: its first sum takes the worst case of both.
        super::widths::apply(&mut f, Some(context))?;
        Ok(Self {
            g,
            f,
            defaults: meta_g.defaults,
            mlp_hidden,
            sha256_g,
            sha256_f,
        })
    }
}

// -------------------------------------------------------------------------------------
// runs
// -------------------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize)]
#[allow(non_snake_case)]
pub struct TacoDims {
    pub N: usize,
    pub M: usize,
    pub G: usize,
    pub C: usize,
    pub n_classes: usize,
    pub L: usize,
    /// The compression rate, in percent.
    pub r: f64,
    pub N_max: usize,
    pub K_tot: usize,
    pub shards: usize,
}

/// One shard: its rows `start..end` of the training set, and the K rows it keeps.
#[derive(Clone, Debug, Deserialize)]
#[allow(non_snake_case)]
pub struct ShardMeta {
    pub start: usize,
    pub end: usize,
    pub n: usize,
    pub K: usize,
    /// The exponents of the raw grid of each feature, fitted on the shard (M9).
    pub exponents: Vec<i64>,
}

/// The constants of the fixed-point preprocessing of every shard, and where the
/// statistics of a query come from.
#[derive(Clone, Debug, Deserialize)]
pub struct TacoPrepMeta {
    pub raw_bits: u32,
    pub sigma_bits: u32,
    pub div_shift: u32,
    /// `"shard 0"`: the queries read the statistics of shard 0 (Decision 6 of
    /// `taco.md`).
    pub query_stats: String,
    /// The target of a query row on the grid, `(0, −2^13)`.
    pub query_target: [i64; 2],
}

/// K of a shard of n rows at the rate r in percent, `max(1, ⌈n · r / 100⌉)`, in the
/// floating point of `qtab.taco.keep_count`, of which this is a check of the metadata.
pub fn keep_count(n: usize, r: f64) -> usize {
    ((n as f64 * r / 100.0).ceil() as usize).max(1)
}

/// The inputs and the outputs of the compressor on one shard.
#[derive(Clone, Debug)]
pub struct Shard {
    pub meta: ShardMeta,
    /// The integer model inputs of the shard's n rows, `(n, G, 4)` and `(n, 2)`.
    pub train_features: IntTensor,
    pub train_targets: IntTensor,
    /// Its K test rows: copies of the features of the last K rows, with the target
    /// of a test row of M9, `(2^12 ⌈Σ y / n⌉, −2^13)`.
    pub test_features: IntTensor,
    pub test_targets: IntTensor,
    /// The compressor's column embeddings, `(G, E)`.
    pub column_embeddings: IntTensor,
    /// The raw rows and the statistics of M9 on the shard. Its test rows are the raw
    /// rows of the K kept rows, i.e. the last K of its training rows.
    pub prep: Prep,
    /// Phase A of the compressor: every column of every block, `(n, C, D)`, the keys
    /// at the compressor's 10 fractional bits.
    pub cache_keys: Vec<IntTensor>,
    pub cache_values: Vec<IntTensor>,
    /// The compressor's output on the K test rows, `(K, C, E)`, at 12 fractional bits.
    pub z: IntTensor,
}

/// The witness of one TACO run.
#[derive(Clone, Debug)]
pub struct TacoRun {
    pub name: String,
    /// The TACO variant, `taco-qk10-v2w`.
    pub config_name: String,
    /// The name of the formats of each network, by `compressor`, `mlp`, `predictor`.
    pub config_names: BTreeMap<String, String>,
    /// The hash of the predictor's configuration.
    pub config_hash: String,
    /// The SHA-256 of `params_g` and `params_f`, by `g` and `f`.
    pub params_sha256: BTreeMap<String, String>,
    pub dims: TacoDims,
    pub prep_meta: TacoPrepMeta,
    pub shards: Vec<Shard>,
    /// The MLP on the concatenated `Z`, `(K_tot, C, E)`: the stream of the predictor's
    /// context rows as they enter its block 0.
    pub context: IntTensor,
    /// Phase A of the predictor, as `com_KV` of TabPFN v2: `(K_tot, C, D)` per block,
    /// `(K_tot, 1, D)` in the last.
    pub cache_keys: Vec<IntTensor>,
    pub cache_values: Vec<IntTensor>,
    /// The query rows from the statistics of shard 0, `(M, G, 4)` and `(M, 2)`.
    pub test_features: IntTensor,
    pub test_targets: IntTensor,
    /// The predictor's column embeddings, `(G, E)`.
    pub column_embeddings: IntTensor,
    /// The raw query rows on the grid of shard 0, `(M, G, 2)`.
    pub test_values: IntTensor,
    pub test_codes: IntTensor,
    pub logits: IntTensor,
    /// Output softmax probabilities, `(M, n_classes)` with 16 fractional bits.
    pub proba: IntTensor,
    pub y_test: IntTensor,
}

fn cache(
    tensors: &mut BTreeMap<String, IntTensor>,
    prefix: &str,
    blocks: usize,
) -> Result<(Vec<IntTensor>, Vec<IntTensor>)> {
    let mut keys = Vec::with_capacity(blocks);
    let mut values = Vec::with_capacity(blocks);
    for i in 0..blocks {
        keys.push(take(tensors, &format!("{prefix}cache/keys/{i}"))?);
        values.push(take(tensors, &format!("{prefix}cache/values/{i}"))?);
    }
    Ok((keys, values))
}

impl TacoRun {
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        if file.string("model")? != "taco" {
            return Err(invalid(format!("{} is not a TACO run", path.display())));
        }
        // The traces, which the small case stores in full, are left on disk.
        let mut tensors = file.tensors_where(|name| !name.starts_with("trace_"))?;
        let dims: TacoDims = file.json("dims")?;
        let shard_meta: Vec<ShardMeta> = file.json("shards")?;
        let prep_meta: TacoPrepMeta = file.json("prep")?;
        let mut shards = Vec::with_capacity(shard_meta.len());
        for (j, meta) in shard_meta.into_iter().enumerate() {
            let p = format!("shard/{j}/");
            let t = |tensors: &mut BTreeMap<String, IntTensor>, name: &str| {
                take(tensors, &format!("{p}{name}"))
            };
            let (cache_keys, cache_values) = cache(&mut tensors, &p, dims.L)?;
            let train_values = t(&mut tensors, "raw/train/values")?;
            let train_codes = t(&mut tensors, "raw/train/codes")?;
            let k = meta.K;
            if k > meta.n {
                return Err(invalid(format!("shard {j}: K = {k} of {} rows", meta.n)));
            }
            let prep = Prep {
                meta: PrepMeta {
                    exponents: meta.exponents.clone(),
                    raw_bits: prep_meta.raw_bits,
                    sigma_bits: prep_meta.sigma_bits,
                    div_shift: prep_meta.div_shift,
                },
                test_values: train_values.slice(0, meta.n - k, meta.n),
                test_codes: train_codes.slice(0, meta.n - k, meta.n),
                train_values,
                train_codes,
                labels: t(&mut tensors, "raw/train/labels")?,
                impute: t(&mut tensors, "prep/impute")?,
                mean: t(&mut tensors, "prep/mean")?,
                squares: t(&mut tensors, "prep/squares")?,
                divisor: t(&mut tensors, "prep/divisor")?,
                test_target: t(&mut tensors, "prep/test_target")?.data[0],
            };
            shards.push(Shard {
                train_features: t(&mut tensors, "input/train/features")?,
                train_targets: t(&mut tensors, "input/train/targets")?,
                test_features: t(&mut tensors, "input/test/features")?,
                test_targets: t(&mut tensors, "input/test/targets")?,
                column_embeddings: t(&mut tensors, "input/column_embeddings")?,
                z: t(&mut tensors, "z")?,
                prep,
                cache_keys,
                cache_values,
                meta,
            });
        }
        let (cache_keys, cache_values) = cache(&mut tensors, "", dims.L)?;
        let run = Self {
            name: file.string("run")?.to_string(),
            config_name: file.string("config_name")?.to_string(),
            config_names: file.json("config_names")?,
            config_hash: file.string("config_hash")?.to_string(),
            params_sha256: file.json("params_sha256")?,
            shards,
            context: take(&mut tensors, "context")?,
            cache_keys,
            cache_values,
            test_features: take(&mut tensors, "input/test/features")?,
            test_targets: take(&mut tensors, "input/test/targets")?,
            column_embeddings: take(&mut tensors, "input/column_embeddings")?,
            test_values: take(&mut tensors, "raw/test/values")?,
            test_codes: take(&mut tensors, "raw/test/codes")?,
            logits: take(&mut tensors, "output/logits")?,
            proba: take(&mut tensors, "output/proba")?,
            y_test: take(&mut tensors, "output/y_test")?,
            dims,
            prep_meta,
        };
        if let Some(stray) = tensors.keys().next() {
            return Err(invalid(format!("unexpected tensor {stray}")));
        }
        run.check_shapes()?;
        Ok(run)
    }

    /// The shapes, the shards and the test rows follow from the dimensions.
    fn check_shapes(&self) -> Result<()> {
        let d = &self.dims;
        if d.C != d.G + 1 {
            return Err(invalid(format!("C = {} but G = {}", d.C, d.G)));
        }
        if d.N_max == 0 || d.shards != d.N.div_ceil(d.N_max) || d.shards != self.shards.len() {
            return Err(invalid(format!(
                "{} shards for N = {} and N_max = {}",
                self.shards.len(),
                d.N,
                d.N_max
            )));
        }
        if self.prep_meta.query_stats != "shard 0" {
            return Err(invalid(format!(
                "query statistics from {}, expected shard 0",
                self.prep_meta.query_stats
            )));
        }
        let mut k_tot = 0;
        for (j, s) in self.shards.iter().enumerate() {
            let m = &s.meta;
            // Contiguous shards of N_max rows in order, the last one shorter.
            let (start, end) = (j * d.N_max, ((j + 1) * d.N_max).min(d.N));
            if (m.start, m.end, m.n) != (start, end, end - start) {
                return Err(invalid(format!(
                    "shard {j}: rows {}..{} ({}), expected {start}..{end}",
                    m.start, m.end, m.n
                )));
            }
            if m.K != keep_count(m.n, d.r) {
                return Err(invalid(format!("shard {j}: K = {} at r = {}", m.K, d.r)));
            }
            k_tot += m.K;
            let name = |t: &str| format!("shard {j} {t}");
            expect_shape(
                &name("train features"),
                &s.train_features.shape,
                &[m.n, d.G, 4],
            )?;
            expect_shape(&name("train targets"), &s.train_targets.shape, &[m.n, 2])?;
            expect_shape(
                &name("test features"),
                &s.test_features.shape,
                &[m.K, d.G, 4],
            )?;
            expect_shape(&name("test targets"), &s.test_targets.shape, &[m.K, 2])?;
            if s.test_features != s.train_features.slice(0, m.n - m.K, m.n) {
                return Err(invalid(format!(
                    "shard {j}: the test rows are not the last {} rows",
                    m.K
                )));
            }
            let target = [s.prep.test_target << 12, self.prep_meta.query_target[1]];
            if s.test_targets.data.chunks(2).any(|row| row != target) {
                return Err(invalid(format!(
                    "shard {j}: the test target is not {target:?}"
                )));
            }
            let p = &s.prep;
            expect_shape(&name("raw values"), &p.train_values.shape, &[m.n, d.G, 2])?;
            expect_shape(&name("raw codes"), &p.train_codes.shape, &[m.n, d.G, 2])?;
            expect_shape(&name("labels"), &p.labels.shape, &[m.n])?;
            for (t, x) in [
                ("impute", &p.impute),
                ("mean", &p.mean),
                ("squares", &p.squares),
                ("divisor", &p.divisor),
            ] {
                expect_shape(&name(t), &x.shape, &[d.G, 2])?;
            }
            if m.exponents.len().div_ceil(2) != d.G {
                return Err(invalid(format!(
                    "shard {j}: {} raw features for {} groups",
                    m.exponents.len(),
                    d.G
                )));
            }
            if s.cache_keys.len() != d.L {
                return Err(invalid(format!(
                    "shard {j}: cache of {} blocks",
                    s.cache_keys.len()
                )));
            }
        }
        if k_tot != d.K_tot {
            return Err(invalid(format!(
                "K_tot = {} but the shards keep {k_tot}",
                d.K_tot
            )));
        }
        expect_shape("test features", &self.test_features.shape, &[d.M, d.G, 4])?;
        expect_shape("test targets", &self.test_targets.shape, &[d.M, 2])?;
        expect_shape("raw test values", &self.test_values.shape, &[d.M, d.G, 2])?;
        expect_shape("raw test codes", &self.test_codes.shape, &[d.M, d.G, 2])?;
        if self
            .test_targets
            .data
            .chunks(2)
            .any(|row| row != self.prep_meta.query_target)
        {
            return Err(invalid("a query target is not the metadata's".into()));
        }
        expect_shape("proba", &self.proba.shape, &[d.M, d.n_classes])?;
        expect_shape("y_test", &self.y_test.shape, &[d.M])?;
        Ok(())
    }

    /// The run must have been produced with these parameters: the SHA-256 of both
    /// files, the configurations, and shapes which follow from the architecture.
    pub fn check_against(&self, params: &TacoParams) -> Result<()> {
        let (d, a) = (&self.dims, &params.g.arch);
        for (part, sha) in [("g", &params.sha256_g), ("f", &params.sha256_f)] {
            if self.params_sha256.get(part) != Some(sha) {
                return Err(invalid(format!(
                    "{}: params_{part} is not the file of the run",
                    self.name
                )));
            }
        }
        if self.config_hash != params.f.config_hash {
            return Err(invalid(format!(
                "{}: configuration hash {} differs from the predictor's",
                self.name, self.config_hash
            )));
        }
        for (network, p) in [("compressor", &params.g), ("predictor", &params.f)] {
            if self.config_names.get(network) != Some(&p.config_name) {
                return Err(invalid(format!(
                    "{}: the {network}'s formats are not {}",
                    self.name, p.config_name
                )));
            }
        }
        if d.L != a.L || d.G > a.max_groups || d.n_classes > params.f.arch.n_out {
            return Err(invalid(format!(
                "{}: dimensions {d:?} do not fit the architecture",
                self.name
            )));
        }
        let (e, head_dim) = (a.E, a.D);
        for (j, s) in self.shards.iter().enumerate() {
            let n = s.meta.n;
            expect_shape(&format!("shard {j} z"), &s.z.shape, &[s.meta.K, d.C, e])?;
            expect_shape(
                &format!("shard {j} column embeddings"),
                &s.column_embeddings.shape,
                &[d.G, e],
            )?;
            if s.column_embeddings.data[..] != params.g.column_embeddings.data[..d.G * e] {
                return Err(invalid(format!(
                    "shard {j}: column embeddings differ from the compressor's"
                )));
            }
            for (i, (k, v)) in s.cache_keys.iter().zip(&s.cache_values).enumerate() {
                expect_shape(
                    &format!("shard {j} keys {i}"),
                    &k.shape,
                    &[n, d.C, head_dim],
                )?;
                expect_shape(
                    &format!("shard {j} values {i}"),
                    &v.shape,
                    &[n, d.C, head_dim],
                )?;
            }
        }
        expect_shape("context", &self.context.shape, &[d.K_tot, d.C, e])?;
        expect_shape(
            "column embeddings",
            &self.column_embeddings.shape,
            &[d.G, e],
        )?;
        if self.column_embeddings.data[..] != params.f.column_embeddings.data[..d.G * e] {
            return Err(invalid(
                "column embeddings differ from the predictor's".into(),
            ));
        }
        for (i, (k, v)) in self.cache_keys.iter().zip(&self.cache_values).enumerate() {
            let columns = if i + 1 == d.L { 1 } else { d.C };
            expect_shape(
                &format!("keys {i}"),
                &k.shape,
                &[d.K_tot, columns, head_dim],
            )?;
            expect_shape(
                &format!("values {i}"),
                &v.shape,
                &[d.K_tot, columns, head_dim],
            )?;
        }
        expect_shape("logits", &self.logits.shape, &[d.M, params.f.arch.n_out])?;
        Ok(())
    }

    /// What a query's preprocessing reads under Decision 6 of `taco.md`: the raw rows
    /// and the statistics of shard 0, with the query rows as its test rows and the
    /// target of a query, 0, i.e. the statistics of `com_Sq` (T2). Shard 0's own test
    /// rows carry its `⌈Σ y / n⌉`. `tabpfn::taco::check_inputs` checks these
    /// statistics against the raw rows.
    pub fn query_prep(&self) -> Prep {
        let mut prep = self.shards[0].prep.clone();
        prep.test_values = self.test_values.clone();
        prep.test_codes = self.test_codes.clone();
        prep.test_target = 0;
        prep
    }
}
