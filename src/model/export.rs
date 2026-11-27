//! The files written by `export_zktfm.py`: `params.safetensors` and one `run_*.safetensors`
//! per run. Both are safetensors files of `i64` tensors with a JSON metadata block.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use safetensors::SafeTensors;
use safetensors::tensor::Dtype;
use serde::Deserialize;
use thiserror::Error;

use super::tensor::IntTensor;

const FORMAT: &str = "zktfm-export-1";
/// The configuration this crate implements; `Params::load` refuses any other. v2 has
/// the deferred arithmetisation of the plan, Section 3.8: the queries and keys at
/// `qk_frac_bits` fractional bits, no score rescale, an exponential table indexed by
/// the input shifted right by `tables.exp_body.shift`, and the softmax division
/// deferred to the attention output.
const CONFIG_NAME: &str = "zktfm-v2";

#[derive(Debug, Error)]
pub enum ExportError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("safetensors: {0}")]
    SafeTensors(#[from] safetensors::SafeTensorError),
    #[error("metadata: {0}")]
    Json(#[from] serde_json::Error),
    #[error("missing metadata key {0}")]
    MissingMeta(String),
    #[error("missing tensor {0}")]
    MissingTensor(String),
    #[error("tensor {0} is not int64")]
    NotInt64(String),
    #[error("unexpected format {0}")]
    Format(String),
    #[error("configuration {0} is not zktfm-v2")]
    Config(String),
    #[error("{0}")]
    Invalid(String),
}

pub(super) type Result<T> = std::result::Result<T, ExportError>;

/// One safetensors file in memory, with typed access to its metadata.
pub(super) struct File {
    bytes: Vec<u8>,
    meta: HashMap<String, String>,
}

impl File {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let (_, metadata) = SafeTensors::read_metadata(&bytes)?;
        let meta = metadata.metadata().clone().unwrap_or_default();
        let file = Self { bytes, meta };
        let format = file.string("format")?;
        if format != FORMAT {
            return Err(ExportError::Format(format.to_string()));
        }
        Ok(file)
    }

    pub(super) fn string(&self, key: &str) -> Result<&str> {
        self.meta
            .get(key)
            .map(String::as_str)
            .ok_or_else(|| ExportError::MissingMeta(key.to_string()))
    }

    pub(super) fn json<T: for<'de> Deserialize<'de>>(&self, key: &str) -> Result<T> {
        Ok(serde_json::from_str(self.string(key)?)?)
    }

    /// The SHA-256 of the whole file, in hexadecimal.
    pub(super) fn sha256(&self) -> String {
        use sha2::{Digest, Sha256};
        Sha256::digest(&self.bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    fn tensors(&self) -> Result<BTreeMap<String, IntTensor>> {
        self.tensors_where(|_| true)
    }

    /// The tensors whose name passes `keep`; the others are neither checked nor
    /// copied.
    pub(super) fn tensors_where(
        &self,
        keep: impl Fn(&str) -> bool,
    ) -> Result<BTreeMap<String, IntTensor>> {
        let st = SafeTensors::deserialize(&self.bytes)?;
        let mut out = BTreeMap::new();
        for (name, view) in st.tensors() {
            if !keep(&name) {
                continue;
            }
            if view.dtype() != Dtype::I64 {
                return Err(ExportError::NotInt64(name));
            }
            let data = view
                .data()
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            out.insert(name, IntTensor::new(view.shape().to_vec(), data));
        }
        Ok(out)
    }
}

pub(super) fn take(tensors: &mut BTreeMap<String, IntTensor>, name: &str) -> Result<IntTensor> {
    tensors
        .remove(name)
        .ok_or_else(|| ExportError::MissingTensor(name.to_string()))
}

// -------------------------------------------------------------------------------------
// parameters
// -------------------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize)]
#[allow(non_snake_case)]
pub struct Arch {
    pub E: usize,
    pub H: usize,
    pub D: usize,
    pub L: usize,
    pub X: usize,
    pub n_out: usize,
    pub features_per_group: usize,
    pub max_groups: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Formats {
    pub stream_frac_bits: u32,
    pub score_frac_bits: u32,
    pub attn_out_frac_bits: u32,
    pub exp_out_frac_bits: u32,
    pub prob_frac_bits: u32,
    pub score_shift: u32,
    pub attend_shift: u32,
    pub rounding: String,
    /// Fractional bits of the queries and keys as they leave their linear layer;
    /// `Params::load` refuses a file without them.
    #[serde(default)]
    pub qk_frac_bits: Option<u32>,
    /// The attention output is `floor(Σ e·v / Σ e)` per output, from the
    /// unnormalised exponentials, instead of a division per (query, key) pair;
    /// `Params::load` refuses a file without it.
    #[serde(default)]
    pub deferred_division: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct LayerNorm {
    pub width: usize,
    pub eps_int: i64,
    pub mantissa_bits: u32,
    pub rsqrt_bits: u32,
    pub rsqrt: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TableMeta {
    pub size: usize,
    #[serde(default)]
    pub bound: Option<i64>,
    /// The table is indexed by the input shifted right by this many bits (7 for the
    /// v2 attention exponential, 0 elsewhere); the dropped bits are a remainder.
    #[serde(default)]
    pub shift: u32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Tables {
    pub exp_body: TableMeta,
    pub exp_head: TableMeta,
    pub gelu: TableMeta,
}

#[derive(Clone, Debug, Deserialize)]
struct LayerMeta {
    #[serde(rename = "in")]
    in_dim: usize,
    out: usize,
    shift: u32,
    weight_bits: u32,
    clamp_bits: u32,
    bias: bool,
    /// Fractional bits of the output; the stream's when absent.
    #[serde(default)]
    out_frac_bits: Option<u32>,
}

/// One linear layer: pre-shifted integer weights `(out, in)`, bias at the accumulator
/// scale, one right shift and the clamp width of the output, which `Params::load`
/// checks against the `<site>:linear` entry of `Params::clamp_bits`, the one the
/// model reads.
#[derive(Clone, Debug)]
pub struct Layer {
    pub weight: IntTensor,
    pub bias: Option<IntTensor>,
    pub shift: u32,
    pub weight_bits: u32,
    pub clamp_bits: u32,
    /// Fractional bits of the output: the stream's, or `qk_frac_bits` for the
    /// queries and keys of v2.
    pub out_frac_bits: u32,
}

/// The public parameters of the v2 semantics.
#[derive(Clone, Debug)]
pub struct Params {
    pub config_name: String,
    pub config_hash: String,
    pub config: serde_json::Value,
    pub checkpoint: String,
    pub checkpoint_sha256: String,
    pub arch: Arch,
    pub formats: Formats,
    pub layernorm: LayerNorm,
    pub tables: Tables,
    pub layers: BTreeMap<String, Layer>,
    /// `(max_groups, E)` on the stream grid.
    pub column_embeddings: IntTensor,
    /// `size + 1` entries: index `min(max - score, size)`, the last entry is 0.
    pub exp_body: Vec<i64>,
    pub exp_head: Vec<i64>,
    /// `2 * bound` entries indexed by `x + bound`.
    pub gelu: Vec<i64>,
    /// Clamp width per `site:op` key: calibrated at the model inputs, the linear
    /// layers and the attention outputs, whose clamp is proven or checked, and the
    /// worst case of their operands at the scores, the sums and the LayerNorm outputs
    /// (`widths`), where the file's width is not read.
    pub clamp_bits: BTreeMap<String, u32>,
    /// The part of a TACO checkpoint the file holds (T2), when its metadata says
    /// `model` = `taco`; `None` for TabPFN v2. The digest of `com_W` binds it.
    pub taco: Option<TacoPart>,
}

/// The part of a TACO checkpoint which a parameter file holds: `g`, the compressor
/// and the MLP, or `f`, the predictor, with the checkpoint's name and SHA-256. The
/// predictor's file has the configuration and the configuration hash of TabPFN v2,
/// so that only these fields tell its `com_W` from that of a TabPFN v2 checkpoint
/// in the label of its digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TacoPart {
    pub part: String,
    pub checkpoint: String,
    pub checkpoint_sha256: String,
}

/// The tables of a parameter file as its metadata lists them: a TACO compressor file
/// has no head exponential, since TACO never applies the compressor's head.
#[derive(Clone, Debug, Deserialize)]
struct TablesMeta {
    exp_body: TableMeta,
    #[serde(default)]
    exp_head: Option<TableMeta>,
    gelu: TableMeta,
}

impl Params {
    pub fn load(path: &Path) -> Result<Self> {
        Self::from_v2_file(File::open(path)?)
    }

    /// The loader of `Params::load` on a file already read.
    pub(super) fn from_v2_file(file: File) -> Result<Self> {
        let config_name = file.string("config_name")?;
        if config_name != CONFIG_NAME {
            return Err(ExportError::Config(config_name.to_string()));
        }
        Self::from_file(file, true)
    }

    /// The parameters of a file whose configuration name the caller has accepted.
    /// Without `head_table`, the file must not have the head exponential, and the
    /// table is left empty: one entry 0 at index 0, so that an output softmax on these
    /// parameters fails on its zero row sum.
    pub(super) fn from_file(file: File, head_table: bool) -> Result<Self> {
        let formats: Formats = file.json("formats")?;
        // The formats of v2 (the v1 semantics were removed): queries and keys of
        // their own format and the deferred division.
        let Some(qk_frac_bits) = formats.qk_frac_bits.filter(|_| formats.deferred_division) else {
            return Err(ExportError::Invalid(
                "formats without the deferred division and the format of the queries and keys"
                    .into(),
            ));
        };
        let mut tensors = file.tensors()?;
        let clamp_bits: BTreeMap<String, u32> = file.json("clamp_bits")?;
        let layer_meta: BTreeMap<String, LayerMeta> = file.json("layers")?;
        let mut layers = BTreeMap::new();
        for (site, m) in layer_meta {
            if clamp_bits.get(&format!("{site}:linear")) != Some(&m.clamp_bits) {
                return Err(ExportError::Invalid(format!(
                    "{site}: layer clamp width {} is not the width of its site",
                    m.clamp_bits
                )));
            }
            let weight = take(&mut tensors, &format!("weight/{site}"))?;
            if weight.shape != [m.out, m.in_dim] {
                return Err(ExportError::Invalid(format!(
                    "{site}: weight shape {:?}",
                    weight.shape
                )));
            }
            let bias = if m.bias {
                Some(take(&mut tensors, &format!("bias/{site}"))?)
            } else {
                None
            };
            if let Some(b) = &bias
                && b.shape != [m.out]
            {
                return Err(ExportError::Invalid(format!(
                    "{site}: bias shape {:?}",
                    b.shape
                )));
            }
            let out_frac_bits = m.out_frac_bits.unwrap_or(formats.stream_frac_bits);
            let query_or_key = site.ends_with(".q") || site.ends_with(".k");
            let expected = if query_or_key {
                qk_frac_bits
            } else {
                formats.stream_frac_bits
            };
            if out_frac_bits != expected {
                return Err(ExportError::Invalid(format!(
                    "{site}: output format of {out_frac_bits} fractional bits, expected {expected}"
                )));
            }
            layers.insert(
                site,
                Layer {
                    weight,
                    bias,
                    shift: m.shift,
                    weight_bits: m.weight_bits,
                    clamp_bits: m.clamp_bits,
                    out_frac_bits,
                },
            );
        }
        let meta: TablesMeta = file.json("tables")?;
        let (exp_head_meta, exp_head) = match (head_table, meta.exp_head) {
            (true, Some(m)) => (m, take(&mut tensors, "table/exp_head")?.data),
            (true, None) => return Err(ExportError::MissingMeta("tables.exp_head".into())),
            (false, None) => (
                TableMeta {
                    size: 0,
                    bound: None,
                    shift: 0,
                },
                vec![0],
            ),
            (false, Some(_)) => {
                return Err(ExportError::Invalid(
                    "a file without a head has no head exponential".into(),
                ));
            }
        };
        let tables = Tables {
            exp_body: meta.exp_body,
            exp_head: exp_head_meta,
            gelu: meta.gelu,
        };
        let exp_body = take(&mut tensors, "table/exp_body")?.data;
        let gelu = take(&mut tensors, "table/gelu")?.data;
        if exp_body.len() != tables.exp_body.size + 1
            || exp_head.len() != tables.exp_head.size + 1
            || gelu.len() != tables.gelu.size
        {
            return Err(ExportError::Invalid("table sizes".into()));
        }
        if tables.gelu.bound.map(|b| 2 * b as usize) != Some(gelu.len()) {
            return Err(ExportError::Invalid(
                "GELU table is not 2 * bound entries".into(),
            ));
        }
        if formats.score_shift != 2 * qk_frac_bits - formats.score_frac_bits {
            return Err(ExportError::Invalid(format!(
                "score shift {} is not 2 · {qk_frac_bits} − {}",
                formats.score_shift, formats.score_frac_bits
            )));
        }
        if tables.exp_head.shift != 0 || tables.gelu.shift != 0 {
            return Err(ExportError::Invalid(
                "the head exponential and GELU tables drop no input bit".into(),
            ));
        }
        let arch: Arch = file.json("arch")?;
        let column_embeddings = take(&mut tensors, "const/column_embeddings")?;
        if column_embeddings.shape != [arch.max_groups, arch.E] {
            return Err(ExportError::Invalid("column embeddings shape".into()));
        }
        if !tensors.is_empty() {
            return Err(ExportError::Invalid(format!(
                "unexpected tensors {:?}",
                tensors.keys().collect::<Vec<_>>()
            )));
        }
        let taco = match file.meta.get("model").map(String::as_str) {
            None => None,
            Some("taco") => Some(TacoPart {
                part: file.string("part")?.to_string(),
                checkpoint: file.string("checkpoint")?.to_string(),
                checkpoint_sha256: file.string("checkpoint_sha256")?.to_string(),
            }),
            Some(other) => return Err(ExportError::Invalid(format!("the model {other}"))),
        };
        let mut params = Self {
            config_name: file.string("config_name")?.to_string(),
            config_hash: file.string("config_hash")?.to_string(),
            config: file.json("config")?,
            checkpoint: file.string("checkpoint")?.to_string(),
            checkpoint_sha256: file.string("checkpoint_sha256")?.to_string(),
            arch,
            formats,
            layernorm: file.json("layernorm")?,
            tables,
            layers,
            column_embeddings,
            exp_body,
            exp_head,
            gelu,
            clamp_bits,
            taco,
        };
        // The scores, the sums and the LayerNorm outputs take the worst case of their
        // operands, not the calibrated width of the file (`widths`).
        super::widths::apply(&mut params, None)?;
        Ok(params)
    }

    pub fn n_values(&self) -> usize {
        self.layers
            .values()
            .map(|l| l.weight.len() + l.bias.as_ref().map_or(0, IntTensor::len))
            .sum::<usize>()
            + self.column_embeddings.len()
            + self.exp_body.len()
            + self.exp_head.len()
            + self.gelu.len()
    }
}

// -------------------------------------------------------------------------------------
// runs
// -------------------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize)]
#[allow(non_snake_case)]
pub struct Dims {
    pub N: usize,
    pub M: usize,
    pub G: usize,
    pub C: usize,
    pub n_classes: usize,
    pub L: usize,
}

/// The schema of the raw rows and the constants of the fixed-point preprocessing
/// which produced a run's model inputs (`qtab.intprep`, M9).
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct PrepMeta {
    /// The exponent of the raw grid of each feature.
    pub exponents: Vec<i64>,
    pub raw_bits: u32,
    pub sigma_bits: u32,
    pub div_shift: u32,
}

/// What a run exported under `--prep int` carries besides its model inputs: the raw
/// rows on their grid, `(rows, G, 2)` with the indicator codes, the training labels
/// and the statistics of the training rows, `(G, 2)` per slot.
#[derive(Clone, Debug)]
pub struct Prep {
    pub meta: PrepMeta,
    pub train_values: IntTensor,
    pub train_codes: IntTensor,
    pub labels: IntTensor,
    pub test_values: IntTensor,
    pub test_codes: IntTensor,
    pub impute: IntTensor,
    pub mean: IntTensor,
    pub squares: IntTensor,
    pub divisor: IntTensor,
    pub test_target: i64,
}

/// One traced operation: site key, shape and SHA-256 of the integer output.
#[derive(Clone, Debug, Deserialize)]
pub struct TraceEntry(pub String, pub Vec<usize>, pub String);

/// The witness of one run: the integer inputs, the cache, the logits and the traces.
#[derive(Clone, Debug)]
pub struct Run {
    pub name: String,
    pub config_hash: String,
    pub dims: Dims,
    pub train_features: IntTensor,
    pub train_targets: IntTensor,
    pub test_features: IntTensor,
    pub test_targets: IntTensor,
    pub column_embeddings: IntTensor,
    pub logits: IntTensor,
    /// Output softmax probabilities, `(M, n_classes)` with 16 fractional bits.
    pub proba: IntTensor,
    pub y_test: IntTensor,
    pub cache_keys: Vec<IntTensor>,
    pub cache_values: Vec<IntTensor>,
    pub trace_a: Vec<TraceEntry>,
    pub trace_b: Vec<TraceEntry>,
    /// The traced tensors, keyed `trace_<phase>/<index>/<site:op>`, when exported.
    pub trace_tensors: BTreeMap<String, IntTensor>,
    /// The raw rows and the statistics, when the model inputs come from them.
    pub prep: Option<Prep>,
}

impl Run {
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let mut tensors = file.tensors()?;
        let dims: Dims = file.json("dims")?;
        let mut cache_keys = Vec::new();
        let mut cache_values = Vec::new();
        // A training set to be proven need not come with its cache, which phase A
        // computes: a run file has every block's cache or none.
        if tensors.contains_key("cache/keys/0") {
            for i in 0..dims.L {
                cache_keys.push(take(&mut tensors, &format!("cache/keys/{i}"))?);
                cache_values.push(take(&mut tensors, &format!("cache/values/{i}"))?);
            }
        }
        let prep = match file.meta.get("prep") {
            None => None,
            Some(_) => Some(Prep {
                meta: file.json("prep")?,
                train_values: take(&mut tensors, "raw/train/values")?,
                train_codes: take(&mut tensors, "raw/train/codes")?,
                labels: take(&mut tensors, "raw/train/labels")?,
                test_values: take(&mut tensors, "raw/test/values")?,
                test_codes: take(&mut tensors, "raw/test/codes")?,
                impute: take(&mut tensors, "prep/impute")?,
                mean: take(&mut tensors, "prep/mean")?,
                squares: take(&mut tensors, "prep/squares")?,
                divisor: take(&mut tensors, "prep/divisor")?,
                test_target: take(&mut tensors, "prep/test_target")?.data[0],
            }),
        };
        let run = Self {
            name: file.string("run")?.to_string(),
            config_hash: file.string("config_hash")?.to_string(),
            train_features: take(&mut tensors, "input/train/features")?,
            train_targets: take(&mut tensors, "input/train/targets")?,
            test_features: take(&mut tensors, "input/test/features")?,
            test_targets: take(&mut tensors, "input/test/targets")?,
            column_embeddings: take(&mut tensors, "input/column_embeddings")?,
            logits: take(&mut tensors, "output/logits")?,
            proba: take(&mut tensors, "output/proba")?,
            y_test: take(&mut tensors, "output/y_test")?,
            cache_keys,
            cache_values,
            trace_a: file.json("trace_a")?,
            trace_b: file.json("trace_b")?,
            trace_tensors: tensors,
            prep,
            dims,
        };
        run.check_shapes()?;
        Ok(run)
    }

    fn check_shapes(&self) -> Result<()> {
        let d = &self.dims;
        let expect = |name: &str, got: &[usize], want: &[usize]| {
            if got != want {
                Err(ExportError::Invalid(format!(
                    "{name}: shape {got:?}, expected {want:?}"
                )))
            } else {
                Ok(())
            }
        };
        expect("train features", &self.train_features.shape, &[d.N, d.G, 4])?;
        expect("train targets", &self.train_targets.shape, &[d.N, 2])?;
        expect("test features", &self.test_features.shape, &[d.M, d.G, 4])?;
        expect("test targets", &self.test_targets.shape, &[d.M, 2])?;
        expect("proba", &self.proba.shape, &[d.M, d.n_classes])?;
        expect("y_test", &self.y_test.shape, &[d.M])?;
        if d.C != d.G + 1 {
            return Err(ExportError::Invalid(format!("C = {} but G = {}", d.C, d.G)));
        }
        if let Some(p) = &self.prep {
            expect("raw train values", &p.train_values.shape, &[d.N, d.G, 2])?;
            expect("raw train codes", &p.train_codes.shape, &[d.N, d.G, 2])?;
            expect("labels", &p.labels.shape, &[d.N])?;
            expect("raw test values", &p.test_values.shape, &[d.M, d.G, 2])?;
            expect("raw test codes", &p.test_codes.shape, &[d.M, d.G, 2])?;
            for (name, t) in [
                ("impute", &p.impute),
                ("mean", &p.mean),
                ("squares", &p.squares),
                ("divisor", &p.divisor),
            ] {
                expect(name, &t.shape, &[d.G, 2])?;
            }
            if p.meta.exponents.len().div_ceil(2) != d.G {
                return Err(ExportError::Invalid(format!(
                    "{} raw features for {} groups",
                    p.meta.exponents.len(),
                    d.G
                )));
            }
        }
        if let Some(stray) = self
            .trace_tensors
            .keys()
            .find(|k| !k.starts_with("trace_a/") && !k.starts_with("trace_b/"))
        {
            return Err(ExportError::Invalid(format!("unexpected tensor {stray}")));
        }
        Ok(())
    }

    /// The run must have been produced with these parameters: same configuration, and
    /// shapes which follow from the architecture.
    pub fn check_against(&self, params: &Params) -> Result<()> {
        let (d, a) = (&self.dims, &params.arch);
        let expect = |name: &str, got: &[usize], want: &[usize]| {
            if got != want {
                Err(ExportError::Invalid(format!(
                    "{name}: shape {got:?}, expected {want:?}"
                )))
            } else {
                Ok(())
            }
        };
        if self.config_hash != params.config_hash {
            return Err(ExportError::Invalid(format!(
                "{}: configuration hash {} differs from the parameters",
                self.name, self.config_hash
            )));
        }
        if d.L != a.L || d.G > a.max_groups || d.n_classes > a.n_out {
            return Err(ExportError::Invalid(format!(
                "{}: dimensions {d:?} do not fit the architecture",
                self.name
            )));
        }
        expect("logits", &self.logits.shape, &[d.M, a.n_out])?;
        expect(
            "column embeddings",
            &self.column_embeddings.shape,
            &[d.G, a.E],
        )?;
        if self.column_embeddings.data[..] != params.column_embeddings.data[..d.G * a.E] {
            return Err(ExportError::Invalid(
                "column embeddings differ from the parameters".into(),
            ));
        }
        for (i, (k, v)) in self.cache_keys.iter().zip(&self.cache_values).enumerate() {
            let columns = if i + 1 == d.L { 1 } else { d.C };
            expect(&format!("cache keys {i}"), &k.shape, &[d.N, columns, a.D])?;
            expect(&format!("cache values {i}"), &v.shape, &[d.N, columns, a.D])?;
        }
        Ok(())
    }

    /// Number of cached integers, `2 * D * N * ((L - 1) * C + 1)` in the notation of the plan.
    pub fn cache_size(&self) -> usize {
        self.cache_keys
            .iter()
            .chain(&self.cache_values)
            .map(IntTensor::len)
            .sum()
    }

    /// Every stored traced tensor must hash to the digest of its entry.
    pub fn check_trace_digests(&self) -> Result<usize> {
        let mut checked = 0;
        for (phase, entries) in [("a", &self.trace_a), ("b", &self.trace_b)] {
            for (index, entry) in entries.iter().enumerate() {
                let key = format!("trace_{phase}/{index:05}/{}", entry.0);
                if let Some(tensor) = self.trace_tensors.get(&key) {
                    if tensor.shape != entry.1 || tensor.digest() != entry.2 {
                        return Err(ExportError::Invalid(format!(
                            "trace digest mismatch at {key}"
                        )));
                    }
                    checked += 1;
                }
            }
        }
        Ok(checked)
    }
}

/// The directory of the exports: `$ZKTFM_EXPORT_DIR`, else `../quantization_experiments/exports`
/// next to the repository.
pub fn default_export_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("ZKTFM_EXPORT_DIR") {
        return dir.into();
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../quantization_experiments/exports")
}

/// The directory of the v2 exports: `$ZKTFM_EXPORT_DIR_V2`, else the `v2`
/// subdirectory of the default export directory.
pub fn export_dir_v2() -> PathBuf {
    if let Ok(dir) = std::env::var("ZKTFM_EXPORT_DIR_V2") {
        return dir.into();
    }
    default_export_dir().join("v2")
}

/// The directory of the v2 exports whose model inputs come from the fixed-point
/// preprocessing, with their raw rows (M9): `$ZKTFM_EXPORT_DIR_V2P`, else the `v2p`
/// subdirectory of the default export directory.
pub fn export_dir_v2p() -> PathBuf {
    if let Ok(dir) = std::env::var("ZKTFM_EXPORT_DIR_V2P") {
        return dir.into();
    }
    default_export_dir().join("v2p")
}

/// The directory of the TACO exports (T0), `params_g.safetensors`,
/// `params_f.safetensors` and the runs: `$ZKTFM_EXPORT_DIR_TACO`, else the
/// `taco_cuda` subdirectory of the default export directory, i.e. the model with the
/// column embeddings TACO draws on CUDA, which are those of its checkpoint. The `taco`
/// subdirectory holds the exports made with the draws of the CPU generator, another
/// model, kept for the record (`docs/bench.md`).
pub fn export_dir_taco() -> PathBuf {
    if let Ok(dir) = std::env::var("ZKTFM_EXPORT_DIR_TACO") {
        return dir.into();
    }
    default_export_dir().join("taco_cuda")
}

/// The run files of an export directory, `run_<name>.safetensors`, as `(name, path)`
/// sorted by name.
pub fn run_files(dir: &Path) -> std::io::Result<Vec<(String, PathBuf)>> {
    let mut runs: Vec<(String, PathBuf)> = std::fs::read_dir(dir)?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter_map(|path| {
            let name = path
                .file_name()?
                .to_str()?
                .strip_prefix("run_")?
                .strip_suffix(".safetensors")?
                .to_string();
            Some((name, path))
        })
        .collect();
    runs.sort();
    Ok(runs)
}
