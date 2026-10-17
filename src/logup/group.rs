//! The grouping of the lookups of a proof into instances (plan, Section 3.9,
//! Table 1c). An instance pays the tree of its table once, so that fewer instances
//! pay fewer tables; more instances keep the multiplicities and the trees of a site
//! or a chunk apart, which a proof cut in chunks needs. The policy is a parameter
//! and the batching code is the same for all three: the instances are proven one
//! after the other in the order of their first site.

use std::collections::BTreeMap;

use p3_challenger::fs::TranscriptField;
use p3_field::{ExtensionField, Field, PrimeField64};
use serde::{Deserialize, Serialize};

use super::instance::{self, InstanceClaims, InstanceProof, InstanceShape, LookupShape};
use super::table::{Table, TableShape};
use super::{LogupError, Reduced, Result};
use crate::poly::Tensor;
use crate::sumcheck::Transcript;

/// How the sites of a proof are grouped into instances.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Grouping {
    /// One instance per table, the default until M8.
    #[default]
    PerTable,
    /// One instance per table and site.
    PerSite,
    /// One instance per table and chunk.
    PerChunk,
}

/// The instances of a proof, and for each the indices of its sites in the list the
/// grouping was given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogupShape<F> {
    instances: Vec<InstanceShape<F>>,
    members: Vec<Vec<usize>>,
}

impl<F: Field> LogupShape<F> {
    /// Group the sites under a policy. Every site names one of the tables.
    pub fn new(
        tables: &[&TableShape],
        lookups: &[LookupShape<F>],
        grouping: Grouping,
    ) -> Result<Self> {
        let mut order: Vec<(String, String)> = Vec::new();
        let mut groups: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
        for (i, l) in lookups.iter().enumerate() {
            let key = match grouping {
                Grouping::PerTable => (l.table().to_string(), String::new()),
                Grouping::PerSite => (l.table().to_string(), l.site().to_string()),
                Grouping::PerChunk => (l.table().to_string(), format!("#{}", l.chunk())),
            };
            let members = groups.entry(key.clone()).or_default();
            if members.is_empty() {
                order.push(key);
            }
            members.push(i);
        }
        let mut instances = Vec::with_capacity(order.len());
        let mut members = Vec::with_capacity(order.len());
        for key in order {
            let table = tables
                .iter()
                .find(|t| t.name() == key.0)
                .ok_or_else(|| LogupError::Shape(format!("no table {}", key.0)))?;
            let ids = groups.remove(&key).unwrap();
            let name = match grouping {
                Grouping::PerTable => key.0.clone(),
                Grouping::PerSite => format!("{}:{}", key.0, key.1),
                Grouping::PerChunk => format!("{}{}", key.0, key.1),
            };
            let sites = ids.iter().map(|&i| lookups[i].clone()).collect();
            instances.push(InstanceShape::new(&name, table, sites)?);
            members.push(ids);
        }
        Ok(Self { instances, members })
    }

    pub fn instances(&self) -> &[InstanceShape<F>] {
        &self.instances
    }

    /// The indices of the sites of instance `i` in the list given to `new`.
    pub fn members(&self, i: usize) -> &[usize] {
        &self.members[i]
    }

    pub fn num_lookups(&self) -> usize {
        self.instances.iter().map(InstanceShape::num_lookups).sum()
    }

    /// Table rows over the instances, padded: the table-side work of the proof.
    pub fn num_table_rows(&self) -> usize {
        self.instances.iter().map(|i| i.table().padded_size()).sum()
    }

    fn table_of<'a>(&self, i: usize, tables: &[&'a Table<F>]) -> Result<&'a Table<F>>
    where
        F: PrimeField64,
    {
        let name = self.instances[i].table().name();
        tables
            .iter()
            .copied()
            .find(|t| t.shape().name() == name)
            .ok_or_else(|| LogupError::Shape(format!("no table {name}")))
    }

    fn columns_of<'a>(&self, i: usize, columns: &[Vec<&'a Tensor<F>>]) -> Vec<Vec<&'a Tensor<F>>> {
        self.members[i]
            .iter()
            .map(|&j| columns[j].clone())
            .collect()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LogupProof<F, EF> {
    instances: Vec<InstanceProof<F, EF>>,
}

impl<F, EF> LogupProof<F, EF> {
    /// Extension elements the proof carries.
    pub fn len(&self) -> usize {
        self.instances.iter().map(InstanceProof::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }
}

fn check_sites<F>(columns: &[Vec<&Tensor<F>>], shape: &LogupShape<F>) -> Result<()> {
    let sites: usize = shape.members.iter().map(Vec::len).sum();
    if columns.len() != sites {
        return Err(LogupError::Shape(format!(
            "tensors for {} sites, {sites} grouped",
            columns.len()
        )));
    }
    Ok(())
}

/// The multiplicities of every instance, which the caller commits to before it
/// calls `prove`. `columns[j]` are the tuple tensors of site `j` of the list.
pub fn multiplicities<F: PrimeField64>(
    shape: &LogupShape<F>,
    tables: &[&Table<F>],
    columns: &[Vec<&Tensor<F>>],
) -> Result<Vec<Vec<F>>> {
    check_sites(columns, shape)?;
    (0..shape.instances.len())
        .map(|i| {
            instance::multiplicities(
                &shape.instances[i],
                shape.table_of(i, tables)?,
                &shape.columns_of(i, columns),
            )
        })
        .collect()
}

pub fn prove<F, EF, T>(
    shape: &LogupShape<F>,
    tables: &[&Table<F>],
    columns: &[Vec<&Tensor<F>>],
    multiplicities: &[Vec<F>],
    t: &mut T,
) -> Reduced<LogupProof<F, EF>, Vec<InstanceClaims<EF>>>
where
    F: TranscriptField + PrimeField64,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    check_sites(columns, shape)?;
    if multiplicities.len() != shape.instances.len() {
        return Err(LogupError::Shape(format!(
            "{} multiplicity tensors for {} instances",
            multiplicities.len(),
            shape.instances.len()
        )));
    }
    let mut proofs = Vec::with_capacity(shape.instances.len());
    let mut claims = Vec::with_capacity(shape.instances.len());
    for (i, inst) in shape.instances.iter().enumerate() {
        let (proof, c) = instance::prove(
            inst,
            shape.table_of(i, tables)?,
            &shape.columns_of(i, columns),
            &multiplicities[i],
            t,
        )?;
        proofs.push(proof);
        claims.push(c);
    }
    Ok((LogupProof { instances: proofs }, claims))
}

pub fn verify<F, EF, T>(
    shape: &LogupShape<F>,
    proof: &LogupProof<F, EF>,
    t: &mut T,
) -> Result<Vec<InstanceClaims<EF>>>
where
    F: TranscriptField + PrimeField64,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    if proof.instances.len() != shape.instances.len() {
        return Err(LogupError::Rejected(format!(
            "{} instance proofs for {} instances",
            proof.instances.len(),
            shape.instances.len()
        )));
    }
    shape
        .instances
        .iter()
        .zip(&proof.instances)
        .map(|(inst, p)| instance::verify(inst, p, t))
        .collect()
}
