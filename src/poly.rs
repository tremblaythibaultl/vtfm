//! Tensors as multilinear polynomials with named axes (plan, Section 6, item 1):
//! padding, masks, the embedding of the integers in the field, the restriction of a
//! tensor to a point on one of its axes, its evaluation, and the relabelings of
//! variables which the graph's reshapes and transposes are.
//!
//! The variable order is fixed here and used everywhere. A tensor with axes
//! `(a, b, c)`, each padded to a power of two, is the multilinear polynomial in the
//! bits of `a`, then the bits of `b`, then the bits of `c`, with the bits of `a` the
//! most significant variables and, within an axis, the most significant bit first.
//! This is the lexicographic order of Plonky3's `Poly`, where the first variable is
//! the most significant bit of the index, and the C order of `model::IntTensor`:
//! the padded tensor is stored row-major and the first coordinate of a point binds
//! the first variable. Points are slices `&[EF]` in that order, and a point on some
//! axes is the slice of the coordinates of those axes.
//!
//! The field is Goldilocks and the challenges live in its quadratic extension
//! `F_p[X]/(X² − 7)`; the pair is named once below. An integer `z` is embedded as
//! `z mod p`, so a negative value becomes `p − |z|`; the widest honest integer of
//! the proofs is of 62 bits, so the embedding of an `i64` is exact and `unembed`
//! inverts it on the signed range. Masks are public: the mask of an axis is the
//! indicator of its real positions and the verifier evaluates it in closed form
//! from the binary expansion of the real size.

pub mod eq;
pub mod layout;
pub mod tensor;
pub mod values;

use p3_field::extension::BinomialExtensionField;
use p3_goldilocks::Goldilocks;

pub use eq::{eq_eval, eq_table, restrict_vars, restrict_vars_by};
pub use layout::{Axis, Layout, PolyError, log2_ceil};
pub use tensor::{Tensor, embed, pad_values, pad_with, unembed};
pub use values::{Entries, Evals, Values, Widen};

/// The base field of the witnesses and tables.
pub type F = Goldilocks;
/// The extension field of the challenges and of the sumcheck working tables.
pub type EF = BinomialExtensionField<Goldilocks, 2>;
