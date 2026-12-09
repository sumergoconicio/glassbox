//! Module: glassbox-inspect universal zero-content structured shape profiling.
//! File: shape/mod.rs.
//! Responsibility: Expose the unified ShapeProfile AST types and organize bounded format-specific profilers.

pub(crate) mod arrow;
pub mod ast;
pub(crate) mod io;
pub(crate) mod json;
pub(crate) mod parquet;
pub(crate) mod spreadsheet;
pub(crate) mod sqlite;
pub(crate) mod tabular;
pub(crate) mod toml_profile;
pub(crate) mod xml;
pub(crate) mod yaml;

pub use ast::{
    CanonicalType, ColumnShape, FieldEntry, LeafTelemetry, MagnitudeBand, ShapeNode, ShapeProfile,
    SheetVisibility, TabObjectKind, TabShape, project_json_pointers, structural_signature,
};
