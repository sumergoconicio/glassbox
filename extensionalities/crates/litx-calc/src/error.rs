//! Module: glassbox-calc domain error definitions.
//! File: error.rs.
//! Responsibility: Define typed validation, schema, geometry, and arithmetic errors for the calculator core.

use thiserror::Error;

/// Domain errors returned by `glassbox-calc` registry loading, validation, and sizing operations.
#[derive(Debug, Error)]
pub enum CalcError {
    /// Failed to deserialize a JSON registry payload.
    #[error("invalid {registry} registry JSON: {source}")]
    InvalidRegistryJson {
        /// Registry name (for example, `"hardware_profiles"`).
        registry: &'static str,
        /// Underlying JSON parser failure.
        #[source]
        source: serde_json::Error,
    },

    /// A registry payload declared an unsupported `schema_version`.
    #[error("unsupported {registry} schema_version {found}; expected {expected}")]
    UnsupportedSchemaVersion {
        /// Registry name.
        registry: &'static str,
        /// Required schema version.
        expected: u32,
        /// Observed schema version in the input payload.
        found: u32,
    },

    /// General structural validation error inside a registry payload.
    #[error("{registry} registry validation failed: {message}")]
    RegistryValidation {
        /// Registry name.
        registry: &'static str,
        /// Human-readable validation failure detail.
        message: String,
    },

    /// Duplicate `receipt_id` detected inside a calibration receipt registry.
    #[error("duplicate calibration receipt_id '{receipt_id}'")]
    DuplicateReceiptId {
        /// Duplicate receipt identifier.
        receipt_id: String,
    },

    /// Required provenance field missing or blank in a calibration receipt.
    #[error("calibration receipt '{receipt_id}' is missing required field '{field}'")]
    MissingReceiptField {
        /// Receipt identifier (or `<empty>` if the identifier itself is blank).
        receipt_id: String,
        /// Name of the missing required field.
        field: &'static str,
    },

    /// Measured metric or workload field in a calibration receipt is non-finite or non-positive.
    #[error("calibration receipt '{receipt_id}' has invalid '{field}': {detail}")]
    InvalidReceiptMetric {
        /// Receipt identifier.
        receipt_id: String,
        /// Field name failing validation.
        field: &'static str,
        /// Explanation of why the value is invalid.
        detail: String,
    },

    /// Requested declarative hardware profile identifier does not exist.
    #[error("unknown hardware profile '{profile_id}'")]
    UnknownHostProfile {
        /// Requested profile identifier.
        profile_id: String,
    },

    /// Requested quantization specification identifier does not exist.
    #[error("unknown quantization spec '{quant_id}'")]
    UnknownQuantSpec {
        /// Requested quantization identifier.
        quant_id: String,
    },

    /// Declarative or probed hardware profile violates capacity or bandwidth invariants.
    #[error("invalid hardware profile '{profile_id}': {detail}")]
    InvalidHardwareProfile {
        /// Profile identifier.
        profile_id: String,
        /// Explanation of the violated invariant.
        detail: String,
    },

    /// Quantization specification violates single-counting or numeric invariants.
    #[error("invalid quant spec '{quant_id}': {detail}")]
    InvalidQuantSpec {
        /// Quantization identifier.
        quant_id: String,
        /// Explanation of the violated invariant.
        detail: String,
    },

    /// Requested workload specification has invalid context, concurrency, or batch parameters.
    #[error("invalid workload specification: {detail}")]
    InvalidWorkload {
        /// Explanation of the invalid workload field.
        detail: String,
    },

    /// Model geometry lacks required fields for safe placement or speed evaluation.
    #[error("insufficient model geometry: {detail}")]
    InsufficientGeometry {
        /// Explanation of missing or inconsistent geometry.
        detail: String,
    },

    /// Checked integer arithmetic overflowed while sizing bytes or tokens.
    #[error("checked arithmetic overflow while computing {context}")]
    ArithmeticOverflow {
        /// Description of the calculation that overflowed.
        context: &'static str,
    },
}
