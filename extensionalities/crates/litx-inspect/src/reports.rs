//! Module: glassbox-inspect versioned report contracts.
//! File: reports.rs.
//! Responsibility: Define typed inspection and extraction models without coupling metadata to body extraction.
//!
//! The crate-root legacy options and report remain operational while readers migrate.
//! No adapter projects a legacy body-producing report into [`MetadataReport`]: such a
//! projection would discard content without proving metadata-only execution.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Current public canonical schema v3 wire version (used by `InspectReportV3` and `ExtractReportV3`).
pub const REPORT_SCHEMA_VERSION: u32 = 3;
/// Legacy v2 wire version used when serializing [`MetadataReport`] and [`ExtractReport`] directly.
pub const LEGACY_REPORT_SCHEMA_VERSION: u32 = 2;
/// Default maximum thumbnail edge in pixels.
pub const DEFAULT_THUMBNAIL_MAX_EDGE: u32 = 320;
/// Approved default OCR raster long edge in pixels for later extraction readers.
pub const DEFAULT_OCR_RASTER_LONG_EDGE: u32 = 3072;

/// Distinguishes metadata inspection from explicit content extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReportKind {
    Inspect,
    Extract,
}

/// Requested-operation outcome used by exit-status adapters; unknown is not final.
/// Intentional selection omissions can leave source coverage partial without making
/// a completely emitted requested operation partial.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OperationStatus {
    Complete,
    Partial,
    Unsupported,
    Failed,
    #[default]
    Unknown,
}

/// Qualifies how completely a fact or payload was established.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Completeness {
    Exact,
    Claimed,
    Partial,
    #[default]
    Unavailable,
}

/// Identifies the native unit used by counts, selection, and extracted content.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum NativeUnit {
    PhysicalPage,
    Slide,
    DocumentBlock,
    Paragraph,
    Table,
    PageBreak,
    SpineItem,
    MobiTextRecord,
    LogicalLine,
    DatasetPreview,
    DatasetRow,
    JsonScalar,
    XmlElement,
    Worksheet,
    Image,
    ArchiveEntry,
    DerivedPreviewUnit,
    Byte,
    PdfObject(PdfObjectKind),
    TimeInterval,
    Column,
    Record,
    Document,
    Tensor,
    ModelShard,
    RecordBatch,
    #[default]
    Unknown,
}

/// Native PDF object kinds that can be counted without extracting text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PdfObjectKind {
    Text,
    Image,
    Path,
    Shading,
    Form,
    Other,
    Unknown,
}

/// Identifies the mechanism that supplied a fact without embedding arbitrary payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FactSource {
    NativeStructure,
    EmbeddedProperty,
    ContainerIndex,
    DecoderMetadata,
    ByteScan,
    FileSystem,
    GeneratedArtifact,
    DerivedPreview,
    #[default]
    Unknown,
}

/// A count with an explicit native unit, source, and completeness qualification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct QualifiedCount {
    pub unit: NativeUnit,
    pub value: Option<u64>,
    pub source: FactSource,
    pub completeness: Completeness,
}

/// Supported digest algorithm for source identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DigestAlgorithm {
    #[default]
    Sha256,
}

/// Consistency between identity observations or between a digest and its source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ConsistencyStatus {
    Consistent,
    SourceChanged,
    Mismatched,
    #[default]
    Unavailable,
}

/// Explicitly states that before/after checks do not create an immutable snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SnapshotGuarantee {
    #[default]
    NotImmutable,
}

/// Domain-separated sampled file fingerprint used above the full-hash size threshold.
///
/// Fingerprints are comparable only against other fingerprints with the same
/// `scheme` and never substitute for a full-file `sha256` digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampledFingerprint {
    pub scheme: String,
    pub value: String,
}

/// Streamed digest facts and their relationship to the observed source identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct DigestReport {
    pub algorithm: DigestAlgorithm,
    pub digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<SampledFingerprint>,
    pub bytes_hashed: QualifiedCount,
    pub consistency: ConsistencyStatus,
    pub source_identity: ConsistencyStatus,
    pub snapshot_guarantee: SnapshotGuarantee,
}

/// Source path and file identity facts; the opaque ID never contains file content.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct SourceIdentity {
    pub path: PathBuf,
    pub byte_size: Option<u64>,
    pub opaque_file_id: Option<String>,
    pub consistency: ConsistencyStatus,
}

/// Container identification facts without extracted text or preview values.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FormatIdentity {
    pub extension: String,
    pub detected_mime: Option<String>,
    pub detected_name: Option<String>,
    pub bucket: String,
    pub basis: String,
    pub disagreement: bool,
    pub detector: String,
}

/// Permitted schema-identifier classes, including user-defined keys and column names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchemaKind {
    Document,
    Embedded,
    JsonPointer,
    XmlPath,
    Column,
    Worksheet,
    ArchiveEntry,
}

/// A schema name and its source, never a value from the identified location.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchemaIdentifier {
    pub kind: SchemaKind,
    pub name: String,
    pub source: FactSource,
}

/// Allowlisted embedded-property fields that cannot address body or row payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddedMetadataField {
    Title,
    Subject,
    Author,
    Keywords,
    Creator,
    Producer,
    Language,
    CreatedAt,
    ModifiedAt,
    Application,
}

/// A sourced embedded property; body text and table cells have no field variant here.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourcedMetadata {
    pub field: EmbeddedMetadataField,
    pub value: String,
    pub source: FactSource,
    pub completeness: Completeness,
}

/// Encryption observation kept separate from extraction support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EncryptionStatus {
    NotEncrypted,
    EncryptedAccessible,
    EncryptedInaccessible,
    #[default]
    Unknown,
}

/// Extraction capability, which is independent of operation success.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SupportStatus {
    Supported,
    IdentificationOnly,
    Unsupported,
    #[default]
    Unknown,
}

/// Native text-layer signal; presence does not claim readability or completeness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TextLayerStatus {
    Present,
    Absent,
    Mixed,
    #[default]
    Unknown,
}

/// Qualified OCR advice without OCR output or confidence payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OcrRecommendation {
    Recommended,
    NotRecommended,
    #[default]
    Unknown,
}

/// Explains why native evidence is partial or cannot support a stronger inference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Uncertainty {
    pub code: String,
    pub message: String,
    pub source: FactSource,
}

/// PDF document structural version, catalog, and security facts that do not imply body extraction support.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct PdfDocumentSignals {
    /// Verified effective PDF version (`major.minor`, accounting for catalog `/Version` override);
    /// omitted when version could not be verified (e.g., encrypted catalog or parse failure).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    pub security_handler_revision: Option<i32>,
    pub permissions: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tagged: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_forms: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_xfa: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_signatures: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_javascript: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_open_action: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outlines: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub form_fields: Option<u64>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub annotations: std::collections::BTreeMap<String, u64>,
}

/// Content-free structural and active-content triage signals for OOXML/ODF packages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct OfficeMetadataSignals {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_macros: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_comments: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_revisions: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_external_links: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedded_objects: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charts: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pivot_tables: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_slides: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub custom_property_keys: Vec<String>,
}

impl OfficeMetadataSignals {
    pub fn is_empty(&self) -> bool {
        self.has_macros.is_none()
            && self.has_comments.is_none()
            && self.has_revisions.is_none()
            && self.has_external_links.is_none()
            && self.embedded_objects.is_none()
            && self.charts.is_none()
            && self.pivot_tables.is_none()
            && self.hidden_slides.is_none()
            && self.custom_property_keys.is_empty()
    }
}

/// Content-free geospatial CRS, bounding-box, and GeoTIFF metadata signals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct GeoMetadataSignals {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crs_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crs_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epsg: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projected_epsg: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geographic_epsg: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vertical_epsg: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raster_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox: Option<[f64; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pixel_scale: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiepoint_count: Option<u64>,
}

impl GeoMetadataSignals {
    pub fn is_empty(&self) -> bool {
        self.crs_type.is_none()
            && self.crs_name.is_none()
            && self.epsg.is_none()
            && self.projected_epsg.is_none()
            && self.geographic_epsg.is_none()
            && self.vertical_epsg.is_none()
            && self.raster_type.is_none()
            && self.shape_type.is_none()
            && self.bbox.is_none()
            && self.pixel_scale.is_none()
            && self.tiepoint_count.is_none()
    }
}

/// Native pure-Rust audio stream properties inspected without spawning FFmpeg.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct AudioMetadataSignals {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate_hz: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channels: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bitrate_kbps: Option<u32>,
}

impl AudioMetadataSignals {
    pub fn is_empty(&self) -> bool {
        self.container.is_none()
            && self.duration_ms.is_none()
            && self.sample_rate_hz.is_none()
            && self.channels.is_none()
            && self.bitrate_kbps.is_none()
    }
}

/// Bounded archive sizing and path-safety signals (TAR, GZIP, 7z, ZIP).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ArchiveMetadataSignals {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncompressed_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unsafe_paths: Option<u64>,
}

/// Decoded raster pixel geometry for image-only documents.
///
/// COND-09: values are decoded pixel counts, never PDF-style points, and no
/// DPI is inferred, so these numbers cannot support a physical-size claim.
/// Raster pixels never enter the `width_points`/`height_points` fields of
/// [`NativePageSignal`], which stay reserved for PDF-style page geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RasterDimensions {
    pub width_pixels: u32,
    pub height_pixels: u32,
}

/// Page-local native object evidence with explicit coverage and uncertainty.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativePageSignal {
    pub page_index: u64,
    pub text_layer: TextLayerStatus,
    pub ocr_recommended: OcrRecommendation,
    pub object_counts: Vec<QualifiedCount>,
    pub coverage: Completeness,
    pub uncertainties: Vec<Uncertainty>,
    pub width_points: Option<f32>,
    pub height_points: Option<f32>,
    pub rotation_quarter_turns: Option<i32>,
}

/// Stage identifier for a structured diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticStage {
    Input,
    Detection,
    Hashing,
    Metadata,
    NativeSignals,
    Thumbnail,
    Selection,
    Extraction,
    Ocr,
    Media,
    Artifact,
    Internal,
}

/// Diagnostic severity; intentionally unavailable optional metadata need not be an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticSeverity {
    Info,
    Warning,
    Error,
}

/// A structured stage diagnostic with an optional native-unit location.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub stage: DiagnosticStage,
    pub severity: DiagnosticSeverity,
    pub code: String,
    pub message: String,
    pub unit_index: Option<u64>,
}

/// Report artifact classes; artifact records contain paths, not embedded file bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    Thumbnail,
    MetadataJson,
    MetadataSummary,
    ExtractionJson,
    MarkdownContent,
    ContactSheet,
    AudioExtract,
}

/// A requested or generated artifact with source and dimensional metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Artifact {
    pub kind: ArtifactKind,
    pub path: PathBuf,
    pub source: FactSource,
    pub completeness: Completeness,
    pub width: Option<u32>,
    pub height: Option<u32>,
}

/// Operation targeted by inert migration or follow-up advice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdviceOperation {
    Inspect,
    Extract,
}

/// Cost remains unknown until a measured calibration supplies a stronger value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AdviceCost {
    #[default]
    Unknown,
}

/// Structured argument-list advice; it is never a shell command and is never executed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Advice {
    pub operation: AdviceOperation,
    pub arguments: Vec<String>,
    pub reason: String,
    pub cost: AdviceCost,
}

/// Metadata reader provenance with no OCR or extracted-content payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetadataProvenance {
    pub reader: String,
    pub stage: String,
    pub source: FactSource,
}

/// Shared typed metadata embedded in both v2 report envelopes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct DocumentMetadata {
    pub identity: SourceIdentity,
    pub format: FormatIdentity,
    pub digest: DigestReport,
    pub counts: Vec<QualifiedCount>,
    pub schema_identifiers: Vec<SchemaIdentifier>,
    /// Namespace prefix-to-URI map (`ns0`, `ns1`, ...) for XML schema paths; omitted when empty.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub xml_namespaces: std::collections::BTreeMap<String, String>,
    pub embedded_metadata: Vec<SourcedMetadata>,
    pub text_layer: TextLayerStatus,
    pub ocr_recommended: OcrRecommendation,
    pub encryption: EncryptionStatus,
    pub extraction_support: SupportStatus,
    pub native_page_signals: Vec<NativePageSignal>,
    pub pdf: Option<PdfDocumentSignals>,
    /// Decoded raster pixel dimensions for image-only documents; the field is
    /// absent for every other format, so other v2 JSON outputs are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raster: Option<RasterDimensions>,
    /// Zero-content structural shape profile for structured formats; omitted for
    /// non-structured files so existing outputs stay byte-identical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<crate::shape::ShapeProfile>,
    /// Structural and companion metadata for AI model artifacts; omitted for
    /// non-model files so existing outputs stay byte-identical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<crate::models::ModelMetadata>,
    /// Content-free OOXML/ODF active-content and structural triage signals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub office: Option<OfficeMetadataSignals>,
    /// Allowlisted bounded EXIF/XMP metadata tags for raster images.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub exif: std::collections::BTreeMap<String, String>,
    /// Content-free geospatial CRS, bounding-box, and GeoTIFF metadata signals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geospatial: Option<GeoMetadataSignals>,
    /// Pure-Rust audio header stream properties (duration, sample rate, channels, bitrate).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioMetadataSignals>,
    /// Bounded archive sizing and unsafe-path security signals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archive: Option<ArchiveMetadataSignals>,
    pub status: OperationStatus,
    pub completeness: Completeness,
    pub diagnostics: Vec<Diagnostic>,
    pub artifacts: Vec<Artifact>,
    pub advice: Vec<Advice>,
    pub provenance: Vec<MetadataProvenance>,
}

/// Metadata-only report; it has no legacy report, body, rows, or OCR output field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetadataReport {
    pub schema_version: u32,
    pub kind: ReportKind,
    pub metadata: DocumentMetadata,
}

impl Default for MetadataReport {
    /// Creates an inspect-marked legacy-envelope report whose facts start unknown or unavailable.
    ///
    /// Accepts no parameters. Returns a metadata-only report stamped with
    /// [`LEGACY_REPORT_SCHEMA_VERSION`] (`2`) for its `metadata`-wrapper layout;
    /// project with [`MetadataReport::to_v3`] to obtain canonical schema v3 (`3`).
    /// This constructor performs no I/O and has no failure states.
    fn default() -> Self {
        Self {
            schema_version: LEGACY_REPORT_SCHEMA_VERSION,
            kind: ReportKind::Inspect,
            metadata: DocumentMetadata::default(),
        }
    }
}

/// Requested thumbnail output; rendering never implies OCR or body extraction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThumbnailOptions {
    pub path: PathBuf,
    pub max_edge: u32,
}

/// One shared file/OCR concurrency budget for later sequential or batched sessions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionBudget {
    /// Total file and OCR job slots, not a multiplier for each subsystem.
    pub shared_job_slots: usize,
    /// Maximum admitted requests waiting for a worker.
    pub queue_capacity: usize,
    /// Maximum completed out-of-order results retained before flushing.
    pub result_buffer_capacity: usize,
}

impl Default for SessionBudget {
    /// Creates the conservative sequential shared-session budget.
    ///
    /// Accepts no parameters. Returns one job slot and single-item queue/result bounds.
    /// This constructor performs no allocation or I/O and has no failure states.
    fn default() -> Self {
        Self {
            shared_job_slots: 1,
            queue_capacity: 1,
            result_buffer_capacity: 1,
        }
    }
}

/// Helper for serde to default [`InspectOptions::allow_companions`] to `true`.
///
/// Accepts no parameters. Returns `true`. Performs no I/O and cannot fail.
fn default_true() -> bool {
    true
}

/// Metadata inspection controls; content, selection, and OCR controls are intentionally absent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectOptions {
    pub thumbnail: Option<ThumbnailOptions>,
    pub budget: SessionBudget,
    /// Whether AI model inspection may consult allowlisted local companion files.
    #[serde(default = "default_true")]
    pub allow_companions: bool,
    /// Optional command-scoped directory companion cache shared across workers.
    #[serde(skip)]
    pub companion_cache: Option<std::sync::Arc<crate::models::DirCompanionCache>>,
}

impl Default for InspectOptions {
    /// Creates metadata inspection defaults with companion enrichment enabled.
    ///
    /// Accepts no parameters. Returns options with no thumbnail, sequential
    /// single-slot budget, `allow_companions: true`, and no shared directory
    /// companion cache. Performs no I/O and cannot fail.
    fn default() -> Self {
        Self {
            thumbnail: None,
            budget: SessionBudget::default(),
            allow_companions: true,
            companion_cache: None,
        }
    }
}

impl PartialEq for InspectOptions {
    /// Compares inspection options by serialized policy fields, ignoring runtime cache handles.
    ///
    /// Accepts `&self` and `other`. Returns `true` when `thumbnail`, `budget`,
    /// and `allow_companions` are equal. Performs no I/O and cannot fail.
    fn eq(&self, other: &Self) -> bool {
        self.thumbnail == other.thumbnail
            && self.budget == other.budget
            && self.allow_companions == other.allow_companions
    }
}

impl Eq for InspectOptions {}

/// One-based inclusive native-unit range; readers reject zero or descending bounds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeRange {
    pub start: u64,
    pub end: u64,
}

/// Full, first-N, or explicit-range selection in native source units.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum NativeSelection {
    #[default]
    All,
    FirstN {
        count: u64,
    },
    Ranges {
        ranges: Vec<NativeRange>,
    },
}

/// OCR controls retained only for explicit extraction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrOptions {
    pub enabled: bool,
    pub language: String,
    pub raster_long_edge: u32,
}

impl Default for OcrOptions {
    /// Creates local OCR controls using the approved 3072-pixel raster edge.
    ///
    /// Accepts no parameters. Returns enabled English OCR options for extraction.
    /// This constructor loads no model and has no failure states.
    fn default() -> Self {
        Self {
            enabled: true,
            language: "eng".to_owned(),
            raster_long_edge: DEFAULT_OCR_RASTER_LONG_EDGE,
        }
    }
}

/// Extraction controls for later readers, including native selection and shared budgets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractOptions {
    pub selection: NativeSelection,
    pub max_tokens: Option<usize>,
    pub max_chars: usize,
    pub max_units: usize,
    pub thumbnail: Option<ThumbnailOptions>,
    pub ocr: OcrOptions,
    pub budget: SessionBudget,
}

impl Default for ExtractOptions {
    /// Creates full-document extraction defaults with existing preview safeguards.
    ///
    /// Accepts no parameters. Returns all-unit selection, a 64 MiB character cap,
    /// five dataset units, default OCR, and one shared job slot. No reader runs.
    fn default() -> Self {
        Self {
            selection: NativeSelection::All,
            max_tokens: None,
            max_chars: 64 << 20,
            max_units: 5,
            thumbnail: None,
            ocr: OcrOptions::default(),
            budget: SessionBudget::default(),
        }
    }
}

/// Reason that requested extraction coverage was not returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OmissionStatus {
    None,
    Selection,
    SafetyLimit,
    PartialFailure,
    Unsupported,
    #[default]
    Unknown,
}

/// Requested and observed native-unit selection with returned source-order indices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct SelectionReport {
    pub requested: NativeSelection,
    pub unit: NativeUnit,
    pub available: QualifiedCount,
    pub returned_indices: Vec<u64>,
    pub omitted: OmissionStatus,
    pub completeness: Completeness,
}

/// Origin of extracted content, kept outside metadata reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentOrigin {
    Native,
    Ocr,
    Mixed,
    DerivedPreview,
}

/// OCR process provenance without OCR text; text belongs in [`ContentUnit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrProvenance {
    pub engine: String,
    pub language: String,
    pub mean_confidence: Option<f64>,
    pub raster_long_edge: Option<u32>,
}

/// Extraction provenance with optional OCR process facts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractionProvenance {
    pub reader: String,
    pub stage: String,
    pub source: FactSource,
    pub origin: ContentOrigin,
    pub ocr: Option<OcrProvenance>,
}

/// One extracted dataset row; values exist only in the explicit extraction content model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentRow {
    pub row_index: u64,
    pub values: Vec<String>,
}

/// Additive per-unit extraction state for PDF slots (`blank` or `ocr_needed`).
///
/// Omitted on ordinary digital content units so existing wire outputs stay byte-identical.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentUnitStatus {
    /// Verified blank physical page (absent/empty `/Contents` and no appearance-bearing annotations).
    Blank,
    /// Selected physical page whose text requires OCR (`text` is `null`, `provenance` is empty).
    OcrNeeded,
}

/// A selected native unit with explicit text/row payloads and provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContentUnit {
    pub unit_index: u64,
    pub unit: NativeUnit,
    pub source_part: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Optional one-based source-order ordinal for typed structural markers
    /// (such as document tables and explicit page breaks) preserved across
    /// partial native-unit selections.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marker_index: Option<u64>,
    /// Optional inclusive start timestamp in milliseconds for [`NativeUnit::TimeInterval`] units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_ms: Option<u64>,
    /// Optional exclusive end timestamp in milliseconds for [`NativeUnit::TimeInterval`] units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_ms: Option<u64>,
    /// Optional per-unit extraction state (`blank` or `ocr_needed`); omitted on ordinary units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<ContentUnitStatus>,
    pub text: Option<String>,
    pub rows: Vec<ContentRow>,
    pub provenance: Vec<ExtractionProvenance>,
    pub completeness: Completeness,
}

/// Typed receipt describing a generated video contact-sheet image artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactSheetReceipt {
    /// Destination path where the contact sheet image was published.
    pub output: PathBuf,
    /// Probed motion-video duration in seconds.
    pub duration_seconds: f64,
    /// Number of tile columns in the sheet grid.
    pub columns: u32,
    /// Number of tile rows in the sheet grid.
    pub rows: u32,
    /// Total number of sampled tiles composited onto the sheet.
    pub tiles: u32,
    /// Scheduling mode (`"default"`, `"adaptive"`, or `"custom"`).
    pub mode: String,
    /// Resolution preset (`"quality"` or `"performance"`).
    pub preset: String,
    /// Encoded image format (`"jpg"` or `"png"`).
    pub format: String,
    /// Total composited sheet width in pixels.
    pub width_px: u32,
    /// Total composited sheet height in pixels.
    pub height_px: u32,
    /// Individual tile cell width in pixels.
    pub cell_width_px: u32,
    /// Individual tile cell height in pixels.
    pub cell_height_px: u32,
    /// Chronological seek timestamps in seconds for every tile.
    pub seek_seconds: Vec<f64>,
    /// Count of tiles populated by reusing an earlier frame after seek fallback.
    pub reused_tiles: u32,
    /// Count of tiles decoded via linear output-seek fallback after input-seek failure.
    pub linear_seek_tiles: u32,
    /// Explicit interval in seconds when `mode == "custom"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub every_seconds: Option<f64>,
}

/// Typed receipt describing an automatic speech recognition (ASR) extraction pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsrReceipt {
    /// Sampling mode (`"short"`, `"adaptive"`, or `"full"`).
    pub mode: String,
    /// Resolved ASR backend identifier (`"openai"` or `"whisper-onnx"`).
    pub backend: String,
    /// Model identifier or local model directory label used for transcription.
    pub model: String,
    /// Actual execution provider or endpoint label (for example `"cpu"`, `"cuda"`, or endpoint name/URL host).
    pub provider: String,
    /// Optional HTTP protocol (`"transcriptions"` or `"chat"`) for OpenAI-compatible endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol: Option<String>,
    /// Optional BCP-47 / ISO language hint supplied to or detected by ASR.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Probed source media duration in milliseconds.
    pub duration_ms: u64,
    /// Transcribed `[start_ms, end_ms]` interval spans in ascending order.
    pub sampled_ranges_ms: Vec<[u64; 2]>,
    /// Number of scheduled audio windows attempted.
    pub windows_attempted: u64,
    /// Number of scheduled audio windows transcribed without error.
    pub windows_succeeded: u64,
}

/// Typed receipt describing an extracted standalone or teed audio artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioExtractReceipt {
    /// Destination path where the extracted audio file was published.
    pub path: PathBuf,
    /// Encoded audio format (`"wav"`, `"flac"`, `"m4a"`, or `"opus"`).
    pub format: String,
    /// Duration of the extracted audio track in milliseconds.
    pub duration_ms: u64,
}

/// Typed media-extraction receipts attached only when media stages ran.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct MediaReceipt {
    /// Video contact-sheet receipt when `--imagegrid` ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contact_sheet: Option<ContactSheetReceipt>,
    /// ASR transcription receipt when `--asr` ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asr: Option<AsrReceipt>,
    /// Audio-track extraction receipt when `--extract-audio` ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_extract: Option<AudioExtractReceipt>,
}

impl MediaReceipt {
    /// Reports whether every media sub-receipt is absent.
    ///
    /// Accepts `&self`. Returns `true` when `contact_sheet`, `asr`, and
    /// `audio_extract` are all `None`. Performs no I/O and cannot fail.
    pub fn is_empty(&self) -> bool {
        self.contact_sheet.is_none() && self.asr.is_none() && self.audio_extract.is_none()
    }
}

/// Explicit extracted payload kept separate from [`DocumentMetadata`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ExtractedContent {
    /// Budgeted column headers for row-stream tabular extractions (such as CSV/TSV).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub headers: Vec<String>,
    pub units: Vec<ContentUnit>,
}

/// Extraction report with content, provenance, source coverage, and selection.
/// Top-level `status` and `diagnostics` describe the extraction operation
/// independently of the embedded standalone inspection result in `metadata`.
/// Top-level `completeness` describes returned source coverage, independently of
/// whether the requested operation in `status` completed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractReport {
    pub schema_version: u32,
    pub kind: ReportKind,
    /// Extraction operation outcome, kept independent of `metadata.status`.
    #[serde(default)]
    pub status: OperationStatus,
    /// Extraction-stage diagnostics (selection, limits, reader/OCR, and artifact errors).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<Diagnostic>,
    pub metadata: DocumentMetadata,
    pub content: ExtractedContent,
    pub provenance: Vec<ExtractionProvenance>,
    pub completeness: Completeness,
    pub selection: SelectionReport,
    /// Optional media-extraction receipts (`contact_sheet`, `asr`, `audio_extract`);
    /// omitted for non-media document extractions so existing JSON stays byte-identical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media: Option<MediaReceipt>,
}

impl ExtractReport {
    /// Returns the effective extraction operation status, falling back to
    /// `metadata.status` only for legacy deserialized reports whose top-level
    /// `status` defaulted to [`OperationStatus::Unknown`].
    ///
    /// Accepts `&self`. Returns the resolved [`OperationStatus`]. Performs no
    /// I/O and cannot fail.
    pub fn extraction_status(&self) -> OperationStatus {
        if self.status == OperationStatus::Unknown {
            self.metadata.status
        } else {
            self.status
        }
    }

    /// Reports whether this report represents a completed PDF page enumeration
    /// (excluding non-PDFs, outer iWork packages, and fatal PDF failures).
    ///
    /// Accepts `&self`. Returns `true` only when the outer format is PDF, neither
    /// extraction nor metadata failed fatally, and physical page enumeration succeeded.
    /// Performs no I/O and cannot fail.
    fn has_completed_pdf_enumeration(&self) -> bool {
        crate::detect::bucket_to_format_type(&self.metadata.format.bucket) == "pdf"
            && self.extraction_status() != OperationStatus::Failed
            && self.metadata.status != OperationStatus::Failed
            && self.selection.unit == NativeUnit::PhysicalPage
            && self
                .selection
                .available
                .value
                .and_then(|value| u32::try_from(value).ok())
                .is_some()
    }

    /// Returns the verified document physical page count for completed PDF extractions.
    ///
    /// Accepts `&self`. Returns `Some(total)` for completed PDF enumerations, or `None`
    /// on non-PDFs (including outer iWork packages) and fatal PDF failures. Performs no I/O.
    pub fn pdf_page_count(&self) -> Option<u32> {
        if !self.has_completed_pdf_enumeration() {
            return None;
        }
        self.selection
            .available
            .value
            .and_then(|value| u32::try_from(value).ok())
    }

    /// Returns the sorted one-based physical ordinals of selected PDF pages needing OCR.
    ///
    /// Accepts `&self`. Returns `Some(Vec::new())` for clean completed PDF extractions,
    /// `Some(sorted_ordinals)` when selected pages require OCR, or `None` on non-PDFs
    /// (including outer iWork packages) and fatal PDF failures. Performs no I/O.
    pub fn pdf_pages_needing_ocr(&self) -> Option<Vec<u32>> {
        if !self.has_completed_pdf_enumeration() {
            return None;
        }
        let mut pages: Vec<u32> = self
            .content
            .units
            .iter()
            .filter(|unit| {
                unit.unit == NativeUnit::PhysicalPage
                    && unit.status == Some(ContentUnitStatus::OcrNeeded)
            })
            .filter_map(|unit| u32::try_from(unit.unit_index).ok())
            .collect();
        pages.sort_unstable();
        pages.dedup();
        Some(pages)
    }
}

/// Owned pairing of a public [`ExtractReport`] and its private rich Markdown companion.
///
/// Gives extraction and publication pipelines explicit, lifetime-bound ownership of
/// retained rich fragments without adding serialized fields to [`ExtractReport`] or
/// relying on process-global mutable state. When an [`ExtractionOutput`] is dropped,
/// its private rich companion is dropped automatically.
#[derive(Debug, Clone)]
pub struct ExtractionOutput {
    /// Canonical extraction report carrying plain text, rows, selection, and v3-projectable metadata.
    pub report: ExtractReport,
    /// Optional private rich companion keyed by retained one-based `unit_index`.
    rich_companion: Option<crate::rich_projection::RichCompanion>,
}

impl ExtractionOutput {
    /// Creates an [`ExtractionOutput`] from an [`ExtractReport`] and optional [`crate::rich_projection::RichCompanion`].
    ///
    /// Accepts a report and optional companion. Normalizes empty companions to
    /// `None` and stores the companion with explicit ownership on `self`.
    /// Performs no I/O and cannot fail.
    pub fn new(
        report: ExtractReport,
        rich_companion: Option<crate::rich_projection::RichCompanion>,
    ) -> Self {
        Self {
            report,
            rich_companion: rich_companion.filter(|companion| !companion.is_empty()),
        }
    }

    /// Creates an [`ExtractionOutput`] carrying only a plain [`ExtractReport`] with no rich companion.
    ///
    /// Accepts an [`ExtractReport`]. Returns an [`ExtractionOutput`] whose
    /// companion is `None`. Performs no I/O and cannot fail.
    pub fn from_report(report: ExtractReport) -> Self {
        Self {
            report,
            rich_companion: None,
        }
    }

    /// Consumes this bundle and returns its owned [`ExtractReport`], dropping any private companion.
    ///
    /// Accepts `self` by value. Returns the inner [`ExtractReport`]. Performs
    /// no I/O and cannot fail.
    pub fn into_report(self) -> ExtractReport {
        self.report
    }

    /// Returns a shared reference to the owned private rich Markdown companion, if present.
    ///
    /// Accepts `&self`. Returns `Some(&RichCompanion)` when retained from live
    /// extraction, or `None` when absent. Performs no I/O and cannot fail.
    #[doc(hidden)]
    pub fn rich_companion(&self) -> Option<&crate::rich_projection::RichCompanion> {
        self.rich_companion.as_ref()
    }

    /// Renders Markdown using this bundle's explicit companion, markers, and frontmatter controls.
    ///
    /// Accepts `&self`, `include_markers`, and `include_frontmatter`. Returns
    /// rendered GFM Markdown via [`crate::selection::render_markdown_with_companion`].
    /// Performs no I/O and cannot fail.
    pub fn render_markdown_full(&self, include_markers: bool, include_frontmatter: bool) -> String {
        crate::selection::render_markdown_with_companion(
            &self.report,
            self.rich_companion.as_ref(),
            include_markers,
            include_frontmatter,
        )
    }

    /// Projects the inner extraction report into the canonical schema v3 wire envelope.
    ///
    /// Accepts `&self` and `verbose` (`true` includes reader and extraction
    /// provenance). Returns [`crate::reports_v3::ExtractReportV3`] without
    /// leaking any private rich companion fields. Performs no I/O and cannot fail.
    pub fn to_v3(&self, verbose: bool) -> crate::reports_v3::ExtractReportV3 {
        self.report.to_v3(verbose)
    }
}

impl Default for ExtractReport {
    /// Creates an extract-marked legacy-envelope report with empty content and unavailable facts.
    ///
    /// Accepts no parameters. Returns [`LEGACY_REPORT_SCHEMA_VERSION`] (`2`) for the
    /// legacy `metadata`-wrapper layout and an all-unit unknown selection; project with
    /// [`ExtractReport::to_v3`] to obtain canonical schema v3 (`3`).
    /// This constructor performs no extraction or I/O and has no failure states.
    fn default() -> Self {
        Self {
            schema_version: LEGACY_REPORT_SCHEMA_VERSION,
            kind: ReportKind::Extract,
            status: OperationStatus::Unknown,
            diagnostics: Vec::new(),
            metadata: DocumentMetadata::default(),
            content: ExtractedContent::default(),
            provenance: Vec::new(),
            completeness: Completeness::Unavailable,
            selection: SelectionReport::default(),
            media: None,
        }
    }
}
