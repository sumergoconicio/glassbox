//! Module: glassbox-inspect metadata-only dispatch.
//! File: metadata.rs.
//! Responsibility: Populate v2 reports from identity, properties, and structure without body extraction or OCR.

use crate::InspectReport;
#[cfg(not(target_arch = "wasm32"))]
use crate::binary::Source;
use crate::reports::*;
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::io::Write;
use std::io::{BufRead, Read, Seek};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

type ReaderResult<T> = Result<T, Box<dyn std::error::Error>>;

/// Adds one qualified native-unit count to a metadata report.
///
/// Accepts the destination metadata, unit, optional value, source, and
/// completeness. Returns unit after appending the count. No I/O or failure
/// states occur; unavailable counts use `None` rather than an invented zero.
pub(crate) fn add_count(
    metadata: &mut DocumentMetadata,
    unit: NativeUnit,
    value: Option<u64>,
    source: FactSource,
    completeness: Completeness,
) {
    metadata.counts.push(QualifiedCount {
        unit,
        value,
        source,
        completeness,
    });
}

/// Adds one schema identifier without reading or publishing its value.
///
/// Accepts metadata, identifier class, user/schema name, and source. Returns
/// unit. This helper cannot fail and never inspects document body values.
pub(crate) fn add_schema(
    metadata: &mut DocumentMetadata,
    kind: SchemaKind,
    name: impl Into<String>,
    source: FactSource,
) {
    metadata.schema_identifiers.push(SchemaIdentifier {
        kind,
        name: name.into(),
        source,
    });
}

/// Adds one allowlisted sourced embedded property.
///
/// Accepts metadata, property field, property value, and completeness. Returns
/// unit. The caller must select only metadata properties, never body text.
pub(crate) fn add_property(
    metadata: &mut DocumentMetadata,
    field: EmbeddedMetadataField,
    value: impl Into<String>,
    completeness: Completeness,
) {
    metadata.embedded_metadata.push(SourcedMetadata {
        field,
        value: value.into(),
        source: FactSource::EmbeddedProperty,
        completeness,
    });
}

/// Adds one structured content-free diagnostic.
///
/// Accepts metadata, stage, severity, stable code, message, and optional unit.
/// Returns unit. Callers must keep parser values out of error messages.
pub(crate) fn add_diagnostic(
    metadata: &mut DocumentMetadata,
    stage: DiagnosticStage,
    severity: DiagnosticSeverity,
    code: &str,
    message: impl ToString,
    unit_index: Option<u64>,
) {
    metadata.diagnostics.push(Diagnostic {
        stage,
        severity,
        code: code.to_owned(),
        message: message.to_string(),
        unit_index,
    });
}

/// Records the structural reader that supplied metadata.
///
/// Accepts metadata, reader name, stage name, and source. Returns unit after
/// appending provenance. This helper performs no I/O and cannot fail.
pub(crate) fn add_provenance(
    metadata: &mut DocumentMetadata,
    reader: &str,
    stage: &str,
    source: FactSource,
) {
    metadata.provenance.push(MetadataProvenance {
        reader: reader.to_owned(),
        stage: stage.to_owned(),
        source,
    });
}

/// Marks structural or artifact coverage partial without hiding existing facts.
///
/// Accepts mutable metadata. Returns unit after setting partial status unless
/// an operational failure already owns the outcome. No errors occur.
pub(crate) fn mark_partial(metadata: &mut DocumentMetadata) {
    metadata.completeness = Completeness::Partial;
    if metadata.status != OperationStatus::Failed {
        metadata.status = OperationStatus::Partial;
    }
}

/// Sets the concrete format identity after package or header confirmation.
///
/// Accepts metadata plus canonical confirmed extension, MIME, display name,
/// bucket, and detector. Returns unit while preserving the literal normalized
/// filename suffix in `metadata.format.extension` and recomputing extension
/// mismatch against the confirmed format family.
fn identify(
    metadata: &mut DocumentMetadata,
    canonical_extension: &str,
    mime: &str,
    name: &str,
    bucket: &str,
    detector: &str,
) {
    let (_, disagreement) =
        crate::detect::format_type(None, Some(canonical_extension), &metadata.format.extension);
    metadata.format.detected_mime = Some(mime.to_owned());
    metadata.format.detected_name = Some(name.to_owned());
    metadata.format.bucket = bucket.to_owned();
    metadata.format.basis = "bytes".to_owned();
    metadata.format.disagreement = disagreement;
    metadata.format.detector = detector.to_owned();
}

/// Copies identification produced by a header-only legacy structural reader.
///
/// Accepts destination and source format records. Returns unit after copying
/// detected labels while preserving the literal normalized filename suffix in
/// `metadata.format.extension` and recomputing extension mismatch from the
/// reader-confirmed format bucket against the literal suffix. Performs no I/O
/// and cannot fail.
#[cfg(not(target_arch = "wasm32"))]
fn copy_format(metadata: &mut DocumentMetadata, format: &crate::Format) {
    let literal_extension = metadata.format.extension.clone();
    let detected_type = crate::detect::bucket_to_format_type(&format.bucket);
    let literal_type = crate::detect::format_type_for_extension(&literal_extension);
    let disagreement = format.basis == "bytes"
        && !literal_extension.is_empty()
        && literal_type != "other"
        && literal_type != detected_type;
    metadata.format = FormatIdentity {
        extension: literal_extension,
        detected_mime: format.detected_mime.clone(),
        detected_name: format.detected_name.clone(),
        bucket: format.bucket.clone(),
        basis: format.basis.clone(),
        disagreement,
        detector: format.detector.clone(),
    };
}

/// Creates an empty transitional shell for readers that only list structure.
///
/// Accepts an extension hint. Returns a legacy-typed shell used solely by the
/// bounded ZIP/RAR directory readers. No body reader or OCR session is called.
fn structural_shell(extension: &str) -> InspectReport {
    let mut report = InspectReport::default();
    report.format.extension = extension.to_owned();
    report
}

/// Decodes and writes one explicitly requested thumbnail with create-new semantics.
///
/// Accepts an encoded image reader, thumbnail options, and artifact source.
/// Returns path and verified dimensions in a typed artifact. Invalid edges,
/// oversized input, decode/encode errors, existing paths, and write/sync
/// failures are returned. No OCR runs, and ordinary inspection never calls this.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn write_thumbnail<R: BufRead + Seek>(
    input: R,
    options: &ThumbnailOptions,
    source: FactSource,
) -> ReaderResult<Artifact> {
    if !(1..=4096).contains(&options.max_edge) {
        return Err("thumbnail edge must be between 1 and 4096".into());
    }
    let mut bytes = Vec::new();
    input
        .take(crate::archive::MAX_ENTRY_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > crate::archive::MAX_ENTRY_BYTES {
        return Err("thumbnail encoded-byte read cap exceeded".into());
    }
    let mut reader = image::ImageReader::new(std::io::Cursor::new(&bytes)).with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(16_384);
    limits.max_image_height = Some(16_384);
    limits.max_alloc = Some(128 << 20);
    reader.limits(limits);
    let decoded = reader.decode()?;
    let image = if decoded.width().max(decoded.height()) <= options.max_edge {
        decoded
    } else {
        decoded.thumbnail(options.max_edge, options.max_edge)
    };
    let mut encoded = std::io::Cursor::new(Vec::new());
    image.write_to(&mut encoded, image::ImageFormat::Png)?;
    let mut open = std::fs::OpenOptions::new();
    open.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        open.mode(0o600);
    }
    let mut file = open.open(&options.path)?;
    file.write_all(encoded.get_ref())?;
    file.sync_all()?;
    Ok(Artifact {
        kind: ArtifactKind::Thumbnail,
        path: options.path.clone(),
        source,
        completeness: Completeness::Exact,
        width: Some(image.width()),
        height: Some(image.height()),
    })
}

/// Thumbnail filesystem publication is unavailable on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub(crate) fn write_thumbnail<R: BufRead + Seek>(
    _input: R,
    _options: &ThumbnailOptions,
    _source: FactSource,
) -> ReaderResult<Artifact> {
    Err("thumbnail filesystem writes are unavailable on wasm32".into())
}

/// Handles an explicitly requested thumbnail result without hiding failures.
///
/// Accepts metadata and the artifact result. Returns unit after appending the
/// artifact or a warning and partial status. Existing paths remain untouched.
pub(crate) fn thumbnail_result(metadata: &mut DocumentMetadata, result: ReaderResult<Artifact>) {
    match result {
        Ok(artifact) => metadata.artifacts.push(artifact),
        Err(error) => {
            add_diagnostic(
                metadata,
                DiagnosticStage::Thumbnail,
                DiagnosticSeverity::Warning,
                "thumbnail_failed",
                error,
                None,
            );
            mark_partial(metadata);
        }
    }
}

/// Withholds digest and fingerprint and marks metadata partial when the source
/// file changes or is replaced between hashing and subsequent reads.
///
/// Accepts mutable [`DocumentMetadata`]. Returns unit after clearing `digest`
/// and `fingerprint`, marking consistency `SourceChanged`, appending a single
/// `source_changed_during_read` warning diagnostic, and downgrading status to
/// `Partial` (unless already `Failed`). Performs no I/O and cannot fail.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn record_source_changed_during_read(metadata: &mut DocumentMetadata) {
    metadata.digest.digest = None;
    metadata.digest.fingerprint = None;
    metadata.digest.consistency = ConsistencyStatus::SourceChanged;
    metadata.digest.source_identity = ConsistencyStatus::SourceChanged;
    metadata.identity.consistency = ConsistencyStatus::SourceChanged;
    if !metadata
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "source_changed_during_read")
    {
        add_diagnostic(
            metadata,
            DiagnosticStage::Hashing,
            DiagnosticSeverity::Warning,
            "source_changed_during_read",
            "source file changed between hashing and reading; digest and fingerprint withheld",
            None,
        );
    }
    mark_partial(metadata);
}

/// Inspects one file through the canonical content-free metadata path using the default hash policy.
///
/// Accepts a source path and metadata-only options. Returns a metadata report
/// with streamed identity (full SHA-256 up to threshold, sampled fingerprint
/// above it), structure, properties, native signals, diagnostics, and explicitly
/// requested artifacts. Missing/invalid files, parser failures, structural caps,
/// and source mutation are qualified; no body reader or OCR engine is invoked.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn inspect(path: &Path, options: &InspectOptions) -> MetadataReport {
    inspect_with_policy(
        path,
        options,
        crate::hashing::HashPolicy::SampledAboveThreshold,
    )
}

/// Inspects one file through the canonical content-free metadata path with an explicit [`crate::hashing::HashPolicy`].
///
/// Accepts a source path, metadata-only options, and a hash policy controlling
/// full SHA-256 versus sampled fingerprinting. Returns a metadata report with
/// identity, structure, embedded properties, diagnostics, and optional artifacts.
/// Input, hashing, detection, and structural failures are recorded as diagnostics;
/// no body reader or OCR engine is invoked.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn inspect_with_policy(
    path: &Path,
    options: &InspectOptions,
    policy: crate::hashing::HashPolicy,
) -> MetadataReport {
    inspect_with_policy_and_observation(path, options, policy).0
}

/// Inspects one file through the canonical content-free metadata path and
/// returns both the metadata report and the initial opened-handle identity
/// observation for downstream read-binding checks.
///
/// Accepts a source path, metadata-only options, and an explicit [`crate::hashing::HashPolicy`].
/// Binds detection and structural readers to the validated symlink-free path
/// returned by hashing, and re-verifies source identity after metadata dispatch
/// so concurrent replacement withholds digest/fingerprint with
/// `source_changed_during_read`. Returns `(MetadataReport, Option<Observation>)`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn inspect_with_policy_and_observation(
    path: &Path,
    options: &InspectOptions,
    policy: crate::hashing::HashPolicy,
) -> (MetadataReport, Option<crate::hashing::IdentityObservation>) {
    inspect_with_policy_and_hook(path, options, policy, || {})
}

/// Inspects an already-admitted [`crate::hashing::PinnedInspectSource`] through the canonical
/// content-free metadata path without reopening its logical pathname.
///
/// Accepts an admitted [`crate::hashing::PinnedInspectSource`], metadata-only [`InspectOptions`],
/// and an explicit [`crate::hashing::HashPolicy`]. Streams the digest directly from `source`,
/// reuses that same pinned handle through format detection and structural dispatch, and
/// re-verifies post-read identity and any original Hugging Face snapshot link binding on both
/// success and error paths. Returns [`MetadataReport`].
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn inspect_pinned_source_with_policy(
    source: crate::hashing::PinnedInspectSource,
    options: &InspectOptions,
    policy: crate::hashing::HashPolicy,
) -> MetadataReport {
    inspect_pinned_source_with_hook(source, options, policy, || {}).0
}

/// Builds a fail-closed metadata report when enabling the Darwin no-materialization policy fails.
///
/// Accepts the logical source `path` and the underlying `error`. Returns a failed
/// [`MetadataReport`] recording `no_materialize_guard_failed` at [`DiagnosticStage::Input`]
/// without opening or probing the source file. Performs no I/O and cannot panic.
#[cfg(not(target_arch = "wasm32"))]
fn no_materialize_guard_failed_report(path: &Path, error: std::io::Error) -> MetadataReport {
    let mut report = MetadataReport::default();
    report.metadata.identity.path = path.to_path_buf();
    report.metadata.status = OperationStatus::Failed;
    report.metadata.completeness = Completeness::Unavailable;
    add_diagnostic(
        &mut report.metadata,
        DiagnosticStage::Input,
        DiagnosticSeverity::Error,
        "no_materialize_guard_failed",
        format!("failed to enable dataless no-materialization policy: {error}"),
        None,
    );
    report
}

/// Runs metadata-only inspection on an already-admitted [`crate::hashing::PinnedInspectSource`]
/// with a post-dispatch hook for deterministic concurrent-replacement testing.
///
/// Accepts an admitted source, metadata options, hash policy, and a closure executed immediately
/// before the post-read identity recheck. Enters [`crate::hashing::NoMaterializeGuard`] across
/// hashing, detection, structural dispatch, and companion enrichment so Darwin cloud-evicted
/// placeholders are never hydrated. Returns `(MetadataReport, Option<IdentityObservation>)`.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_pinned_source_with_hook(
    source: crate::hashing::PinnedInspectSource,
    options: &InspectOptions,
    policy: crate::hashing::HashPolicy,
    before_recheck: impl FnOnce(),
) -> (MetadataReport, Option<crate::hashing::IdentityObservation>) {
    let _no_materialize = match crate::hashing::NoMaterializeGuard::enter() {
        Ok(guard) => guard,
        Err(error) => {
            return (
                no_materialize_guard_failed_report(source.path(), error),
                None,
            );
        }
    };
    let hashed = crate::hashing::hash_pinned_source_with_policy(source, policy);
    inspect_hashed_outcome_with_hook(hashed, options, before_recheck)
}

/// Runs metadata-only inspection with a post-dispatch hook for deterministic
/// concurrent-replacement testing.
///
/// Accepts a source path, metadata options, hash policy, and a closure executed
/// immediately after structural dispatch and before the post-read identity
/// recheck. Production callers pass a no-op closure. Enters
/// [`crate::hashing::NoMaterializeGuard`] across hashing, detection, structural
/// dispatch, and companion enrichment so Darwin cloud-evicted placeholders are
/// never hydrated. Returns the metadata report and initial identity observation.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_with_policy_and_hook(
    path: &Path,
    options: &InspectOptions,
    policy: crate::hashing::HashPolicy,
    before_recheck: impl FnOnce(),
) -> (MetadataReport, Option<crate::hashing::IdentityObservation>) {
    let _no_materialize = match crate::hashing::NoMaterializeGuard::enter() {
        Ok(guard) => guard,
        Err(error) => return (no_materialize_guard_failed_report(path, error), None),
    };
    let hashed = crate::hashing::hash_file_with_policy(path, policy);
    inspect_hashed_outcome_with_hook(hashed, options, before_recheck)
}

/// Completes format detection, structural dispatch, and post-read identity verification from
/// an already-completed [`crate::hashing::HashOutcome`] without reopening the source by pathname.
///
/// Accepts `hashed`, metadata-only `options`, and `before_recheck`. Requires a valid rewound
/// `pinned_file` (never falling back to pathname-based `detect::identify` or reader opens when
/// rewinding failed or the handle is absent), and runs `verify_unchanged_after_read` using the
/// retained `pinned_file` on both success and failure paths (including rewind failures). Returns
/// `(MetadataReport, Option<IdentityObservation>)`.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_hashed_outcome_with_hook(
    hashed: crate::hashing::HashOutcome,
    options: &InspectOptions,
    before_recheck: impl FnOnce(),
) -> (MetadataReport, Option<crate::hashing::IdentityObservation>) {
    let mut report = MetadataReport::default();
    let validated_path = hashed.identity.path.clone();
    let file_len = hashed.identity.byte_size;
    let expected_observation = hashed.observation;
    let mut pinned_file = hashed.pinned_file;
    let rewind_failed = hashed.rewind_failed;
    report.metadata.identity = hashed.identity;
    report.metadata.digest = hashed.digest;
    report.metadata.diagnostics.extend(hashed.diagnostics);
    if !hashed.input_valid || rewind_failed || pinned_file.is_none() || file_len.is_none() {
        if rewind_failed
            && !report
                .metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "source_rewind_failed")
        {
            add_diagnostic(
                &mut report.metadata,
                DiagnosticStage::Hashing,
                DiagnosticSeverity::Error,
                "source_rewind_failed",
                "failed to rewind pinned source handle after hashing",
                None,
            );
        } else if hashed.input_valid && (pinned_file.is_none() || file_len.is_none()) {
            add_diagnostic(
                &mut report.metadata,
                DiagnosticStage::Input,
                DiagnosticSeverity::Error,
                "source_handle_unavailable",
                "pinned source file handle unavailable after hashing; refusing pathname reopen",
                None,
            );
        }
        report.metadata.status = OperationStatus::Failed;
        before_recheck();
        if report.metadata.identity.consistency != ConsistencyStatus::SourceChanged
            && let Some(ref expected) = expected_observation
            && !crate::hashing::verify_unchanged_after_read(
                &validated_path,
                pinned_file.as_ref(),
                expected,
            )
        {
            record_source_changed_during_read(&mut report.metadata);
        }
        return (report, None);
    }
    let extension = crate::detect::extension(&validated_path);
    let detect_result = {
        let file = pinned_file
            .as_mut()
            .expect("pinned_file verified present above");
        let len = file_len.expect("file_len verified present above");
        crate::detect::identify_from_file(file, len, &extension)
    };
    match detect_result {
        Ok(format) => report.metadata.format = format,
        Err(error) => {
            add_diagnostic(
                &mut report.metadata,
                DiagnosticStage::Detection,
                DiagnosticSeverity::Error,
                "detection_failed",
                error,
                None,
            );
            report.metadata.status = OperationStatus::Failed;
            before_recheck();
            if let Some(ref expected) = expected_observation
                && !crate::hashing::verify_unchanged_after_read(
                    &validated_path,
                    pinned_file.as_ref(),
                    expected,
                )
            {
                record_source_changed_during_read(&mut report.metadata);
            }
            return (report, expected_observation);
        }
    }
    if let Err(error) = dispatch(
        &validated_path,
        pinned_file
            .as_mut()
            .expect("pinned_file verified present above"),
        file_len.expect("file_len verified present above"),
        options,
        &mut report.metadata,
    ) {
        reader_error(&mut report.metadata, error);
    }
    before_recheck();
    if let Some(ref expected) = expected_observation
        && !crate::hashing::verify_unchanged_after_read(
            &validated_path,
            pinned_file.as_ref(),
            expected,
        )
    {
        record_source_changed_during_read(&mut report.metadata);
    }
    finalize(&mut report.metadata);
    (report, expected_observation)
}

/// Reports whether the compiled raster header/pixel reader supports decoding `mime` or `extension`.
///
/// Accepts the detected MIME type (empty when absent), literal normalized
/// filename suffix, and detection basis (`"bytes"` or `"extension"`). Returns
/// `true` only when the compiled `image` crate enables reading for the resolved
/// raster format. Extension fallback runs only when `basis == "extension"` and
/// `mime` is absent or generic (`application/octet-stream` / `text/plain`), so
/// a byte-confirmed unsupported raster (such as a PSD named `.png`) never enters
/// the decoder. Formats classified as `"images"` without a compiled decoder
/// (such as PSD, HEIC, or AVIF without an AVIF decoder feature) return `false`.
/// Performs no I/O and cannot fail.
pub(crate) fn is_supported_raster_format(mime: &str, extension: &str, basis: &str) -> bool {
    let from_mime = if mime.is_empty() {
        None
    } else {
        image::ImageFormat::from_mime_type(mime).or(match mime {
            "image/x-bmp" | "image/x-ms-bmp" => Some(image::ImageFormat::Bmp),
            "image/x-icon" | "image/vnd.microsoft.icon" => Some(image::ImageFormat::Ico),
            "image/x-portable-bitmap"
            | "image/x-portable-graymap"
            | "image/x-portable-pixmap"
            | "image/x-portable-anymap" => Some(image::ImageFormat::Pnm),
            "image/x-tga" | "image/x-targa" => Some(image::ImageFormat::Tga),
            "image/vnd.ms-dds" | "image/vnd-ms.dds" => Some(image::ImageFormat::Dds),
            "image/x-exr" => Some(image::ImageFormat::OpenExr),
            "image/vnd.radiance" => Some(image::ImageFormat::Hdr),
            "image/x-farbfeld" => Some(image::ImageFormat::Farbfeld),
            "image/qoi" => Some(image::ImageFormat::Qoi),
            _ => None,
        })
    };
    if let Some(format) = from_mime {
        return format.reading_enabled();
    }
    if basis == "extension"
        && (mime.is_empty() || matches!(mime, "application/octet-stream" | "text/plain"))
        && !extension.is_empty()
        && let Some(format) = image::ImageFormat::from_extension(extension)
    {
        return format.reading_enabled();
    }
    false
}

/// Checks whether any seekable reader begins with the 8-byte OLE2 MS-CFB magic header.
///
/// Accepts a mutable seekable `reader` and its verified `file_len`. Rewinds to byte `0`, reads
/// 8 bytes, rewinds back to byte `0`, and returns `true` iff the prefix equals
/// [`crate::legacy_office::OLE_MAGIC`]. Returns `false` on short streams or seek/read errors.
pub(crate) fn is_ole_header_from_reader<R: Read + Seek>(reader: &mut R, file_len: u64) -> bool {
    if file_len < crate::legacy_office::OLE_MAGIC.len() as u64 {
        return false;
    }
    if reader.seek(std::io::SeekFrom::Start(0)).is_err() {
        return false;
    }
    let mut magic = [0u8; 8];
    let matched = reader.read_exact(&mut magic).is_ok() && magic == crate::legacy_office::OLE_MAGIC;
    let _ = reader.seek(std::io::SeekFrom::Start(0));
    matched
}

/// Checks whether an already-opened pinned file begins with the 8-byte OLE2 MS-CFB magic header.
///
/// Accepts a mutable pinned [`std::fs::File`] and its verified `file_len`. Delegates directly
/// to [`is_ole_header_from_reader`] without reopening by pathname. Returns `true` iff the prefix
/// matches [`crate::legacy_office::OLE_MAGIC`], or `false` on short files or I/O errors.
#[cfg(not(target_arch = "wasm32"))]
fn is_ole_header_from_file(file: &mut std::fs::File, file_len: u64) -> bool {
    is_ole_header_from_reader(file, file_len)
}

/// Reports whether a detected MIME string identifies a ZIP-backed archive or Office/ODF/EPUB/iWork package.
///
/// Accepts the lowercase or mixed-case detected MIME string. Returns `true` for
/// generic ZIP, EPUB, OOXML (including macro-enabled and binary `.xlsb` `.12`
/// media types), ODF, and iWork package media types. Performs no I/O and cannot fail.
fn is_zip_package_mime(mime: &str) -> bool {
    matches!(
        mime,
        "application/zip" | "application/epub+zip" | "application/vnd.google-earth.kmz"
    ) || mime.starts_with("application/vnd.openxmlformats-officedocument.")
        || mime.starts_with("application/vnd.oasis.opendocument.")
        || mime.starts_with("application/vnd.apple.")
        || mime.eq_ignore_ascii_case("application/vnd.ms-word.document.macroEnabled.12")
        || mime.eq_ignore_ascii_case("application/vnd.ms-word.template.macroEnabled.12")
        || mime.eq_ignore_ascii_case("application/vnd.ms-powerpoint.presentation.macroEnabled.12")
        || mime.eq_ignore_ascii_case("application/vnd.ms-powerpoint.slideshow.macroEnabled.12")
        || mime.eq_ignore_ascii_case("application/vnd.ms-powerpoint.template.macroEnabled.12")
        || mime.eq_ignore_ascii_case("application/vnd.ms-excel.sheet.macroEnabled.12")
        || mime.eq_ignore_ascii_case("application/vnd.ms-excel.sheet.binary.macroEnabled.12")
        || mime.eq_ignore_ascii_case("application/vnd.ms-excel.template.macroEnabled.12")
        || mime.eq_ignore_ascii_case("application/vnd.ms-excel.addin.macroEnabled.12")
}

/// Checks whether any seekable reader begins with Classic TIFF (`42`) or BigTIFF (`43`) magic.
///
/// Accepts a mutable seekable `reader` and its verified `file_len`. Rewinds to byte `0`, reads
/// up to 16 bytes, rewinds back to byte `0`, and delegates to
/// [`crate::geospatial::is_tiff_or_bigtiff_magic`]. Returns `false` on short streams or I/O errors.
#[cfg(not(target_arch = "wasm32"))]
fn is_tiff_header_from_reader<R: Read + Seek>(reader: &mut R, file_len: u64) -> bool {
    if file_len < 8 {
        return false;
    }
    if reader.seek(std::io::SeekFrom::Start(0)).is_err() {
        return false;
    }
    let to_read = file_len.min(16) as usize;
    let mut header = [0u8; 16];
    let matched = reader.read_exact(&mut header[..to_read]).is_ok()
        && crate::geospatial::is_tiff_or_bigtiff_magic(&header[..to_read]);
    let _ = reader.seek(std::io::SeekFrom::Start(0));
    matched
}

/// Checks whether any seekable reader begins with the 16-byte SQLite3 magic header.
///
/// Accepts a mutable seekable `reader` and its verified `file_len`. Rewinds to byte `0`, reads
/// 16 bytes, rewinds back to byte `0`, and returns `true` iff they equal `b"SQLite format 3\0"`.
/// Returns `false` on short streams or seek/read errors.
pub(crate) fn is_sqlite_header_from_reader<R: Read + Seek>(reader: &mut R, file_len: u64) -> bool {
    const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";
    if file_len < SQLITE_MAGIC.len() as u64 {
        return false;
    }
    if reader.seek(std::io::SeekFrom::Start(0)).is_err() {
        return false;
    }
    let mut magic = [0u8; 16];
    let matched = reader.read_exact(&mut magic).is_ok() && &magic == SQLITE_MAGIC;
    let _ = reader.seek(std::io::SeekFrom::Start(0));
    matched
}

/// Checks whether an already-opened pinned file begins with the 16-byte SQLite3 magic header.
///
/// Accepts a mutable pinned [`std::fs::File`] and its verified `file_len`. Delegates directly
/// to [`is_sqlite_header_from_reader`] without reopening by pathname. Returns `true` iff the
/// prefix matches `b"SQLite format 3\0"`, or `false` on short files or I/O errors.
#[cfg(not(target_arch = "wasm32"))]
fn is_sqlite_header_from_file(file: &mut std::fs::File, file_len: u64) -> bool {
    is_sqlite_header_from_reader(file, file_len)
}

/// Dispatches to one dedicated structural metadata reader through the already-opened pinned handle.
///
/// Accepts validated logical path, the pinned read-only [`std::fs::File`] handle and verified
/// `file_len` from hashing, options, and metadata with identity and format already set. Routes
/// every structural reader directly through `pinned_file` (never reopening `path` by pathname).
/// Returns unit after populating metadata or a parser/I/O error.
#[cfg(not(target_arch = "wasm32"))]
fn dispatch(
    path: &Path,
    pinned_file: &mut std::fs::File,
    file_len: u64,
    options: &InspectOptions,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    let extension = metadata.format.extension.clone();
    let mime = metadata.format.detected_mime.as_deref().unwrap_or("");
    let zip_mime = is_zip_package_mime(mime);
    let ole_mime = matches!(
        mime,
        "application/x-cfb"
            | "application/msword"
            | "application/vnd.ms-powerpoint"
            | "application/vnd.ms-excel"
            | "application/vnd.ms-outlook"
    );
    let zip_ext = metadata.format.basis == "extension"
        && matches!(
            extension.as_str(),
            "zip"
                | "cbz"
                | "epub"
                | "docx"
                | "docm"
                | "dotx"
                | "dotm"
                | "xlsx"
                | "xlsm"
                | "xlsb"
                | "xltx"
                | "xltm"
                | "xlam"
                | "pptx"
                | "pptm"
                | "ppsx"
                | "ppsm"
                | "potx"
                | "potm"
                | "odt"
                | "ott"
                | "ods"
                | "ots"
                | "odp"
                | "otp"
                | "pages"
                | "numbers"
                | "key"
                | "kmz"
                | "shz"
        );
    let ole_ext = metadata.format.basis == "extension"
        && matches!(
            extension.as_str(),
            "doc" | "dot" | "ppt" | "pps" | "pot" | "xls" | "xlt" | "xla" | "msg"
        );
    if metadata.format.bucket == "AI Models" {
        inspect_model(path, Some(pinned_file), Some(file_len), options, metadata);
        Ok(())
    } else if zip_mime {
        inspect_archive(pinned_file, file_len, options, metadata)
    } else if ole_mime {
        inspect_ole(pinned_file, file_len, metadata)
    } else if zip_ext {
        if is_ole_header_from_file(pinned_file, file_len) {
            inspect_ole(pinned_file, file_len, metadata)
        } else {
            inspect_archive(pinned_file, file_len, options, metadata)
        }
    } else if ole_ext {
        inspect_ole(pinned_file, file_len, metadata)
    } else if matches!(mime, "application/rtf" | "text/rtf")
        || (metadata.format.basis == "extension" && extension == "rtf")
    {
        inspect_rtf(pinned_file, file_len, metadata)
    } else if mime == "application/vnd.wordperfect"
        || crate::wordperfect::is_wpc_header_from_reader(pinned_file, file_len)
        || (metadata.format.basis == "extension"
            && matches!(extension.as_str(), "wpd" | "wp" | "wp5" | "wp6"))
    {
        crate::wordperfect::inspect_wordperfect_reader(pinned_file, file_len, metadata)
    } else if mime == "text/x-opml"
        || ((metadata.format.basis == "extension"
            || matches!(mime, "application/xml" | "text/xml"))
            && extension == "opml")
    {
        crate::opml::inspect_opml_reader(pinned_file, file_len, metadata)
    } else if matches!(mime, "text/html" | "application/xhtml+xml")
        || ((metadata.format.basis == "extension"
            || matches!(mime, "application/xml" | "text/xml"))
            && matches!(extension.as_str(), "html" | "htm" | "xhtml" | "xht"))
    {
        crate::web::inspect_html_reader(pinned_file, file_len, metadata)
    } else if mime == "multipart/related"
        || (metadata.format.basis == "extension" && matches!(extension.as_str(), "mhtml" | "mht"))
    {
        crate::web::inspect_mhtml_reader(pinned_file, file_len, metadata)
    } else if mime == "message/rfc822"
        || (metadata.format.basis == "extension" && extension == "eml")
    {
        crate::email::inspect_eml_reader(pinned_file, file_len, metadata)
    } else if mime.contains("mobipocket")
        || mime == "application/vnd.amazon.ebook"
        || (metadata.format.basis == "extension"
            && matches!(extension.as_str(), "mobi" | "azw" | "azw3" | "prc"))
    {
        inspect_mobi(pinned_file, file_len, options, metadata)
    } else if mime.contains("djvu")
        || (metadata.format.basis == "extension" && matches!(extension.as_str(), "djvu" | "djv"))
    {
        metadata.extraction_support = SupportStatus::IdentificationOnly;
        metadata.status = OperationStatus::Unsupported;
        metadata.completeness = Completeness::Exact;
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Info,
            "djvu_identification_only",
            "DjVu extraction is unsupported; identification only",
            None,
        );
        add_provenance(
            metadata,
            "djvu-identity",
            "static-boundary",
            FactSource::NativeStructure,
        );
        Ok(())
    } else if matches!(mime, "application/vnd.rar" | "application/x-rar-compressed")
        || (metadata.format.basis == "extension" && matches!(extension.as_str(), "cbr" | "rar"))
    {
        inspect_rar(pinned_file, file_len, options, metadata)
    } else if mime == "application/pdf"
        || (metadata.format.basis == "extension" && extension == "pdf")
    {
        crate::pdf::metadata_from_file(pinned_file, file_len, metadata, options.thumbnail.as_ref())
    } else if metadata.format.bucket == "Images"
        || matches!(extension.as_str(), "tif" | "tiff" | "geotiff")
        || is_tiff_header_from_reader(pinned_file, file_len)
    {
        if is_supported_raster_format(mime, &extension, &metadata.format.basis)
            || matches!(extension.as_str(), "tif" | "tiff" | "geotiff")
            || is_tiff_header_from_reader(pinned_file, file_len)
        {
            inspect_image(pinned_file, file_len, options, metadata)
        } else {
            metadata.extraction_support = SupportStatus::Unsupported;
            metadata.status = OperationStatus::Unsupported;
            metadata.completeness = Completeness::Unavailable;
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Info,
                "unsupported_image_format",
                "image format identification is available; raster decoder is unsupported",
                None,
            );
            Ok(())
        }
    } else if mime == "application/vnd.apache.parquet"
        || (metadata.format.basis == "extension" && extension == "parquet")
    {
        inspect_parquet(pinned_file, file_len, metadata)
    } else if matches!(
        mime,
        "application/vnd.apache.arrow.file"
            | "application/vnd.apache.arrow.stream"
            | "application/vnd.apache.arrow.feather"
    ) || (metadata.format.basis == "extension"
        && matches!(extension.as_str(), "arrow" | "feather" | "arrows" | "ipc"))
    {
        let expected_kind = match mime {
            "application/vnd.apache.arrow.file" => {
                Some(crate::shape::arrow::ArrowFormatKind::IpcFile)
            }
            "application/vnd.apache.arrow.stream" => {
                Some(crate::shape::arrow::ArrowFormatKind::IpcStream)
            }
            "application/vnd.apache.arrow.feather" => {
                Some(crate::shape::arrow::ArrowFormatKind::FeatherV1)
            }
            _ => None,
        };
        inspect_arrow(
            path,
            Some(pinned_file),
            Some(file_len),
            expected_kind,
            metadata,
        );
        Ok(())
    } else if matches!(mime, "application/vnd.sqlite3" | "application/x-sqlite3")
        || (matches!(extension.as_str(), "sqlite" | "sqlite3" | "db")
            && is_sqlite_header_from_file(pinned_file, file_len))
    {
        if matches!(extension.as_str(), "gpkg" | "gpkx") {
            crate::geospatial::inspect_geopackage_reader(pinned_file, file_len, metadata)
        } else {
            inspect_sqlite(pinned_file, file_len, metadata)
        }
    } else if matches!(extension.as_str(), "gpkg" | "gpkx")
        && is_sqlite_header_from_file(pinned_file, file_len)
    {
        crate::geospatial::inspect_geopackage_reader(pinned_file, file_len, metadata)
    } else if mime == "application/x-esri-shape"
        || (metadata.format.basis == "extension" && extension == "shp")
    {
        crate::geospatial::inspect_shapefile_reader(pinned_file, file_len, metadata)
    } else if mime == "application/geo+json"
        || ((metadata.format.basis == "extension" || mime == "application/json")
            && extension == "geojson")
    {
        crate::geospatial::inspect_geojson_reader(pinned_file, file_len, metadata)
    } else if mime == "application/vnd.google-earth.kml+xml"
        || ((metadata.format.basis == "extension"
            || matches!(mime, "application/xml" | "text/xml"))
            && extension == "kml")
    {
        crate::geospatial::inspect_geo_xml_reader(pinned_file, file_len, "kml", metadata)
    } else if mime == "application/gpx+xml"
        || ((metadata.format.basis == "extension"
            || matches!(mime, "application/xml" | "text/xml"))
            && extension == "gpx")
    {
        crate::geospatial::inspect_geo_xml_reader(pinned_file, file_len, "gpx", metadata)
    } else if mime == "application/gml+xml"
        || ((metadata.format.basis == "extension"
            || matches!(mime, "application/xml" | "text/xml"))
            && extension == "gml")
    {
        crate::geospatial::inspect_geo_xml_reader(pinned_file, file_len, "gml", metadata)
    } else if matches!(mime, "model/step" | "application/x-step")
        || (metadata.format.basis == "extension"
            && matches!(extension.as_str(), "ifc" | "stp" | "step"))
    {
        crate::cad::inspect_step_or_ifc_reader(pinned_file, file_len, metadata)
    } else if mime == "model/iges"
        || (metadata.format.basis == "extension" && matches!(extension.as_str(), "igs" | "iges"))
    {
        crate::cad::inspect_iges_reader(pinned_file, file_len, metadata)
    } else if mime == "image/vnd.dxf"
        || (metadata.format.basis == "extension" && extension == "dxf")
    {
        crate::cad::inspect_dxf_reader(pinned_file, file_len, metadata)
    } else if mime == "application/x-dbf"
        || (metadata.format.basis == "extension" && extension == "dbf")
    {
        crate::dbf::inspect_dbf_reader(pinned_file, file_len, metadata)
    } else if (metadata.format.basis == "extension" && matches!(extension.as_str(), "csv" | "tsv"))
        || matches!(mime, "text/csv" | "text/tab-separated-values")
    {
        inspect_csv(pinned_file, metadata)
    } else if mime == "application/json"
        || (metadata.format.basis == "extension" && extension == "json")
    {
        inspect_json(pinned_file, metadata)
    } else if matches!(
        mime,
        "application/jsonl" | "application/x-ndjson" | "application/ndjson"
    ) || (metadata.format.basis == "extension"
        && matches!(extension.as_str(), "jsonl" | "ndjson"))
    {
        inspect_jsonl(pinned_file, metadata)
    } else if matches!(mime, "application/xml" | "text/xml")
        || (metadata.format.basis == "extension" && extension == "xml")
    {
        inspect_xml(pinned_file, file_len, metadata)
    } else if matches!(
        mime,
        "application/yaml" | "text/yaml" | "application/x-yaml"
    ) || (metadata.format.basis == "extension"
        && matches!(extension.as_str(), "yaml" | "yml"))
    {
        inspect_yaml(pinned_file, metadata)
    } else if matches!(mime, "application/toml" | "text/toml")
        || (metadata.format.basis == "extension" && extension == "toml")
    {
        inspect_toml(pinned_file, metadata)
    } else if matches!(mime, "text/vtt" | "application/x-subrip")
        || (metadata.format.basis == "extension" && matches!(extension.as_str(), "vtt" | "srt"))
    {
        crate::subtitles::inspect_subtitle_reader(pinned_file, &extension, metadata)
    } else if mime == "application/x-tar"
        || (metadata.format.basis == "extension" && extension == "tar")
    {
        crate::media_and_archives::inspect_tar_reader(pinned_file, file_len, metadata)
    } else if matches!(mime, "application/gzip" | "application/x-gzip")
        || (metadata.format.basis == "extension"
            && matches!(extension.as_str(), "gz" | "tgz" | "tar.gz"))
    {
        crate::media_and_archives::inspect_gzip_reader(pinned_file, metadata)
    } else if mime == "application/x-7z-compressed"
        || (metadata.format.basis == "extension" && extension == "7z")
    {
        crate::media_and_archives::inspect_7z_reader(pinned_file, file_len, metadata)
    } else if metadata.format.bucket == "Audio" {
        metadata.extraction_support = SupportStatus::IdentificationOnly;
        crate::media_and_archives::inspect_audio_reader(pinned_file, file_len, metadata)
    } else if metadata.format.basis == "extension"
        && let Some(dialect) = crate::markup::MarkupDialect::from_extension(&extension)
    {
        crate::markup::inspect_markup_reader(pinned_file, file_len, dialect, metadata)
    } else if metadata.format.basis == "extension"
        && matches!(metadata.format.bucket.as_str(), "Text" | "Source Code")
    {
        inspect_text(pinned_file, file_len, metadata)
    } else {
        metadata.extraction_support = SupportStatus::Unsupported;
        metadata.status = OperationStatus::Unsupported;
        metadata.completeness = Completeness::Unavailable;
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Info,
            "unsupported_format",
            "format identification is available; metadata reader is unsupported",
            None,
        );
        Ok(())
    }
}

/// Converts a reader error into an operational failure or qualified cap result.
///
/// Accepts metadata and the reader error. Returns unit after recording a
/// content-free diagnostic. Cap exhaustion preserves partial metadata; other
/// parser and I/O failures mark the operation failed.
fn reader_error(metadata: &mut DocumentMetadata, error: Box<dyn std::error::Error>) {
    let message = error.to_string();
    let capped = message.contains("cap exceeded") || message.contains("budget exceeded");
    add_diagnostic(
        metadata,
        DiagnosticStage::Metadata,
        if capped {
            DiagnosticSeverity::Warning
        } else {
            DiagnosticSeverity::Error
        },
        if capped {
            "metadata_cap_exceeded"
        } else {
            "metadata_reader_failed"
        },
        message,
        None,
    );
    if capped {
        mark_partial(metadata);
    } else {
        metadata.status = OperationStatus::Failed;
        metadata.completeness = Completeness::Partial;
    }
}

/// Applies aggregate hashing and reader outcomes after successful dispatch.
///
/// Accepts mutable metadata. Returns unit after assigning complete/partial/
/// unsupported/failed status. Failed hashing and thumbnail generation are
/// partial; operational reader errors remain failures.
fn finalize(metadata: &mut DocumentMetadata) {
    if metadata.digest.consistency != ConsistencyStatus::Consistent
        && metadata.status != OperationStatus::Failed
    {
        mark_partial(metadata);
    }
    if metadata.status == OperationStatus::Unknown {
        metadata.status = OperationStatus::Complete;
        if metadata.completeness == Completeness::Unavailable {
            metadata.completeness = Completeness::Exact;
        }
    }
}

/// Reads a bounded ZIP directory from a pinned regular file and dispatches package-specific structure.
///
/// Accepts the pinned [`std::fs::File`] handle, verified `file_len`, metadata `options`, and
/// destination `metadata`. Opens the archive via [`crate::archive::Archive::open_file`] without
/// reopening any pathname and delegates to [`inspect_archive_with_opened`]. Returns `Ok(())` or
/// a bounded archive/package reader error.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_archive(
    pinned_file: &mut std::fs::File,
    file_len: u64,
    options: &InspectOptions,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    let mut shell = structural_shell(&metadata.format.extension);
    let mut archive =
        crate::archive::Archive::open_file(pinned_file.try_clone()?, file_len, &mut shell)?;
    inspect_archive_with_opened(
        &mut archive,
        || {
            let mut file = pinned_file.try_clone()?;
            file.seek(std::io::SeekFrom::Start(0))?;
            Ok(file)
        },
        shell,
        options,
        metadata,
    )
}

/// Reads a bounded ZIP directory from a borrowed byte slice and dispatches package-specific structure.
///
/// Accepts raw ZIP `bytes`, metadata `options`, and destination `metadata`. Opens the archive
/// via [`crate::archive::Archive::open_bytes`] and delegates to [`inspect_archive_with_opened`]
/// with a zero-copy [`std::io::Cursor`] shape reader. Returns `Ok(())` or a bounded reader error.
#[allow(dead_code)]
pub(crate) fn inspect_archive_bytes(
    bytes: &[u8],
    options: &InspectOptions,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    let mut shell = structural_shell(&metadata.format.extension);
    let mut archive = crate::archive::Archive::open_bytes(bytes, &mut shell)?;
    inspect_archive_with_opened(
        &mut archive,
        || Ok(std::io::Cursor::new(bytes)),
        shell,
        options,
        metadata,
    )
}

/// Dispatches package-specific metadata inspection on an already-opened [`crate::archive::Archive<R>`].
///
/// Accepts a mutable audited archive `archive`, a deferred `open_shape_reader` closure yielding
/// a rewound seekable reader for streaming XLSX/ODS shape profiling, the pre-populated structural
/// `shell`, metadata `options`, and destination `metadata`. Returns `Ok(())` after populating
/// entry counts, schema identifiers, package properties, and optional thumbnails, or an error on
/// directory, XML, property, or entry-read failure.
fn inspect_archive_with_opened<R, S, F>(
    archive: &mut crate::archive::Archive<R>,
    open_shape_reader: F,
    shell: InspectReport,
    options: &InspectOptions,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()>
where
    R: Read + Seek,
    S: Read + Seek,
    F: FnOnce() -> ReaderResult<S>,
{
    for error in shell.errors {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "archive_name_warning",
            error.message,
            None,
        );
    }
    add_count(
        metadata,
        NativeUnit::ArchiveEntry,
        shell.counts.entries.map(|v| v as u64),
        FactSource::ContainerIndex,
        Completeness::Exact,
    );
    for entry in &shell.entries {
        add_schema(
            metadata,
            SchemaKind::ArchiveEntry,
            entry.name.clone(),
            FactSource::ContainerIndex,
        );
    }
    let has_encrypted_entries = archive.has_encrypted_entries();
    if has_encrypted_entries {
        metadata.encryption = EncryptionStatus::EncryptedInaccessible;
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Info,
            "encrypted_document",
            "ZIP archive contains encrypted entries",
            None,
        );
    }
    let unsafe_paths = archive
        .names
        .iter()
        .filter(|n| crate::media_and_archives::is_unsafe_archive_path(n))
        .count() as u64;
    if unsafe_paths > 0 {
        metadata.archive = Some(crate::reports::ArchiveMetadataSignals {
            format: Some("ZIP".to_owned()),
            uncompressed_bytes: None,
            unsafe_paths: Some(unsafe_paths),
        });
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "archive_unsafe_entry_paths",
            format!(
                "ZIP archive contains {unsafe_paths} entry path(s) with path traversal or absolute roots"
            ),
            None,
        );
    }

    match inspect_office_package(open_shape_reader, archive, options, metadata) {
        Ok(true) => return Ok(()),
        Ok(false) => {}
        Err(_) if has_encrypted_entries => {}
        Err(err) => return Err(err),
    }
    match inspect_epub(archive, options, metadata) {
        Ok(true) => return Ok(()),
        Ok(false) => {}
        Err(_) if has_encrypted_entries => {}
        Err(err) => return Err(err),
    }
    match inspect_iwork(archive, options, metadata) {
        Ok(true) => return Ok(()),
        Ok(false) => {}
        Err(_) if has_encrypted_entries => {}
        Err(err) => return Err(err),
    }
    if crate::geospatial::inspect_geo_zip(archive, metadata) {
        return Ok(());
    }
    match inspect_cbz(archive, options, metadata) {
        Ok(true) => return Ok(()),
        Ok(false) => {}
        Err(_) if has_encrypted_entries => {}
        Err(err) => return Err(err),
    }
    // Every specialized ZIP package reader (Office/ODF, EPUB, iWork, CBZ)
    // declined this archive, so byte inspection confirms it is a generic ZIP
    // archive rather than the family implied by any misleading container suffix.
    identify(
        metadata,
        "zip",
        "application/zip",
        "ZIP",
        "Archives",
        "zip-directory",
    );
    if !has_encrypted_entries && metadata.encryption == EncryptionStatus::Unknown {
        metadata.encryption = EncryptionStatus::NotEncrypted;
    }
    // COND-07: a generic ZIP listing identifies entries but the reader produces
    // no native content units, so the support fact must agree with actual
    // extraction: identification only, exactly like the documented "no content
    // units" boundary. Office/EPUB packages keep their own supported paths.
    metadata.extraction_support = SupportStatus::IdentificationOnly;
    add_diagnostic(
        metadata,
        DiagnosticStage::Metadata,
        DiagnosticSeverity::Info,
        "zip_listing_identification_only",
        "generic ZIP entry listing supports identification only; no native content units are extracted",
        None,
    );
    add_provenance(
        metadata,
        "zip-directory",
        "central-directory-declared",
        FactSource::ContainerIndex,
    );
    if let Some(thumbnail) = &options.thumbnail {
        for name in [
            "docProps/thumbnail.jpeg",
            "docProps/thumbnail.png",
            "Thumbnails/thumbnail.png",
        ] {
            if let Some(bytes) = archive.read(name)? {
                let result = write_thumbnail(
                    std::io::Cursor::new(bytes),
                    thumbnail,
                    FactSource::EmbeddedProperty,
                )
                .map_err(|error| error.to_string().into());
                thumbnail_result(metadata, result);
                break;
            }
        }
    }
    Ok(())
}

/// Maps one package-property node to the allowlisted v2 metadata field.
///
/// Accepts namespace and local property name. Returns the permitted field or
/// `None` for body, row, statistic, and unrecognised properties. No values are
/// read and no failure states occur.
fn property_field(namespace: &str, name: &str, is_odf_meta: bool) -> Option<EmbeddedMetadataField> {
    const DC: &str = "http://purl.org/dc/elements/1.1/";
    const DCT: &str = "http://purl.org/dc/terms/";
    const META: &str = "urn:oasis:names:tc:opendocument:xmlns:meta:1.0";
    const APP: &str = "http://schemas.openxmlformats.org/officeDocument/2006/extended-properties";
    match (namespace, name) {
        (DC, "title") => Some(EmbeddedMetadataField::Title),
        (DC, "subject") => Some(EmbeddedMetadataField::Subject),
        (META, "initial-creator") => Some(EmbeddedMetadataField::Author),
        (DC, "creator") if !is_odf_meta => Some(EmbeddedMetadataField::Author),
        (DC, "language") => Some(EmbeddedMetadataField::Language),
        (DCT, "created") | (META, "creation-date") => Some(EmbeddedMetadataField::CreatedAt),
        (DCT, "modified") => Some(EmbeddedMetadataField::ModifiedAt),
        (DC, "date") if is_odf_meta => Some(EmbeddedMetadataField::ModifiedAt),
        (META, "generator") => Some(EmbeddedMetadataField::Creator),
        (_, "keywords") => Some(EmbeddedMetadataField::Keywords),
        (_, "creator") => Some(EmbeddedMetadataField::Creator),
        (_, "producer") => Some(EmbeddedMetadataField::Producer),
        (APP, "Application") => Some(EmbeddedMetadataField::Application),
        _ => None,
    }
}

/// Reads only allowlisted Office, ODF, or EPUB embedded properties plus content-free
/// central-directory triage signals (`vbaProject.bin`, comments, revisions, external links,
/// embedded objects, charts, pivot tables, and `docProps/custom.xml` property key names).
///
/// Accepts an open archive over any seekable reader and destination metadata. Returns unit after
/// adding sourced properties. Missing property parts are optional; malformed present XML and
/// entry-cap errors are returned. No document body part is visited.
fn office_properties<R: Read + Seek>(
    archive: &mut crate::archive::Archive<R>,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    const DC: &str = "http://purl.org/dc/elements/1.1/";
    for name in ["docProps/core.xml", "docProps/app.xml", "meta.xml"] {
        if !archive.names.iter().any(|entry| entry == name) {
            continue;
        }
        let is_odf_meta = name == "meta.xml";
        let root = crate::office::read_xml(archive, name)?;
        let mut odf_dc_creator: Option<String> = None;
        let mut odf_has_initial_creator = false;
        root.visit(&mut |node| {
            if node.children().next().is_some() {
                return;
            }
            let value = node.text();
            if value.trim().is_empty() {
                return;
            }
            if is_odf_meta && node.ns == DC && node.name == "creator" {
                odf_dc_creator = Some(value);
                return;
            }
            if let Some(field) = property_field(&node.ns, &node.name, is_odf_meta) {
                if is_odf_meta && field == EmbeddedMetadataField::Author {
                    odf_has_initial_creator = true;
                }
                add_property(metadata, field, value, Completeness::Exact);
            }
        });
        // ODF stores original author in `meta:initial-creator` and last modifier in `dc:creator`.
        // Fall back to `dc:creator` as Author only when `meta:initial-creator` is absent.
        if is_odf_meta
            && !odf_has_initial_creator
            && let Some(fallback_author) = odf_dc_creator
        {
            add_property(
                metadata,
                EmbeddedMetadataField::Author,
                fallback_author,
                Completeness::Exact,
            );
        }
    }

    populate_office_package_signals(archive, metadata);
    Ok(())
}

/// Inspects content-free active-content and structural triage signals from an already-opened
/// OOXML/ODF ZIP central directory plus `docProps/custom.xml` property key names (zero values).
fn populate_office_package_signals<R: Read + Seek>(
    archive: &mut crate::archive::Archive<R>,
    metadata: &mut DocumentMetadata,
) {
    let mut signals = metadata.office.take().unwrap_or_default();
    let mut embedded_objects = 0u64;
    let mut charts = 0u64;
    let mut pivot_tables = 0u64;

    for raw in &archive.names {
        let lower = raw.to_ascii_lowercase();
        if lower.ends_with("vbaproject.bin")
            || lower.starts_with("basic/")
            || lower.starts_with("scripts/")
        {
            signals.has_macros = Some(true);
        }
        if lower == "word/comments.xml"
            || lower == "word/commentsextended.xml"
            || (lower.starts_with("ppt/comments/comment") && lower.ends_with(".xml"))
            || (lower.starts_with("xl/comments") && lower.ends_with(".xml"))
            || (lower.starts_with("xl/threadedcomments/") && lower.ends_with(".xml"))
        {
            signals.has_comments = Some(true);
        }
        if lower.starts_with("xl/revisions/") {
            signals.has_revisions = Some(true);
        }
        if lower.starts_with("xl/externallinks/") {
            signals.has_external_links = Some(true);
        }
        if (lower.starts_with("word/embeddings/")
            || lower.starts_with("ppt/embeddings/")
            || lower.starts_with("xl/embeddings/"))
            && !lower.ends_with('/')
        {
            embedded_objects += 1;
        }
        if lower.contains("/charts/chart") && lower.ends_with(".xml") {
            charts += 1;
        }
        if lower.starts_with("xl/pivottables/pivottable") && lower.ends_with(".xml") {
            pivot_tables += 1;
        }
    }

    if embedded_objects > 0 {
        signals.embedded_objects = Some(embedded_objects);
    }
    if charts > 0 {
        signals.charts = Some(charts);
    }
    if pivot_tables > 0 {
        signals.pivot_tables = Some(pivot_tables);
    }

    // Read only property key names (never values) from docProps/custom.xml.
    if archive.names.iter().any(|n| n == "docProps/custom.xml")
        && let Ok(root) = crate::office::read_xml(archive, "docProps/custom.xml")
    {
        let mut keys = Vec::new();
        root.visit(&mut |node| {
            if keys.len() >= 256 {
                return;
            }
            if node.name == "property"
                && let Some(prop_name) = node.attr("name")
            {
                let trimmed = prop_name.trim();
                if !trimmed.is_empty() && !keys.iter().any(|k| k == trimmed) {
                    keys.push(crate::opml::truncate_chars(trimmed, 128));
                }
            }
        });
        if !keys.is_empty() {
            signals.custom_property_keys = keys;
        }
    }

    if !signals.is_empty() {
        metadata.office = Some(signals);
    }
}

/// Counts PPTX hidden slides (`show="0"` on the `<p:sld>` root tag) via a bounded prefix scan
/// without parsing slide body text.
fn count_hidden_pptx_slides<R: Read + Seek>(archive: &mut crate::archive::Archive<R>) -> u64 {
    let slide_parts: Vec<String> = archive
        .names
        .iter()
        .filter(|n| {
            let l = n.to_ascii_lowercase();
            l.starts_with("ppt/slides/slide") && l.ends_with(".xml")
        })
        .take(512)
        .cloned()
        .collect();
    let mut hidden = 0u64;
    for part in slide_parts {
        if let Ok(Some(prefix)) = archive.read_prefix(&part, 4096) {
            let s = String::from_utf8_lossy(&prefix);
            if let Some(sld_pos) = s.find(":sld").or_else(|| s.find("<sld")) {
                let tail = &s[sld_pos..];
                if let Some(end) = tail.find('>') {
                    let open_tag = &tail[..end];
                    if open_tag.contains("show=\"0\"") || open_tag.contains("show='0'") {
                        hidden += 1;
                    }
                }
            }
        }
    }
    hidden
}

/// Classified OOXML main document part resolved from `[Content_Types].xml`.
enum OoxmlMainKind {
    /// Standard XML-based OOXML document, presentation, workbook, or out-of-scope template.
    Xml {
        extension: &'static str,
        namespace: &'static str,
        root_name: &'static str,
        mime: &'static str,
        name: &'static str,
        bucket: &'static str,
        supported: bool,
    },
    /// Binary Excel workbook (`xl/workbook.bin`) parsed via bounded BIFF12 `BrtBundleSh` records.
    Xlsb {
        mime: &'static str,
        name: &'static str,
    },
}

/// Inspects an ODF manifest for `<manifest:encryption-data>` without decrypting payloads.
///
/// Accepts an open ZIP archive over any seekable reader. Returns `Ok(true)` when
/// `META-INF/manifest.xml` declares encrypted entries, `Ok(false)` when absent or unencrypted,
/// or a bounded XML/archive error on malformed manifest XML.
fn odf_manifest_declares_encryption<R: Read + Seek>(
    archive: &mut crate::archive::Archive<R>,
) -> ReaderResult<bool> {
    const MANIFEST_NS: &str = "urn:oasis:names:tc:opendocument:xmlns:manifest:1.0";
    if !archive
        .names
        .iter()
        .any(|name| name == "META-INF/manifest.xml")
    {
        return Ok(false);
    }
    let manifest = crate::office::read_xml(archive, "META-INF/manifest.xml")?;
    Ok(!manifest
        .descendants(MANIFEST_NS, "encryption-data")
        .is_empty())
}

/// Maps a bounded [`crate::legacy_office::EncryptionState`] into the report [`EncryptionStatus`].
///
/// Accepts an [`crate::legacy_office::EncryptionState`] reference. Returns the
/// corresponding [`EncryptionStatus`]. Performs no I/O and cannot fail.
fn map_legacy_encryption(state: &crate::legacy_office::EncryptionState) -> EncryptionStatus {
    match state {
        crate::legacy_office::EncryptionState::None => EncryptionStatus::NotEncrypted,
        crate::legacy_office::EncryptionState::Locked(_) => EncryptionStatus::EncryptedInaccessible,
        crate::legacy_office::EncryptionState::Unknown(_) => EncryptionStatus::Unknown,
    }
}

/// Inspects OOXML and ODF package structure without extracting document text.
///
/// Accepts a deferred `open_shape_reader` closure for streaming spreadsheet shape profiling,
/// open `archive` over any seekable reader, `options`, and `metadata`. Returns `true` when an
/// OOXML/ODF package (including macro variants, supported Word/presentation templates, binary
/// `.xlsb` workbooks, or out-of-scope spreadsheet templates) was identified, `false` for another
/// ZIP family, or a structural error. Counts come from elements and workbook/slide declarations,
/// XLSX/XLSM/ODS spreadsheets attach a bounded zero-content `ShapeProfile::MultiTable`, and
/// binary `.xlsb` exposes `BrtBundleSh` directory metadata while deferring legacy `MultiTable`
/// classification.
fn inspect_office_package<R, S, F>(
    open_shape_reader: F,
    archive: &mut crate::archive::Archive<R>,
    options: &InspectOptions,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<bool>
where
    R: Read + Seek,
    S: Read + Seek,
    F: FnOnce() -> ReaderResult<S>,
{
    if archive.names.iter().any(|name| name == "mimetype") {
        let bytes = archive.read("mimetype")?.ok_or("missing ODF mimetype")?;
        let mime = std::str::from_utf8(&bytes)?.trim();
        let (extension, body_kind, name, bucket, supported) = match mime {
            "application/vnd.oasis.opendocument.text" => {
                ("odt", "text", "OpenDocument text", "Office Docs", true)
            }
            "application/vnd.oasis.opendocument.text-template" => (
                "ott",
                "text",
                "OpenDocument text template",
                "Office Docs",
                true,
            ),
            "application/vnd.oasis.opendocument.presentation" => (
                "odp",
                "presentation",
                "OpenDocument presentation",
                "Presentations",
                true,
            ),
            "application/vnd.oasis.opendocument.presentation-template" => (
                "otp",
                "presentation",
                "OpenDocument presentation template",
                "Presentations",
                true,
            ),
            "application/vnd.oasis.opendocument.spreadsheet" => (
                "ods",
                "spreadsheet",
                "OpenDocument spreadsheet",
                "Spreadsheets",
                true,
            ),
            "application/vnd.oasis.opendocument.spreadsheet-template" => (
                "ots",
                "spreadsheet",
                "OpenDocument spreadsheet template",
                "Spreadsheets",
                false,
            ),
            _ => return Ok(false),
        };
        if odf_manifest_declares_encryption(archive)? {
            identify(metadata, extension, mime, name, bucket, "package-mimetype");
            metadata.encryption = EncryptionStatus::EncryptedInaccessible;
            metadata.extraction_support = if supported {
                SupportStatus::Supported
            } else {
                SupportStatus::Unsupported
            };
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Info,
                "encrypted_document",
                "ODF package declares encrypted content in manifest",
                None,
            );
            add_provenance(
                metadata,
                "odf-manifest",
                "encryption-check",
                FactSource::NativeStructure,
            );
            return Ok(true);
        }
        let root = crate::office::read_xml(archive, "content.xml")?;
        if !root.is(crate::odf::O, "document-content") {
            return Err("invalid ODF content namespace/root".into());
        }
        let body = root
            .children()
            .find(|node| node.is(crate::odf::O, "body"))
            .and_then(|node| {
                node.children()
                    .find(|node| node.is(crate::odf::O, body_kind))
            })
            .ok_or("ODF body does not match mimetype")?;
        identify(metadata, extension, mime, name, bucket, "package-mimetype");
        office_properties(archive, metadata)?;
        if !archive.has_encrypted_entries()
            && metadata.encryption != EncryptionStatus::EncryptedInaccessible
        {
            metadata.encryption = EncryptionStatus::NotEncrypted;
        }
        if !supported {
            metadata.extraction_support = SupportStatus::Unsupported;
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Info,
                "unsupported_spreadsheet_template",
                "spreadsheet template extraction is outside supported scope",
                None,
            );
            add_provenance(
                metadata,
                "odf-structure",
                "template-boundary",
                FactSource::NativeStructure,
            );
            return Ok(true);
        }
        match extension {
            "odt" | "ott" => {
                add_count(
                    metadata,
                    NativeUnit::Paragraph,
                    Some(
                        (body.descendants(crate::odf::T, "p").len()
                            + body.descendants(crate::odf::T, "h").len())
                            as u64,
                    ),
                    FactSource::NativeStructure,
                    Completeness::Exact,
                );
                add_count(
                    metadata,
                    NativeUnit::Table,
                    Some(body.descendants(crate::odf::TABLE, "table").len() as u64),
                    FactSource::NativeStructure,
                    Completeness::Exact,
                );
            }
            "odp" | "otp" => add_count(
                metadata,
                NativeUnit::Slide,
                Some(
                    body.children()
                        .filter(|node| {
                            node.is("urn:oasis:names:tc:opendocument:xmlns:drawing:1.0", "page")
                        })
                        .count() as u64,
                ),
                FactSource::NativeStructure,
                Completeness::Exact,
            ),
            "ods" => {
                let sheets: Vec<_> = body
                    .children()
                    .filter(|node| node.is(crate::odf::TABLE, "table"))
                    .collect();
                add_count(
                    metadata,
                    NativeUnit::Worksheet,
                    Some(sheets.len() as u64),
                    FactSource::NativeStructure,
                    Completeness::Exact,
                );
                for sheet in sheets {
                    if let Some(name) = sheet.attr_ns(crate::odf::TABLE, "name") {
                        add_schema(
                            metadata,
                            SchemaKind::Worksheet,
                            name,
                            FactSource::NativeStructure,
                        );
                    }
                }
                let ods_reader = open_shape_reader()?;
                attach_spreadsheet_shape(
                    metadata,
                    crate::shape::spreadsheet::profile_ods_reader(ods_reader),
                );
            }
            _ => unreachable!(),
        }
        // Detect ODF tracked changes and annotations on the already-parsed content.xml (zero prose).
        let odf_has_revisions = !root
            .descendants(crate::odf::T, "tracked-changes")
            .is_empty();
        let odf_has_comments = !root.descendants(crate::odf::O, "annotation").is_empty();
        if odf_has_revisions || odf_has_comments {
            let signals = metadata.office.get_or_insert_with(Default::default);
            if odf_has_revisions {
                signals.has_revisions = Some(true);
            }
            if odf_has_comments {
                signals.has_comments = Some(true);
            }
        }
        metadata.extraction_support = SupportStatus::Supported;
        add_provenance(
            metadata,
            "odf-structure",
            "package-xml",
            FactSource::NativeStructure,
        );
        embedded_package_thumbnail(archive, options, metadata)?;
        return Ok(true);
    }
    if !archive
        .names
        .iter()
        .any(|name| name == "[Content_Types].xml")
    {
        return Ok(false);
    }
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    let types = crate::office::read_xml(archive, "[Content_Types].xml")?;
    if !types.is(CT, "Types") {
        return Err("invalid OOXML content types root".into());
    }
    let mut main = None;
    for node in types.children().filter(|node| node.is(CT, "Override")) {
        let content_type = node.attr("ContentType").unwrap_or("").to_ascii_lowercase();
        let kind = match content_type.as_str() {
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml" => {
                Some(OoxmlMainKind::Xml {
                    extension: "docx",
                    namespace: crate::office::W,
                    root_name: "document",
                    mime: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    name: "Word document",
                    bucket: "Office Docs",
                    supported: true,
                })
            }
            "application/vnd.ms-word.document.macroenabled.main+xml" => Some(OoxmlMainKind::Xml {
                extension: "docm",
                namespace: crate::office::W,
                root_name: "document",
                mime: "application/vnd.ms-word.document.macroEnabled.12",
                name: "Word macro-enabled document",
                bucket: "Office Docs",
                supported: true,
            }),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml" => {
                Some(OoxmlMainKind::Xml {
                    extension: "dotx",
                    namespace: crate::office::W,
                    root_name: "document",
                    mime: "application/vnd.openxmlformats-officedocument.wordprocessingml.template",
                    name: "Word template",
                    bucket: "Office Docs",
                    supported: true,
                })
            }
            "application/vnd.ms-word.template.macroenabledtemplate.main+xml" => {
                Some(OoxmlMainKind::Xml {
                    extension: "dotm",
                    namespace: crate::office::W,
                    root_name: "document",
                    mime: "application/vnd.ms-word.template.macroEnabled.12",
                    name: "Word macro-enabled template",
                    bucket: "Office Docs",
                    supported: true,
                })
            }
            "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml" => {
                Some(OoxmlMainKind::Xml {
                    extension: "pptx",
                    namespace: crate::office::P,
                    root_name: "presentation",
                    mime: "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                    name: "PowerPoint presentation",
                    bucket: "Presentations",
                    supported: true,
                })
            }
            "application/vnd.ms-powerpoint.presentation.macroenabled.main+xml" => {
                Some(OoxmlMainKind::Xml {
                    extension: "pptm",
                    namespace: crate::office::P,
                    root_name: "presentation",
                    mime: "application/vnd.ms-powerpoint.presentation.macroEnabled.12",
                    name: "PowerPoint macro-enabled presentation",
                    bucket: "Presentations",
                    supported: true,
                })
            }
            "application/vnd.openxmlformats-officedocument.presentationml.slideshow.main+xml" => {
                Some(OoxmlMainKind::Xml {
                    extension: "ppsx",
                    namespace: crate::office::P,
                    root_name: "presentation",
                    mime: "application/vnd.openxmlformats-officedocument.presentationml.slideshow",
                    name: "PowerPoint slideshow",
                    bucket: "Presentations",
                    supported: true,
                })
            }
            "application/vnd.ms-powerpoint.slideshow.macroenabled.main+xml" => {
                Some(OoxmlMainKind::Xml {
                    extension: "ppsm",
                    namespace: crate::office::P,
                    root_name: "presentation",
                    mime: "application/vnd.ms-powerpoint.slideshow.macroEnabled.12",
                    name: "PowerPoint macro-enabled slideshow",
                    bucket: "Presentations",
                    supported: true,
                })
            }
            "application/vnd.openxmlformats-officedocument.presentationml.template.main+xml" => {
                Some(OoxmlMainKind::Xml {
                    extension: "potx",
                    namespace: crate::office::P,
                    root_name: "presentation",
                    mime: "application/vnd.openxmlformats-officedocument.presentationml.template",
                    name: "PowerPoint template",
                    bucket: "Presentations",
                    supported: true,
                })
            }
            "application/vnd.ms-powerpoint.template.macroenabled.main+xml" => {
                Some(OoxmlMainKind::Xml {
                    extension: "potm",
                    namespace: crate::office::P,
                    root_name: "presentation",
                    mime: "application/vnd.ms-powerpoint.template.macroEnabled.12",
                    name: "PowerPoint macro-enabled template",
                    bucket: "Presentations",
                    supported: true,
                })
            }
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml" => {
                Some(OoxmlMainKind::Xml {
                    extension: "xlsx",
                    namespace: crate::office::S,
                    root_name: "workbook",
                    mime: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    name: "Excel workbook",
                    bucket: "Spreadsheets",
                    supported: true,
                })
            }
            "application/vnd.ms-excel.sheet.macroenabled.main+xml" => Some(OoxmlMainKind::Xml {
                extension: "xlsm",
                namespace: crate::office::S,
                root_name: "workbook",
                mime: "application/vnd.ms-excel.sheet.macroEnabled.12",
                name: "Excel macro-enabled workbook",
                bucket: "Spreadsheets",
                supported: true,
            }),
            "application/vnd.ms-excel.sheet.binary.macroenabled.main" => {
                Some(OoxmlMainKind::Xlsb {
                    mime: "application/vnd.ms-excel.sheet.binary.macroEnabled.12",
                    name: "Excel binary workbook",
                })
            }
            "application/vnd.openxmlformats-officedocument.spreadsheetml.template.main+xml" => {
                Some(OoxmlMainKind::Xml {
                    extension: "xltx",
                    namespace: crate::office::S,
                    root_name: "workbook",
                    mime: "application/vnd.openxmlformats-officedocument.spreadsheetml.template",
                    name: "Excel template",
                    bucket: "Spreadsheets",
                    supported: false,
                })
            }
            "application/vnd.ms-excel.template.macroenabled.main+xml" => Some(OoxmlMainKind::Xml {
                extension: "xltm",
                namespace: crate::office::S,
                root_name: "workbook",
                mime: "application/vnd.ms-excel.template.macroEnabled.12",
                name: "Excel macro-enabled template",
                bucket: "Spreadsheets",
                supported: false,
            }),
            "application/vnd.ms-excel.addin.macroenabled.main+xml" => Some(OoxmlMainKind::Xml {
                extension: "xlam",
                namespace: crate::office::S,
                root_name: "workbook",
                mime: "application/vnd.ms-excel.addin.macroEnabled.12",
                name: "Excel macro-enabled add-in",
                bucket: "Spreadsheets",
                supported: false,
            }),
            _ => None,
        };
        if let Some(kind) = kind {
            if main.is_some() {
                return Err("ambiguous OOXML main parts".into());
            }
            let part = node
                .attr("PartName")
                .ok_or("main part has no name")?
                .trim_start_matches('/')
                .to_owned();
            main = Some((kind, part));
        }
    }
    let Some((kind, part)) = main else {
        return Ok(false);
    };
    if part
        .split('/')
        .any(|component| matches!(component, ".." | "." | ""))
        || part.contains('\\')
    {
        return Err("unsafe OOXML main part name".into());
    }

    match kind {
        OoxmlMainKind::Xlsb { mime, name } => {
            let wb_part = crate::legacy_office::resolve_xlsb_workbook_part_from_archive(archive)
                .map_err(std::io::Error::other)?;
            let workbook_bin = archive
                .read(&wb_part)?
                .ok_or("missing XLSB workbook part")?;
            let directory = crate::legacy_office::parse_xlsb_workbook_directory(&workbook_bin)?;
            let has_undecodable = directory
                .entries
                .iter()
                .any(crate::legacy_office::SheetDirectoryEntry::is_undecodable_placeholder);
            identify(
                metadata,
                "xlsb",
                mime,
                name,
                "Spreadsheets",
                "package-content-types",
            );
            office_properties(archive, metadata)?;
            let directory_encryption = map_legacy_encryption(&directory.encrypted);
            if directory_encryption == EncryptionStatus::EncryptedInaccessible {
                metadata.encryption = EncryptionStatus::EncryptedInaccessible;
            } else if !archive.has_encrypted_entries()
                && metadata.encryption != EncryptionStatus::EncryptedInaccessible
            {
                metadata.encryption = directory_encryption;
            }
            add_count(
                metadata,
                NativeUnit::Worksheet,
                Some(directory.entries.len() as u64),
                FactSource::NativeStructure,
                if has_undecodable {
                    Completeness::Partial
                } else {
                    Completeness::Exact
                },
            );
            for entry in &directory.entries {
                if entry.is_undecodable_placeholder() {
                    add_diagnostic(
                        metadata,
                        DiagnosticStage::Metadata,
                        DiagnosticSeverity::Warning,
                        "sheet_directory_entry_unreadable",
                        format!(
                            "XLSB worksheet directory entry {} could not be decoded",
                            entry.index
                        ),
                        Some(entry.index as u64),
                    );
                    mark_partial(metadata);
                } else {
                    add_schema(
                        metadata,
                        SchemaKind::Worksheet,
                        entry.name.clone(),
                        FactSource::NativeStructure,
                    );
                }
            }
            // Legacy XLSB MultiTable shape profiling is intentionally deferred per ADR-002.
            metadata.extraction_support = SupportStatus::Supported;
            add_provenance(
                metadata,
                "xlsb-directory",
                "brt-bundle-sh",
                FactSource::NativeStructure,
            );
            embedded_package_thumbnail(archive, options, metadata)?;
            Ok(true)
        }
        OoxmlMainKind::Xml {
            extension,
            namespace,
            root_name,
            mime,
            name,
            bucket,
            supported,
        } => {
            let canonical_part = if matches!(extension, "xlsx" | "xlsm") {
                crate::spreadsheet::resolve_canonical_ooxml_workbook_part(archive, &part)
            } else {
                part
            };
            let root = crate::office::read_xml(archive, &canonical_part)?;
            if !root.is(namespace, root_name) {
                return Err("OOXML main part namespace/root mismatch".into());
            }
            identify(
                metadata,
                extension,
                mime,
                name,
                bucket,
                "package-content-types",
            );
            office_properties(archive, metadata)?;
            if !archive.has_encrypted_entries()
                && metadata.encryption != EncryptionStatus::EncryptedInaccessible
            {
                metadata.encryption = EncryptionStatus::NotEncrypted;
            }
            if !supported {
                if matches!(extension, "xltx" | "xltm" | "xlam") {
                    let sheets = root.descendants(crate::office::S, "sheet");
                    add_count(
                        metadata,
                        NativeUnit::Worksheet,
                        Some(sheets.len() as u64),
                        FactSource::NativeStructure,
                        Completeness::Exact,
                    );
                    for sheet in sheets {
                        if let Some(sheet_name) = sheet.attr("name") {
                            add_schema(
                                metadata,
                                SchemaKind::Worksheet,
                                sheet_name,
                                FactSource::NativeStructure,
                            );
                        }
                    }
                }
                metadata.extraction_support = SupportStatus::Unsupported;
                add_diagnostic(
                    metadata,
                    DiagnosticStage::Metadata,
                    DiagnosticSeverity::Info,
                    "unsupported_spreadsheet_template",
                    "spreadsheet template or add-in extraction is outside supported scope",
                    None,
                );
                add_provenance(
                    metadata,
                    "ooxml-structure",
                    "template-boundary",
                    FactSource::NativeStructure,
                );
                return Ok(true);
            }
            match extension {
                "docx" | "docm" | "dotx" | "dotm" => {
                    add_count(
                        metadata,
                        NativeUnit::Paragraph,
                        Some(root.descendants(crate::office::W, "p").len() as u64),
                        FactSource::NativeStructure,
                        Completeness::Exact,
                    );
                    add_count(
                        metadata,
                        NativeUnit::Table,
                        Some(root.descendants(crate::office::W, "tbl").len() as u64),
                        FactSource::NativeStructure,
                        Completeness::Exact,
                    );
                    if !root.descendants(crate::office::W, "ins").is_empty()
                        || !root.descendants(crate::office::W, "del").is_empty()
                    {
                        metadata
                            .office
                            .get_or_insert_with(Default::default)
                            .has_revisions = Some(true);
                    }
                }
                "pptx" | "pptm" | "ppsx" | "ppsm" | "potx" | "potm" => {
                    add_count(
                        metadata,
                        NativeUnit::Slide,
                        Some(root.descendants(crate::office::P, "sldId").len() as u64),
                        FactSource::NativeStructure,
                        Completeness::Exact,
                    );
                    add_count(
                        metadata,
                        NativeUnit::Table,
                        Some(root.descendants(crate::office::A, "tbl").len() as u64),
                        FactSource::NativeStructure,
                        Completeness::Exact,
                    );
                    let hidden = count_hidden_pptx_slides(archive);
                    if hidden > 0 {
                        metadata
                            .office
                            .get_or_insert_with(Default::default)
                            .hidden_slides = Some(hidden);
                    }
                }
                "xlsx" | "xlsm" => {
                    let sheets = root.descendants(crate::office::S, "sheet");
                    add_count(
                        metadata,
                        NativeUnit::Worksheet,
                        Some(sheets.len() as u64),
                        FactSource::NativeStructure,
                        Completeness::Exact,
                    );
                    for sheet in sheets {
                        if let Some(name) = sheet.attr("name") {
                            add_schema(
                                metadata,
                                SchemaKind::Worksheet,
                                name,
                                FactSource::NativeStructure,
                            );
                        }
                    }
                    let xlsx_reader = open_shape_reader()?;
                    attach_spreadsheet_shape(
                        metadata,
                        crate::shape::spreadsheet::profile_xlsx_reader(xlsx_reader),
                    );
                }
                _ => unreachable!(),
            }
            metadata.extraction_support = SupportStatus::Supported;
            add_provenance(
                metadata,
                "ooxml-structure",
                "package-xml",
                FactSource::NativeStructure,
            );
            embedded_package_thumbnail(archive, options, metadata)?;
            Ok(true)
        }
    }
}

/// Inspects an OLE2 compound file (`.doc`, `.ppt`/`.pps`/`.pot`, `.xls`, or encrypted OOXML)
/// from a pinned native [`std::fs::File`] handle without invoking anydoc or leaking body content.
///
/// Accepts the pinned [`std::fs::File`] handle, its verified `file_len`, and mutable
/// [`DocumentMetadata`]. Delegates directly to [`inspect_ole_reader`] without reopening by
/// pathname. Returns `Ok(())` or a bounded container error.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_ole(
    pinned_file: &mut std::fs::File,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    inspect_ole_reader(pinned_file, file_len, metadata)
}

/// Inspects an OLE2 compound file directly from a borrowed byte slice without leaking body content.
///
/// Accepts raw OLE2 `bytes` and mutable [`DocumentMetadata`]. Delegates directly to
/// [`inspect_ole_reader`] over [`std::io::Cursor`]. Returns `Ok(())` or a bounded container error.
#[allow(dead_code)]
pub(crate) fn inspect_ole_bytes(bytes: &[u8], metadata: &mut DocumentMetadata) -> ReaderResult<()> {
    let mut cursor = std::io::Cursor::new(bytes);
    inspect_ole_reader(&mut cursor, bytes.len() as u64, metadata)
}

/// Inspects an OLE2 compound file from any seekable reader through bounded directory and
/// control-header reads without invoking anydoc or leaking body content.
///
/// Accepts a mutable seekable `reader`, its verified `file_len`, and mutable [`DocumentMetadata`].
/// Delegates container inspection to [`crate::legacy_office::inspect_ole_from_reader`], reports
/// confirmed or unknown encryption in `metadata.encryption` while preserving format capability in
/// `metadata.extraction_support`, and publishes BIFF8 worksheet counts and permitted names without
/// legacy `MultiTable` classification. Returns `Ok(())` or a bounded container error.
fn inspect_ole_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    use crate::legacy_office::{EncryptionState, OleDocumentKind};

    let literal_ext = metadata.format.extension.clone();
    let is_msg_hint = literal_ext == "msg"
        || metadata.format.detected_mime.as_deref() == Some("application/vnd.ms-outlook");
    let inspection = match crate::legacy_office::inspect_ole_from_reader(reader, file_len) {
        Ok(inspection) => inspection,
        Err(ole_err) => {
            if is_msg_hint && crate::email::inspect_msg_reader(reader, file_len, metadata).is_ok() {
                return Ok(());
            }
            return Err(ole_err.into());
        }
    };
    metadata.encryption = map_legacy_encryption(&inspection.encrypted);

    match inspection.kind {
        OleDocumentKind::WordDoc => {
            let (canonical_ext, display_name) = if literal_ext == "dot" {
                ("dot", "Microsoft Word template")
            } else {
                ("doc", "Microsoft Word document")
            };
            identify(
                metadata,
                canonical_ext,
                "application/msword",
                display_name,
                "Office Docs",
                "ole-directory",
            );
            metadata.extraction_support = SupportStatus::Supported;
            match &inspection.encrypted {
                EncryptionState::None => {}
                EncryptionState::Locked(reason) => add_diagnostic(
                    metadata,
                    DiagnosticStage::Metadata,
                    DiagnosticSeverity::Info,
                    "encrypted_document",
                    format!("OLE2 Word document is encrypted ({reason})"),
                    None,
                ),
                EncryptionState::Unknown(reason) => add_diagnostic(
                    metadata,
                    DiagnosticStage::Metadata,
                    DiagnosticSeverity::Warning,
                    "encryption_status_unknown",
                    format!("unable to confirm OLE2 Word encryption state ({reason})"),
                    None,
                ),
            }
            add_provenance(
                metadata,
                "ole-word-fib",
                "fib-header",
                FactSource::NativeStructure,
            );
        }
        OleDocumentKind::PowerPointPpt => {
            let canonical_ext = match literal_ext.as_str() {
                "pps" => "pps",
                "pot" => "pot",
                _ => "ppt",
            };
            identify(
                metadata,
                canonical_ext,
                "application/vnd.ms-powerpoint",
                "Microsoft PowerPoint presentation",
                "Presentations",
                "ole-directory",
            );
            add_count(
                metadata,
                NativeUnit::Document,
                Some(1),
                FactSource::NativeStructure,
                Completeness::Exact,
            );
            metadata.extraction_support = SupportStatus::Supported;
            match &inspection.encrypted {
                EncryptionState::None => {}
                EncryptionState::Locked(reason) => add_diagnostic(
                    metadata,
                    DiagnosticStage::Metadata,
                    DiagnosticSeverity::Info,
                    "encrypted_document",
                    format!("OLE2 PowerPoint presentation is encrypted ({reason})"),
                    None,
                ),
                EncryptionState::Unknown(reason) => add_diagnostic(
                    metadata,
                    DiagnosticStage::Metadata,
                    DiagnosticSeverity::Warning,
                    "encryption_status_unknown",
                    format!("unable to confirm OLE2 PowerPoint encryption state ({reason})"),
                    None,
                ),
            }
            add_provenance(
                metadata,
                "ole-powerpoint",
                "current-user-header",
                FactSource::NativeStructure,
            );
        }
        OleDocumentKind::ExcelXls => {
            let (canonical_ext, display_name, extractable) = match literal_ext.as_str() {
                "xlt" => (
                    "xlt",
                    "Microsoft Excel template",
                    SupportStatus::IdentificationOnly,
                ),
                "xla" => (
                    "xla",
                    "Microsoft Excel add-in",
                    SupportStatus::IdentificationOnly,
                ),
                _ => ("xls", "Microsoft Excel workbook", SupportStatus::Supported),
            };
            identify(
                metadata,
                canonical_ext,
                "application/vnd.ms-excel",
                display_name,
                "Spreadsheets",
                "ole-directory",
            );
            metadata.extraction_support = extractable;
            if let Some(directory) = &inspection.sheet_directory
                && !matches!(inspection.encrypted, EncryptionState::Locked(_))
            {
                let has_undecodable = directory
                    .entries
                    .iter()
                    .any(crate::legacy_office::SheetDirectoryEntry::is_undecodable_placeholder);
                let completeness =
                    if matches!(inspection.encrypted, EncryptionState::None) && !has_undecodable {
                        Completeness::Exact
                    } else {
                        Completeness::Partial
                    };
                add_count(
                    metadata,
                    NativeUnit::Worksheet,
                    Some(directory.entries.len() as u64),
                    FactSource::NativeStructure,
                    completeness,
                );
                for entry in &directory.entries {
                    if entry.is_undecodable_placeholder() {
                        add_diagnostic(
                            metadata,
                            DiagnosticStage::Metadata,
                            DiagnosticSeverity::Warning,
                            "sheet_directory_entry_unreadable",
                            format!(
                                "BIFF worksheet directory entry {} could not be decoded",
                                entry.index
                            ),
                            Some(entry.index as u64),
                        );
                        mark_partial(metadata);
                    } else {
                        add_schema(
                            metadata,
                            SchemaKind::Worksheet,
                            entry.name.clone(),
                            FactSource::NativeStructure,
                        );
                    }
                }
            }
            // Legacy XLS MultiTable shape profiling is intentionally deferred per ADR-002.
            match &inspection.encrypted {
                EncryptionState::None => {}
                EncryptionState::Locked(reason) => add_diagnostic(
                    metadata,
                    DiagnosticStage::Metadata,
                    DiagnosticSeverity::Info,
                    "encrypted_document",
                    format!("OLE2 Excel workbook is encrypted ({reason})"),
                    None,
                ),
                EncryptionState::Unknown(reason) => add_diagnostic(
                    metadata,
                    DiagnosticStage::Metadata,
                    DiagnosticSeverity::Warning,
                    "encryption_status_unknown",
                    format!("unable to confirm OLE2 Excel encryption state ({reason})"),
                    None,
                ),
            }
            add_provenance(
                metadata,
                "ole-biff-directory",
                "boundsheet8",
                FactSource::NativeStructure,
            );
        }
        OleDocumentKind::EncryptedOoxml => {
            match literal_ext.as_str() {
                "docx" | "docm" | "dotx" | "dotm" => {
                    identify(
                        metadata,
                        &literal_ext,
                        "application/x-cfb",
                        "Encrypted Office Open XML document",
                        "Office Docs",
                        "ole-encrypted-package",
                    );
                    metadata.extraction_support = SupportStatus::Supported;
                }
                "pptx" | "pptm" | "ppsx" | "ppsm" | "potx" | "potm" => {
                    identify(
                        metadata,
                        &literal_ext,
                        "application/x-cfb",
                        "Encrypted Office Open XML presentation",
                        "Presentations",
                        "ole-encrypted-package",
                    );
                    metadata.extraction_support = SupportStatus::Supported;
                }
                "xlsx" | "xlsm" | "xlsb" => {
                    identify(
                        metadata,
                        &literal_ext,
                        "application/x-cfb",
                        "Encrypted Office Open XML workbook",
                        "Spreadsheets",
                        "ole-encrypted-package",
                    );
                    metadata.extraction_support = SupportStatus::Supported;
                }
                "xltx" | "xltm" | "xlam" => {
                    identify(
                        metadata,
                        &literal_ext,
                        "application/x-cfb",
                        "Encrypted Office Open XML spreadsheet template",
                        "Spreadsheets",
                        "ole-encrypted-package",
                    );
                    metadata.extraction_support = SupportStatus::Unsupported;
                }
                _ => {
                    let literal_type = crate::detect::format_type_for_extension(&literal_ext);
                    metadata.format.detected_mime = Some("application/x-cfb".to_owned());
                    metadata.format.detected_name =
                        Some("Encrypted Office Open XML container".to_owned());
                    metadata.format.bucket = "Other".to_owned();
                    metadata.format.basis = "bytes".to_owned();
                    metadata.format.disagreement =
                        !literal_ext.is_empty() && literal_type != "other";
                    metadata.format.detector = "ole-encrypted-package".to_owned();
                    metadata.extraction_support = SupportStatus::IdentificationOnly;
                }
            }
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Info,
                "encrypted_document",
                "OLE2 EncryptedPackage container is password-protected",
                None,
            );
            add_provenance(
                metadata,
                "ole-encrypted-package",
                "encryption-info",
                FactSource::NativeStructure,
            );
        }
        OleDocumentKind::OtherOle => {
            if crate::email::is_outlook_msg_streams(&inspection.stream_names) {
                return crate::email::inspect_msg_reader(reader, file_len, metadata);
            }
            if crate::wordperfect::is_ole_wordperfect_streams(&inspection.stream_names) {
                return crate::wordperfect::inspect_wordperfect_reader(reader, file_len, metadata);
            }
            metadata.format.detected_mime = Some("application/x-cfb".to_owned());
            metadata.format.detected_name = Some("Compound File Binary".to_owned());
            metadata.format.detector = "ole-directory".to_owned();
            if !matches!(literal_ext.as_str(), "msg" | "msi") {
                let literal_type = crate::detect::format_type_for_extension(&literal_ext);
                metadata.format.bucket = "Other".to_owned();
                metadata.format.basis = "bytes".to_owned();
                metadata.format.disagreement = !literal_ext.is_empty() && literal_type != "other";
            }
            metadata.extraction_support = SupportStatus::IdentificationOnly;
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Warning,
                "encryption_status_unknown",
                "OLE2 container lacks recognized Office streams; encryption status is unknown",
                None,
            );
            add_provenance(
                metadata,
                "ole-directory",
                "root-storage",
                FactSource::ContainerIndex,
            );
        }
    }
    Ok(())
}

/// Inspects an RTF file strictly via its leading `{\rtf` signature from a pinned native handle.
///
/// Accepts the pinned [`std::fs::File`] handle, its verified `file_len`, and mutable
/// [`DocumentMetadata`]. Delegates directly to [`inspect_rtf_reader`] without reopening by
/// pathname. Returns `Ok(())` or an error when the required `{\rtf` signature is absent.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_rtf(
    pinned_file: &mut std::fs::File,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    inspect_rtf_reader(pinned_file, file_len, metadata)
}

/// Inspects an RTF document strictly via its leading `{\rtf` signature from a borrowed byte slice.
///
/// Accepts raw RTF `bytes` and mutable [`DocumentMetadata`]. Delegates directly to
/// [`inspect_rtf_reader`] over [`std::io::Cursor`]. Returns `Ok(())` or an error when `{\rtf` is absent.
#[allow(dead_code)]
pub(crate) fn inspect_rtf_bytes(bytes: &[u8], metadata: &mut DocumentMetadata) -> ReaderResult<()> {
    let mut cursor = std::io::Cursor::new(bytes);
    inspect_rtf_reader(&mut cursor, bytes.len() as u64, metadata)
}

/// Inspects an RTF stream strictly via its leading `{\rtf` signature without reading body prose.
///
/// Accepts any mutable seekable `reader`, its verified `file_len`, and mutable
/// [`DocumentMetadata`]. Reads at most 16 bytes from offset `0` to confirm the `{\rtf` header
/// signature, marks `Office Docs` / `NotEncrypted` / `Supported`, and never retains or inspects
/// RTF body content. Returns `Ok(())` or an error when the required `{\rtf` signature is absent.
fn inspect_rtf_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    reader.seek(std::io::SeekFrom::Start(0))?;
    let take = file_len.min(16) as usize;
    let mut header = vec![0u8; take];
    reader.read_exact(&mut header)?;
    reader.seek(std::io::SeekFrom::Start(0))?;
    if !header.starts_with(b"{\\rtf") {
        return Err("missing RTF header signature".into());
    }
    identify(
        metadata,
        "rtf",
        "application/rtf",
        "Rich Text Format",
        "Office Docs",
        "rtf-header",
    );
    metadata.encryption = EncryptionStatus::NotEncrypted;
    metadata.extraction_support = SupportStatus::Supported;
    metadata.text_layer = TextLayerStatus::Present;
    metadata.ocr_recommended = OcrRecommendation::NotRecommended;
    add_provenance(
        metadata,
        "rtf-header",
        "signature-check",
        FactSource::NativeStructure,
    );
    Ok(())
}

/// Writes an allowlisted embedded package thumbnail only when requested.
///
/// Accepts an open archive over any seekable reader, options, and metadata. Returns unit after
/// recording an artifact or qualified failure. Entry-read and image errors are returned; no
/// thumbnail path is touched when `options.thumbnail` is absent.
fn embedded_package_thumbnail<R: Read + Seek>(
    archive: &mut crate::archive::Archive<R>,
    options: &InspectOptions,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    let Some(thumbnail) = &options.thumbnail else {
        return Ok(());
    };
    for name in [
        "docProps/thumbnail.jpeg",
        "docProps/thumbnail.png",
        "Thumbnails/thumbnail.png",
    ] {
        if let Some(bytes) = archive.read(name)? {
            thumbnail_result(
                metadata,
                write_thumbnail(
                    std::io::Cursor::new(bytes),
                    thumbnail,
                    FactSource::EmbeddedProperty,
                ),
            );
            break;
        }
    }
    Ok(())
}

/// Resolves an EPUB package target without accessing external resources.
///
/// Accepts base part and target href. Returns a validated package-internal
/// path. Invalid percent encoding, external targets, and package-root escapes
/// produce errors; no network or filesystem access occurs.
fn epub_resolve(base: &str, target: &str) -> ReaderResult<String> {
    let target = target.split('#').next().unwrap_or("");
    let decoded = percent_encoding::percent_decode_str(target).decode_utf8()?;
    crate::office::resolve_part(base, &decoded)
}

/// Inspects EPUB OPF metadata and spine counts without reading spine documents.
///
/// Accepts an open archive over any seekable reader, options, and metadata. Returns `true` for
/// EPUB, `false` for other ZIP files, or structural errors. XHTML, body text, and OCR are never
/// read; an optional cover is decoded only for an explicit thumbnail.
fn inspect_epub<R: Read + Seek>(
    archive: &mut crate::archive::Archive<R>,
    options: &InspectOptions,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<bool> {
    if !archive
        .names
        .iter()
        .any(|name| name == "META-INF/container.xml")
    {
        return Ok(false);
    }
    const CONTAINER: &str = "urn:oasis:names:tc:opendocument:xmlns:container";
    const OPF: &str = "http://www.idpf.org/2007/opf";
    const DC: &str = "http://purl.org/dc/elements/1.1/";
    let container = crate::office::read_xml(archive, "META-INF/container.xml")?;
    if !container.is(CONTAINER, "container") {
        return Err("invalid EPUB container namespace/root".into());
    }
    let package = container
        .descendants(CONTAINER, "rootfile")
        .into_iter()
        .find(|node| node.attr("media-type") == Some("application/oebps-package+xml"))
        .ok_or("EPUB has no OPF rootfile")?;
    let path = epub_resolve(
        "",
        package
            .attr("full-path")
            .ok_or("missing EPUB rootfile path")?,
    )?;
    let root = crate::office::read_xml(archive, &path)?;
    if !root.is(OPF, "package") {
        return Err("invalid OPF namespace/root".into());
    }
    identify(
        metadata,
        "epub",
        "application/epub+zip",
        "EPUB ebook",
        "Ebooks",
        "epub-opf",
    );
    let mut cover_id = None;
    if let Some(properties) = root.children().find(|node| node.is(OPF, "metadata")) {
        for node in properties.children() {
            if node.ns == DC
                && let Some(field) = property_field(&node.ns, &node.name, false)
            {
                let value = node.text();
                if !value.trim().is_empty() {
                    add_property(metadata, field, value, Completeness::Exact);
                }
            }
            if node.is(OPF, "meta") && node.attr("name") == Some("cover") {
                cover_id = node.attr("content");
            }
        }
    }
    let manifest = root
        .children()
        .find(|node| node.is(OPF, "manifest"))
        .ok_or("missing EPUB manifest")?;
    let mut items = BTreeMap::new();
    for item in manifest.children().filter(|node| node.is(OPF, "item")) {
        if items.len() >= 4096 {
            return Err("EPUB manifest item cap exceeded".into());
        }
        let id = item.attr("id").ok_or("manifest item has no id")?;
        if items.insert(id, item).is_some() {
            return Err("duplicate EPUB manifest id".into());
        }
    }
    let spine = root
        .children()
        .find(|node| node.is(OPF, "spine"))
        .ok_or("missing EPUB spine")?;
    let references: Vec<_> = spine
        .children()
        .filter(|node| node.is(OPF, "itemref"))
        .collect();
    if references.len() > 4096 {
        return Err("EPUB spine cap exceeded".into());
    }
    add_count(
        metadata,
        NativeUnit::SpineItem,
        Some(references.len() as u64),
        FactSource::ContainerIndex,
        Completeness::Exact,
    );
    if !archive
        .names
        .iter()
        .any(|name| name == "META-INF/encryption.xml")
        && !archive.has_encrypted_entries()
        && metadata.encryption != EncryptionStatus::EncryptedInaccessible
    {
        metadata.encryption = EncryptionStatus::NotEncrypted;
    }
    metadata.extraction_support = SupportStatus::Supported;
    add_provenance(
        metadata,
        "epub-opf",
        "package-properties-and-spine",
        FactSource::ContainerIndex,
    );
    if let Some(thumbnail) = &options.thumbnail {
        let cover = cover_id.and_then(|id| items.get(id).copied()).or_else(|| {
            items.values().copied().find(|node| {
                node.attr("properties")
                    .unwrap_or("")
                    .split_whitespace()
                    .any(|property| property == "cover-image")
            })
        });
        if let Some(cover) = cover {
            let part = epub_resolve(&path, cover.attr("href").ok_or("missing cover href")?)?;
            let bytes = archive.read(&part)?.ok_or("missing EPUB cover part")?;
            thumbnail_result(
                metadata,
                write_thumbnail(
                    std::io::Cursor::new(bytes),
                    thumbnail,
                    FactSource::EmbeddedProperty,
                ),
            );
        }
    }
    Ok(true)
}

/// Reports iWork archive and derived-preview presence without preview extraction.
///
/// Accepts an open archive over any seekable reader, options, and metadata. Returns `Ok(true)`
/// for Pages, Numbers, or Keynote packages containing a structural iWork marker, `Ok(false)` for
/// other extensions or generic ZIP archives lacking iWork markers (so `inspect_archive` falls
/// through to generic ZIP identification), or a reader error if reading an explicitly requested
/// thumbnail fails. Preview text/PDF content is never parsed; only an explicitly requested
/// image/PDF thumbnail is decoded or rendered.
fn inspect_iwork<R: Read + Seek>(
    archive: &mut crate::archive::Archive<R>,
    options: &InspectOptions,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<bool> {
    let extension = metadata.format.extension.clone();
    if !matches!(extension.as_str(), "pages" | "numbers" | "key") {
        return Ok(false);
    }
    if !crate::iwork::has_iwork_marker(&archive.names) {
        return Ok(false);
    }
    let (name, bucket) = match extension.as_str() {
        "pages" => ("Apple Pages", "Office Docs"),
        "numbers" => ("Apple Numbers", "Spreadsheets"),
        _ => ("Apple Keynote", "Presentations"),
    };
    identify(
        metadata,
        &extension,
        &format!("application/vnd.apple.{extension}"),
        name,
        bucket,
        "iwork-package",
    );
    let iwork_encrypted = metadata.encryption == EncryptionStatus::EncryptedInaccessible
        || archive.has_encrypted_entries()
        || archive.names.iter().any(|n| {
            let lower = n.to_ascii_lowercase();
            lower.ends_with("encryptionkey")
                || lower.ends_with("encryptionkey.plist")
                || lower == "index/encryption.iwa"
                || lower == "data/encryptionkey"
        });
    metadata.encryption = if iwork_encrypted {
        if !archive.has_encrypted_entries() {
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Info,
                "encrypted_document",
                "Apple iWork package is encrypted",
                None,
            );
        }
        EncryptionStatus::EncryptedInaccessible
    } else {
        EncryptionStatus::NotEncrypted
    };
    let has_native_iwa = crate::iwork_native::has_native_iwa_entries(&archive.names);
    if has_native_iwa {
        metadata.extraction_support = SupportStatus::Supported;
        add_schema(
            metadata,
            SchemaKind::Document,
            "iwork:iwa-native",
            FactSource::ContainerIndex,
        );
    }
    let preview = [
        "QuickLook/Preview.pdf",
        "QuickLook/Preview.txt",
        "QuickLook/Preview.png",
        "QuickLook/Preview.jpg",
        "preview.png",
        "preview.jpg",
        "QuickLook/Thumbnail.jpg",
    ]
    .into_iter()
    .find(|name| archive.names.iter().any(|entry| entry == name));
    if let Some(name) = preview {
        if !has_native_iwa {
            add_count(
                metadata,
                NativeUnit::DerivedPreviewUnit,
                Some(1),
                FactSource::DerivedPreview,
                Completeness::Partial,
            );
        }
        add_schema(
            metadata,
            SchemaKind::Embedded,
            name,
            FactSource::DerivedPreview,
        );
        metadata.extraction_support = SupportStatus::Supported;
        if let Some(thumbnail) = &options.thumbnail {
            // Confirmed B1: prefer an eligible embedded raster thumbnail over QuickLook/Preview.pdf.
            // When QuickLook/Preview.pdf is the sole thumbnail source, emit `pdf_thumbnail_unsupported`
            // with partial status and leave any destination untouched.
            let raster_thumb = [
                "QuickLook/Thumbnail.jpg",
                "QuickLook/Thumbnail.png",
                "QuickLook/Preview.png",
                "QuickLook/Preview.jpg",
                "preview.png",
                "preview.jpg",
            ]
            .into_iter()
            .find(|candidate| archive.names.iter().any(|entry| entry == candidate));

            if let Some(raster_name) = raster_thumb {
                let bytes = archive
                    .read(raster_name)?
                    .ok_or("missing iWork image preview")?;
                thumbnail_result(
                    metadata,
                    write_thumbnail(
                        std::io::Cursor::new(bytes),
                        thumbnail,
                        FactSource::DerivedPreview,
                    ),
                );
            } else if name.ends_with(".pdf") {
                crate::pdf::record_pdf_thumbnail_unsupported(metadata);
            }
        }
    } else if !has_native_iwa {
        metadata.extraction_support = SupportStatus::Unsupported;
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Info,
            "iwork_preview_unavailable",
            "no supported embedded QuickLook preview; native IWA structure is unavailable",
            None,
        );
    }
    add_provenance(
        metadata,
        "iwork-archive",
        if has_native_iwa {
            "iwa-native-index"
        } else {
            "derived-preview-index"
        },
        FactSource::ContainerIndex,
    );
    Ok(true)
}

/// Counts CBZ image entries and optionally decodes the first cover.
///
/// Accepts an open archive over any seekable reader, options, and metadata. Returns `Ok(true)`
/// for `.cbz` archives containing at least one non-macOS image entry, `Ok(false)` for other
/// extensions or generic ZIP archives lacking image entries (so `inspect_archive` falls through
/// to generic ZIP identification), or a reader error if reading an explicitly requested cover
/// thumbnail fails. Image headers and pixels are untouched unless a thumbnail was explicitly
/// requested; no OCR or page text extraction occurs. The report classifies extraction support as
/// identification-only because entry names carry the page facts and extraction produces no
/// content units.
fn inspect_cbz<R: Read + Seek>(
    archive: &mut crate::archive::Archive<R>,
    options: &InspectOptions,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<bool> {
    if metadata.format.extension != "cbz" {
        return Ok(false);
    }
    let pages: Vec<String> = archive
        .names
        .iter()
        .filter(|name| {
            crate::comics::image_name(name)
                && !name
                    .split('/')
                    .any(|part| part == "__MACOSX" || part.starts_with("._"))
        })
        .cloned()
        .collect();
    if pages.is_empty() {
        return Ok(false);
    }
    identify(
        metadata,
        "cbz",
        "application/vnd.comicbook+zip",
        "ZIP comic book",
        "Comics",
        "zip-entry-names",
    );
    add_count(
        metadata,
        NativeUnit::PhysicalPage,
        Some(pages.len() as u64),
        FactSource::ContainerIndex,
        Completeness::Exact,
    );
    // COND-07: CBZ page facts come from image entry names, and the reader
    // produces no native content units on extraction, so the support fact
    // must agree with actual extraction: identification only.
    metadata.extraction_support = SupportStatus::IdentificationOnly;
    add_diagnostic(
        metadata,
        DiagnosticStage::Metadata,
        DiagnosticSeverity::Info,
        "cbz_listing_identification_only",
        "CBZ image entry names support identification only; no native content units are extracted",
        None,
    );
    add_provenance(
        metadata,
        "cbz-index",
        "image-entry-names",
        FactSource::ContainerIndex,
    );
    if let (Some(thumbnail), Some(first)) = (&options.thumbnail, pages.first()) {
        let bytes = archive.read(first)?.ok_or("missing CBZ cover entry")?;
        thumbnail_result(
            metadata,
            write_thumbnail(
                std::io::Cursor::new(bytes),
                thumbnail,
                FactSource::EmbeddedProperty,
            ),
        );
    }
    Ok(true)
}

/// Decodes a MOBI title/property header without decompressing text records.
///
/// Accepts bytes and the header encoding identifier. Returns UTF-8 or Windows-
/// 1252 text. Unsupported encodings and malformed UTF-8 return errors.
#[cfg(not(target_arch = "wasm32"))]
fn mobi_decode(bytes: &[u8], encoding: u32) -> ReaderResult<String> {
    match encoding {
        65001 => Ok(std::str::from_utf8(bytes)?.to_owned()),
        1252 => Ok(encoding_rs::WINDOWS_1252.decode(bytes).0.into_owned()),
        _ => Err("unsupported MOBI metadata encoding".into()),
    }
}

/// Inspects MOBI/PalmDB headers, properties, encryption, and claimed records.
///
/// Accepts path, options, and metadata. Returns unit after header metadata or
/// an error. Text records are never read or decompressed; a cover record is
/// accessed only when a thumbnail was explicitly requested.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_mobi(
    pinned_file: &mut std::fs::File,
    file_len: u64,
    options: &InspectOptions,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    use crate::binary::{be16, be32, slice};
    let mut source = Source::from_file(pinned_file.try_clone()?, file_len)?;
    let pdb = source.range(0, 78)?;
    if slice(&pdb, 60, 8)? != b"BOOKMOBI" {
        return Err("invalid MOBI PalmDB signature".into());
    }
    let count = be16(&pdb, 76)? as usize;
    if count == 0 || count > 4096 {
        return Err("MOBI record-count cap exceeded".into());
    }
    let table = source.range(78, count * 8)?;
    let mut offsets = Vec::with_capacity(count + 1);
    for index in 0..count {
        offsets.push(u64::from(be32(&table, index * 8)?));
    }
    offsets.push(source.len);
    if offsets[0] < (78 + count * 8) as u64 || offsets.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err("invalid MOBI record offsets".into());
    }
    let head = source.range(offsets[0], (offsets[1] - offsets[0]) as usize)?;
    if slice(&head, 16, 4)? != b"MOBI" {
        return Err("missing MOBI record header".into());
    }
    let header_size = be32(&head, 20)? as usize;
    if header_size < 116 {
        return Err("short MOBI header".into());
    }
    slice(&head, 16, header_size)?;
    let encoding = be32(&head, 28)?;
    identify(
        metadata,
        "mobi",
        "application/x-mobipocket-ebook",
        "MOBI ebook",
        "Ebooks",
        "palmdb-mobi-header",
    );
    let title_offset = be32(&head, 84)? as usize;
    let title_length = be32(&head, 88)? as usize;
    if title_length > 0 {
        add_property(
            metadata,
            EmbeddedMetadataField::Title,
            mobi_decode(slice(&head, title_offset, title_length)?, encoding)?,
            Completeness::Exact,
        );
    }
    let encrypted = be16(&head, 12)? != 0;
    metadata.encryption = if encrypted {
        EncryptionStatus::EncryptedInaccessible
    } else {
        EncryptionStatus::NotEncrypted
    };
    let compression = be16(&head, 0)?;
    let text_records = be16(&head, 8)? as usize;
    add_count(
        metadata,
        NativeUnit::MobiTextRecord,
        Some(text_records as u64),
        FactSource::ContainerIndex,
        Completeness::Claimed,
    );
    metadata.extraction_support = if encrypted || !matches!(compression, 1 | 2) {
        SupportStatus::IdentificationOnly
    } else {
        SupportStatus::Supported
    };
    let mut cover = None;
    if be32(&head, 128)? & 0x40 != 0 {
        let exth = slice(&head, 16 + header_size, 12)?;
        if &exth[..4] != b"EXTH" {
            return Err("missing EXTH signature".into());
        }
        let exth = slice(&head, 16 + header_size, be32(exth, 4)? as usize)?;
        let records = be32(exth, 8)? as usize;
        if records > 4096 {
            return Err("EXTH record-count cap exceeded".into());
        }
        let mut cursor = 12;
        for _ in 0..records {
            let kind = be32(exth, cursor)?;
            let length = be32(exth, cursor + 4)? as usize;
            if length < 8 {
                return Err("invalid EXTH record length".into());
            }
            let data = slice(exth, cursor + 8, length - 8)?;
            let field = match kind {
                100 => Some(EmbeddedMetadataField::Author),
                503 => Some(EmbeddedMetadataField::Title),
                524 => Some(EmbeddedMetadataField::Language),
                _ => None,
            };
            if let Some(field) = field {
                add_property(
                    metadata,
                    field,
                    mobi_decode(data, encoding)?,
                    Completeness::Exact,
                );
            }
            if kind == 201 {
                cover = Some(be32(data, 0)?);
            }
            cursor += length;
        }
    }
    add_provenance(
        metadata,
        "mobi-header",
        "palmdb-and-exth",
        FactSource::ContainerIndex,
    );
    if let (Some(thumbnail), Some(relative)) = (&options.thumbnail, cover) {
        let index = be32(&head, 108)?
            .checked_add(relative)
            .ok_or("MOBI cover offset overflow")? as usize;
        if index >= count {
            return Err("MOBI cover record out of bounds".into());
        }
        let bytes = source.range(
            offsets[index],
            (offsets[index + 1] - offsets[index]) as usize,
        )?;
        thumbnail_result(
            metadata,
            write_thumbnail(
                std::io::Cursor::new(bytes),
                thumbnail,
                FactSource::EmbeddedProperty,
            ),
        );
    }
    Ok(())
}

/// Reuses the header-only RAR listing without payload decompression.
///
/// Accepts path, options, and metadata. Returns unit after entry names/counts
/// and multi-volume warnings. No compressed entry is read; CBR thumbnails are
/// explicitly unavailable because decoding would require decompression.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_rar(
    pinned_file: &mut std::fs::File,
    file_len: u64,
    options: &InspectOptions,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    let mut shell = structural_shell(&metadata.format.extension);
    crate::rar::inspect_from_file(pinned_file.try_clone()?, file_len, &mut shell);
    copy_format(metadata, &shell.format);
    for error in shell.errors {
        let message = error.message;
        if message.contains("multi-volume") {
            mark_partial(metadata);
        }
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "rar_listing_qualification",
            message,
            None,
        );
    }
    if shell.counts.entries.is_none() {
        return Err("RAR header listing failed".into());
    }
    add_count(
        metadata,
        NativeUnit::ArchiveEntry,
        shell.counts.entries.map(|value| value as u64),
        FactSource::ContainerIndex,
        Completeness::Exact,
    );
    for entry in shell.entries {
        add_schema(
            metadata,
            SchemaKind::ArchiveEntry,
            entry.name,
            FactSource::ContainerIndex,
        );
    }
    if let Some(pages) = shell.counts.pages {
        add_count(
            metadata,
            NativeUnit::PhysicalPage,
            Some(pages as u64),
            FactSource::ContainerIndex,
            Completeness::Claimed,
        );
    }
    metadata.extraction_support = SupportStatus::IdentificationOnly;
    add_provenance(
        metadata,
        "rar-headers",
        "header-listing",
        FactSource::ContainerIndex,
    );
    if options.thumbnail.is_some() {
        thumbnail_result(
            metadata,
            Err("RAR thumbnail requires entry decompression and is unavailable".into()),
        );
    }
    Ok(())
}

/// Reads raster dimensions from headers without decoding pixels or OCR.
///
/// Accepts path, options, and metadata. Returns unit after one image count,
/// the decoded header dimensions as the raster's single native page signal,
/// and an optional thumbnail. Header/cap errors are returned; pixel decode
/// occurs only inside explicit thumbnail generation.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_image(
    pinned_file: &mut std::fs::File,
    file_len: u64,
    options: &InspectOptions,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    let is_tiff = is_tiff_header_from_reader(pinned_file, file_len);
    if is_tiff && file_len > 16 << 20 {
        return crate::geospatial::inspect_geotiff_reader(pinned_file, file_len, metadata);
    }
    let mut source = Source::from_file(pinned_file.try_clone()?, file_len)?;
    let bytes = source.range(0, source.len as usize)?;
    if is_tiff {
        if let Err(err) = inspect_image_bytes(&bytes, options.thumbnail.as_ref(), metadata) {
            if crate::geospatial::inspect_geotiff_reader(pinned_file, file_len, metadata).is_ok() {
                return Ok(());
            }
            return Err(err);
        }
        return Ok(());
    }
    inspect_image_bytes(&bytes, options.thumbnail.as_ref(), metadata)
}

/// Reads raster header dimensions from borrowed bytes without decoding pixels or running OCR.
///
/// Enforces the exact same physical (256 MiB) and single-range (16 MiB) encoded byte caps as
/// native [`inspect_image`] alongside the 16,384 px dimension cap, routing BigTIFF and
/// `>16 MiB` / `>16,384 px` TIFF/GeoTIFF payloads directly to [`crate::geospatial::inspect_geotiff_reader`].
fn inspect_image_bytes(
    bytes: &[u8],
    thumbnail: Option<&ThumbnailOptions>,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    let is_tiff = crate::geospatial::is_tiff_or_bigtiff_magic(bytes);
    let is_bigtiff =
        is_tiff && bytes.len() >= 4 && (&bytes[..4] == b"II+\0" || &bytes[..4] == b"MM\0+");
    if is_tiff && (is_bigtiff || bytes.len() > 16 << 20) {
        let mut cursor = std::io::Cursor::new(bytes);
        return crate::geospatial::inspect_geotiff_reader(
            &mut cursor,
            bytes.len() as u64,
            metadata,
        );
    }
    crate::binary::check_admitted_range_len(bytes.len())?;
    let dims: ReaderResult<(u32, u32)> = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(Into::into)
        .and_then(|r| r.into_dimensions().map_err(Into::into));
    let (width, height) = match dims {
        Ok((w, h)) if w > 0 && h > 0 && w <= 16_384 && h <= 16_384 => (w, h),
        _ if is_tiff => {
            let mut cursor = std::io::Cursor::new(bytes);
            return crate::geospatial::inspect_geotiff_reader(
                &mut cursor,
                bytes.len() as u64,
                metadata,
            );
        }
        Ok(_) => return Err("image dimension cap exceeded".into()),
        Err(err) => return Err(err),
    };
    add_count(
        metadata,
        NativeUnit::Image,
        Some(1),
        FactSource::DecoderMetadata,
        Completeness::Exact,
    );
    // COND-09: publish the decoder-reported dimensions in the dedicated
    // raster field instead of discarding them. The values are decoded pixel
    // counts, so they never enter the PDF-style width_points/height_points
    // fields of native page signals, and no DPI is inferred; the field names
    // carry the pixel disclosure themselves.
    metadata.raster = Some(crate::reports::RasterDimensions {
        width_pixels: width,
        height_pixels: height,
    });
    metadata.encryption = EncryptionStatus::NotEncrypted;
    metadata.extraction_support = SupportStatus::Supported;
    add_provenance(
        metadata,
        "raster-header",
        "encoded-dimensions",
        FactSource::DecoderMetadata,
    );
    crate::media_and_archives::inspect_image_exif_and_geotiff(bytes, metadata);
    if let Some(thumbnail) = thumbnail {
        thumbnail_result(
            metadata,
            write_thumbnail(
                std::io::Cursor::new(bytes),
                thumbnail,
                FactSource::GeneratedArtifact,
            ),
        );
    }
    Ok(())
}

/// Attaches a finalized [`crate::shape::ast::ShapeResult`] to `metadata`,
/// propagating cap diagnostics and marking the report partial when truncated.
///
/// Accepts mutable `metadata` and `result`. Stores `result.profile`, appends any
/// deduplicated diagnostics from `result.diagnostics`, guarantees a warning
/// diagnostic when `result.truncated` is `true`, and calls [`mark_partial`] when
/// truncated. Performs no I/O and cannot fail.
fn attach_shape_result(metadata: &mut DocumentMetadata, result: crate::shape::ast::ShapeResult) {
    let truncated = result.truncated;
    let scan_cap_hit = result.scan_cap_hit;
    metadata.shape = Some(result.profile);
    for diagnostic in result.diagnostics {
        if !metadata.diagnostics.iter().any(|existing| {
            existing.code == diagnostic.code && existing.message == diagnostic.message
        }) {
            metadata.diagnostics.push(diagnostic);
        }
    }
    if truncated {
        let has_cap_diagnostic = metadata.diagnostics.iter().any(|diagnostic| {
            matches!(
                diagnostic.code.as_str(),
                "shape_scan_cap_exceeded" | "metadata_cap_exceeded"
            )
        });
        if !has_cap_diagnostic {
            let (code, message) = if scan_cap_hit {
                (
                    "shape_scan_cap_exceeded",
                    "streaming shape scan byte cap exceeded; profile reflects observed prefix",
                )
            } else {
                (
                    "metadata_cap_exceeded",
                    "structural shape metadata cap exceeded; profile reflects observed prefix",
                )
            };
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Warning,
                code,
                message,
                None,
            );
        }
        mark_partial(metadata);
    }
}

/// Attaches a streaming spreadsheet shape profiling result onto workbook metadata.
///
/// Accepts mutable `metadata` and the outcome of `profile_xlsx_file` or
/// `profile_ods_file`. On `Ok`, attaches `shape` and propagates any cap
/// diagnostics via [`attach_shape_result`]. On `Err`, records a content-free
/// warning diagnostic and marks the report partial without discarding valid
/// workbook-level counts or sheet names. Performs no I/O and cannot fail.
fn attach_spreadsheet_shape(
    metadata: &mut DocumentMetadata,
    result: ReaderResult<crate::shape::spreadsheet::SpreadsheetShapeOutput>,
) {
    match result {
        Ok(out) => attach_shape_result(metadata, out.shape),
        Err(error) => {
            let message = error.to_string();
            let code = if message.contains("cap exceeded") || message.contains("budget exceeded") {
                "metadata_cap_exceeded"
            } else {
                "spreadsheet_shape_warning"
            };
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Warning,
                code,
                message,
                None,
            );
            mark_partial(metadata);
        }
    }
}

/// Streams CSV/TSV headers, row counts, and zero-content column shape profiles.
///
/// Accepts path and metadata. Uses [`crate::shape::tabular::profile_delimited`]
/// under the 256 MiB streaming scan cap to collect column headers, exact or
/// partial row counts, canonical column types, and byte-length telemetry without
/// retaining cell values. Cap hits emit `shape_scan_cap_exceeded` and mark the
/// report partial; full-file hashing remains independent.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_csv(
    pinned_file: &mut std::fs::File,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    pinned_file.seek(std::io::SeekFrom::Start(0))?;
    inspect_csv_reader(&mut *pinned_file, metadata)
}

fn inspect_csv_reader<R: Read>(
    reader: &mut R,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    let delimiter = if metadata.format.extension == "tsv"
        || metadata.format.detected_mime.as_deref() == Some("text/tab-separated-values")
    {
        b'\t'
    } else {
        b','
    };
    let out = crate::shape::tabular::profile_delimited_reader(
        reader,
        delimiter,
        crate::shape::io::STREAM_SCAN_CAP_BYTES,
    )?;
    for header in &out.headers {
        add_schema(
            metadata,
            SchemaKind::Column,
            header.clone(),
            FactSource::NativeStructure,
        );
    }
    add_count(
        metadata,
        NativeUnit::Column,
        Some(out.columns as u64),
        FactSource::NativeStructure,
        Completeness::Exact,
    );
    add_count(
        metadata,
        NativeUnit::DatasetRow,
        Some(out.rows),
        FactSource::NativeStructure,
        if out.shape.truncated {
            Completeness::Partial
        } else {
            Completeness::Exact
        },
    );
    attach_shape_result(metadata, out.shape);
    metadata.extraction_support = SupportStatus::Supported;
    add_provenance(
        metadata,
        "delimited-structure",
        "headers-and-record-count",
        FactSource::NativeStructure,
    );
    Ok(())
}

/// Publishes JSON wildcarded schema pointers, scalar counts, and `ShapeProfile::Tree` without values.
///
/// Accepts path and metadata. Streams the input through
/// [`crate::shape::json::profile_json`] under the 256 MiB scan cap and AST
/// node/key bounds. Emits scalar counts, RFC 6901 wildcarded `json_pointers`,
/// and `metadata.shape`; cap hits disclose structured warning diagnostics and
/// mark the report partial without retaining scalar values.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_json(
    pinned_file: &mut std::fs::File,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    pinned_file.seek(std::io::SeekFrom::Start(0))?;
    inspect_json_reader(&mut *pinned_file, metadata)
}

fn inspect_json_reader<R: Read>(
    reader: &mut R,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    let out =
        crate::shape::json::profile_json_reader(reader, crate::shape::io::STREAM_SCAN_CAP_BYTES)?;
    let truncated = out.shape.truncated || out.pointers_truncated;
    add_count(
        metadata,
        NativeUnit::JsonScalar,
        Some(out.total_scalars),
        FactSource::NativeStructure,
        if truncated {
            Completeness::Partial
        } else {
            Completeness::Exact
        },
    );
    for pointer in out.json_pointers {
        add_schema(
            metadata,
            SchemaKind::JsonPointer,
            pointer,
            FactSource::NativeStructure,
        );
    }
    attach_shape_result(metadata, out.shape);
    if out.pointers_truncated {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "JSON pointer projection byte cap exceeded",
            None,
        );
        mark_partial(metadata);
    }
    metadata.extraction_support = SupportStatus::Supported;
    add_provenance(
        metadata,
        "json-structure",
        "value-free-stream-profile",
        FactSource::NativeStructure,
    );
    Ok(())
}

/// Publishes JSONL/NDJSON record counts, scalar counts, wildcarded pointers, and `ShapeProfile::RecordStream`.
///
/// Accepts path and metadata. Streams line-by-line via
/// [`crate::shape::json::profile_jsonl`] under the 256 MiB scan cap and AST
/// bounds without retaining scalar values. Sets `extraction_support` to
/// [`SupportStatus::IdentificationOnly`] per ADR-004 while allowing inspection
/// to finalize as `Complete` (or `Partial` on cap hit).
#[cfg(not(target_arch = "wasm32"))]
fn inspect_jsonl(
    pinned_file: &mut std::fs::File,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    pinned_file.seek(std::io::SeekFrom::Start(0))?;
    inspect_jsonl_reader(&mut *pinned_file, metadata)
}

fn inspect_jsonl_reader<R: Read>(
    reader: &mut R,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    let out =
        crate::shape::json::profile_jsonl_reader(reader, crate::shape::io::STREAM_SCAN_CAP_BYTES)?;
    let truncated = out.shape.truncated || out.pointers_truncated;
    let completeness = if truncated {
        Completeness::Partial
    } else {
        Completeness::Exact
    };
    add_count(
        metadata,
        NativeUnit::Record,
        Some(out.record_count.unwrap_or(0)),
        FactSource::NativeStructure,
        completeness,
    );
    add_count(
        metadata,
        NativeUnit::JsonScalar,
        Some(out.total_scalars),
        FactSource::NativeStructure,
        completeness,
    );
    for pointer in out.json_pointers {
        add_schema(
            metadata,
            SchemaKind::JsonPointer,
            pointer,
            FactSource::NativeStructure,
        );
    }
    attach_shape_result(metadata, out.shape);
    if out.pointers_truncated {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "JSONL pointer projection byte cap exceeded",
            None,
        );
        mark_partial(metadata);
    }
    metadata.extraction_support = SupportStatus::IdentificationOnly;
    add_provenance(
        metadata,
        "jsonl-structure",
        "value-free-stream-profile",
        FactSource::NativeStructure,
    );
    Ok(())
}

/// Captures `(len, dev, ino)` directly from an already-opened pinned file handle on Unix.
///
/// Accepts a reference to a pinned [`std::fs::File`]. Returns `Some(CompanionFileStat)` on
/// Unix when `File::metadata()` succeeds, and `None` on non-Unix hosts or metadata error.
/// Performs no path re-resolution and never opens additional descriptors.
#[cfg(not(target_arch = "wasm32"))]
fn companion_stat_from_file(_file: &std::fs::File) -> Option<crate::hashing::CompanionFileStat> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        _file
            .metadata()
            .ok()
            .map(|meta| crate::hashing::CompanionFileStat {
                len: meta.len(),
                dev: meta.dev(),
                ino: meta.ino(),
            })
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// Inspects an AI model artifact (GGUF, Safetensors, or ONNX) through its pinned file handle
/// and optional bounded local companion enrichment.
///
/// Accepts the logical source `path`, optional pinned [`std::fs::File`] handle and `file_len`
/// from hashing, [`InspectOptions`], and mutable [`DocumentMetadata`]. Reuses the single pinned
/// handle (falling back to [`crate::hashing::open_inspect_source`] only if unavailable), derives
/// `target_file_stat` from that same descriptor for shard/sidecar deduplication, populates
/// `metadata.model`, allowlisted `description` properties, `NativeUnit::{Tensor, ModelShard}`,
/// `SupportStatus::IdentificationOnly`, and typed diagnostics without relying on substring
/// matching. Cannot panic.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_model(
    path: &Path,
    pinned_file: Option<&mut std::fs::File>,
    file_len: Option<u64>,
    options: &InspectOptions,
    metadata: &mut DocumentMetadata,
) {
    use crate::models::ModelFormatKind;

    metadata.extraction_support = SupportStatus::IdentificationOnly;
    metadata.ocr_recommended = OcrRecommendation::NotRecommended;

    let mime = metadata.format.detected_mime.as_deref().unwrap_or("");
    let ext = metadata.format.extension.as_str();
    let format_kind = if mime == "application/x-gguf"
        || (metadata.format.basis == "extension" && ext == "gguf")
    {
        ModelFormatKind::Gguf
    } else if metadata.format.basis == "extension" && ext == "safetensors" {
        ModelFormatKind::Safetensors
    } else if metadata.format.basis == "extension" && ext == "onnx" {
        ModelFormatKind::Onnx
    } else {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Error,
            "model_format_unsupported",
            "unrecognized AI model format variant",
            None,
        );
        metadata.status = OperationStatus::Failed;
        metadata.completeness = Completeness::Partial;
        return;
    };

    let (file, len) = match (pinned_file, file_len) {
        (Some(handle), Some(len)) => (handle, len),
        _ => {
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Error,
                "source_handle_unavailable",
                "pinned model file handle unavailable; refusing pathname reopen",
                None,
            );
            metadata.status = OperationStatus::Failed;
            metadata.completeness = Completeness::Partial;
            return;
        }
    };

    let target_file_stat = companion_stat_from_file(file);
    match crate::models::inspect_model_from_file(
        format_kind,
        file,
        len,
        path,
        target_file_stat,
        options,
    ) {
        Ok(result) => {
            metadata.encryption = EncryptionStatus::NotEncrypted;
            match format_kind {
                ModelFormatKind::Gguf => {
                    metadata.format.detected_mime = Some("application/x-gguf".to_owned());
                    metadata.format.detected_name = Some("GGUF Model".to_owned());
                    metadata.format.bucket = "AI Models".to_owned();
                    add_provenance(
                        metadata,
                        "gguf-header",
                        "binary-kv-and-tensor-dir",
                        FactSource::NativeStructure,
                    );
                }
                ModelFormatKind::Safetensors => {
                    metadata.format.detected_mime = Some("application/x-safetensors".to_owned());
                    metadata.format.detected_name = Some("Safetensors Model".to_owned());
                    metadata.format.bucket = "AI Models".to_owned();
                    metadata.format.detector = "safetensors-header".to_owned();
                    add_provenance(
                        metadata,
                        "safetensors-header",
                        "json-tensor-dir",
                        FactSource::NativeStructure,
                    );
                }
                ModelFormatKind::Onnx => {
                    metadata.format.detected_mime = Some("application/x-onnx".to_owned());
                    metadata.format.detected_name = Some("ONNX Model".to_owned());
                    metadata.format.bucket = "AI Models".to_owned();
                    metadata.format.detector = "onnx-protobuf".to_owned();
                    add_provenance(
                        metadata,
                        "onnx-protobuf",
                        "wire-graph-and-initializers",
                        FactSource::NativeStructure,
                    );
                }
            }

            if !result.model.companion_files.is_empty() {
                add_provenance(
                    metadata,
                    "model-companions",
                    "local-companion-enrichment",
                    FactSource::ContainerIndex,
                );
            }

            if let Some(title) = result.description.title {
                add_property(
                    metadata,
                    EmbeddedMetadataField::Title,
                    title,
                    Completeness::Exact,
                );
            }
            for author in result.description.authors {
                add_property(
                    metadata,
                    EmbeddedMetadataField::Author,
                    author,
                    Completeness::Exact,
                );
            }
            if let Some(producer) = result.description.producer {
                add_property(
                    metadata,
                    EmbeddedMetadataField::Producer,
                    producer,
                    Completeness::Exact,
                );
            }

            if let Some(tensors) = result.tensor_count {
                add_count(
                    metadata,
                    NativeUnit::Tensor,
                    Some(tensors),
                    FactSource::NativeStructure,
                    if result.partial {
                        Completeness::Partial
                    } else {
                        Completeness::Exact
                    },
                );
            }
            if let Some(ref shard) = result.model.shard {
                add_count(
                    metadata,
                    NativeUnit::ModelShard,
                    Some(u64::from(shard.count)),
                    FactSource::NativeStructure,
                    if shard.complete {
                        Completeness::Exact
                    } else {
                        Completeness::Partial
                    },
                );
            }

            metadata.model = Some(result.model);
            metadata.diagnostics.extend(result.diagnostics);
            if result.partial {
                mark_partial(metadata);
            }
        }
        Err(error) => {
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                if error.partial {
                    DiagnosticSeverity::Warning
                } else {
                    DiagnosticSeverity::Error
                },
                error.code,
                error.message,
                None,
            );
            if error.partial {
                mark_partial(metadata);
            } else {
                metadata.status = OperationStatus::Failed;
                metadata.completeness = Completeness::Partial;
            }
        }
    }
}

/// Profiles an Apache Arrow IPC File, Arrow IPC Stream, or Feather v1 dataset through the
/// pinned file handle into `ShapeProfile::Table` with zero row-payload reads.
///
/// Accepts the pinned [`std::fs::File`] handle and `file_len` from hashing, optional
/// byte-detected [`crate::shape::arrow::ArrowFormatKind`], and mutable [`DocumentMetadata`].
/// Never reopens by pathname; rewinds the pinned handle to byte `0`, emits `ShapeProfile::Table`,
/// `NativeUnit::{Column, RecordBatch}` (and exact `NativeUnit::DatasetRow` when within seek
/// budget), `SupportStatus::IdentificationOnly`, and exhaustively mapped typed diagnostics
/// (`arrow_footer_malformed`, `metadata_cap_exceeded`, `arrow_ipc_malformed`,
/// `shape_scan_cap_exceeded`, `source_rewind_failed`, `source_handle_unavailable`). Never panics.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_arrow(
    _path: &Path,
    pinned_file: Option<&mut std::fs::File>,
    file_len: Option<u64>,
    expected_kind: Option<crate::shape::arrow::ArrowFormatKind>,
    metadata: &mut DocumentMetadata,
) {
    use crate::shape::arrow::{ArrowFormatKind, ArrowProfileError};
    use std::io::SeekFrom;

    metadata.extraction_support = SupportStatus::IdentificationOnly;
    metadata.ocr_recommended = OcrRecommendation::NotRecommended;

    let (file, len) = match (pinned_file, file_len) {
        (Some(file), Some(len)) => (file, len),
        _ => {
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Error,
                "source_handle_unavailable",
                "pinned Arrow/Feather file handle unavailable; refusing pathname reopen",
                None,
            );
            metadata.status = OperationStatus::Failed;
            metadata.completeness = Completeness::Partial;
            return;
        }
    };

    if let Err(error) = file.seek(SeekFrom::Start(0)) {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Error,
            "source_rewind_failed",
            format!("failed to rewind pinned Arrow/Feather handle: {error}"),
            None,
        );
        metadata.status = OperationStatus::Failed;
        metadata.completeness = Completeness::Partial;
        return;
    }

    let profile_result = match expected_kind {
        Some(kind) => crate::shape::arrow::profile_arrow_seeker_as(file, len, kind),
        None => crate::shape::arrow::profile_arrow_seeker(file, len),
    };

    let out = match profile_result {
        Ok(out) => out,
        Err(error) => {
            let code = match &error {
                ArrowProfileError::FooterMalformed(_) => error.diagnostic_code(),
                ArrowProfileError::MetadataCapExceeded(_) => error.diagnostic_code(),
                ArrowProfileError::IpcMalformed(_) => error.diagnostic_code(),
                ArrowProfileError::SeekBudgetExceeded(_) => error.diagnostic_code(),
                ArrowProfileError::Io(_) => error.diagnostic_code(),
            };
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Error,
                code,
                error,
                None,
            );
            metadata.status = OperationStatus::Failed;
            metadata.completeness = Completeness::Partial;
            return;
        }
    };

    match out.format {
        ArrowFormatKind::IpcFile => {
            identify(
                metadata,
                "arrow",
                "application/vnd.apache.arrow.file",
                "Apache Arrow IPC File",
                "Tabular Data",
                "arrow-ipc-file",
            );
            add_provenance(
                metadata,
                "arrow-ipc-file",
                "flatbuffers-footer-schema",
                FactSource::NativeStructure,
            );
        }
        ArrowFormatKind::IpcStream => {
            identify(
                metadata,
                "arrows",
                "application/vnd.apache.arrow.stream",
                "Apache Arrow IPC Stream",
                "Tabular Data",
                "arrow-ipc-stream",
            );
            add_provenance(
                metadata,
                "arrow-ipc-stream",
                "flatbuffers-stream-schema",
                FactSource::NativeStructure,
            );
        }
        ArrowFormatKind::FeatherV1 => {
            identify(
                metadata,
                "feather",
                "application/vnd.apache.arrow.feather",
                "Apache Feather v1",
                "Tabular Data",
                "feather-v1",
            );
            add_provenance(
                metadata,
                "feather-v1",
                "flatbuffers-ctable-schema",
                FactSource::NativeStructure,
            );
        }
    }

    metadata.encryption = EncryptionStatus::NotEncrypted;
    let partial = out.partial_cap_exceeded || out.shape.truncated;
    let count_completeness = if partial {
        Completeness::Partial
    } else {
        Completeness::Exact
    };
    let column_completeness = if out.shape.truncated {
        Completeness::Partial
    } else {
        Completeness::Exact
    };

    add_count(
        metadata,
        NativeUnit::Column,
        Some(out.column_names.len() as u64),
        FactSource::NativeStructure,
        column_completeness,
    );
    if let Some(rows) = out.rows {
        add_count(
            metadata,
            NativeUnit::DatasetRow,
            Some(rows),
            FactSource::NativeStructure,
            count_completeness,
        );
    }
    if let Some(record_batches) = out.record_batches {
        let batch_completeness = if out.format == ArrowFormatKind::IpcFile {
            Completeness::Exact
        } else {
            count_completeness
        };
        add_count(
            metadata,
            NativeUnit::RecordBatch,
            Some(record_batches),
            FactSource::NativeStructure,
            batch_completeness,
        );
    }
    for col in out.column_names {
        add_schema(
            metadata,
            SchemaKind::Column,
            col,
            FactSource::NativeStructure,
        );
    }

    attach_shape_result(metadata, out.shape);
    if out.partial_cap_exceeded {
        if !metadata
            .diagnostics
            .iter()
            .any(|d| d.code == "shape_scan_cap_exceeded")
        {
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Warning,
                "shape_scan_cap_exceeded",
                "Arrow seek budget exceeded before counting all record batches; schema and observed metadata retained",
                None,
            );
        }
        mark_partial(metadata);
    }
}

/// Profiles a Parquet file via bounded header, trailer, and Thrift footer seeks.
///
/// Accepts path and metadata. Uses [`crate::shape::parquet::profile_parquet`]
/// without scanning row-group data pages. Emits row count, column count, leaf
/// column names, and `ShapeProfile::Table` with `extraction_support` set to
/// [`SupportStatus::IdentificationOnly`] per ADR-002/ADR-004. Malformed or
/// encrypted (`PARE`) footers return an error so the report fails cleanly.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_parquet(
    pinned_file: &mut std::fs::File,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    pinned_file.seek(std::io::SeekFrom::Start(0))?;
    let out = match crate::shape::parquet::profile_parquet_seeker(&mut *pinned_file, file_len) {
        Ok(out) => out,
        Err(error) => {
            if error.to_string().contains("encrypted Parquet footer") {
                metadata.encryption = EncryptionStatus::EncryptedInaccessible;
                metadata.extraction_support = SupportStatus::IdentificationOnly;
            }
            return Err(error);
        }
    };
    identify(
        metadata,
        "parquet",
        "application/vnd.apache.parquet",
        "Apache Parquet",
        "Tabular Data",
        "parquet-footer",
    );
    metadata.encryption = EncryptionStatus::NotEncrypted;
    let completeness = if out.shape.truncated {
        Completeness::Partial
    } else {
        Completeness::Exact
    };
    add_count(
        metadata,
        NativeUnit::DatasetRow,
        Some(out.rows),
        FactSource::NativeStructure,
        completeness,
    );
    add_count(
        metadata,
        NativeUnit::Column,
        Some(out.column_names.len() as u64),
        FactSource::NativeStructure,
        completeness,
    );
    for col in out.column_names {
        add_schema(
            metadata,
            SchemaKind::Column,
            col,
            FactSource::NativeStructure,
        );
    }
    attach_shape_result(metadata, out.shape);
    metadata.extraction_support = SupportStatus::IdentificationOnly;
    add_provenance(
        metadata,
        "parquet-footer",
        "thrift-footer-schema",
        FactSource::NativeStructure,
    );
    Ok(())
}

/// Profiles a verified SQLite 3 database strictly read-only from its page-1 `sqlite_schema` B-tree.
///
/// Accepts path and metadata. Invokes [`crate::shape::sqlite::profile_sqlite`]
/// without scanning table data pages or creating WAL/SHM/journal sidecars.
/// Identifies the file as SQLite 3, records table count and `ShapeProfile::MultiTable`,
/// and sets `extraction_support` to [`SupportStatus::IdentificationOnly`] per ADR-004.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_sqlite(
    pinned_file: &mut std::fs::File,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    pinned_file.seek(std::io::SeekFrom::Start(0))?;
    let out = crate::shape::sqlite::profile_sqlite_seeker(&mut *pinned_file, file_len)?;
    identify(
        metadata,
        "sqlite",
        "application/vnd.sqlite3",
        "SQLite 3 database",
        "Databases",
        "sqlite-header",
    );
    let completeness = if out.shape.truncated {
        Completeness::Partial
    } else {
        Completeness::Exact
    };
    add_count(
        metadata,
        NativeUnit::Table,
        Some(out.table_count),
        FactSource::NativeStructure,
        completeness,
    );
    attach_shape_result(metadata, out.shape);
    metadata.extraction_support = SupportStatus::IdentificationOnly;
    add_provenance(
        metadata,
        "sqlite-catalog",
        "page-1-schema-btree",
        FactSource::NativeStructure,
    );
    Ok(())
}

/// Publishes XML element paths, counts, namespaces, and `ShapeProfile::Tree` without values.
///
/// Accepts path and metadata. Returns unit after a complete bounded profile or
/// a parser error. Preserves existing `xml_paths`, `xml_namespaces`, and exact
/// element counts while projecting the unified zero-content `ShapeProfile::Tree`.
/// Element and attribute values never enter the report.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_xml(
    pinned_file: &mut std::fs::File,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    let profile = crate::xml_profile::metadata_from_file(pinned_file.try_clone()?, file_len)?;
    add_count(
        metadata,
        NativeUnit::XmlElement,
        Some(profile.total_elements),
        FactSource::NativeStructure,
        Completeness::Exact,
    );
    let (paths, truncated) = crate::xml_profile::schema_paths(&profile);
    for (index, uri) in profile.namespaces.iter().enumerate() {
        metadata
            .xml_namespaces
            .insert(format!("ns{index}"), uri.clone());
    }
    for name in paths {
        add_schema(
            metadata,
            SchemaKind::XmlPath,
            name,
            FactSource::NativeStructure,
        );
    }
    let xml_shape = crate::shape::xml::project_xml_profile(&profile);
    attach_shape_result(metadata, xml_shape);
    metadata.extraction_support = SupportStatus::Supported;
    if truncated {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "XML schema-path byte cap exceeded",
            None,
        );
        mark_partial(metadata);
    }
    add_provenance(
        metadata,
        "xml-structure",
        "value-free-event-profile",
        FactSource::NativeStructure,
    );
    Ok(())
}

/// Publishes YAML 1.2 scalar/document counts and `ShapeProfile` (`Tree` or `MultiDoc`) without values.
///
/// Accepts path and metadata. Streams YAML events through
/// [`crate::shape::yaml::profile_yaml`] with anchor/alias-bomb bounds and a
/// 256 MiB scan cap. Sets `extraction_support` to
/// [`SupportStatus::IdentificationOnly`] per ADR-004 while finalizing as
/// `Complete` (or `Partial` on cap hit).
#[cfg(not(target_arch = "wasm32"))]
fn inspect_yaml(
    pinned_file: &mut std::fs::File,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    pinned_file.seek(std::io::SeekFrom::Start(0))?;
    inspect_yaml_reader(&mut *pinned_file, metadata)
}

fn inspect_yaml_reader<R: Read>(
    reader: &mut R,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    let out =
        crate::shape::yaml::profile_yaml_reader(reader, crate::shape::io::STREAM_SCAN_CAP_BYTES)?;
    let completeness = if out.shape.truncated {
        Completeness::Partial
    } else {
        Completeness::Exact
    };
    add_count(
        metadata,
        NativeUnit::JsonScalar,
        Some(out.total_scalars),
        FactSource::NativeStructure,
        completeness,
    );
    if out.document_count > 0 {
        add_count(
            metadata,
            NativeUnit::Document,
            Some(out.document_count),
            FactSource::NativeStructure,
            completeness,
        );
    }
    attach_shape_result(metadata, out.shape);
    metadata.extraction_support = SupportStatus::IdentificationOnly;
    add_provenance(
        metadata,
        "yaml-structure",
        "value-free-stream-profile",
        FactSource::NativeStructure,
    );
    Ok(())
}

/// Publishes TOML scalar counts and `ShapeProfile::Tree` without values.
///
/// Accepts path and metadata. Streams bounded TOML inputs (`<= 16 MiB`) through
/// [`crate::shape::toml_profile::profile_toml`] without retaining scalar values.
/// Sets `extraction_support` to [`SupportStatus::IdentificationOnly`] per ADR-004
/// while finalizing as `Complete` (or `Partial` on cap hit).
#[cfg(not(target_arch = "wasm32"))]
fn inspect_toml(
    pinned_file: &mut std::fs::File,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    pinned_file.seek(std::io::SeekFrom::Start(0))?;
    inspect_toml_reader(&mut *pinned_file, metadata)
}

fn inspect_toml_reader<R: Read>(
    reader: &mut R,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    let out = crate::shape::toml_profile::profile_toml_reader(
        reader,
        crate::shape::io::TOML_SCAN_CAP_BYTES,
    )?;
    let completeness = if out.shape.truncated {
        Completeness::Partial
    } else {
        Completeness::Exact
    };
    add_count(
        metadata,
        NativeUnit::JsonScalar,
        Some(out.total_scalars),
        FactSource::NativeStructure,
        completeness,
    );
    attach_shape_result(metadata, out.shape);
    metadata.extraction_support = SupportStatus::IdentificationOnly;
    add_provenance(
        metadata,
        "toml-structure",
        "value-free-stream-profile",
        FactSource::NativeStructure,
    );
    Ok(())
}

/// Counts UTF-8 logical lines without publishing document text.
///
/// Accepts path and metadata. Returns unit after an exact count or the existing
/// Source/UTF-8 error. Empty input has zero lines; standard `str::lines` final-
/// line semantics apply and no body string is retained in the report.
#[cfg(not(target_arch = "wasm32"))]
fn inspect_text(
    pinned_file: &mut std::fs::File,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> ReaderResult<()> {
    let mut source = Source::from_file(pinned_file.try_clone()?, file_len)?;
    let bytes = source.range(0, source.len as usize)?;
    inspect_text_bytes(&bytes, metadata)
}

fn inspect_text_bytes(bytes: &[u8], metadata: &mut DocumentMetadata) -> ReaderResult<()> {
    crate::binary::check_admitted_range_len(bytes.len())?;
    let text = std::str::from_utf8(bytes)?;
    add_count(
        metadata,
        NativeUnit::LogicalLine,
        Some(text.lines().count() as u64),
        FactSource::NativeStructure,
        Completeness::Exact,
    );
    metadata.extraction_support = SupportStatus::Supported;
    add_provenance(
        metadata,
        "plain-text-structure",
        "utf8-line-count",
        FactSource::NativeStructure,
    );
    Ok(())
}

/// Performs metadata-only inspection directly on borrowed bytes with a validated logical filename.
///
/// Accepts `bytes`, a pre-validated basename `filename`, and an explicit
/// [`crate::hashing::HashPolicy`]. Computes shared full/sampled digests, detects format via
/// [`crate::detect::identify_from_reader`], omits filesystem-only observations (`opaque_file_id`),
/// and dispatches through bounded portable readers covering PDF, Office/ODF/RTF/EPUB/iWork,
/// archives, raster images, CSV/TSV, JSON/JSONL, YAML, TOML, plain text, and DjVu.
pub(crate) fn inspect_bytes_with_policy(
    bytes: &[u8],
    filename: &str,
    policy: crate::hashing::HashPolicy,
) -> MetadataReport {
    let mut report = MetadataReport::default();
    let logical_path = std::path::PathBuf::from(filename);
    report.metadata.identity = SourceIdentity {
        path: logical_path.clone(),
        byte_size: Some(bytes.len() as u64),
        opaque_file_id: None,
        consistency: ConsistencyStatus::Consistent,
    };
    let (digest, hash_diags) = crate::hashing::hash_bytes_with_policy(bytes, policy);
    report.metadata.digest = digest;
    report.metadata.diagnostics.extend(hash_diags);

    let extension = crate::detect::extension_from_basename(filename);
    let mut cursor = std::io::Cursor::new(bytes);
    match crate::detect::identify_from_reader(&mut cursor, bytes.len() as u64, &extension) {
        Ok(format) => report.metadata.format = format,
        Err(error) => {
            add_diagnostic(
                &mut report.metadata,
                DiagnosticStage::Detection,
                DiagnosticSeverity::Error,
                "detection_failed",
                error,
                None,
            );
            report.metadata.status = OperationStatus::Failed;
            return report;
        }
    }

    if let Err(error) = dispatch_bytes(bytes, &mut report.metadata) {
        reader_error(&mut report.metadata, error);
    }
    finalize(&mut report.metadata);
    report
}

/// Dispatches byte-backed metadata inspection to portable structural readers.
fn dispatch_bytes(bytes: &[u8], metadata: &mut DocumentMetadata) -> ReaderResult<()> {
    let extension = metadata.format.extension.clone();
    let mime = metadata.format.detected_mime.as_deref().unwrap_or("");
    let zip_mime = is_zip_package_mime(mime);
    let ole_mime = matches!(
        mime,
        "application/x-cfb"
            | "application/msword"
            | "application/vnd.ms-powerpoint"
            | "application/vnd.ms-excel"
            | "application/vnd.ms-outlook"
    );
    let zip_ext = metadata.format.basis == "extension"
        && matches!(
            extension.as_str(),
            "zip"
                | "cbz"
                | "epub"
                | "docx"
                | "docm"
                | "dotx"
                | "dotm"
                | "xlsx"
                | "xlsm"
                | "xlsb"
                | "xltx"
                | "xltm"
                | "xlam"
                | "pptx"
                | "pptm"
                | "ppsx"
                | "ppsm"
                | "potx"
                | "potm"
                | "odt"
                | "ott"
                | "ods"
                | "ots"
                | "odp"
                | "otp"
                | "pages"
                | "numbers"
                | "key"
                | "kmz"
                | "shz"
        );
    let ole_ext = metadata.format.basis == "extension"
        && matches!(
            extension.as_str(),
            "doc" | "dot" | "ppt" | "pps" | "pot" | "xls" | "xlt" | "xla" | "msg"
        );
    let byte_opts = InspectOptions {
        thumbnail: None,
        allow_companions: false,
        ..InspectOptions::default()
    };

    if zip_mime {
        inspect_archive_bytes(bytes, &byte_opts, metadata)
    } else if ole_mime {
        inspect_ole_bytes(bytes, metadata)
    } else if zip_ext {
        let mut cursor = std::io::Cursor::new(bytes);
        if is_ole_header_from_reader(&mut cursor, bytes.len() as u64) {
            inspect_ole_bytes(bytes, metadata)
        } else {
            inspect_archive_bytes(bytes, &byte_opts, metadata)
        }
    } else if ole_ext {
        inspect_ole_bytes(bytes, metadata)
    } else if matches!(mime, "application/rtf" | "text/rtf")
        || (metadata.format.basis == "extension" && extension == "rtf")
    {
        inspect_rtf_bytes(bytes, metadata)
    } else if mime == "application/vnd.wordperfect"
        || {
            let mut cursor = std::io::Cursor::new(bytes);
            crate::wordperfect::is_wpc_header_from_reader(&mut cursor, bytes.len() as u64)
        }
        || (metadata.format.basis == "extension"
            && matches!(extension.as_str(), "wpd" | "wp" | "wp5" | "wp6"))
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::wordperfect::inspect_wordperfect_reader(&mut cursor, bytes.len() as u64, metadata)
    } else if mime == "text/x-opml"
        || ((metadata.format.basis == "extension"
            || matches!(mime, "application/xml" | "text/xml"))
            && extension == "opml")
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::opml::inspect_opml_reader(&mut cursor, bytes.len() as u64, metadata)
    } else if matches!(mime, "text/html" | "application/xhtml+xml")
        || ((metadata.format.basis == "extension"
            || matches!(mime, "application/xml" | "text/xml"))
            && matches!(extension.as_str(), "html" | "htm" | "xhtml" | "xht"))
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::web::inspect_html_reader(&mut cursor, bytes.len() as u64, metadata)
    } else if mime == "multipart/related"
        || (metadata.format.basis == "extension" && matches!(extension.as_str(), "mhtml" | "mht"))
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::web::inspect_mhtml_reader(&mut cursor, bytes.len() as u64, metadata)
    } else if mime == "message/rfc822"
        || (metadata.format.basis == "extension" && extension == "eml")
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::email::inspect_eml_reader(&mut cursor, bytes.len() as u64, metadata)
    } else if mime.contains("djvu")
        || (metadata.format.basis == "extension" && matches!(extension.as_str(), "djvu" | "djv"))
    {
        metadata.extraction_support = SupportStatus::IdentificationOnly;
        metadata.status = OperationStatus::Unsupported;
        metadata.completeness = Completeness::Exact;
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Info,
            "djvu_identification_only",
            "DjVu extraction is unsupported; identification only",
            None,
        );
        add_provenance(
            metadata,
            "djvu-identity",
            "static-boundary",
            FactSource::NativeStructure,
        );
        Ok(())
    } else if mime == "application/pdf"
        || (metadata.format.basis == "extension" && extension == "pdf")
    {
        crate::pdf::metadata_from_bytes(bytes, metadata, None)
    } else if metadata.format.bucket == "Images"
        || matches!(extension.as_str(), "tif" | "tiff" | "geotiff")
        || crate::geospatial::is_tiff_or_bigtiff_magic(bytes)
    {
        if is_supported_raster_format(mime, &extension, &metadata.format.basis)
            || matches!(extension.as_str(), "tif" | "tiff" | "geotiff")
            || crate::geospatial::is_tiff_or_bigtiff_magic(bytes)
        {
            inspect_image_bytes(bytes, None, metadata)
        } else {
            metadata.extraction_support = SupportStatus::Unsupported;
            metadata.status = OperationStatus::Unsupported;
            metadata.completeness = Completeness::Unavailable;
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Info,
                "unsupported_image_format",
                "image format identification is available; raster decoder is unsupported",
                None,
            );
            Ok(())
        }
    } else if matches!(extension.as_str(), "gpkg" | "gpkx") && {
        let mut cursor = std::io::Cursor::new(bytes);
        is_sqlite_header_from_reader(&mut cursor, bytes.len() as u64)
    } {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::geospatial::inspect_geopackage_reader(&mut cursor, bytes.len() as u64, metadata)
    } else if mime == "application/x-esri-shape"
        || (metadata.format.basis == "extension" && extension == "shp")
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::geospatial::inspect_shapefile_reader(&mut cursor, bytes.len() as u64, metadata)
    } else if mime == "application/geo+json"
        || ((metadata.format.basis == "extension" || mime == "application/json")
            && extension == "geojson")
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::geospatial::inspect_geojson_reader(&mut cursor, bytes.len() as u64, metadata)
    } else if mime == "application/vnd.google-earth.kml+xml"
        || ((metadata.format.basis == "extension"
            || matches!(mime, "application/xml" | "text/xml"))
            && extension == "kml")
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::geospatial::inspect_geo_xml_reader(&mut cursor, bytes.len() as u64, "kml", metadata)
    } else if mime == "application/gpx+xml"
        || ((metadata.format.basis == "extension"
            || matches!(mime, "application/xml" | "text/xml"))
            && extension == "gpx")
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::geospatial::inspect_geo_xml_reader(&mut cursor, bytes.len() as u64, "gpx", metadata)
    } else if mime == "application/gml+xml"
        || ((metadata.format.basis == "extension"
            || matches!(mime, "application/xml" | "text/xml"))
            && extension == "gml")
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::geospatial::inspect_geo_xml_reader(&mut cursor, bytes.len() as u64, "gml", metadata)
    } else if matches!(mime, "model/step" | "application/x-step")
        || (metadata.format.basis == "extension"
            && matches!(extension.as_str(), "ifc" | "stp" | "step"))
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::cad::inspect_step_or_ifc_reader(&mut cursor, bytes.len() as u64, metadata)
    } else if mime == "model/iges"
        || (metadata.format.basis == "extension" && matches!(extension.as_str(), "igs" | "iges"))
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::cad::inspect_iges_reader(&mut cursor, bytes.len() as u64, metadata)
    } else if mime == "image/vnd.dxf"
        || (metadata.format.basis == "extension" && extension == "dxf")
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::cad::inspect_dxf_reader(&mut cursor, bytes.len() as u64, metadata)
    } else if mime == "application/x-dbf"
        || (metadata.format.basis == "extension" && extension == "dbf")
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::dbf::inspect_dbf_reader(&mut cursor, bytes.len() as u64, metadata)
    } else if (metadata.format.basis == "extension" && matches!(extension.as_str(), "csv" | "tsv"))
        || matches!(mime, "text/csv" | "text/tab-separated-values")
    {
        let mut cursor = std::io::Cursor::new(bytes);
        inspect_csv_reader(&mut cursor, metadata)
    } else if mime == "application/json"
        || (metadata.format.basis == "extension" && extension == "json")
    {
        let mut cursor = std::io::Cursor::new(bytes);
        inspect_json_reader(&mut cursor, metadata)
    } else if matches!(
        mime,
        "application/jsonl" | "application/x-ndjson" | "application/ndjson"
    ) || (metadata.format.basis == "extension"
        && matches!(extension.as_str(), "jsonl" | "ndjson"))
    {
        let mut cursor = std::io::Cursor::new(bytes);
        inspect_jsonl_reader(&mut cursor, metadata)
    } else if matches!(
        mime,
        "application/yaml" | "text/yaml" | "application/x-yaml"
    ) || (metadata.format.basis == "extension"
        && matches!(extension.as_str(), "yaml" | "yml"))
    {
        let mut cursor = std::io::Cursor::new(bytes);
        inspect_yaml_reader(&mut cursor, metadata)
    } else if matches!(mime, "application/toml" | "text/toml")
        || (metadata.format.basis == "extension" && extension == "toml")
    {
        let mut cursor = std::io::Cursor::new(bytes);
        inspect_toml_reader(&mut cursor, metadata)
    } else if matches!(mime, "text/vtt" | "application/x-subrip")
        || (metadata.format.basis == "extension" && matches!(extension.as_str(), "vtt" | "srt"))
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::subtitles::inspect_subtitle_reader(&mut cursor, &extension, metadata)
    } else if mime == "application/x-tar"
        || (metadata.format.basis == "extension" && extension == "tar")
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::media_and_archives::inspect_tar_reader(&mut cursor, bytes.len() as u64, metadata)
    } else if matches!(mime, "application/gzip" | "application/x-gzip")
        || (metadata.format.basis == "extension"
            && matches!(extension.as_str(), "gz" | "tgz" | "tar.gz"))
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::media_and_archives::inspect_gzip_reader(&mut cursor, metadata)
    } else if mime == "application/x-7z-compressed"
        || (metadata.format.basis == "extension" && extension == "7z")
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::media_and_archives::inspect_7z_reader(&mut cursor, bytes.len() as u64, metadata)
    } else if metadata.format.bucket == "Audio" {
        metadata.extraction_support = SupportStatus::IdentificationOnly;
        let mut cursor = std::io::Cursor::new(bytes);
        crate::media_and_archives::inspect_audio_reader(&mut cursor, bytes.len() as u64, metadata)
    } else if metadata.format.basis == "extension"
        && let Some(dialect) = crate::markup::MarkupDialect::from_extension(&extension)
    {
        let mut cursor = std::io::Cursor::new(bytes);
        crate::markup::inspect_markup_reader(&mut cursor, bytes.len() as u64, dialect, metadata)
    } else if metadata.format.basis == "extension"
        && matches!(metadata.format.bucket.as_str(), "Text" | "Source Code")
    {
        inspect_text_bytes(bytes, metadata)
    } else {
        metadata.extraction_support = SupportStatus::Unsupported;
        metadata.status = OperationStatus::Unsupported;
        metadata.completeness = Completeness::Unavailable;
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Info,
            "unsupported_format",
            "format identification is available; metadata reader is unsupported",
            None,
        );
        Ok(())
    }
}

/// Renders a default (non-verbose) v3 Markdown inspection summary.
///
/// Accepts a metadata report. Returns a content-free Markdown summary reflecting
/// schema v3 fields (`Schema: 3`, `format.type`, full SHA-256 or sampled
/// fingerprint, readiness, and non-empty structure/description/diagnostic sections).
/// Performs no I/O and cannot fail.
pub fn summary(report: &MetadataReport) -> String {
    summary_markdown(report, false)
}

/// Formats an [`OperationStatus`] as its lowercase schema v3 status string.
///
/// Accepts an operational status enum value. Returns the matching lowercase
/// token. Performs no I/O and cannot fail.
fn status_label(status: OperationStatus) -> &'static str {
    match status {
        OperationStatus::Complete => "complete",
        OperationStatus::Partial => "partial",
        OperationStatus::Unsupported => "unsupported",
        OperationStatus::Failed => "failed",
        OperationStatus::Unknown => "unknown",
    }
}

/// Formats the v3 format summary line value (`type`, optional MIME, optional extension, optional mismatch).
///
/// Accepts a v3 format block and target [`SummaryStyle`]. Escapes untrusted MIME and extension
/// strings via [`escape_summary_inline`] while keeping the concise human-readable wrapper.
/// Performs no I/O and cannot fail.
fn format_summary_value(format: &crate::reports_v3::FormatBlockV3, style: SummaryStyle) -> String {
    let mut parts = Vec::new();
    if let Some(mime) = &format.mime {
        parts.push(escape_summary_inline(mime, style));
    }
    if let Some(ext) = &format.extension {
        parts.push(format!(".{}", escape_summary_inline(ext, style)));
    }
    let mut value = if parts.is_empty() {
        escape_summary_inline(&format.format_type, style)
    } else {
        format!(
            "{} ({})",
            escape_summary_inline(&format.format_type, style),
            parts.join(", ")
        )
    };
    if format.extension_mismatch == Some(true) {
        value.push_str(" [extension mismatch]");
    }
    value
}

/// Output format for v3 inspection summaries rendered by [`render_summary`].
#[derive(Clone, Copy)]
enum SummaryStyle {
    /// Markdown heading (`# Glassbox inspection`), `## Section` headers, and `- ` bullets.
    Markdown,
    /// Plain-text top-level `Key: value` lines, `Section:` headers, and two-space indented items.
    Text,
}

impl SummaryStyle {
    /// Returns the document header written before top-level summary fields.
    ///
    /// Accepts `self`. Returns `"# Glassbox inspection\n\n"` for Markdown or
    /// `""` for plain text. Performs no I/O and cannot fail.
    fn header(self) -> &'static str {
        match self {
            Self::Markdown => "# Glassbox inspection\n\n",
            Self::Text => "",
        }
    }

    /// Returns the line prefix used for top-level summary entries.
    ///
    /// Accepts `self`. Returns `"- "` for Markdown or `""` for plain text.
    /// Performs no I/O and cannot fail.
    fn top_prefix(self) -> &'static str {
        match self {
            Self::Markdown => "- ",
            Self::Text => "",
        }
    }

    /// Returns the line prefix used for entries inside named sections.
    ///
    /// Accepts `self`. Returns `"- "` for Markdown or `"  "` for plain text.
    /// Performs no I/O and cannot fail.
    fn item_prefix(self) -> &'static str {
        match self {
            Self::Markdown => "- ",
            Self::Text => "  ",
        }
    }

    /// Appends a formatted section heading to `out`.
    ///
    /// Accepts `self`, destination buffer `out`, and section `title`. Returns
    /// unit after appending `\n## {title}\n\n` for Markdown or `\n{title}:\n`
    /// for plain text. Performs no I/O and cannot fail.
    fn push_section(self, out: &mut String, title: &str) {
        match self {
            Self::Markdown => out.push_str(&format!("\n## {title}\n\n")),
            Self::Text => out.push_str(&format!("\n{title}:\n")),
        }
    }
}

/// Renders a v3 inspection summary in the requested [`SummaryStyle`].
///
/// Accepts a metadata report, `verbose` flag (`true` adds a provenance section
/// when reader provenance exists), and output [`SummaryStyle`]. Returns a
/// content-free summary with empty sections omitted. Performs no I/O and cannot
/// fail.
fn render_summary(report: &MetadataReport, verbose: bool, style: SummaryStyle) -> String {
    let v3 = crate::reports_v3::inspect_to_v3(report, verbose);
    let top = style.top_prefix();
    let item = style.item_prefix();
    let esc = |value: &str| escape_summary_inline(value, style);
    let mut out = String::from(style.header());
    out.push_str(&format!("{top}Schema: {}\n", v3.schema_version));
    out.push_str(&format!("{top}Status: {}\n", status_label(v3.status)));
    out.push_str(&format!("{top}Source: {}\n", esc(&v3.file.path)));
    out.push_str(&format!(
        "{top}Format: {}\n",
        format_summary_value(&v3.format, style)
    ));
    out.push_str(&format!(
        "{top}Bytes: {}\n",
        v3.file
            .bytes
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unavailable".to_owned())
    ));
    if let Some(sha256) = &v3.file.sha256 {
        out.push_str(&format!("{top}SHA-256: {}\n", esc(sha256)));
    } else if let Some(fp) = &v3.file.fingerprint {
        out.push_str(&format!(
            "{top}Fingerprint ({}): {}\n",
            esc(&fp.scheme),
            esc(&fp.value)
        ));
    } else {
        out.push_str(&format!("{top}SHA-256: unavailable\n"));
    }
    out.push_str(&format!(
        "{top}Readiness: extractable={}; encrypted={}; text_layer={}; ocr={}\n",
        v3.readiness.extractable, v3.readiness.encrypted, v3.readiness.text_layer, v3.readiness.ocr
    ));

    if !v3.description.is_empty() {
        style.push_section(&mut out, "Description");
        if let Some(title) = &v3.description.title {
            out.push_str(&format!("{item}Title: {}\n", esc(title)));
        }
        if !v3.description.authors.is_empty() {
            let authors: Vec<String> = v3.description.authors.iter().map(|a| esc(a)).collect();
            out.push_str(&format!("{item}Authors: {}\n", authors.join(", ")));
        }
        if let Some(subject) = &v3.description.subject {
            out.push_str(&format!("{item}Subject: {}\n", esc(subject)));
        }
        if !v3.description.keywords.is_empty() {
            let keywords: Vec<String> = v3.description.keywords.iter().map(|k| esc(k)).collect();
            out.push_str(&format!("{item}Keywords: {}\n", keywords.join(", ")));
        }
        if let Some(language) = &v3.description.language {
            out.push_str(&format!("{item}Language: {}\n", esc(language)));
        }
        if let Some(created_at) = &v3.description.created_at {
            out.push_str(&format!("{item}Created: {}\n", esc(created_at)));
        }
        if let Some(modified_at) = &v3.description.modified_at {
            out.push_str(&format!("{item}Modified: {}\n", esc(modified_at)));
        }
        if let Some(software) = &v3.description.software {
            if let Some(application) = &software.application {
                out.push_str(&format!("{item}Application: {}\n", esc(application)));
            }
            if let Some(creator_tool) = &software.creator_tool {
                out.push_str(&format!("{item}Creator tool: {}\n", esc(creator_tool)));
            }
            if let Some(producer) = &software.producer {
                out.push_str(&format!("{item}Producer: {}\n", esc(producer)));
            }
        }
    }

    if !v3.structure.counts.is_empty() {
        style.push_section(&mut out, "Counts");
        for (key, value) in &v3.structure.counts {
            out.push_str(&format!("{item}{}: {value}\n", esc(key)));
        }
    }

    if let Some(names) = &v3.structure.names {
        style.push_section(&mut out, "Structure names");
        for (label, list) in [
            ("Sheets", &names.sheets),
            ("Columns", &names.columns),
            ("Entries", &names.entries),
            ("XML paths", &names.xml_paths),
            ("JSON pointers", &names.json_pointers),
            ("Documents", &names.documents),
            ("Embedded", &names.embedded),
        ] {
            if !list.is_empty() {
                let escaped_items: Vec<String> = list.iter().map(|entry| esc(entry)).collect();
                out.push_str(&format!("{item}{label}: {}\n", escaped_items.join(", ")));
            }
        }
    }

    if let Some(pdf) = &v3.structure.pdf {
        style.push_section(&mut out, "PDF geometry");
        if let Some(version) = &pdf.version {
            out.push_str(&format!("{item}Version: {}\n", esc(version)));
        }
        if let Some(pages) = pdf.pages {
            out.push_str(&format!("{item}Pages: {pages}\n"));
        }
        if let (Some(w), Some(h)) = (pdf.width_points, pdf.height_points) {
            let uniformity = match pdf.uniform_page_size {
                Some(true) => " (uniform)",
                Some(false) => " (varying)",
                None => "",
            };
            out.push_str(&format!(
                "{item}Page size: {w:.2} x {h:.2} pt{uniformity}\n"
            ));
        }
        if let Some(rev) = pdf.security_handler_revision {
            out.push_str(&format!("{item}Security revision: {rev}\n"));
        }
        if let Some(perms) = pdf.permissions {
            out.push_str(&format!("{item}Permissions: 0x{perms:x}\n"));
        }
    }

    if let Some(image) = &v3.structure.image {
        style.push_section(&mut out, "Image geometry");
        out.push_str(&format!(
            "{item}{} x {} decoded pixels; no DPI is inferred\n",
            image.width_pixels, image.height_pixels
        ));
    }

    if let Some(shape) = &v3.structure.shape {
        render_shape_summary(&mut out, style, shape);
    }

    if let Some(model) = &v3.structure.model {
        render_model_summary(&mut out, style, model, verbose);
    }

    if !v3.diagnostics.is_empty() {
        style.push_section(&mut out, "Diagnostics");
        for diagnostic in &v3.diagnostics {
            out.push_str(&format!(
                "{item}{:?} {:?} {}: {}\n",
                diagnostic.stage,
                diagnostic.severity,
                esc(&diagnostic.code),
                esc(&diagnostic.message)
            ));
        }
    }

    if !v3.artifacts.is_empty() {
        style.push_section(&mut out, "Artifacts");
        for artifact in &v3.artifacts {
            let artifact_path = artifact.path.display().to_string();
            out.push_str(&format!(
                "{item}{:?}: {} ({}x{})\n",
                artifact.kind,
                esc(&artifact_path),
                artifact
                    .width
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "unknown".to_owned()),
                artifact
                    .height
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "unknown".to_owned())
            ));
        }
    }

    if verbose
        && let Some(provenance) = &v3.provenance
        && !provenance.is_empty()
    {
        style.push_section(&mut out, "Provenance");
        for entry in provenance {
            out.push_str(&format!(
                "{item}{}: {} ({:?})\n",
                esc(&entry.reader),
                esc(&entry.stage),
                entry.source
            ));
        }
    }

    out
}

/// Returns the canonical lowercase label for a [`crate::shape::CanonicalType`].
///
/// Accepts a canonical type variant. Returns its snake_case identifier string.
/// Performs no I/O and cannot fail.
fn canonical_type_label(kind: crate::shape::CanonicalType) -> &'static str {
    use crate::shape::CanonicalType;
    match kind {
        CanonicalType::String => "string",
        CanonicalType::Integer => "integer",
        CanonicalType::Float => "float",
        CanonicalType::Boolean => "boolean",
        CanonicalType::Null => "null",
        CanonicalType::Object => "object",
        CanonicalType::Array => "array",
        CanonicalType::Map => "map",
        CanonicalType::Mixed => "mixed",
    }
}

/// Reports whether `node` or any descendant inside a bounded shape AST is a collapsed `Map`.
///
/// Accepts a reference to a finalized [`crate::shape::ShapeNode`]. Walks iteratively
/// using an explicit stack so deep ASTs never risk stack overflow. Performs no I/O
/// and cannot fail.
fn contains_map_node(node: &crate::shape::ShapeNode) -> bool {
    use crate::shape::ShapeNode;
    let mut stack = vec![node];
    while let Some(current) = stack.pop() {
        match current {
            ShapeNode::Map { .. } => return true,
            ShapeNode::Object { fields, .. } => {
                for entry in fields.values() {
                    stack.push(&entry.shape);
                }
            }
            ShapeNode::Array {
                element_shape: Some(child),
                ..
            } => stack.push(child),
            ShapeNode::Scalar { .. }
            | ShapeNode::Array {
                element_shape: None,
                ..
            }
            | ShapeNode::Mixed { .. } => {}
        }
    }
    false
}

/// Appends one compact, content-free root node cardinality line to `out`.
///
/// Accepts destination buffer `out`, `item` prefix, and root [`crate::shape::ShapeNode`].
/// Emits only top-level counts or canonical type labels — never scalar values or deep
/// recursive dumps. Performs no I/O and cannot fail.
fn push_root_shape_line(out: &mut String, item: &str, root: &crate::shape::ShapeNode) {
    use crate::shape::ShapeNode;
    match root {
        ShapeNode::Object { fields, .. } => {
            out.push_str(&format!("{item}Top-level fields: {}\n", fields.len()));
        }
        ShapeNode::Map { key_count, .. } => {
            out.push_str(&format!("{item}Top-level map keys: {key_count}\n"));
        }
        ShapeNode::Array { element_count, .. } => {
            out.push_str(&format!(
                "{item}Top-level array elements: {element_count}\n"
            ));
        }
        ShapeNode::Scalar { value_type, .. } => {
            out.push_str(&format!(
                "{item}Root type: {}\n",
                canonical_type_label(*value_type)
            ));
        }
        ShapeNode::Mixed { .. } => {
            out.push_str(&format!("{item}Root type: mixed\n"));
        }
    }
}

/// Appends a compact, strictly content-free `Shape` section to an inspection summary.
///
/// Accepts destination buffer `out`, [`SummaryStyle`], and [`crate::shape::ShapeProfile`].
/// Summarizes profile kind, top-level fields/columns/tables count, rows/records/documents
/// count, map-collapse detection, and truncation status without ever emitting scalar values
/// or recursive AST dumps. Performs no I/O and cannot fail.
fn render_shape_summary(out: &mut String, style: SummaryStyle, shape: &crate::shape::ShapeProfile) {
    use crate::shape::ShapeProfile;
    let item = style.item_prefix();
    style.push_section(out, "Shape");
    match shape {
        ShapeProfile::Tree { root, truncated } => {
            out.push_str(&format!("{item}Kind: tree\n"));
            push_root_shape_line(out, item, root);
            if contains_map_node(root) {
                out.push_str(&format!(
                    "{item}Map collapse: present (homogeneous high-cardinality object collapsed)\n"
                ));
            }
            if *truncated {
                out.push_str(&format!("{item}Truncated: yes\n"));
            }
        }
        ShapeProfile::RecordStream {
            record_count,
            uniform,
            root,
            truncated,
        } => {
            out.push_str(&format!("{item}Kind: record_stream\n"));
            out.push_str(&format!(
                "{item}Records: {record_count} (uniform={uniform})\n"
            ));
            push_root_shape_line(out, item, root);
            if contains_map_node(root) {
                out.push_str(&format!(
                    "{item}Map collapse: present (homogeneous high-cardinality object collapsed)\n"
                ));
            }
            if *truncated {
                out.push_str(&format!("{item}Truncated: yes\n"));
            }
        }
        ShapeProfile::MultiDoc {
            document_count,
            uniform,
            documents,
            truncated,
        } => {
            out.push_str(&format!("{item}Kind: multi_doc\n"));
            out.push_str(&format!(
                "{item}Documents: {document_count} (uniform={uniform})\n"
            ));
            if documents.iter().any(contains_map_node) {
                out.push_str(&format!(
                    "{item}Map collapse: present (homogeneous high-cardinality object collapsed)\n"
                ));
            }
            if *truncated {
                out.push_str(&format!("{item}Truncated: yes\n"));
            }
        }
        ShapeProfile::Table { table, truncated } => {
            out.push_str(&format!("{item}Kind: table\n"));
            out.push_str(&format!("{item}Columns: {}\n", table.column_count));
            if let Some(rows) = table.rows {
                out.push_str(&format!("{item}Rows: {rows}\n"));
            }
            if let Some(row_groups) = table.row_groups {
                out.push_str(&format!("{item}Row groups: {row_groups}\n"));
            }
            if table.root.as_ref().is_some_and(contains_map_node) {
                out.push_str(&format!(
                    "{item}Map collapse: present (homogeneous high-cardinality object collapsed)\n"
                ));
            }
            if *truncated || table.truncated {
                out.push_str(&format!("{item}Truncated: yes\n"));
            }
        }
        ShapeProfile::MultiTable { tables, truncated } => {
            out.push_str(&format!("{item}Kind: multi_table\n"));
            out.push_str(&format!("{item}Tables: {}\n", tables.len()));
            let total_columns: usize = tables.iter().map(|table| table.column_count).sum();
            out.push_str(&format!("{item}Total columns: {total_columns}\n"));
            if tables
                .iter()
                .any(|table| table.root.as_ref().is_some_and(contains_map_node))
            {
                out.push_str(&format!(
                    "{item}Map collapse: present (homogeneous high-cardinality object collapsed)\n"
                ));
            }
            if *truncated || tables.iter().any(|table| table.truncated) {
                out.push_str(&format!("{item}Truncated: yes\n"));
            }
        }
    }
}

/// Escapes an untrusted metadata string into a guaranteed single-line representation for
/// inspection summaries, neutralizing newlines, control characters, and Markdown control syntax.
///
/// Accepts raw metadata text and the target [`SummaryStyle`]. Replaces `\r`, `\n`, `\t`,
/// Unicode line/paragraph separators (`\u{2028}`, `\u{2029}`), and all control characters
/// with printable escape sequences so hostile metadata never injects extra lines or headings.
/// Under [`SummaryStyle::Markdown`], also escapes Markdown control punctuation (`\`, `` ` ``,
/// `*`, `[`, `]`, `<`, `>`, `#`, `|`, `~`, and non-intra-word `_`) so headings, links, HTML,
/// and emphasis cannot be forged while preserving readable tokens such as `Q4_K_M` and
/// `text_generation`. Performs no I/O and cannot fail.
fn escape_summary_inline(raw: &str, style: SummaryStyle) -> String {
    let chars: Vec<char> = raw.chars().collect();
    let mut out = String::with_capacity(raw.len());
    for (idx, &ch) in chars.iter().enumerate() {
        match ch {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{2028}' | '\u{2029}' => out.push_str(&format!("\\u{{{:04X}}}", ch as u32)),
            c if c.is_control() => out.push_str(&format!("\\u{{{:04X}}}", c as u32)),
            '\\' | '`' | '*' | '[' | ']' | '(' | ')' | '<' | '>' | '#' | '|' | '~'
                if matches!(style, SummaryStyle::Markdown) =>
            {
                out.push('\\');
                out.push(ch);
            }
            '_' if matches!(style, SummaryStyle::Markdown) => {
                let prev_alnum = idx
                    .checked_sub(1)
                    .and_then(|i| chars.get(i))
                    .is_some_and(|c| c.is_ascii_alphanumeric());
                let next_alnum = chars
                    .get(idx + 1)
                    .is_some_and(|c| c.is_ascii_alphanumeric());
                if prev_alnum && next_alnum {
                    out.push('_');
                } else {
                    out.push_str("\\_");
                }
            }
            _ => out.push(ch),
        }
    }
    out
}

/// Appends a compact, single-line-escaped `Model` section to a v3 inspection summary.
///
/// Accepts destination buffer `out`, [`SummaryStyle`], projected [`crate::reports_v3::ModelStructureV3`],
/// and `verbose` flag. Emits only populated fields, escapes every string via
/// [`escape_summary_inline`], omits `Sources` unless `verbose == true`, and keeps every
/// rendered property strictly on one line. Performs no I/O and cannot fail.
fn render_model_summary(
    out: &mut String,
    style: SummaryStyle,
    model: &crate::reports_v3::ModelStructureV3,
    verbose: bool,
) {
    let item = style.item_prefix();
    let esc = |value: &str| escape_summary_inline(value, style);
    style.push_section(out, "Model");

    match &model.format_version {
        Some(version) => out.push_str(&format!(
            "{item}Format: {} ({})\n",
            esc(&model.format),
            esc(version)
        )),
        None => out.push_str(&format!("{item}Format: {}\n", esc(&model.format))),
    }
    if let Some(arch) = &model.architecture {
        out.push_str(&format!("{item}Architecture: {}\n", esc(arch)));
    }
    if let Some(task) = &model.task {
        out.push_str(&format!("{item}Task: {}\n", esc(task)));
    }
    if let Some(modalities) = &model.modalities {
        let mut parts = Vec::new();
        if !modalities.inputs.is_empty() {
            let joined: Vec<String> = modalities.inputs.iter().map(|m| esc(m)).collect();
            parts.push(format!("in=[{}]", joined.join(", ")));
        }
        if !modalities.outputs.is_empty() {
            let joined: Vec<String> = modalities.outputs.iter().map(|m| esc(m)).collect();
            parts.push(format!("out=[{}]", joined.join(", ")));
        }
        if !parts.is_empty() {
            out.push_str(&format!("{item}Modalities: {}\n", parts.join("; ")));
        }
    }
    if !model.capabilities.is_empty() {
        let caps: Vec<String> = model.capabilities.iter().map(|c| esc(c)).collect();
        out.push_str(&format!("{item}Capabilities: {}\n", caps.join(", ")));
    }
    if let Some(params) = model.parameter_count {
        out.push_str(&format!("{item}Parameters: {params}\n"));
    }
    if let Some(quant) = &model.quantization {
        out.push_str(&format!("{item}Quantization: {}\n", esc(quant)));
    }
    if !model.dtypes.is_empty() {
        let dtypes: Vec<String> = model
            .dtypes
            .iter()
            .map(|(k, v)| format!("{}={v}", esc(k)))
            .collect();
        out.push_str(&format!("{item}Dtypes: {}\n", dtypes.join(", ")));
    }
    if let Some(ctx) = model.context_length {
        out.push_str(&format!("{item}Context length: {ctx}\n"));
    }
    if let Some(vocab) = model.vocab_size {
        out.push_str(&format!("{item}Vocab size: {vocab}\n"));
    }
    if let Some(license) = &model.license {
        out.push_str(&format!("{item}License: {}\n", esc(license)));
    }
    if let Some(base) = &model.base_model {
        out.push_str(&format!("{item}Base model: {}\n", esc(base)));
    }
    if let Some(repo) = &model.huggingface_repo {
        out.push_str(&format!("{item}Hugging Face repo: {}\n", esc(repo)));
    }
    if let Some(bytes) = model.package_bytes {
        out.push_str(&format!("{item}Package bytes: {bytes}\n"));
    }
    if let Some(shard) = &model.shard {
        let state = if shard.complete {
            "complete"
        } else {
            "incomplete"
        };
        out.push_str(&format!(
            "{item}Shard: {}/{} ({state})\n",
            shard.index, shard.count
        ));
    }
    if let Some(onnx) = &model.onnx {
        let mut parts = Vec::new();
        if !onnx.opsets.is_empty() {
            let opsets: Vec<String> = onnx
                .opsets
                .iter()
                .map(|(domain, ver)| {
                    let label = if domain.is_empty() {
                        "ai.onnx".to_owned()
                    } else {
                        esc(domain)
                    };
                    format!("{label}={ver}")
                })
                .collect();
            parts.push(format!("opsets=[{}]", opsets.join(", ")));
        }
        if let Some(nodes) = onnx.node_count {
            parts.push(format!("nodes={nodes}"));
        }
        if let Some(inits) = onnx.initializer_count {
            parts.push(format!("initializers={inits}"));
        }
        if !onnx.inputs.is_empty() {
            parts.push(format!("inputs={}", onnx.inputs.len()));
        }
        if !onnx.outputs.is_empty() {
            parts.push(format!("outputs={}", onnx.outputs.len()));
        }
        parts.push(format!(
            "external_weights={}",
            if onnx.external_weights { "yes" } else { "no" }
        ));
        if onnx.io_truncated == Some(true) {
            parts.push("io_truncated=yes".to_owned());
        }
        out.push_str(&format!("{item}ONNX: {}\n", parts.join("; ")));
    }
    if !model.companion_files.is_empty() {
        let files: Vec<String> = model.companion_files.iter().map(|f| esc(f)).collect();
        out.push_str(&format!("{item}Companion files: {}\n", files.join(", ")));
    }
    if verbose
        && let Some(sources) = &model.sources
        && !sources.is_empty()
    {
        let entries: Vec<String> = sources
            .iter()
            .map(|(k, v)| format!("{}={}", esc(k), v.as_str()))
            .collect();
        out.push_str(&format!("{item}Sources: {}\n", entries.join(", ")));
    }
}

/// Renders a v3 inspection summary in Markdown format.
///
/// Accepts a metadata report and `verbose` flag (`true` adds a `Provenance`
/// section when reader provenance exists). Returns a content-free Markdown
/// summary with empty sections omitted. Performs no I/O and cannot fail.
pub fn summary_markdown(report: &MetadataReport, verbose: bool) -> String {
    render_summary(report, verbose, SummaryStyle::Markdown)
}

/// Renders a v3 inspection summary in plain text format.
///
/// Accepts a metadata report and `verbose` flag (`true` adds a `Provenance:`
/// section when reader provenance exists). Returns a content-free plain-text
/// summary with empty sections omitted. Performs no I/O and cannot fail.
pub fn summary_text(report: &MetadataReport, verbose: bool) -> String {
    render_summary(report, verbose, SummaryStyle::Text)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Proves metadata inspection withholds digest/fingerprint, marks status
    /// partial, and emits `source_changed_during_read` when the source file is
    /// atomically replaced between hashing and the post-read identity check (GB-AUD-15).
    ///
    /// Accepts no parameters. Returns unit after simulating atomic file
    /// replacement at the post-dispatch hook. Unexpected retained digests or
    /// missing diagnostics panic.
    #[test]
    fn metadata_inspection_withholds_digest_when_source_replaced_during_read() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests")
            .join(format!(
                "metadata-identity-{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("doc.txt");
        let replacement = dir.join("replacement.txt");
        std::fs::write(&target, b"line one\nline two\n").unwrap();
        std::fs::write(&replacement, b"replaced payload\n").unwrap();

        let (report, obs) = inspect_with_policy_and_hook(
            &target,
            &InspectOptions::default(),
            crate::hashing::HashPolicy::Full,
            || {
                std::fs::rename(&replacement, &target).unwrap();
            },
        );
        assert!(obs.is_some());
        assert_eq!(report.metadata.status, OperationStatus::Partial);
        assert!(report.metadata.digest.digest.is_none());
        assert!(report.metadata.digest.fingerprint.is_none());
        assert_eq!(
            report.metadata.digest.consistency,
            ConsistencyStatus::SourceChanged
        );
        assert!(report.metadata.diagnostics.iter().any(|d| {
            d.code == "source_changed_during_read" && d.severity == DiagnosticSeverity::Warning
        }));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Proves `summary_markdown` and `summary_text` emit exact v3 output across
    /// every section (header, description/software, counts, structure names,
    /// PDF geometry, image geometry, diagnostics, artifacts, and verbose
    /// provenance) via the shared `render_summary` helper.
    ///
    /// Accepts no parameters. Returns unit after asserting exact Markdown and
    /// plain-text outputs for both verbose and non-verbose invocations. Panics
    /// if any byte differs from the expected v3 summary contract.
    #[test]
    fn summary_markdown_and_text_render_all_sections_consistently() {
        let mut report = MetadataReport::default();
        report.metadata.status = OperationStatus::Complete;
        report.metadata.identity.path = std::path::PathBuf::from("fixtures/sample.pdf");
        report.metadata.identity.byte_size = Some(4096);
        report.metadata.format.bucket = "PDF".into();
        report.metadata.format.detected_mime = Some("application/pdf".into());
        report.metadata.format.extension = "pdf".into();
        report.metadata.format.disagreement = true;
        report.metadata.digest.digest = Some("deadbeef".into());
        report.metadata.extraction_support = SupportStatus::Supported;
        report.metadata.encryption = EncryptionStatus::NotEncrypted;
        add_property(
            &mut report.metadata,
            EmbeddedMetadataField::Title,
            "Quarterly Report",
            Completeness::Exact,
        );
        add_property(
            &mut report.metadata,
            EmbeddedMetadataField::Author,
            "Alice",
            Completeness::Exact,
        );
        add_property(
            &mut report.metadata,
            EmbeddedMetadataField::Author,
            "Bob",
            Completeness::Exact,
        );
        add_property(
            &mut report.metadata,
            EmbeddedMetadataField::Subject,
            "Finance",
            Completeness::Exact,
        );
        add_property(
            &mut report.metadata,
            EmbeddedMetadataField::Keywords,
            "q1, audit",
            Completeness::Exact,
        );
        add_property(
            &mut report.metadata,
            EmbeddedMetadataField::Language,
            "en",
            Completeness::Exact,
        );
        add_property(
            &mut report.metadata,
            EmbeddedMetadataField::CreatedAt,
            "2026-01-01T00:00:00Z",
            Completeness::Exact,
        );
        add_property(
            &mut report.metadata,
            EmbeddedMetadataField::ModifiedAt,
            "2026-01-02T00:00:00Z",
            Completeness::Exact,
        );
        add_property(
            &mut report.metadata,
            EmbeddedMetadataField::Application,
            "Glassbox Writer",
            Completeness::Exact,
        );
        add_property(
            &mut report.metadata,
            EmbeddedMetadataField::Creator,
            "Glassbox CLI",
            Completeness::Exact,
        );
        add_property(
            &mut report.metadata,
            EmbeddedMetadataField::Producer,
            "PDFium",
            Completeness::Exact,
        );
        add_count(
            &mut report.metadata,
            NativeUnit::PhysicalPage,
            Some(2),
            FactSource::NativeStructure,
            Completeness::Exact,
        );
        for (kind, name) in [
            (SchemaKind::Worksheet, "Summary"),
            (SchemaKind::Column, "Total"),
            (SchemaKind::ArchiveEntry, "doc.xml"),
            (SchemaKind::XmlPath, "/root/item"),
            (SchemaKind::JsonPointer, "/items/0"),
            (SchemaKind::Document, "main"),
            (SchemaKind::Embedded, "attach.bin"),
        ] {
            add_schema(
                &mut report.metadata,
                kind,
                name,
                FactSource::NativeStructure,
            );
        }
        report.metadata.pdf = Some(PdfDocumentSignals {
            version: None,
            security_handler_revision: Some(4),
            permissions: Some(0x1f),
            ..PdfDocumentSignals::default()
        });
        report.metadata.native_page_signals = vec![
            NativePageSignal {
                page_index: 0,
                text_layer: TextLayerStatus::Present,
                ocr_recommended: OcrRecommendation::NotRecommended,
                object_counts: vec![],
                coverage: Completeness::Exact,
                uncertainties: vec![],
                width_points: Some(612.0),
                height_points: Some(792.0),
                rotation_quarter_turns: Some(0),
            },
            NativePageSignal {
                page_index: 1,
                text_layer: TextLayerStatus::Present,
                ocr_recommended: OcrRecommendation::NotRecommended,
                object_counts: vec![],
                coverage: Completeness::Exact,
                uncertainties: vec![],
                width_points: Some(612.0),
                height_points: Some(792.0),
                rotation_quarter_turns: Some(0),
            },
        ];
        report.metadata.raster = Some(RasterDimensions {
            width_pixels: 800,
            height_pixels: 600,
        });
        report.metadata.diagnostics.push(Diagnostic {
            stage: DiagnosticStage::Metadata,
            severity: DiagnosticSeverity::Info,
            code: "test_notice".into(),
            message: "synthetic notice".into(),
            unit_index: None,
        });
        report.metadata.artifacts.push(Artifact {
            kind: ArtifactKind::Thumbnail,
            path: std::path::PathBuf::from("thumb.png"),
            source: FactSource::GeneratedArtifact,
            completeness: Completeness::Exact,
            width: Some(320),
            height: None,
        });
        add_provenance(
            &mut report.metadata,
            "pdfium-reader",
            "page-signals",
            FactSource::NativeStructure,
        );

        let expected_md = concat!(
            "# Glassbox inspection\n\n",
            "- Schema: 3\n",
            "- Status: complete\n",
            "- Source: fixtures/sample.pdf\n",
            "- Format: pdf (application/pdf, .pdf) [extension mismatch]\n",
            "- Bytes: 4096\n",
            "- SHA-256: deadbeef\n",
            "- Readiness: extractable=supported; encrypted=none; text_layer=unknown; ocr=unknown\n",
            "\n## Description\n\n",
            "- Title: Quarterly Report\n",
            "- Authors: Alice, Bob\n",
            "- Subject: Finance\n",
            "- Keywords: q1, audit\n",
            "- Language: en\n",
            "- Created: 2026-01-01T00:00:00Z\n",
            "- Modified: 2026-01-02T00:00:00Z\n",
            "- Application: Glassbox Writer\n",
            "- Creator tool: Glassbox CLI\n",
            "- Producer: PDFium\n",
            "\n## Counts\n\n",
            "- columns: 1\n",
            "- pages: 2\n",
            "\n## Structure names\n\n",
            "- Sheets: Summary\n",
            "- Columns: Total\n",
            "- Entries: doc.xml\n",
            "- XML paths: /root/item\n",
            "- JSON pointers: /items/0\n",
            "- Documents: main\n",
            "- Embedded: attach.bin\n",
            "\n## PDF geometry\n\n",
            "- Pages: 2\n",
            "- Page size: 612.00 x 792.00 pt (uniform)\n",
            "- Security revision: 4\n",
            "- Permissions: 0x1f\n",
            "\n## Image geometry\n\n",
            "- 800 x 600 decoded pixels; no DPI is inferred\n",
            "\n## Diagnostics\n\n",
            "- Metadata Info test_notice: synthetic notice\n",
            "\n## Artifacts\n\n",
            "- Thumbnail: thumb.png (320xunknown)\n",
            "\n## Provenance\n\n",
            "- pdfium-reader: page-signals (NativeStructure)\n",
        );
        let expected_text = concat!(
            "Schema: 3\n",
            "Status: complete\n",
            "Source: fixtures/sample.pdf\n",
            "Format: pdf (application/pdf, .pdf) [extension mismatch]\n",
            "Bytes: 4096\n",
            "SHA-256: deadbeef\n",
            "Readiness: extractable=supported; encrypted=none; text_layer=unknown; ocr=unknown\n",
            "\nDescription:\n",
            "  Title: Quarterly Report\n",
            "  Authors: Alice, Bob\n",
            "  Subject: Finance\n",
            "  Keywords: q1, audit\n",
            "  Language: en\n",
            "  Created: 2026-01-01T00:00:00Z\n",
            "  Modified: 2026-01-02T00:00:00Z\n",
            "  Application: Glassbox Writer\n",
            "  Creator tool: Glassbox CLI\n",
            "  Producer: PDFium\n",
            "\nCounts:\n",
            "  columns: 1\n",
            "  pages: 2\n",
            "\nStructure names:\n",
            "  Sheets: Summary\n",
            "  Columns: Total\n",
            "  Entries: doc.xml\n",
            "  XML paths: /root/item\n",
            "  JSON pointers: /items/0\n",
            "  Documents: main\n",
            "  Embedded: attach.bin\n",
            "\nPDF geometry:\n",
            "  Pages: 2\n",
            "  Page size: 612.00 x 792.00 pt (uniform)\n",
            "  Security revision: 4\n",
            "  Permissions: 0x1f\n",
            "\nImage geometry:\n",
            "  800 x 600 decoded pixels; no DPI is inferred\n",
            "\nDiagnostics:\n",
            "  Metadata Info test_notice: synthetic notice\n",
            "\nArtifacts:\n",
            "  Thumbnail: thumb.png (320xunknown)\n",
            "\nProvenance:\n",
            "  pdfium-reader: page-signals (NativeStructure)\n",
        );

        assert_eq!(summary_markdown(&report, true), expected_md);
        assert_eq!(summary_text(&report, true), expected_text);
        assert_eq!(summary(&report), summary_markdown(&report, false));
        assert!(!summary_markdown(&report, false).contains("## Provenance"));
        assert!(!summary_text(&report, false).contains("Provenance:"));
    }

    /// Proves post-read swap detection withholds digest and emits `source_changed_during_read`
    /// on both malformed-model error paths and Hugging Face snapshot symlink target swaps.
    ///
    /// Accepts no parameters. Returns unit after simulating mid-read replacement on an invalid
    /// `.safetensors` error path and (on Linux/macOS) retargeting an HF snapshot leaf symlink
    /// during inspection. Panics if any digest survives or diagnostic is missing.
    #[test]
    fn model_error_path_and_hf_symlink_swap_withhold_digest_on_post_read_recheck() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests")
            .join(format!(
                "metadata-model-swap-{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Error-path swap: malformed `.safetensors` swapped mid-read must still withhold digest
        //    while preserving `OperationStatus::Failed`.
        let corrupt = dir.join("corrupt.safetensors");
        let replacement = dir.join("replacement.safetensors");
        std::fs::write(&corrupt, b"\x04\x00\x00\x00\x00\x00\x00\x00{bad").unwrap();
        std::fs::write(&replacement, b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();

        let (err_report, _) = inspect_with_policy_and_hook(
            &corrupt,
            &InspectOptions::default(),
            crate::hashing::HashPolicy::Full,
            || {
                std::fs::rename(&replacement, &corrupt).unwrap();
            },
        );
        assert_eq!(err_report.metadata.status, OperationStatus::Failed);
        assert!(err_report.metadata.digest.digest.is_none());
        assert_eq!(
            err_report.metadata.digest.consistency,
            ConsistencyStatus::SourceChanged
        );
        assert!(
            err_report
                .metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "model_header_malformed")
        );
        assert!(
            err_report
                .metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "source_changed_during_read")
        );

        // 2. HF snapshot leaf symlink retargeted mid-read to another repo-local blob.
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            use std::os::unix::fs::symlink;
            let repo = dir.join("models--org--swapdemo");
            let blobs = repo.join("blobs");
            let rev = repo.join("snapshots").join("rev1");
            std::fs::create_dir_all(&blobs).unwrap();
            std::fs::create_dir_all(&rev).unwrap();
            let blob_a = blobs.join("blob_a");
            let blob_b = blobs.join("blob_b");
            std::fs::write(&blob_a, b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();
            std::fs::write(&blob_b, b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();
            let leaf = rev.join("model.safetensors");
            symlink("../../blobs/blob_a", &leaf).unwrap();

            let (hf_report, _) = inspect_with_policy_and_hook(
                &leaf,
                &InspectOptions {
                    allow_companions: false,
                    ..InspectOptions::default()
                },
                crate::hashing::HashPolicy::Full,
                || {
                    let _ = std::fs::remove_file(&leaf);
                    symlink("../../blobs/blob_b", &leaf).unwrap();
                },
            );
            assert_eq!(hf_report.metadata.status, OperationStatus::Partial);
            assert!(hf_report.metadata.digest.digest.is_none());
            assert_eq!(
                hf_report.metadata.digest.consistency,
                ConsistencyStatus::SourceChanged
            );
            assert!(
                hf_report
                    .metadata
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "source_changed_during_read")
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Proves `render_summary` escapes hostile newlines, control characters, and Markdown control
    /// sequences in `Model` sections while gating `Sources:` strictly on `verbose`.
    ///
    /// Accepts no parameters. Panics if hostile metadata injects extra lines, raw control chars,
    /// unescaped headings/links, or if `Sources:` appears when `verbose == false`.
    #[test]
    fn model_summary_escapes_hostile_metadata_and_gates_sources_on_verbose() {
        let mut model = crate::models::ModelMetadata::new(crate::models::ModelFormatKind::Gguf);
        model.format_version = Some("v3".to_owned());
        model.architecture =
            Some("qwen3\n## Injected\r\t\x07[link](http://evil)<script>".to_owned());
        model.task = Some("text_generation".to_owned());
        model.modalities = Some(crate::models::ModelModalities {
            inputs: vec!["text".to_owned()],
            outputs: vec!["text".to_owned()],
        });
        model.capabilities = vec!["quantized".to_owned(), "reasoning".to_owned()];
        model.parameter_count = Some(42);
        model.quantization = Some("Q4_K_M".to_owned());
        model.license = Some("apache-2.0\u{2028}_italic_".to_owned());
        model.companion_files = vec!["config.json".to_owned()];
        model.sources.insert(
            "architecture".to_owned(),
            crate::models::ModelFactSource::BinaryHeader,
        );

        let mut report = MetadataReport::default();
        report.metadata.status = OperationStatus::Complete;
        report.metadata.identity.path = std::path::PathBuf::from("model.gguf");
        report.metadata.format.bucket = "AI Models".to_owned();
        report.metadata.extraction_support = SupportStatus::IdentificationOnly;
        report.metadata.ocr_recommended = OcrRecommendation::NotRecommended;
        report.metadata.model = Some(model);

        let md_quiet = summary_markdown(&report, false);
        assert!(md_quiet.contains("## Model\n\n"));
        assert!(md_quiet.contains("- Task: text_generation\n"));
        assert!(md_quiet.contains("- Quantization: Q4_K_M\n"));
        assert!(!md_quiet.contains("\n## Injected"));
        assert!(!md_quiet.contains('\r'));
        assert!(!md_quiet.contains('\x07'));
        assert!(!md_quiet.contains('\u{2028}'));
        assert!(
            md_quiet.contains(
                "\\n\\#\\# Injected\\r\\t\\u{0007}\\[link\\]\\(http://evil\\)\\<script\\>"
            )
        );
        assert!(md_quiet.contains("apache-2.0\\u{2028}\\_italic\\_"));
        assert!(!md_quiet.contains("Sources:"));

        let md_verbose = summary_markdown(&report, true);
        assert!(md_verbose.contains("- Sources: architecture=binary_header\n"));

        let txt_quiet = summary_text(&report, false);
        assert!(txt_quiet.contains("\nModel:\n"));
        assert!(!txt_quiet.contains("\n## Injected"));
        assert!(!txt_quiet.contains('\r'));
        assert!(!txt_quiet.contains("Sources:"));

        let txt_verbose = summary_text(&report, true);
        assert!(txt_verbose.contains("  Sources: architecture=binary_header\n"));
    }

    /// Measures exact per-run warm metadata-reader latency separated from hashing for real files
    /// listed in `GLASSBOX_BENCH_PATHS` (`V-MAI-11` live timing harness).
    ///
    /// Accepts no parameters; configured via environment variables:
    /// - `GLASSBOX_BENCH_PATHS`: newline- or `|`-separated file paths (returns cleanly if unset).
    /// - `GLASSBOX_BENCH_WARMUPS`: optional warmup count (default `2`).
    /// - `GLASSBOX_BENCH_RUNS`: optional timed run count (default `10`, minimum `1`).
    /// - `GLASSBOX_BENCH_SHARE_CACHE`: set to `"1"` or `"true"` to share one [`DirCompanionCache`]
    ///   across runs; otherwise uses a fresh [`InspectOptions::default()`] per run.
    ///
    /// Runs `hash_file_with_policy` followed immediately by `inspect_hashed_outcome_with_hook`
    /// (the exact body of `inspect_with_policy_and_hook`), timing both end-to-end `total_us` and
    /// post-hash `reader_us` (detection + format reader + companions + post-read verification +
    /// finalize). Emits one compact `GLASSBOX_BENCH_JSON:` line per path. Never modifies files.
    #[test]
    #[ignore = "explicit V-MAI-11 live warm reader latency harness"]
    fn measure_live_metadata_reader_latency_from_env() {
        use std::sync::Arc;
        use std::time::Instant;

        let Ok(raw_paths) = std::env::var("GLASSBOX_BENCH_PATHS") else {
            return;
        };
        let paths: Vec<String> = raw_paths
            .split(['\n', '|'])
            .map(str::trim)
            .filter(|entry| !entry.is_empty())
            .map(str::to_owned)
            .collect();
        if paths.is_empty() {
            return;
        }
        let warmups = std::env::var("GLASSBOX_BENCH_WARMUPS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2);
        let runs = std::env::var("GLASSBOX_BENCH_RUNS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(10)
            .max(1);
        let share_cache = std::env::var("GLASSBOX_BENCH_SHARE_CACHE")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"));

        let median_us = |sorted: &[u64]| -> u64 {
            let n = sorted.len();
            if n == 0 {
                return 0;
            }
            if n % 2 == 1 {
                sorted[n / 2]
            } else {
                (sorted[n / 2 - 1] + sorted[n / 2]) / 2
            }
        };
        let p95_us = |sorted: &[u64]| -> u64 {
            let n = sorted.len();
            if n == 0 {
                return 0;
            }
            let idx = (n * 95).div_ceil(100).saturating_sub(1).min(n - 1);
            sorted[idx]
        };

        for path_str in &paths {
            let target = Path::new(path_str);
            let shared_cache = if share_cache {
                Some(Arc::new(crate::models::DirCompanionCache::new()))
            } else {
                None
            };
            let make_options = || InspectOptions {
                companion_cache: shared_cache.clone(),
                ..InspectOptions::default()
            };

            for _ in 0..warmups {
                let options = make_options();
                let hashed = crate::hashing::hash_file_with_policy(
                    target,
                    crate::hashing::HashPolicy::SampledAboveThreshold,
                );
                let _ = inspect_hashed_outcome_with_hook(hashed, &options, || {});
            }

            let mut reader_samples_us = Vec::with_capacity(runs);
            let mut total_samples_us = Vec::with_capacity(runs);
            let mut last_report: Option<MetadataReport> = None;

            for _ in 0..runs {
                let options = make_options();
                let t_start = Instant::now();
                let hashed = crate::hashing::hash_file_with_policy(
                    target,
                    crate::hashing::HashPolicy::SampledAboveThreshold,
                );
                let t_after_hash = Instant::now();
                let (report, _) = inspect_hashed_outcome_with_hook(hashed, &options, || {});
                let t_end = Instant::now();

                total_samples_us.push(t_end.duration_since(t_start).as_micros() as u64);
                reader_samples_us.push(t_end.duration_since(t_after_hash).as_micros() as u64);
                last_report = Some(report);
            }

            let mut reader_sorted = reader_samples_us.clone();
            reader_sorted.sort_unstable();
            let mut total_sorted = total_samples_us.clone();
            total_sorted.sort_unstable();

            let report = last_report.expect("runs >= 1");
            let v3 = report.to_v3(false);
            let line = serde_json::json!({
                "path": path_str,
                "file_bytes": report.metadata.identity.byte_size,
                "format_type": v3.format.format_type,
                "status": status_label(report.metadata.status),
                "warmups": warmups,
                "runs": runs,
                "reader_samples_us": reader_samples_us,
                "reader_p50_us": median_us(&reader_sorted),
                "reader_p95_us": p95_us(&reader_sorted),
                "reader_min_us": reader_sorted.first().copied().unwrap_or(0),
                "reader_max_us": reader_sorted.last().copied().unwrap_or(0),
                "total_p50_us": median_us(&total_sorted),
                "total_p95_us": p95_us(&total_sorted),
            });
            println!("GLASSBOX_BENCH_JSON:{line}");
        }
    }

    fn build_synthetic_epub(encrypt_chapter_entry: bool) -> Vec<u8> {
        use std::io::Write;
        use zip::CompressionMethod;
        use zip::write::SimpleFileOptions;

        let mut buf = std::io::Cursor::new(Vec::new());
        {
            let mut zip = zip::ZipWriter::new(&mut buf);
            let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);

            zip.start_file("mimetype", stored).unwrap();
            zip.write_all(b"application/epub+zip").unwrap();

            zip.start_file("META-INF/container.xml", stored).unwrap();
            zip.write_all(
                br#"<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>"#,
            )
            .unwrap();

            zip.start_file("OEBPS/content.opf", stored).unwrap();
            zip.write_all(
                br#"<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Encrypted Chapter Test</dc:title>
  </metadata>
  <manifest>
    <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="ch1"/>
  </spine>
</package>"#,
            )
            .unwrap();

            zip.start_file("OEBPS/ch1.xhtml", stored).unwrap();
            zip.write_all(
                b"<html xmlns=\"http://www.w3.org/1999/xhtml\"><body>Secret</body></html>",
            )
            .unwrap();

            zip.finish().unwrap();
        }
        let mut bytes = buf.into_inner();

        if encrypt_chapter_entry {
            let target = b"OEBPS/ch1.xhtml";
            let mut patched_local = false;
            let mut patched_central = false;
            let mut pos = 0usize;
            while pos + 4 <= bytes.len() {
                if &bytes[pos..pos + 4] == b"PK\x03\x04" && pos + 30 <= bytes.len() {
                    let name_len = u16::from_le_bytes([bytes[pos + 26], bytes[pos + 27]]) as usize;
                    if pos + 30 + name_len <= bytes.len()
                        && &bytes[pos + 30..pos + 30 + name_len] == target
                    {
                        bytes[pos + 6] |= 0x01;
                        patched_local = true;
                    }
                } else if &bytes[pos..pos + 4] == b"PK\x01\x02" && pos + 46 <= bytes.len() {
                    let name_len = u16::from_le_bytes([bytes[pos + 28], bytes[pos + 29]]) as usize;
                    if pos + 46 + name_len <= bytes.len()
                        && &bytes[pos + 46..pos + 46 + name_len] == target
                    {
                        bytes[pos + 8] |= 0x01;
                        patched_central = true;
                    }
                }
                pos += 1;
            }
            assert!(
                patched_local && patched_central,
                "failed to set ZIP encryption flag on OEBPS/ch1.xhtml"
            );
        }

        bytes
    }

    #[test]
    fn epub_with_zip_encrypted_chapter_preserves_encrypted_inaccessible_readiness() {
        let bytes = build_synthetic_epub(true);
        let report =
            crate::inspect_bytes(&bytes, "book.epub", &crate::ByteInspectOptions::default());

        assert_eq!(report.metadata.status, OperationStatus::Complete);
        assert_eq!(report.metadata.format.extension, "epub");
        assert_eq!(
            report.metadata.encryption,
            EncryptionStatus::EncryptedInaccessible
        );
        assert!(
            report
                .metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "encrypted_document"),
            "expected encrypted_document diagnostic for ZIP-encrypted EPUB chapter"
        );

        let v3 = report.to_v3(false);
        assert_eq!(v3.readiness.encrypted, "locked");
    }

    #[test]
    fn epub_without_encrypted_entries_reports_not_encrypted() {
        let bytes = build_synthetic_epub(false);
        let report =
            crate::inspect_bytes(&bytes, "book.epub", &crate::ByteInspectOptions::default());

        assert_eq!(report.metadata.status, OperationStatus::Complete);
        assert_eq!(report.metadata.format.extension, "epub");
        assert_eq!(report.metadata.encryption, EncryptionStatus::NotEncrypted);
        assert!(
            !report
                .metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "encrypted_document"),
            "plain EPUB must not emit encrypted_document diagnostic"
        );

        let v3 = report.to_v3(false);
        assert_eq!(v3.readiness.encrypted, "none");
    }

    fn build_synthetic_xlsb(encrypt_sheet_entry: bool) -> Vec<u8> {
        use std::io::Write;
        use zip::write::SimpleFileOptions;

        // Minimal valid BIFF12 `xl/workbook.bin` with one BrtBundleSh (0x009C) record for "Sheet1".
        let mut workbook_bin = Vec::new();
        // Record ID 0x009C encoded as 2-byte BIFF12 varint: low 7 bits | 0x80, high 7 bits.
        workbook_bin.push((0x009Cu16 & 0x7F) as u8 | 0x80);
        workbook_bin.push((0x009Cu16 >> 7) as u8);
        let mut payload = Vec::new();
        payload.extend_from_slice(&0u32.to_le_bytes()); // hsState = visible
        payload.extend_from_slice(&1u32.to_le_bytes()); // iTabID
        payload.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // strRelID = null
        let sheet_name = "Sheet1";
        payload.extend_from_slice(&(sheet_name.len() as u32).to_le_bytes());
        for ch in sheet_name.encode_utf16() {
            payload.extend_from_slice(&ch.to_le_bytes());
        }
        // Payload length (< 128 -> single byte).
        workbook_bin.push(payload.len() as u8);
        workbook_bin.extend_from_slice(&payload);

        let mut buf = std::io::Cursor::new(Vec::new());
        {
            let mut zip = zip::ZipWriter::new(&mut buf);
            let stored =
                SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);

            zip.start_file("[Content_Types].xml", stored).unwrap();
            zip.write_all(
                br#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/>
</Types>"#,
            )
            .unwrap();

            zip.start_file("_rels/.rels", stored).unwrap();
            zip.write_all(
                br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.bin"/>
</Relationships>"#,
            )
            .unwrap();

            zip.start_file("xl/workbook.bin", stored).unwrap();
            zip.write_all(&workbook_bin).unwrap();

            zip.start_file("xl/worksheets/sheet1.bin", stored).unwrap();
            zip.write_all(b"sheet1-data").unwrap();

            zip.finish().unwrap();
        }
        let mut bytes = buf.into_inner();

        if encrypt_sheet_entry {
            let target = b"xl/worksheets/sheet1.bin";
            let mut patched_local = false;
            let mut patched_central = false;
            let mut pos = 0usize;
            while pos + 4 <= bytes.len() {
                if &bytes[pos..pos + 4] == b"PK\x03\x04" && pos + 30 <= bytes.len() {
                    let name_len = u16::from_le_bytes([bytes[pos + 26], bytes[pos + 27]]) as usize;
                    if pos + 30 + name_len <= bytes.len()
                        && &bytes[pos + 30..pos + 30 + name_len] == target
                    {
                        bytes[pos + 6] |= 0x01;
                        patched_local = true;
                    }
                } else if &bytes[pos..pos + 4] == b"PK\x01\x02" && pos + 46 <= bytes.len() {
                    let name_len = u16::from_le_bytes([bytes[pos + 28], bytes[pos + 29]]) as usize;
                    if pos + 46 + name_len <= bytes.len()
                        && &bytes[pos + 46..pos + 46 + name_len] == target
                    {
                        bytes[pos + 8] |= 0x01;
                        patched_central = true;
                    }
                }
                pos += 1;
            }
            assert!(
                patched_local && patched_central,
                "failed to set ZIP encryption flag on xl/worksheets/sheet1.bin"
            );
        }

        bytes
    }

    #[test]
    fn xlsb_with_zip_encrypted_member_preserves_encrypted_inaccessible_readiness() {
        let bytes = build_synthetic_xlsb(true);
        let report =
            crate::inspect_bytes(&bytes, "book.xlsb", &crate::ByteInspectOptions::default());

        assert_eq!(report.metadata.status, OperationStatus::Complete);
        assert_eq!(report.metadata.format.extension, "xlsb");
        assert_eq!(
            report.metadata.encryption,
            EncryptionStatus::EncryptedInaccessible
        );
        assert!(
            report
                .metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "encrypted_document"),
            "expected encrypted_document diagnostic for ZIP-encrypted XLSB member"
        );

        let v3 = report.to_v3(false);
        assert_eq!(v3.readiness.encrypted, "locked");
    }

    #[test]
    fn xlsb_without_encrypted_entries_reports_not_encrypted() {
        let bytes = build_synthetic_xlsb(false);
        let report =
            crate::inspect_bytes(&bytes, "book.xlsb", &crate::ByteInspectOptions::default());

        assert_eq!(report.metadata.status, OperationStatus::Complete);
        assert_eq!(report.metadata.format.extension, "xlsb");
        assert_eq!(report.metadata.encryption, EncryptionStatus::NotEncrypted);
        assert!(
            !report
                .metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "encrypted_document"),
            "clear XLSB must not emit encrypted_document diagnostic"
        );

        let v3 = report.to_v3(false);
        assert_eq!(v3.readiness.encrypted, "none");
    }
}
