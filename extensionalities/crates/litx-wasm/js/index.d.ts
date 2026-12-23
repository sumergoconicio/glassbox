/**
 * TypeScript declarations for `glassbox-wasm` (bundler-free ESM browser worker package).
 * Mirrors canonical Glassbox schema v3 wire contracts (`reports_v3.rs`, `reports.rs`)
 * and ADR-004 boundary error and pre-copy admission rules.
 */

/** Default browser pre-copy byte limit (64 MiB). */
export const DEFAULT_MAX_INPUT_BYTES: 67108864;

/** Hard ceiling for caller-supplied `maxInputBytes` overrides (256 MiB). */
export const MAX_INPUT_BYTES: 268435456;

/** Accepted sources for initializing the WebAssembly module. */
export type InitSource =
  | string
  | URL
  | Response
  | BufferSource
  | WebAssembly.Module;

/** Supported extraction output formats. */
export type ExtractFormat = "markdown" | "text" | "json" | "csv";

/** Options for metadata-only `inspect` calls. */
export interface InspectOptions {
  /** Include reader provenance blocks in the returned v3 report. */
  verbose?: boolean;
  /** Compute full-file SHA-256 even above the sampled fingerprint threshold. */
  fullHash?: boolean;
  /** Override the default 64 MiB pre-copy byte ceiling (integer `1..=268435456`). */
  maxInputBytes?: number;
}

/** Options for native-unit `extract` calls. */
export interface ExtractOptions extends InspectOptions {
  /** Shared one-based page/unit selection grammar (e.g. `"1-3"`, `"2"`, `"1-2,5"`). */
  pages?: string;
  /** Rendered output mode (default `"markdown"`). */
  format?: ExtractFormat;
  /** Emit `bodymatter:v1` page/unit markers in Markdown output (default `true`). */
  includeMarkers?: boolean;
  /** Positive integer character cap applied to retained extracted content. */
  maxChars?: number;
  /** Positive integer token cap applied to retained extracted content. */
  maxTokens?: number;
}

/** Structured boundary error codes returned when a trustworthy report cannot be produced. */
export type GlassboxErrorCode =
  | "invalid_input"
  | "invalid_options"
  | "input_too_large"
  | "internal_error";

/** Structured boundary error payload. */
export interface GlassboxError {
  readonly code: GlassboxErrorCode;
  readonly message: string;
  readonly field?: string;
}

/** Discriminated result envelope for `inspect` and `extract`. */
export type Result<T> =
  | { readonly ok: true; readonly value: T }
  | { readonly ok: false; readonly error: GlassboxError };

/** Top-level schema v3 operational status. */
export type ReportStatus =
  | "complete"
  | "partial"
  | "unsupported"
  | "failed"
  | "unknown";

/** Schema v3 fact or coverage completeness qualification. */
export type Completeness = "exact" | "claimed" | "partial" | "unavailable";

/** Stage identifier for schema v3 diagnostics. */
export type DiagnosticStage =
  | "input"
  | "detection"
  | "hashing"
  | "metadata"
  | "native_signals"
  | "thumbnail"
  | "selection"
  | "extraction"
  | "ocr"
  | "media"
  | "artifact"
  | "internal";

/** Severity level for schema v3 diagnostics. */
export type DiagnosticSeverity = "info" | "warning" | "error";

/** Structured stage diagnostic in schema v3 reports. */
export interface DiagnosticV3 {
  stage: DiagnosticStage;
  severity: DiagnosticSeverity;
  code: string;
  message: string;
  unit_index: number | null;
}

/** Sampled file fingerprint emitted above the full-hash threshold when `fullHash` is false. */
export interface SampledFingerprintV3 {
  scheme: string;
  value: string;
}

/** File identity, byte size, and digest/fingerprint facts in schema v3. */
export interface FileBlockV3 {
  path: string;
  name: string;
  bytes: number | null;
  sha256?: string;
  fingerprint?: SampledFingerprintV3;
  file_id?: string;
}

/** Format classification and extension facts in schema v3. */
export interface FormatBlockV3 {
  type: string;
  mime?: string;
  extension?: string;
  extension_mismatch?: boolean;
}

/** Embedded authoring/producer software properties kept separate from human authors. */
export interface SoftwareBlockV3 {
  application?: string;
  creator_tool?: string;
  producer?: string;
}

/** Verbatim embedded descriptive properties in schema v3 (never body prose). */
export interface DescriptionBlockV3 {
  title?: string;
  authors?: string[];
  subject?: string;
  keywords?: string[];
  language?: string;
  created_at?: string;
  modified_at?: string;
  software?: SoftwareBlockV3;
}

/** Grouped schema and container identifiers without cell, scalar, or body values. */
export interface StructureNamesV3 {
  sheets?: string[];
  columns?: string[];
  entries?: string[];
  xml_paths?: string[];
  xml_namespaces?: Record<string, string>;
  json_pointers?: string[];
  documents?: string[];
  embedded?: string[];
}

/** Optional PDF structural version, geometry, catalog, and security signals in schema v3. */
export interface PdfStructureV3 {
  /** Verified effective PDF version (`major.minor`, accounting for catalog `/Version` override); omitted when unestablished. */
  version?: string;
  pages?: number;
  width_points?: number;
  height_points?: number;
  uniform_page_size?: boolean;
  security_handler_revision?: number;
  permissions?: number;
  tagged?: boolean;
  has_forms?: boolean;
  has_xfa?: boolean;
  has_signatures?: boolean;
  has_javascript?: boolean;
  has_open_action?: boolean;
  outlines?: number;
  form_fields?: number;
  annotations?: Record<string, number>;
}

/** Content-free OOXML/ODF active-content and structural triage signals in schema v3. */
export interface OfficeStructureV3 {
  has_macros?: boolean;
  has_comments?: boolean;
  has_revisions?: boolean;
  has_external_links?: boolean;
  embedded_objects?: number;
  charts?: number;
  pivot_tables?: number;
  hidden_slides?: number;
  custom_property_keys?: string[];
}

/** Content-free geospatial CRS, bounding-box, and GeoTIFF metadata signals in schema v3. */
export interface GeoStructureV3 {
  crs_type?: string;
  crs_name?: string;
  epsg?: number;
  projected_epsg?: number;
  geographic_epsg?: number;
  vertical_epsg?: number;
  raster_type?: string;
  shape_type?: string;
  bbox?: [number, number, number, number];
  pixel_scale?: [number, number, number];
  tiepoint_count?: number;
}

/** Pure-Rust audio header stream properties in schema v3. */
export interface AudioStructureV3 {
  container?: string;
  duration_ms?: number;
  sample_rate_hz?: number;
  channels?: number;
  bitrate_kbps?: number;
}

/** Bounded archive sizing and unsafe-path security signals in schema v3. */
export interface ArchiveStructureV3 {
  format?: string;
  uncompressed_bytes?: number;
  unsafe_paths?: number;
}

/** Decoded raster pixel geometry for image-only documents. */
export interface RasterDimensionsV3 {
  width_pixels: number;
  height_pixels: number;
}

/** Keyed native-unit counts, optional identifier names, and optional format geometry. */
export interface StructureBlockV3 {
  counts: Record<string, number>;
  names?: StructureNamesV3;
  pdf?: PdfStructureV3;
  image?: RasterDimensionsV3;
  shape?: Record<string, unknown>;
  model?: Record<string, unknown>;
  office?: OfficeStructureV3;
  exif?: Record<string, string>;
  geospatial?: GeoStructureV3;
  audio?: AudioStructureV3;
  archive?: ArchiveStructureV3;
}

/** Extraction readiness summary in schema v3. */
export interface ReadinessBlockV3 {
  extractable: string;
  encrypted: string;
  text_layer: string;
  ocr: string;
}

/** Generated artifact record in schema v3. */
export interface ArtifactRecordV3 {
  kind: string;
  path: string;
  source: string;
  completeness: Completeness;
  width: number | null;
  height: number | null;
}

/** Metadata reader provenance emitted when `verbose: true`. */
export interface MetadataProvenanceV3 {
  reader: string;
  stage: string;
  source: string;
}

/** Canonical schema v3 metadata-only inspection report. */
export interface InspectReportV3 {
  schema_version: 3;
  kind: "inspect";
  status: ReportStatus;
  file: FileBlockV3;
  format: FormatBlockV3;
  description: DescriptionBlockV3;
  structure: StructureBlockV3;
  readiness: ReadinessBlockV3;
  diagnostics?: DiagnosticV3[];
  artifacts?: ArtifactRecordV3[];
  provenance?: MetadataProvenanceV3[];
}

/** Native unit identifier serialized from `NativeUnit`. */
export type NativeUnitV3 = string | { pdf_object: string };

/** One-based inclusive native-unit range. */
export interface NativeRangeV3 {
  start: number;
  end: number;
}

/** Requested native-unit selection. */
export type NativeSelectionV3 =
  | { mode: "all" }
  | { mode: "first_n"; count: number }
  | { mode: "ranges"; ranges: NativeRangeV3[] };

/** Qualified native-unit count. */
export interface QualifiedCountV3 {
  unit: NativeUnitV3;
  value: number | null;
  source: string;
  completeness: Completeness;
}

/** Reason requested extraction coverage was omitted. */
export type OmissionStatus =
  | "none"
  | "selection"
  | "safety_limit"
  | "partial_failure"
  | "unsupported"
  | "unknown";

/** Requested and observed native-unit selection summary. */
export interface SelectionReportV3 {
  requested: NativeSelectionV3;
  unit: NativeUnitV3;
  available: QualifiedCountV3;
  returned_indices: number[];
  omitted: OmissionStatus;
  completeness: Completeness;
}

/** Extracted tabular row payload. */
export interface ContentRowV3 {
  row_index: number;
  values: string[];
}

/** Optional OCR provenance metadata. */
export interface OcrProvenanceV3 {
  engine: string;
  language: string;
  mean_confidence: number | null;
  raster_long_edge: number | null;
}

/** Per-unit or document-level extraction provenance. */
export interface ExtractionProvenanceV3 {
  reader: string;
  stage: string;
  source: string;
  origin: "native" | "ocr" | "mixed" | "derived_preview";
  ocr: OcrProvenanceV3 | null;
}

/** Additive per-unit extraction state for PDF physical pages. */
export type ContentUnitStatusV3 = "blank" | "ocr_needed";

/** Extracted native unit carrying text or tabular rows and physical locators. */
export interface ContentUnitV3 {
  unit_index: number;
  unit: NativeUnitV3;
  source_part: string | null;
  label?: string;
  marker_index?: number;
  start_ms?: number;
  end_ms?: number;
  status?: ContentUnitStatusV3;
  text: string | null;
  rows: ContentRowV3[];
  provenance: ExtractionProvenanceV3[];
  completeness: Completeness;
}

/** Extracted content payload block. */
export interface ExtractedContentV3 {
  headers?: string[];
  units: ContentUnitV3[];
}

/** Canonical schema v3 extraction report embedding `InspectReportV3` metadata. */
export interface ExtractReportV3 {
  schema_version: 3;
  kind: "extract";
  status: ReportStatus;
  completeness: Completeness;
  /** Verified total physical pages on completed PDF extractions; omitted on non-PDFs and fatal PDF failures. */
  page_count?: number;
  /** Sorted one-based physical ordinals of selected PDF pages requiring OCR; omitted on non-PDFs and fatal PDF failures. */
  pages_needing_ocr?: number[];
  metadata: InspectReportV3;
  selection: SelectionReportV3;
  content: ExtractedContentV3;
  diagnostics?: DiagnosticV3[];
  artifacts?: ArtifactRecordV3[];
  provenance?: ExtractionProvenanceV3[];
  media?: Record<string, unknown>;
}

/** Markdown extract payload carrying rendered `bodymatter:v1` Markdown alongside the canonical v3 report. */
export interface MarkdownExtractValue {
  readonly format: "markdown";
  readonly output: string;
  readonly report: ExtractReportV3;
}

/** Plain-text extract payload carrying rendered text alongside the canonical v3 report. */
export interface TextExtractValue {
  readonly format: "text";
  readonly output: string;
  readonly report: ExtractReportV3;
}

/** Report-only JSON extract payload (intentionally omits any duplicated `output` string). */
export interface JsonExtractValue {
  readonly format: "json";
  readonly report: ExtractReportV3;
}

/** Per-sheet RFC 4180 CSV payload returned by `format: "csv"`. */
export interface CsvSheetV3 {
  readonly index: number;
  readonly name: string;
  readonly rows: number;
  readonly cols: number;
  readonly csv: string;
}

/** Full spreadsheet RFC 4180 CSV export payload (`.numbers`, `.xlsx`, `.xlsm`, `.xlsb`, `.xls`, `.ods`, `.csv`, `.tsv`). */
export interface CsvExtractValue {
  readonly format: "csv";
  readonly output: string;
  readonly sheets: CsvSheetV3[];
  readonly total_sheets: number;
  readonly truncated: boolean;
  readonly warnings: string[];
}

/** Discriminated extract payload union per ADR-004. */
export type ExtractValue =
  | MarkdownExtractValue
  | TextExtractValue
  | JsonExtractValue
  | CsvExtractValue;

/** Initialized handle returned by `initGlassbox` / `init`. */
export interface GlassboxWasm {
  readonly inspect: typeof inspect;
  readonly extract: typeof extract;
  readonly isInitialized: typeof isInitialized;
  readonly getWasmMemoryBytes: typeof getWasmMemoryBytes;
  readonly getLastCopiedBytes: typeof getLastCopiedBytes;
  readonly getTotalCopiedBytes: typeof getTotalCopiedBytes;
  readonly getWasmReceivedBytes: typeof getWasmReceivedBytes;
}

/**
 * Initialize the `glassbox-wasm` WebAssembly module from a default sibling URL,
 * explicit URL/string, raw WASM bytes (`BufferSource`), `Response`, or compiled
 * `WebAssembly.Module`. Rejects on invalid or missing inputs.
 */
export function initGlassbox(source?: InitSource): Promise<GlassboxWasm>;

/** Alias for {@link initGlassbox}. */
export const init: typeof initGlassbox;

export default initGlassbox;

/** Perform synchronous metadata-only inspection on raw `Uint8Array` document bytes. */
export function inspect(
  bytes: Uint8Array,
  filename: string,
  options?: InspectOptions
): Result<InspectReportV3>;

/** Perform synchronous native-unit extraction on raw `Uint8Array` document bytes. */
export function extract(
  bytes: Uint8Array,
  filename: string,
  options?: ExtractOptions
): Result<ExtractValue>;

/** Report whether the WebAssembly module has completed initialization. */
export function isInitialized(): boolean;

/** Return current WebAssembly linear memory size in bytes (`0` before initialization). */
export function getWasmMemoryBytes(): number;

/** Return document bytes copied into WASM linear memory by the most recent call. */
export function getLastCopiedBytes(): number;

/** Return cumulative document bytes copied into WASM linear memory across calls. */
export function getTotalCopiedBytes(): number;

/** Return Rust-side cumulative document bytes received across the WASM boundary. */
export function getWasmReceivedBytes(): number;
