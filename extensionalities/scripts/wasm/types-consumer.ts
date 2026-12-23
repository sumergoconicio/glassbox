/**
 * Strict TypeScript consumer contract check for `glassbox-wasm` (V-PWA-05).
 * Exercises every initialization mode, option shape, Result<T> narrowing,
 * ExtractValue discriminated union (proving `format: "json"` has no `output` field),
 * and canonical v3 PDF fields (`page_count`, `pages_needing_ocr`, `unit.status`).
 */

import initDefault, {
  DEFAULT_MAX_INPUT_BYTES,
  MAX_INPUT_BYTES,
  extract,
  getLastCopiedBytes,
  getTotalCopiedBytes,
  getWasmMemoryBytes,
  getWasmReceivedBytes,
  init,
  initGlassbox,
  inspect,
  isInitialized,
  type ContentUnitStatusV3,
  type ContentUnitV3,
  type CsvExtractValue,
  type CsvSheetV3,
  type DiagnosticV3,
  type ExtractFormat,
  type ExtractOptions,
  type ExtractReportV3,
  type ExtractValue,
  type GlassboxError,
  type GlassboxErrorCode,
  type GlassboxWasm,
  type InitSource,
  type InspectOptions,
  type InspectReportV3,
  type PdfStructureV3,
  type Result,
} from "glassbox-wasm";

async function verifyInitializationModes(
  wasmUrl: URL,
  wasmBytes: Uint8Array,
  wasmArrayBuffer: ArrayBuffer,
  wasmModule: WebAssembly.Module
): Promise<GlassboxWasm> {
  const sources: readonly (InitSource | undefined)[] = [
    undefined,
    "./glassbox_wasm_bg.wasm",
    wasmUrl,
    wasmBytes,
    wasmArrayBuffer,
    wasmModule,
  ];
  let handle: GlassboxWasm = await initDefault();
  for (const src of sources) {
    handle = await init(src);
  }
  handle = await initGlassbox(wasmModule);
  return handle;
}

function verifyConstantsAndTelemetry(): number {
  const defaultLimit: 67108864 = DEFAULT_MAX_INPUT_BYTES;
  const maxLimit: 268435456 = MAX_INPUT_BYTES;
  const ready: boolean = isInitialized();
  return (
    defaultLimit +
    maxLimit +
    (ready ? 1 : 0) +
    getWasmMemoryBytes() +
    getLastCopiedBytes() +
    getTotalCopiedBytes() +
    getWasmReceivedBytes()
  );
}

function verifyInspectNarrowing(
  gb: GlassboxWasm,
  bytes: Uint8Array
): InspectReportV3 | GlassboxError {
  const opts: InspectOptions = {
    verbose: true,
    fullHash: true,
    maxInputBytes: DEFAULT_MAX_INPUT_BYTES,
  };
  const res: Result<InspectReportV3> = gb.inspect(bytes, "sample.pdf", opts);
  const modRes: Result<InspectReportV3> = inspect(bytes, "sample.pdf");
  void modRes;

  if (res.ok) {
    const report: InspectReportV3 = res.value;
    const version: 3 = report.schema_version;
    const kind: "inspect" = report.kind;
    const diags: DiagnosticV3[] | undefined = report.diagnostics;
    const pdfStruct: PdfStructureV3 | undefined = report.structure.pdf;
    const pdfVersion: string | undefined = report.structure.pdf?.version;
    void version;
    void kind;
    void diags;
    void pdfStruct;
    void pdfVersion;
    return report;
  }

  const err: GlassboxError = res.error;
  const code: GlassboxErrorCode = err.code;
  switch (code) {
    case "invalid_input":
    case "invalid_options":
    case "input_too_large":
    case "internal_error":
      return err;
  }
}

function verifyExtractNarrowing(
  gb: GlassboxWasm,
  bytes: Uint8Array
): string | ExtractReportV3 {
  const formats: readonly ExtractFormat[] = ["markdown", "text", "json", "csv"];
  for (const format of formats) {
    const opts: ExtractOptions = {
      verbose: false,
      fullHash: false,
      maxInputBytes: MAX_INPUT_BYTES,
      pages: "1-3",
      format,
      includeMarkers: true,
      maxChars: 100_000,
      maxTokens: 16_000,
    };
    const res: Result<ExtractValue> = gb.extract(bytes, "mixed.pdf", opts);
    if (!res.ok) {
      const errCode: GlassboxErrorCode = res.error.code;
      switch (errCode) {
        case "invalid_input":
        case "invalid_options":
        case "input_too_large":
        case "internal_error":
          return `${errCode}:${res.error.field ?? ""}:${res.error.message}`;
      }
    }

    const val: ExtractValue = res.value;
    if (val.format === "csv") {
      const csvVal: CsvExtractValue = val;
      const sheets: CsvSheetV3[] = csvVal.sheets;
      const sheetCount: number = sheets.length;
      const firstSheetName: string | undefined = sheets[0]?.name;
      const totalSheets: number = csvVal.total_sheets;
      const truncated: boolean = csvVal.truncated;
      const warnings: string[] = csvVal.warnings;
      const firstWarning: string | undefined = warnings[0];
      // @ts-expect-error CSV extract value does not expose a v3 report object.
      const forbiddenReport = csvVal.report;
      void sheetCount;
      void firstSheetName;
      void totalSheets;
      void truncated;
      void firstWarning;
      void forbiddenReport;
      return csvVal.output;
    }
    const report: ExtractReportV3 = val.report;
    const totalPages: number | undefined = report.page_count;
    const ocrPages: number[] | undefined = report.pages_needing_ocr;
    void totalPages;
    void ocrPages;

    for (const unit of report.content.units) {
      const typedUnit: ContentUnitV3 = unit;
      const status: ContentUnitStatusV3 | undefined = typedUnit.status;
      if (status === "ocr_needed") {
        const textVal: string | null = typedUnit.text;
        void textVal;
      } else if (status === "blank") {
        const blankText: string | null = typedUnit.text;
        void blankText;
      }
    }

    if (val.format === "json") {
      // @ts-expect-error JSON extract value must not expose a duplicated `output` string.
      const forbiddenOutput = val.output;
      void forbiddenOutput;
      return val.report;
    }

    const rendered: string = val.output;
    if (rendered.length > 0) {
      return rendered;
    }
  }

  const fallback = extract(bytes, "mixed.pdf", { format: "markdown", includeMarkers: false });
  if (fallback.ok && fallback.value.format !== "json") {
    return fallback.value.output;
  }
  return "";
}

export {
  verifyConstantsAndTelemetry,
  verifyExtractNarrowing,
  verifyInitializationModes,
  verifyInspectNarrowing,
};
