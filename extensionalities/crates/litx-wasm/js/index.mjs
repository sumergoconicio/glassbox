/**
 * Module: glassbox-wasm public bundler-free ESM browser-worker facade.
 * File: extensionalities/crates/litx-wasm/js/index.mjs
 * Responsibility: Initialize the pure-Rust WebAssembly core from a default sibling URL,
 * explicit URL/string, raw bytes (`BufferSource`), or pre-compiled `WebAssembly.Module`,
 * enforce strict JavaScript pre-copy validation and size admission before copying bytes
 * into WebAssembly linear memory, and expose synchronous `inspect` and `extract` calls
 * returning canonical schema v3 reports and structured boundary errors.
 */

import wasmInit, {
  extract_json,
  inspect_json,
  wasm_memory_bytes,
  wasm_received_bytes,
} from "./glassbox_wasm.js";

/** Default browser pre-copy byte limit (64 MiB). */
export const DEFAULT_MAX_INPUT_BYTES = 64 * 1024 * 1024;

/** Hard ceiling for caller-supplied `maxInputBytes` overrides (256 MiB). */
export const MAX_INPUT_BYTES = 256 * 1024 * 1024;

const MAX_FILENAME_UTF8_BYTES = 1024;
const MAX_WASM_USIZE = 0xffffffff;
const MAX_SAFE_INTEGER = Number.MAX_SAFE_INTEGER;
const MAX_SAFE_INTEGER_BIGINT = 9007199254740991n;

const INSPECT_OPTION_KEYS = new Set(["verbose", "fullHash", "maxInputBytes"]);
const EXTRACT_OPTION_KEYS = new Set([
  "verbose",
  "fullHash",
  "maxInputBytes",
  "pages",
  "format",
  "includeMarkers",
  "maxChars",
  "maxTokens",
]);
const ALLOWED_FORMATS = new Set(["markdown", "text", "json", "csv"]);
const CONTROL_CHAR_RE = /[\p{Cc}\u2028\u2029]/u;
const ASCII_DIGITS_RE = /^[0-9]+$/;

const textEncoder = new TextEncoder();

let activeGlue = {
  wasmInit,
  extract_json,
  inspect_json,
  wasm_memory_bytes,
  wasm_received_bytes,
};
let needsFreshGlue = false;
let glueGeneration = 0;
let initialized = false;
let initPromise = null;
let wasmExports = null;
let lastCopiedBytes = 0;
let totalCopiedBytes = 0;

/**
 * Construct a structured boundary error envelope.
 *
 * @param {"invalid_input" | "invalid_options" | "input_too_large" | "internal_error"} code
 * @param {string} message
 * @param {string} [field]
 */
function boundaryError(code, message, field) {
  const error = field !== undefined ? { code, message, field } : { code, message };
  return { ok: false, error };
}

/**
 * Determine whether `value` is a genuine `Uint8Array` (rejecting `ArrayBuffer`,
 * other typed arrays, plain arrays, strings, and primitives).
 *
 * @param {unknown} value
 * @returns {value is Uint8Array}
 */
function isUint8Array(value) {
  return (
    value instanceof Uint8Array ||
    (ArrayBuffer.isView(value) && Object.prototype.toString.call(value) === "[object Uint8Array]")
  );
}

/**
 * Determine whether `value` is a plain JavaScript object (`{}` or `Object.create(null)`).
 *
 * @param {unknown} value
 * @returns {value is Record<string, unknown>}
 */
function isPlainObject(value) {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return false;
  }
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

/**
 * Validate a logical basename prior to copying bytes into WebAssembly linear memory.
 * Mirrors `glassbox_inspect::validate_logical_filename`.
 *
 * @param {unknown} filename
 * @returns {ReturnType<typeof boundaryError> | null}
 */
function validateFilename(filename) {
  if (typeof filename !== "string") {
    return boundaryError("invalid_input", "logical filename must be a string", "filename");
  }
  if (filename.length === 0) {
    return boundaryError("invalid_input", "logical filename must not be empty", "filename");
  }
  if (textEncoder.encode(filename).byteLength > MAX_FILENAME_UTF8_BYTES) {
    return boundaryError(
      "invalid_input",
      "logical filename exceeds 1024-byte limit",
      "filename"
    );
  }
  if (filename === "." || filename === "..") {
    return boundaryError(
      "invalid_input",
      "logical filename must be a basename, not `.` or `..`",
      "filename"
    );
  }
  if (filename.includes("/") || filename.includes("\\")) {
    return boundaryError(
      "invalid_input",
      "logical filename must not contain path separators",
      "filename"
    );
  }
  if (filename.includes(":")) {
    return boundaryError(
      "invalid_input",
      "logical filename must not contain drive or stream separator `:`",
      "filename"
    );
  }
  if (CONTROL_CHAR_RE.test(filename)) {
    return boundaryError(
      "invalid_input",
      "logical filename must not contain control characters",
      "filename"
    );
  }
  return null;
}

/**
 * Validate the shared page-selection grammar prior to copying bytes into WASM.
 * Mirrors `glassbox_inspect::selection::parse_pages`.
 *
 * @param {string} value
 * @returns {string | null} Error message or `null` when valid.
 */
function validatePagesGrammar(value) {
  if (value.length === 0 || value.trim() !== value) {
    return "page selection must not be empty or surrounded by whitespace";
  }
  if (ASCII_DIGITS_RE.test(value)) {
    const count = BigInt(value);
    if (count > MAX_SAFE_INTEGER_BIGINT) {
      return `page count exceeds JavaScript safe integer limit (${MAX_SAFE_INTEGER})`;
    }
    if (count === 0n) {
      return "page count must be a positive one-based index";
    }
    return null;
  }
  const items = value.split(",");
  if (items.length === 0) {
    return "page selection must contain at least one range";
  }
  for (const item of items) {
    if (item.length === 0 || item.trim() !== item) {
      return "page ranges must not contain empty or whitespace-padded items";
    }
    const dashIndex = item.indexOf("-");
    let startStr = item;
    let endStr = item;
    if (dashIndex !== -1) {
      startStr = item.slice(0, dashIndex);
      endStr = item.slice(dashIndex + 1);
      if (endStr.includes("-")) {
        return `malformed descending or negative page range \`${item}\``;
      }
    }
    if (!ASCII_DIGITS_RE.test(startStr) || !ASCII_DIGITS_RE.test(endStr)) {
      return `malformed page index or range \`${item}\``;
    }
    const start = BigInt(startStr);
    const end = BigInt(endStr);
    if (start > MAX_SAFE_INTEGER_BIGINT || end > MAX_SAFE_INTEGER_BIGINT) {
      return `page index exceeds JavaScript safe integer limit (${MAX_SAFE_INTEGER}) in \`${item}\``;
    }
    if (start === 0n || end === 0n) {
      return "page indices are one-based and must be positive";
    }
    if (start > end) {
      return `descending page range \`${item}\` is not supported`;
    }
  }
  return null;
}

/**
 * Validate an optional positive integer option within `[1, maxAllowed]`.
 *
 * @param {unknown} value
 * @param {string} field
 * @param {number} maxAllowed
 * @returns {{ error: ReturnType<typeof boundaryError> } | { value: number | undefined }}
 */
function validatePositiveInt(value, field, maxAllowed) {
  if (value === undefined) {
    return { value: undefined };
  }
  if (typeof value !== "number" || !Number.isFinite(value) || !Number.isInteger(value)) {
    return {
      error: boundaryError(
        "invalid_options",
        `option \`${field}\` must be a positive integer`,
        field
      ),
    };
  }
  if (!Number.isSafeInteger(value)) {
    return {
      error: boundaryError(
        "invalid_options",
        `option \`${field}\` exceeds JavaScript safe integer limit (${MAX_SAFE_INTEGER})`,
        field
      ),
    };
  }
  if (value <= 0) {
    return {
      error: boundaryError(
        "invalid_options",
        `option \`${field}\` must be greater than zero`,
        field
      ),
    };
  }
  if (value > maxAllowed) {
    return {
      error: boundaryError(
        "invalid_options",
        `option \`${field}\` (${value}) exceeds maximum allowed value of ${maxAllowed}`,
        field
      ),
    };
  }
  return { value };
}

/**
 * Validate and normalize `InspectOptions` or `ExtractOptions` pre-copy.
 *
 * @param {unknown} options
 * @param {boolean} isExtract
 */
function validateOptions(options, isExtract) {
  if (options === undefined) {
    return {
      normalized: {},
      maxInputBytes: DEFAULT_MAX_INPUT_BYTES,
    };
  }
  if (!isPlainObject(options)) {
    return {
      error: boundaryError("invalid_options", "options must be a plain object", "options"),
    };
  }

  const allowedKeys = isExtract ? EXTRACT_OPTION_KEYS : INSPECT_OPTION_KEYS;
  for (const key of Object.keys(options)) {
    if (!allowedKeys.has(key)) {
      return {
        error: boundaryError("invalid_options", `unknown option \`${key}\``, key),
      };
    }
  }

  const normalized = {};

  if (options.verbose !== undefined) {
    if (typeof options.verbose !== "boolean") {
      return {
        error: boundaryError("invalid_options", "option `verbose` must be a boolean", "verbose"),
      };
    }
    normalized.verbose = options.verbose;
  }

  if (options.fullHash !== undefined) {
    if (typeof options.fullHash !== "boolean") {
      return {
        error: boundaryError("invalid_options", "option `fullHash` must be a boolean", "fullHash"),
      };
    }
    normalized.fullHash = options.fullHash;
  }

  const maxInputCheck = validatePositiveInt(
    options.maxInputBytes,
    "maxInputBytes",
    MAX_INPUT_BYTES
  );
  if (maxInputCheck.error) {
    return { error: maxInputCheck.error };
  }
  const effectiveMaxInputBytes =
    maxInputCheck.value !== undefined ? maxInputCheck.value : DEFAULT_MAX_INPUT_BYTES;
  if (maxInputCheck.value !== undefined) {
    normalized.maxInputBytes = maxInputCheck.value;
  }

  if (isExtract) {
    if (options.includeMarkers !== undefined) {
      if (typeof options.includeMarkers !== "boolean") {
        return {
          error: boundaryError(
            "invalid_options",
            "option `includeMarkers` must be a boolean",
            "includeMarkers"
          ),
        };
      }
      normalized.includeMarkers = options.includeMarkers;
    }

    if (options.format !== undefined) {
      if (typeof options.format !== "string" || !ALLOWED_FORMATS.has(options.format)) {
        return {
          error: boundaryError(
            "invalid_options",
            `unsupported format \`${String(options.format)}\`; expected \`markdown\`, \`text\`, \`json\`, or \`csv\``,
            "format"
          ),
        };
      }
      normalized.format = options.format;
    }

    if (options.pages !== undefined) {
      if (typeof options.pages !== "string") {
        return {
          error: boundaryError("invalid_options", "option `pages` must be a string", "pages"),
        };
      }
      const pagesErr = validatePagesGrammar(options.pages);
      if (pagesErr !== null) {
        return {
          error: boundaryError("invalid_options", pagesErr, "pages"),
        };
      }
      normalized.pages = options.pages;
    }

    const maxCharsCheck = validatePositiveInt(options.maxChars, "maxChars", MAX_WASM_USIZE);
    if (maxCharsCheck.error) {
      return { error: maxCharsCheck.error };
    }
    if (maxCharsCheck.value !== undefined) {
      normalized.maxChars = maxCharsCheck.value;
    }

    const maxTokensCheck = validatePositiveInt(options.maxTokens, "maxTokens", MAX_WASM_USIZE);
    if (maxTokensCheck.error) {
      return { error: maxTokensCheck.error };
    }
    if (maxTokensCheck.value !== undefined) {
      normalized.maxTokens = maxTokensCheck.value;
    }
  }

  return {
    normalized,
    maxInputBytes: effectiveMaxInputBytes,
  };
}

/**
 * Validate and normalize the WebAssembly initialization source before calling wasm-bindgen.
 *
 * @param {unknown} source
 */
function resolveInitSource(source) {
  if (source === undefined) {
    return new URL("./glassbox_wasm_bg.wasm", import.meta.url);
  }
  if (typeof source === "string") {
    if (source.trim().length === 0) {
      throw new TypeError("init source string must not be empty");
    }
    return source;
  }
  if (source instanceof URL) {
    return source;
  }
  if (typeof Response === "function" && source instanceof Response) {
    return source;
  }
  if (source instanceof WebAssembly.Module) {
    return source;
  }
  if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) {
    if (source.byteLength === 0) {
      throw new TypeError("WASM binary buffer must not be empty");
    }
    return source;
  }
  throw new TypeError(
    "Invalid WASM init source: expected a URL, string, Response, BufferSource, or WebAssembly.Module"
  );
}

/**
 * Shared pre-copy gate and WASM invocation helper for `inspect` and `extract`.
 *
 * @param {boolean} isExtract
 * @param {unknown} bytes
 * @param {unknown} filename
 * @param {unknown} options
 */
function invokeBoundary(isExtract, bytes, filename, options) {
  lastCopiedBytes = 0;

  if (!initialized) {
    return boundaryError(
      "internal_error",
      "glassbox-wasm is not initialized; await init() or initGlassbox() before calling inspect or extract"
    );
  }

  if (!isUint8Array(bytes)) {
    return boundaryError("invalid_input", "bytes must be a Uint8Array", "bytes");
  }

  const filenameErr = validateFilename(filename);
  if (filenameErr !== null) {
    return filenameErr;
  }

  const optionsCheck = validateOptions(options, isExtract);
  if (optionsCheck.error) {
    return optionsCheck.error;
  }

  if (bytes.byteLength > optionsCheck.maxInputBytes) {
    return boundaryError(
      "input_too_large",
      `input length ${bytes.byteLength} bytes exceeds admitted byte limit of ${optionsCheck.maxInputBytes} bytes`,
      "bytes"
    );
  }

  const optionsJson = JSON.stringify(optionsCheck.normalized);

  try {
    lastCopiedBytes = bytes.byteLength;
    totalCopiedBytes += bytes.byteLength;
    const raw = isExtract
      ? activeGlue.extract_json(bytes, filename, optionsJson)
      : activeGlue.inspect_json(bytes, filename, optionsJson);
    return JSON.parse(raw);
  } catch (err) {
    if (
      err instanceof WebAssembly.RuntimeError ||
      (err && typeof err === "object" && err.name === "RuntimeError")
    ) {
      initialized = false;
      initPromise = null;
      wasmExports = null;
      needsFreshGlue = true;
    }
    const message = err && typeof err.message === "string" ? err.message : String(err);
    return boundaryError("internal_error", `WASM boundary execution failed: ${message}`);
  }
}

/**
 * Perform metadata-only inspection on raw document bytes without exposing body prose.
 *
 * @param {Uint8Array} bytes
 * @param {string} filename
 * @param {import("./index.d.ts").InspectOptions} [options]
 * @returns {import("./index.d.ts").Result<import("./index.d.ts").InspectReportV3>}
 */
export function inspect(bytes, filename, options) {
  return invokeBoundary(false, bytes, filename, options);
}

/**
 * Extract selected native units from raw document bytes into Markdown, text, JSON, or CSV.
 *
 * @param {Uint8Array} bytes
 * @param {string} filename
 * @param {import("./index.d.ts").ExtractOptions} [options]
 * @returns {import("./index.d.ts").Result<import("./index.d.ts").ExtractValue>}
 */
export function extract(bytes, filename, options) {
  return invokeBoundary(true, bytes, filename, options);
}

/**
 * Report whether the WebAssembly module has completed initialization.
 *
 * @returns {boolean}
 */
export function isInitialized() {
  return initialized;
}

/**
 * Return current WebAssembly linear memory size in bytes (`0` before initialization).
 *
 * @returns {number}
 */
export function getWasmMemoryBytes() {
  if (!initialized) {
    return 0;
  }
  try {
    return Number(activeGlue.wasm_memory_bytes());
  } catch {
    const buf = wasmExports?.memory?.buffer;
    return buf ? Number(buf.byteLength) : 0;
  }
}

/**
 * Return the number of document bytes copied into WASM linear memory by the most recent
 * `inspect` or `extract` call (`0` when rejected by pre-copy admission).
 *
 * @returns {number}
 */
export function getLastCopiedBytes() {
  return lastCopiedBytes;
}

/**
 * Return the cumulative number of document bytes copied into WASM linear memory across calls.
 *
 * @returns {number}
 */
export function getTotalCopiedBytes() {
  return totalCopiedBytes;
}

/**
 * Return the Rust-side cumulative count of bytes received across the WASM boundary
 * (`0` before initialization; stays unchanged when JS pre-copy admission rejects a call).
 *
 * @returns {number}
 */
export function getWasmReceivedBytes() {
  if (!initialized) {
    return 0;
  }
  try {
    return Number(activeGlue.wasm_received_bytes());
  } catch {
    return 0;
  }
}

const glassboxHandle = Object.freeze({
  inspect,
  extract,
  isInitialized,
  getWasmMemoryBytes,
  getLastCopiedBytes,
  getTotalCopiedBytes,
  getWasmReceivedBytes,
});

/**
 * Asynchronously initialize the `glassbox-wasm` WebAssembly module.
 *
 * Accepts an omitted source (resolves sibling `./glassbox_wasm_bg.wasm`), a URL or string,
 * raw WASM bytes (`Uint8Array` / `ArrayBuffer` / `BufferSource`), a `Response`, or a
 * pre-compiled `WebAssembly.Module`. Rejects cleanly on invalid or missing inputs without
 * leaving half-initialized state.
 *
 * @param {import("./index.d.ts").InitSource} [source]
 * @returns {Promise<import("./index.d.ts").GlassboxWasm>}
 */
export async function initGlassbox(source) {
  if (initialized) {
    return glassboxHandle;
  }
  if (initPromise !== null) {
    return initPromise;
  }

  let resolvedSource;
  try {
    resolvedSource = resolveInitSource(source);
  } catch (err) {
    return Promise.reject(err);
  }

  initPromise = (async () => {
    let glue = activeGlue;
    if (needsFreshGlue) {
      const freshUrl = new URL(
        `./glassbox_wasm.js?recovery=${++glueGeneration}`,
        import.meta.url
      ).href;
      const fresh = await import(freshUrl);
      glue = {
        wasmInit: fresh.default,
        extract_json: fresh.extract_json,
        inspect_json: fresh.inspect_json,
        wasm_memory_bytes: fresh.wasm_memory_bytes,
        wasm_received_bytes: fresh.wasm_received_bytes,
      };
    }

    const exportsObj = await glue.wasmInit({ module_or_path: resolvedSource });
    activeGlue = glue;
    needsFreshGlue = false;
    wasmExports = exportsObj || null;
    initialized = true;
    return glassboxHandle;
  })().catch((err) => {
    wasmExports = null;
    initialized = false;
    initPromise = null;
    throw err;
  });

  return initPromise;
}

export const init = initGlassbox;
export default initGlassbox;
