/**
 * Module: Glassbox pure-WASM browser Web Worker verification runner.
 * File: extensionalities/scripts/wasm/worker.mjs
 * Responsibility: Load and initialize `glassbox-wasm` in either Wave 5 `core`
 * mode (raw wasm-bindgen `--target web` exports) or Wave 6/7 `package` mode
 * (typed ESM facade), execute synchronous `inspect` and `extract` requests
 * on `Uint8Array` document buffers, run pre-init/invalid-init/pre-copy admission
 * probes and warm latency benchmarks, and report exact latency, copy, and
 * WebAssembly linear-memory telemetry back to the Playwright loopback harness.
 */

const state = {
  initialized: false,
  mode: null,
  mod: null,
  handle: null,
  wasmExports: null,
};

/**
 * Read current WebAssembly linear memory size in bytes.
 */
function readMemoryBytes() {
  if (state.mod && typeof state.mod.getWasmMemoryBytes === "function") {
    try {
      return Number(state.mod.getWasmMemoryBytes());
    } catch {
      // Fall through.
    }
  }
  if (state.mod && typeof state.mod.wasm_memory_bytes === "function") {
    try {
      return Number(state.mod.wasm_memory_bytes());
    } catch {
      // Fall through to raw memory inspection.
    }
  }
  const buffer = state.wasmExports?.memory?.buffer;
  return buffer ? Number(buffer.byteLength) : 0;
}

/**
 * Read Rust-side cumulative bytes received across the WASM boundary when available.
 */
function readWasmReceivedBytes() {
  if (state.mod && typeof state.mod.getWasmReceivedBytes === "function") {
    try {
      return Number(state.mod.getWasmReceivedBytes());
    } catch {
      return 0;
    }
  }
  if (state.mod && typeof state.mod.wasm_received_bytes === "function") {
    try {
      return Number(state.mod.wasm_received_bytes());
    } catch {
      return 0;
    }
  }
  return 0;
}

/**
 * Resolve document payload bytes or construct synthetic invalid/oversize test inputs.
 */
async function resolveInputBytes(message) {
  if (typeof message.rawBytesKind === "string") {
    switch (message.rawBytesKind) {
      case "null":
        return null;
      case "undefined":
        return undefined;
      case "arraybuffer":
        return new ArrayBuffer(16);
      case "plain_array":
        return [1, 2, 3, 4];
      case "string":
        return "not-a-uint8array";
      case "int8array":
        return new Int8Array(8);
      default:
        throw new Error(`unsupported rawBytesKind: ${message.rawBytesKind}`);
    }
  }
  if (typeof message.syntheticJsonBytes === "number" && message.syntheticJsonBytes >= 16) {
    const totalLen = Math.floor(message.syntheticJsonBytes);
    const out = new Uint8Array(totalLen);
    out.fill(0x20); // ASCII space padding keeps JSON strictly valid at exact byte length.
    const prefix = new TextEncoder().encode('{"k":"v"');
    out.set(prefix, 0);
    out[totalLen - 1] = 0x7d; // '}'
    return out;
  }
  if (typeof message.syntheticTextBytes === "number" && message.syntheticTextBytes >= 16) {
    const totalLen = Math.floor(message.syntheticTextBytes);
    const out = new Uint8Array(totalLen);
    const line = new TextEncoder().encode("glassbox-line-0123456789abcdef\n");
    let offset = 0;
    while (offset + line.byteLength <= totalLen) {
      out.set(line, offset);
      offset += line.byteLength;
    }
    if (offset < totalLen) {
      for (let i = offset; i < totalLen - 1; i++) {
        out[i] = 0x78; // 'x'
      }
      out[totalLen - 1] = 0x0a; // '\n'
    }
    return out;
  }
  if (typeof message.oversizeLength === "number" && message.oversizeLength >= 0) {
    return new Uint8Array(message.oversizeLength);
  }
  if (message.bytes instanceof Uint8Array) {
    return message.bytes;
  }
  if (message.bytes instanceof ArrayBuffer) {
    return new Uint8Array(message.bytes);
  }
  if (Array.isArray(message.bytes)) {
    return Uint8Array.from(message.bytes);
  }
  if (typeof message.fixtureUrl === "string" && message.fixtureUrl.length > 0) {
    const response = await fetch(message.fixtureUrl);
    if (!response.ok) {
      throw new Error(
        `failed to fetch fixture ${message.fixtureUrl}: HTTP ${response.status}`
      );
    }
    const buf = await response.arrayBuffer();
    return new Uint8Array(buf);
  }
  throw new Error("request must provide `bytes`, `fixtureUrl`, `oversizeLength`, or `rawBytesKind`");
}

/**
 * Resolve options payload, supporting intentional non-object probes.
 */
function resolveOptions(message) {
  if (typeof message.rawOptionsKind === "string") {
    switch (message.rawOptionsKind) {
      case "null":
        return null;
      case "array":
        return ["not-an-object"];
      case "primitive":
        return "invalid-options-string";
      case "number":
        return 42;
      default:
        throw new Error(`unsupported rawOptionsKind: ${message.rawOptionsKind}`);
    }
  }
  return message.options;
}

/**
 * Resolve filename payload, supporting intentional non-string probes.
 */
function resolveFilename(message) {
  if (message.rawFilenamePresent) {
    return message.rawFilename;
  }
  return String(message.filename ?? "");
}

/**
 * Probe `inspect` and `extract` BEFORE calling `init()` on the packaged ESM facade.
 */
async function handlePreInitProbe(message) {
  const { moduleUrl } = message;
  if (typeof moduleUrl !== "string" || moduleUrl.length === 0) {
    throw new Error("pre_init_probe requires non-empty `moduleUrl`");
  }
  const mod = await import(moduleUrl);
  const sample = new Uint8Array([0x48, 0x69]);
  const initializedBefore = typeof mod.isInitialized === "function" ? mod.isInitialized() : null;
  const inspectResult = mod.inspect(sample, "pre.txt");
  const inspectCopied =
    typeof mod.getLastCopiedBytes === "function" ? mod.getLastCopiedBytes() : null;
  const extractResult = mod.extract(sample, "pre.txt");
  const extractCopied =
    typeof mod.getLastCopiedBytes === "function" ? mod.getLastCopiedBytes() : null;
  return {
    initializedBefore,
    inspectResult,
    inspectCopied,
    extractResult,
    extractCopied,
  };
}

/**
 * Probe invalid initialization inputs and confirm promise rejection without half-init state.
 */
async function handleInitInvalidProbe(message) {
  const { moduleUrl, invalidKind, missingUrl } = message;
  if (typeof moduleUrl !== "string" || moduleUrl.length === 0) {
    throw new Error("init_invalid_probe requires non-empty `moduleUrl`");
  }
  const mod = await import(moduleUrl);
  const initializer =
    typeof mod.initGlassbox === "function"
      ? mod.initGlassbox
      : typeof mod.init === "function"
        ? mod.init
        : mod.default;

  let badSource;
  switch (invalidKind) {
    case "null":
      badSource = null;
      break;
    case "number":
      badSource = 12345;
      break;
    case "empty_string":
      badSource = "";
      break;
    case "empty_bytes":
      badSource = new Uint8Array(0);
      break;
    case "corrupt_bytes":
      badSource = new Uint8Array([0x00, 0x01, 0x02, 0x03, 0x04]);
      break;
    case "missing_url":
      badSource = missingUrl || "/dist/__expected_missing__.wasm";
      break;
    default:
      throw new Error(`unsupported invalidKind: ${String(invalidKind)}`);
  }

  let rejected = false;
  let errorMessage = null;
  try {
    await initializer(badSource);
  } catch (err) {
    rejected = true;
    errorMessage = err && typeof err.message === "string" ? err.message : String(err);
  }
  const isInitializedAfter =
    typeof mod.isInitialized === "function" ? mod.isInitialized() : null;
  return {
    invalidKind,
    rejected,
    errorMessage,
    isInitializedAfter,
  };
}

/**
 * Initialize the WASM module via default sibling URL, explicit URL/string,
 * raw bytes (`Uint8Array`/`ArrayBuffer`), or pre-compiled `WebAssembly.Module`.
 */
async function handleInit(message) {
  const mode = message.mode === "package" ? "package" : "core";
  const initKind = message.initKind || (mode === "package" ? "default" : "url");
  const { moduleUrl, wasmUrl } = message;

  if (typeof moduleUrl !== "string" || moduleUrl.length === 0) {
    throw new Error("init requires non-empty `moduleUrl`");
  }

  const t0 = performance.now();
  const mod = await import(moduleUrl);

  let wasmSource;
  if (initKind === "default") {
    wasmSource = undefined;
  } else if (initKind === "url") {
    wasmSource = wasmUrl;
  } else if (initKind === "url_obj") {
    wasmSource = new URL(wasmUrl, self.location.href);
  } else if (initKind === "bytes" || initKind === "arraybuffer" || initKind === "module") {
    if (typeof wasmUrl !== "string" || wasmUrl.length === 0) {
      throw new Error(`initKind=${initKind} requires non-empty wasmUrl`);
    }
    const resp = await fetch(wasmUrl);
    if (!resp.ok) {
      throw new Error(`failed to fetch wasm binary ${wasmUrl}: HTTP ${resp.status}`);
    }
    const rawBuf = await resp.arrayBuffer();
    if (initKind === "module") {
      wasmSource = await WebAssembly.compile(rawBuf);
    } else if (initKind === "arraybuffer") {
      wasmSource = rawBuf;
    } else {
      wasmSource = new Uint8Array(rawBuf);
    }
  } else {
    throw new Error(`unsupported initKind: ${String(initKind)}`);
  }

  let initOut = null;
  if (mode === "core") {
    if (typeof mod.default !== "function") {
      throw new Error("core wasm-bindgen module does not export default initializer");
    }
    initOut = await mod.default(
      wasmSource !== undefined ? { module_or_path: wasmSource } : undefined
    );
  } else {
    const initializer =
      typeof mod.initGlassbox === "function"
        ? mod.initGlassbox
        : typeof mod.init === "function"
          ? mod.init
          : typeof mod.default === "function"
            ? mod.default
            : null;
    if (!initializer) {
      throw new Error("package module exports neither `initGlassbox`, `init`, nor `default`");
    }
    initOut = await initializer(wasmSource);
  }

  const elapsedMs = performance.now() - t0;
  state.initialized = true;
  state.mode = mode;
  state.mod = mod;
  state.handle = mode === "package" ? initOut : null;
  state.wasmExports = mode === "core" ? initOut || null : null;

  return {
    mode,
    initKind,
    elapsedMs,
    memoryBytes: readMemoryBytes(),
    wasmReceivedBytes: readWasmReceivedBytes(),
    isInitialized:
      typeof mod.isInitialized === "function" ? mod.isInitialized() : true,
  };
}

/**
 * Execute an `inspect` or `extract` call against the initialized core or package module.
 */
async function handleCall(kind, message) {
  if (!state.initialized || !state.mod) {
    throw new Error("worker is not initialized; send `init` first");
  }
  const bytes = await resolveInputBytes(message);
  const filename = resolveFilename(message);
  const options = resolveOptions(message);

  const memoryBeforeBytes = readMemoryBytes();
  const wasmReceivedBefore = readWasmReceivedBytes();
  const t0 = performance.now();
  let result;
  if (state.mode === "core") {
    const raw =
      kind === "extract"
        ? state.mod.extract_json(bytes, filename, JSON.stringify(options ?? {}))
        : state.mod.inspect_json(bytes, filename, JSON.stringify(options ?? {}));
    result = JSON.parse(raw);
  } else {
    const caller = message.useHandle && state.handle ? state.handle : state.mod;
    result =
      kind === "extract"
        ? caller.extract(bytes, filename, options)
        : caller.inspect(bytes, filename, options);
  }
  const elapsedMs = performance.now() - t0;
  const memoryAfterBytes = readMemoryBytes();
  const wasmReceivedAfter = readWasmReceivedBytes();
  const bytesCopied =
    typeof state.mod.getLastCopiedBytes === "function"
      ? Number(state.mod.getLastCopiedBytes())
      : wasmReceivedAfter - wasmReceivedBefore;
  const totalCopiedBytes =
    typeof state.mod.getTotalCopiedBytes === "function"
      ? Number(state.mod.getTotalCopiedBytes())
      : wasmReceivedAfter;

  const byteLength =
    bytes && typeof bytes.byteLength === "number" ? Number(bytes.byteLength) : null;

  return {
    result,
    elapsedMs,
    byteLength,
    bytesCopied,
    totalCopiedBytes,
    wasmReceivedBefore,
    wasmReceivedAfter,
    wasmReceivedDelta: wasmReceivedAfter - wasmReceivedBefore,
    memoryBeforeBytes,
    memoryAfterBytes,
    memoryDeltaBytes: memoryAfterBytes - memoryBeforeBytes,
  };
}

/**
 * Compute linear-interpolated percentile from a sorted numeric array.
 */
function percentile(sorted, pct) {
  if (sorted.length === 0) return 0;
  const rank = (pct / 100) * (sorted.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - lo);
}

/**
 * Run warm-up + measured iterations directly inside the worker for clean p50/p95 timing.
 */
async function handleBenchmark(message) {
  if (!state.initialized || !state.mod) {
    throw new Error("worker is not initialized; send `init` first");
  }
  const kind = message.operation === "inspect" ? "inspect" : "extract";
  const warmup = Number.isInteger(message.warmup) ? message.warmup : 5;
  const iterations = Number.isInteger(message.iterations) ? message.iterations : 21;
  const bytes = await resolveInputBytes(message);
  const filename = String(message.filename ?? "");
  const options = message.options;

  const memoryBeforeBytes = readMemoryBytes();
  let peakMemoryBytes = memoryBeforeBytes;
  const wasmReceivedBefore = readWasmReceivedBytes();
  const totalCopiedBefore =
    state.mod && typeof state.mod.getTotalCopiedBytes === "function"
      ? Number(state.mod.getTotalCopiedBytes())
      : wasmReceivedBefore;

  const runOnce = () => {
    if (state.mode === "core") {
      const raw =
        kind === "extract"
          ? state.mod.extract_json(bytes, filename, JSON.stringify(options ?? {}))
          : state.mod.inspect_json(bytes, filename, JSON.stringify(options ?? {}));
      return JSON.parse(raw);
    }
    return kind === "extract"
      ? state.mod.extract(bytes, filename, options)
      : state.mod.inspect(bytes, filename, options);
  };

  for (let i = 0; i < warmup; i++) {
    runOnce();
    peakMemoryBytes = Math.max(peakMemoryBytes, readMemoryBytes());
  }

  const samplesMs = [];
  let lastResult = null;
  for (let i = 0; i < iterations; i++) {
    const t0 = performance.now();
    lastResult = runOnce();
    samplesMs.push(performance.now() - t0);
    peakMemoryBytes = Math.max(peakMemoryBytes, readMemoryBytes());
  }

  const sorted = samplesMs.slice().sort((a, b) => a - b);
  const sum = sorted.reduce((acc, v) => acc + v, 0);
  const memoryAfterBytes = readMemoryBytes();
  const wasmReceivedAfter = readWasmReceivedBytes();
  const totalCopiedAfter =
    state.mod && typeof state.mod.getTotalCopiedBytes === "function"
      ? Number(state.mod.getTotalCopiedBytes())
      : wasmReceivedAfter;

  return {
    operation: kind,
    warmup,
    iterations,
    byteLength: bytes.byteLength,
    bytesCopiedPerCall: bytes.byteLength,
    bytesCopiedTotal: bytes.byteLength * (warmup + iterations),
    bytesCopiedDelta: totalCopiedAfter - totalCopiedBefore,
    samplesMs: samplesMs.map((v) => Number(v.toFixed(3))),
    minMs: Number(sorted[0].toFixed(3)),
    p50Ms: Number(percentile(sorted, 50).toFixed(3)),
    p95Ms: Number(percentile(sorted, 95).toFixed(3)),
    maxMs: Number(sorted[sorted.length - 1].toFixed(3)),
    meanMs: Number((sum / sorted.length).toFixed(3)),
    memoryBeforeBytes,
    memoryAfterBytes,
    peakMemoryBytes,
    wasmReceivedDelta: wasmReceivedAfter - wasmReceivedBefore,
    lastResultOk: Boolean(lastResult && lastResult.ok === true),
  };
}

self.onmessage = async (event) => {
  const message = event.data || {};
  const id = message.id ?? null;
  const type = message.type ?? "unknown";
  try {
    let payload;
    if (type === "pre_init_probe") {
      payload = await handlePreInitProbe(message);
    } else if (type === "init_invalid_probe") {
      payload = await handleInitInvalidProbe(message);
    } else if (type === "init") {
      payload = await handleInit(message);
    } else if (type === "inspect") {
      payload = await handleCall("inspect", message);
    } else if (type === "extract") {
      payload = await handleCall("extract", message);
    } else if (type === "benchmark") {
      payload = await handleBenchmark(message);
    } else if (type === "memory") {
      payload = {
        memoryBytes: readMemoryBytes(),
        wasmReceivedBytes: readWasmReceivedBytes(),
        totalCopiedBytes:
          state.mod && typeof state.mod.getTotalCopiedBytes === "function"
            ? Number(state.mod.getTotalCopiedBytes())
            : 0,
      };
    } else {
      throw new Error(`unsupported worker message type: ${String(type)}`);
    }
    self.postMessage({ id, ok: true, type, ...payload });
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      type,
      error: {
        message: err && typeof err.message === "string" ? err.message : String(err),
        stack: err && typeof err.stack === "string" ? err.stack : null,
      },
    });
  }
};

self.postMessage({ type: "ready" });
