// Minimal JS glue for the MoonBit Chotu-TTS WASM engine (raw ABI, no wasm-bindgen).
// API used by demo/worker.js:
//   import initWasm, { WasmChotuEngine } from "./vendor/chotu_tts_core.js";

const WASM_URL = new URL("./chotu_tts_core_bg.wasm?v=1", import.meta.url);

const ERRORS = {
  1: "ctts: offset overflow",
  2: "ctts: unexpected EOF",
  3: "ctts: invalid magic header (expected CTTS)",
  4: "ctts: unsupported format version",
  5: "ctts: MATRIX_I8 and MATRIX_I4 flags are mutually exclusive",
  6: "ctts: invalid INT4 group size",
  7: "ctts: trailing unread bytes in weight blob",
  8: "wasm: out of memory",
  9: "step: phoneme_chunk is empty",
  10: "step: commit_len out of bounds",
  11: "step: voice_vec must have length 224",
  12: "wasm: engine not initialized",
  13: "wasm: unknown error",
};

let instance = null;
let exports = null;
let memory = null;

function unwrap(options) {
  if (
    options &&
    typeof options === "object" &&
    !(options instanceof URL) &&
    !(options instanceof Request) &&
    !(options instanceof Response) &&
    !(options instanceof ArrayBuffer) &&
    !ArrayBuffer.isView(options)
  ) {
    return options.module_or_path === undefined ? WASM_URL : options.module_or_path;
  }
  return options === undefined ? WASM_URL : options;
}

async function loadWasm(source) {
  if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) {
    return WebAssembly.instantiate(source, {});
  }
  const response = source instanceof Response ? source : await fetch(source);
  if (!response.ok) {
    throw new Error(`failed to fetch Wasm: ${response.status} ${response.statusText} fetching '${response.url}'`);
  }
  const contentType = response.headers.get("content-type") || "";
  if (
    typeof WebAssembly.instantiateStreaming === "function" &&
    contentType.split(";")[0].trim() === "application/wasm"
  ) {
    try {
      return await WebAssembly.instantiateStreaming(response, {});
    } catch (_) {
      // fall through to ArrayBuffer instantiation
    }
  }
  return WebAssembly.instantiate(await response.arrayBuffer(), {});
}

async function initWasm(options) {
  if (instance) return exports;
  const source = unwrap(options);
  const result = await loadWasm(source);
  instance = result.instance;
  exports = instance.exports;
  memory = exports.memory;
  return exports;
}

let phonemePtr = 0;
let phonemeCap = 0;
let voicePtr = 0;

function ensurePhoneme(n) {
  if (n > phonemeCap) {
    phonemeCap = n < 64 ? 64 : n;
    phonemePtr = exports.chotu_alloc_i32(phonemeCap) >>> 0;
    if (phonemePtr === 0) throw new Error(ERRORS[8]);
  }
  return phonemePtr;
}

function ensureVoice() {
  if (voicePtr === 0) {
    voicePtr = exports.chotu_alloc_f32(224) >>> 0;
    if (voicePtr === 0) throw new Error(ERRORS[8]);
  }
  return voicePtr;
}

export class WasmChotuEngine {
  static isSimdEnabled() {
    return exports.chotu_engine_is_simd_enabled() !== 0;
  }

  constructor(weights) {
    if (!exports) throw new Error("wasm: call initWasm() before constructing WasmChotuEngine");
    const bytes = weights instanceof Uint8Array ? weights : new Uint8Array(weights);
    const ptr = exports.chotu_alloc(bytes.length) >>> 0;
    if (ptr === 0) throw new Error(ERRORS[8]);
    new Uint8Array(memory.buffer, ptr, bytes.length).set(bytes);
    const code = exports.chotu_engine_new(ptr, bytes.length);
    if (code !== 0) throw new Error(ERRORS[-code] || `wasm error ${code}`);
  }

  reset() {
    exports.chotu_engine_reset();
  }

  step(phoneme_chunk, voice_vec, commit_len) {
    const pp = ensurePhoneme(phoneme_chunk.length);
    const vp = ensureVoice();
    new Uint32Array(memory.buffer, pp, phoneme_chunk.length).set(phoneme_chunk);
    new Float32Array(memory.buffer, vp, voice_vec.length).set(voice_vec);
    const code = exports.chotu_engine_step(pp, phoneme_chunk.length, vp, commit_len);
    if (code < 0) throw new Error(ERRORS[-code] || `wasm error ${code}`);
    const ptr = exports.chotu_pcm_ptr() >>> 0;
    return new Float32Array(memory.buffer, ptr, code).slice();
  }
}

export default initWasm;
