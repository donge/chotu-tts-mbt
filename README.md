# chotu-tts-mbt

The Chotu-TTS v0.3 streaming inference engine rewritten in [MoonBit](https://www.moonbitlang.com/),
compiled to a small freestanding WebAssembly module and wired into a static browser demo.

This repo is a MoonBit port of the engine from
[donge/chotu-tts-nano](https://github.com/donge/chotu-tts-nano), which itself is a fork of
[tyrchen/chotu-tts-rs](https://github.com/tyrchen/chotu-tts-rs) and uses the architecture and
base weights of [KingNish24/chotu-tts](https://github.com/KingNish24/chotu-tts).

## Results (measured)

| artifact | raw | brotli |
| :--- | ---: | ---: |
| INT4 g32 + f16 weights (`demo/models/chotu_v0_3_stream_i4g32_f16v.ctts`) | 539,610 B (527.0 KiB) | 461,920 B |
| MoonBit WASM engine (`demo/vendor/chotu_tts_core_bg.wasm`) | **28,868 B (28.2 KiB)** | **9,621 B** |
| JS glue (`glue/chotu_tts_core.js`) | 4,086 B | 1,299 B |
| **total transfer (weights + WASM brotli)** | 568,478 B | **471,541 B (460.5 KiB)** |

WASM size progression for the same engine and ABI surface:

| implementation | WASM raw | brotli |
| :--- | ---: | ---: |
| Rust + wasm-bindgen (`chotu-tts-core` / `chotu-tts-nano`, demo build) | 66,877 B | 26,417 B |
| Zig (`chotu-tts-nano/zig`) | 40,658 B | 14,072 B |
| **MoonBit (`chotu-tts-mbt`, this repo)** | **28,868 B** | **9,621 B** |

The MoonBit WASM is built with MoonBit `0.1.20261207` / `moonc v1.0.0-rc2`, then optimized with
Binaryen `wasm-opt -Oz`. It has **0 imports** (no wasm-bindgen, no JS imports, no WASI) and
exports the raw ABI described below. MoonBit's SIMD support is currently experimental; this repo
uses `moonbitlang/core/simd` (`f32x4_add`, `f32x4_mul`, `f32x4_const`, `f32x4_extract_lane`) to
match the Rust engine's 4×4 register-tiled GEMM and lane-wise accumulation order.

## Numerical parity

The MoonBit engine was compared step-by-step against the Rust and Zig WASM builds on the same
`.ctts` weights, voice vector and phoneme IDs:

| test | samples | differing samples | max abs diff |
| :--- | ---: | ---: | ---: |
| 228 phonemes, 10.175 s, chunk 8 / lookahead 8 | 244,200 | **0** | 0 |
| 228 phonemes, chunk 8 / lookahead 0 | 228,600 | **0** | 0 |
| 16 phonemes, chunk 16 / lookahead 0 | 15,000 | **0** | 0 |
| 4 phonemes, chunk 4 / lookahead 0 | 4,500 | **0** | 0 |

The browser demo loads the model, reaches `就绪 · 浏览器本地实时合成`, and synthesizes the
default text in headless Chrome (measured ~38 ms TTFA and ~15× realtime; numbers vary by machine).

Live demo: <https://donge.org/chotu-tts-mbt/> (also reachable via
<https://donge.github.io/chotu-tts-mbt/>, which redirects to the Pages custom domain).

## Build

Prerequisites:

- MoonBit toolchain (`moon` / `moonc`)
- Binaryen `wasm-opt` (the Makefile points at
  `.tools/binaryen-version_134.a/bin/wasm-opt`, matching `chotu-tts-nano`)
- A browser for the demo; Python 3 for the static server and size check

```bash
# Build the MoonBit wasm, optimize it, and install it into demo/vendor/
make wasm

# Check the 500 KB transfer budget
make size

# Serve the demo at http://localhost:8787
make serve
```

The equivalent compiler command is:

```bash
moon build --target wasm --release
wasm-opt -Oz --enable-simd --enable-bulk-memory \
  --enable-nontrapping-float-to-int --enable-sign-ext --enable-multivalue \
  --strip-debug --strip-producers \
  _build/wasm/release/build/src/src.wasm \
  -o demo/vendor/chotu_tts_core_bg.wasm
```

`moon build --target wasm --release` alone produces 42,962 B; `wasm-opt -Oz` reduces it to
28,868 B.

## Raw WASM ABI

`src/main.mbt` exports:

| export | signature | meaning |
| :--- | :--- | :--- |
| `memory` | memory | linear memory (exported as `"memory"` via `src/moon.pkg`) |
| `chotu_alloc` | `(Int) -> FixedArray[Byte]` | allocate a byte buffer (weights); returns its data pointer to JS |
| `chotu_alloc_f32` | `(Int) -> FixedArray[Float]` | allocate an f32 scratch buffer (voice) |
| `chotu_alloc_i32` | `(Int) -> FixedArray[Int]` | allocate an i32 scratch buffer (phoneme IDs) |
| `chotu_engine_new` | `(FixedArray[Byte], Int) -> Int` | parse `.ctts` weights; `0` on success, negative error code on failure |
| `chotu_engine_reset` | `() -> Unit` | reset all streaming state |
| `chotu_engine_is_simd_enabled` | `() -> Int` | returns `1` (built with SIMD128) |
| `chotu_engine_step` | `(FixedArray[Int], Int, FixedArray[Float], Int) -> Int` | run one streaming step; returns PCM sample count or negative error code |
| `chotu_pcm_ptr` | `() -> Int` | raw pointer to the latest PCM `f32` buffer |

Error codes (shared with `glue/chotu_tts_core.js`):

| code | meaning |
| ---: | :--- |
| 1 | `ctts: offset overflow` |
| 2 | `ctts: unexpected EOF` |
| 3 | `ctts: invalid magic header (expected CTTS)` |
| 4 | `ctts: unsupported format version` |
| 5 | `ctts: MATRIX_I8 and MATRIX_I4 flags are mutually exclusive` |
| 6 | `ctts: invalid INT4 group size` |
| 7 | `ctts: trailing unread bytes in weight blob` |
| 8 | `wasm: out of memory` |
| 9 | `step: phoneme_chunk is empty` |
| 10 | `step: commit_len out of bounds` |
| 11 | `step: voice_vec must have length 224` |
| 12 | `wasm: engine not initialized` |
| 13 | `wasm: unknown error` |

The JS glue keeps the same `initWasm({ module_or_path })` / `WasmChotuEngine` API as the
wasm-bindgen glue, so `demo/worker.js` works unchanged:

```js
import initWasm, { WasmChotuEngine } from "./vendor/chotu_tts_core.js";
await initWasm({ module_or_path: new URL("./vendor/chotu_tts_core_bg.wasm", import.meta.url) });
const engine = new WasmChotuEngine(weightBytes);
engine.reset();
const pcm = engine.step(phonemeIds, voiceVec, commitLen);
```

## Source layout

```text
src/consts.mbt          # architecture constants, format flags, error codes
src/simd.mbt            # fast math + f32x4 dot / 4x4 GEMM / axpy / fma / LayerNorm
src/fft.mbt             # 512-point RFFT / IRFFT
src/weights.mbt         # .ctts v1 parser (INT8 / INT4 group / f16) + DSP tables
src/engine.mbt          # streaming encoder/decoder, ConvNeXt vocoder, DSP synthesis
src/main.mbt           # raw WASM exports
src/moon.pkg            # package config, experimental @simd, memory export name
glue/chotu_tts_core.js # 4 KB hand-written JS glue
demo/                    # static browser demo (index.html, worker.js, models, data)
assets/                  # test voice + phoneme IDs + vocab
scripts/size_report.py # 500 KB transfer-budget check
```

## Provenance and license

- Architecture, vocabulary and upstream base weights:
  [KingNish24/chotu-tts](https://github.com/KingNish24/chotu-tts) (Apache-2.0)
- Original pure-Rust wasm32 + SIMD128 engine, Web SDK and demo UI:
  [tyrchen/chotu-tts-rs](https://github.com/tyrchen/chotu-tts-rs) (MITNC-1.0)
- Direct parent (INT4 g32 format, f16 vectors, 500 KB study, Zig engine, demo):
  [donge/chotu-tts-nano](https://github.com/donge/chotu-tts-nano) (MITNC-1.0)
- Bilingual G2P pinyin library: [zh-lx/pinyin-pro](https://github.com/zh-lx/pinyin-pro) (MIT)
- Bilingual checkpoint: [mlpupil/chotu-v03-bilingual-ckpt](https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt)

See [LICENSE](./LICENSE) and [NOTICE](./NOTICE). The MoonBit port itself is released under
MITNC-1.0, with all upstream notices preserved.
