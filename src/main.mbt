// Raw WebAssembly ABI for the MoonBit Chotu-TTS v0.3 engine.
// Matches the JS glue contract in demo/vendor/chotu_tts_core.js:
//   chotu_alloc(bytes) -> u8 ptr
//   chotu_engine_new(u8 ptr, bytes) -> 0 | -error
//   chotu_engine_reset()
//   chotu_engine_is_simd_enabled() -> 0|1
//   chotu_engine_step(u32 phonemes, len, f32 voice, commit_len) -> pcm len | -error
//   chotu_pcm_ptr() -> f32 ptr
//   memory export

#borrow(a)
extern "wasm" fn raw_addr(a : FixedArray[Float]) -> Int =
  #| (func (param i32) (result i32) (local.get 0))

// Allocate raw bytes for the weights blob (JS writes the .ctts bytes into this buffer).
#export_name("chotu_alloc")
pub fn chotu_alloc(len : Int) -> FixedArray[Byte] {
  let n = if len > 0 { len } else { 1 }
  FixedArray::make(n, b'\x00')
}

// Allocate a Float scratch buffer (used by the demo glue for the voice vector).
#export_name("chotu_alloc_f32")
pub fn chotu_alloc_f32(n : Int) -> FixedArray[Float] {
  f32_zeros(if n > 0 { n } else { 1 })
}

// Allocate an Int scratch buffer (used by the demo glue for phoneme ids).
#export_name("chotu_alloc_i32")
pub fn chotu_alloc_i32(n : Int) -> FixedArray[Int] {
  FixedArray::make(if n > 0 { n } else { 1 }, 0)
}

#borrow(ptr)
#export_name("chotu_engine_new")
pub fn chotu_engine_new(ptr : FixedArray[Byte], _len : Int) -> Int {
  let parsed = try weights_from_bytes(ptr) catch {
    OffsetOverflow => return -ERR_OFFSET_OVERFLOW
    UnexpectedEof => return -ERR_UNEXPECTED_EOF
    InvalidMagic => return -ERR_INVALID_MAGIC
    UnsupportedVersion => return -ERR_UNSUPPORTED_VERSION
    MatrixFlagsExclusive => return -ERR_MATRIX_FLAGS
    InvalidGroupSize => return -ERR_INVALID_GROUP
    TrailingBytes => return -ERR_TRAILING_BYTES
  }
  engine_ref.val = Some({ w: parsed, st: stream_state_new() })
  0
}

#export_name("chotu_engine_reset")
pub fn chotu_engine_reset() -> Unit {
  match engine_ref.val {
    Some(eng) => stream_state_reset(eng.st)
    None => ()
  }
}

#export_name("chotu_engine_is_simd_enabled")
pub fn chotu_engine_is_simd_enabled() -> Int {
  1
}

#borrow(phoneme, voice)
#export_name("chotu_engine_step")
pub fn chotu_engine_step(
  phoneme : FixedArray[Int],
  phoneme_len : Int,
  voice : FixedArray[Float],
  commit_len : Int,
) -> Int {
  match engine_ref.val {
    Some(eng) => engine_step(eng, phoneme, phoneme_len, voice, commit_len)
    None => -ERR_NO_ENGINE
  }
}

#export_name("chotu_pcm_ptr")
pub fn chotu_pcm_ptr() -> Int {
  raw_addr(pcm_out.val)
}
