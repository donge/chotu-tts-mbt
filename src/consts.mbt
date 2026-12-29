// Shared constants for the MoonBit Chotu-TTS v0.3 engine.
// Mirrors crates/chotu-tts-core/src/{weights,engine,simd,fft}.rs.

const PI : Float = 3.1415927410125732F
const TAU : Float = 6.2831854820251465F
const FRAC_1_SQRT_2 : Float = 0.7071067811865476F
const FRAC_2_PI : Float = 0.6366197723675814F
const LN_2 : Float = 0.6931471805599453F
const LOG2_E : Float = 1.4426950408889634F
const LOG10_E : Float = 0.4342944819032518F

const LN_EPS : Float = 0.00001F
const SILENCE_GATE_THRESH : Float = -9.0F
const SILENCE_GATE_SLOPE : Float = 1.5F

const FS : Float = 24000.0F
const HOP_80HZ : Int = 300
const N_FFT : Int = 512
const N_BINS : Int = 257
const OLA_TAIL : Int = 212

const VOCAB_SIZE : Int = 179
const PAD_ID : Int = 178
const VOICE_DIM : Int = 224
const ENC_DIM : Int = 96
const ENC_HEADS : Int = 4
const ENC_HEAD_DIM : Int = 24
const ENC_LOOPS : Int = 4
const ENC_WINDOW : Int = 60
const ENC_LOOKAHEAD : Int = 2
const DEC_SPK_DIM : Int = 128
const DEC_DIM : Int = 160
const DEC_HEADS : Int = 4
const DEC_HEAD_DIM : Int = 40
const DEC_LOOPS : Int = 4
const DEC_WINDOW : Int = 122
const DEC_LOOKAHEAD : Int = 4
const NUM_SINKS : Int = 2
const N_POS_FEAT : Int = 6
const N_MCEP : Int = 48
const N_BAP : Int = 5
const N_LATENT : Int = 32
const VOC_IN_DIM : Int = 88
const VOC_DIM : Int = 120
const VOC_MID_DIM : Int = 240
const VOC_HEAD_MID : Int = 48
const FILM_HIDDEN : Int = 16
const STEM_PAD_LEFT : Int = 3
const CONV_BUF_LEN : Int = 90
const NOISE_FRAMES : Int = 64

const CTTS_MAGIC_0 : Int = 67  // C
const CTTS_MAGIC_1 : Int = 84  // T
const CTTS_MAGIC_2 : Int = 84  // T
const CTTS_MAGIC_3 : Int = 83  // S
const CTTS_VERSION : Int = 1

const FLAG_MATRIX_I8 : Int = 1 << 0
const FLAG_SMALL_F16 : Int = 1 << 1
const FLAG_CREAK_32 : Int = 1 << 2
const FLAG_NOISE_I8 : Int = 1 << 3
const FLAG_MATRIX_I4 : Int = 1 << 4
const FLAG_VEC_F16 : Int = 1 << 5

const ERR_OFFSET_OVERFLOW : Int = 1
const ERR_UNEXPECTED_EOF : Int = 2
const ERR_INVALID_MAGIC : Int = 3
const ERR_UNSUPPORTED_VERSION : Int = 4
const ERR_MATRIX_FLAGS : Int = 5
const ERR_INVALID_GROUP : Int = 6
const ERR_TRAILING_BYTES : Int = 7
const ERR_OUT_OF_MEMORY : Int = 8
const ERR_EMPTY_CHUNK : Int = 9
const ERR_COMMIT_LEN : Int = 10
const ERR_VOICE_LEN : Int = 11
const ERR_NO_ENGINE : Int = 12
const ERR_UNKNOWN : Int = 13

fn f32_zeros(n : Int) -> FixedArray[Float] {
  FixedArray::make(n, 0.0F)
}
