// .ctts v1 weights loader + deterministic DSP table synthesis.
// Ported from crates/chotu-tts-core/src/weights.rs.

suberror WeightError {
  OffsetOverflow
  UnexpectedEof
  InvalidMagic
  UnsupportedVersion
  MatrixFlagsExclusive
  InvalidGroupSize
  TrailingBytes
}

priv struct NormW {
  w : FixedArray[Float]
  b : FixedArray[Float]
}

priv struct LoopW {
  loop_emb : FixedArray[Float]
  sink_k : FixedArray[Float]
  sink_v : FixedArray[Float]
  norm1 : NormW
  qkv_w : FixedArray[Float]
  qkv_b : FixedArray[Float]
  out_w : FixedArray[Float]
  out_b : FixedArray[Float]
  norm2 : NormW
  ffn_gu_w : FixedArray[Float]
  ffn_gu_b : FixedArray[Float]
  ffn_dn_w : FixedArray[Float]
  ffn_dn_b : FixedArray[Float]
}

priv struct ConvW {
  dw_w : FixedArray[Float]
  dw_b : FixedArray[Float]
  norm : NormW
  pw1_w : FixedArray[Float]
  pw1_b : FixedArray[Float]
  pw2_w : FixedArray[Float]
  pw2_b : FixedArray[Float]
}

priv struct Weights {
  lf0_mean : Float
  lf0_std : Float
  mcep_mean : FixedArray[Float]
  mcep_std : FixedArray[Float]
  emb : FixedArray[Float]
  encoder : LoopW
  dur0_w : FixedArray[Float]
  dur0_b : FixedArray[Float]
  dur1_w : FixedArray[Float]
  dur1_b : Float
  dec_in_w : FixedArray[Float]
  dec_in_b : FixedArray[Float]
  dec_spk_w : FixedArray[Float]
  dec_spk_b : FixedArray[Float]
  dec_film0_w : FixedArray[Float]
  dec_film0_b : FixedArray[Float]
  dec_film1_w : FixedArray[Float]
  dec_film1_b : FixedArray[Float]
  decoder : LoopW
  out_head_w : FixedArray[Float]
  out_head_b : FixedArray[Float]
  stem_w : FixedArray[Float]
  stem_b : FixedArray[Float]
  stem_norm : NormW
  blocks : FixedArray[ConvW]
  voc_film0_w : FixedArray[Float]
  voc_film0_b : FixedArray[Float]
  voc_film1_w : FixedArray[Float]
  voc_film1_b : FixedArray[Float]
  out_norm : NormW
  tilt_w : FixedArray[Float]
  tilt_b : Float
  head0_w : FixedArray[Float]
  head0_b : FixedArray[Float]
  creak_w : FixedArray[Float]
  creak_b : Float
  head2_w : FixedArray[Float]
  head2_b : FixedArray[Float]
  min_phase_scale : Float
  noise_re : FixedArray[Float]
  noise_im : FixedArray[Float]
  creak_frames : Int
  creak_re : FixedArray[Float]
  creak_im : FixedArray[Float]
  w_sqrt : FixedArray[Float]
  phi_fused : FixedArray[Float]
  bap_mat : FixedArray[Float]
  enc_inv_freq : FixedArray[Float]
  dec_inv_freq : FixedArray[Float]
  fft : Fft512
}

priv struct Reader {
  buf : FixedArray[Byte]
  pos : @ref.Ref[Int]
  i4 : Bool
  i4_group : Int
  vec_f16 : Bool
}

fn rd_u16(b : FixedArray[Byte], off : Int) -> Int {
  b.unsafe_get(off).to_int() | (b.unsafe_get(off + 1).to_int() << 8)
}

fn rd_u32(b : FixedArray[Byte], off : Int) -> Int {
  b.unsafe_get(off).to_int() |
  (b.unsafe_get(off + 1).to_int() << 8) |
  (b.unsafe_get(off + 2).to_int() << 16) |
  (b.unsafe_get(off + 3).to_int() << 24)
}

fn rd_f32(b : FixedArray[Byte], off : Int) -> Float {
  Float::reinterpret_from_int(rd_u32(b, off))
}

fn reader_take(r : Reader, n : Int) -> Int raise WeightError {
  let pos = r.pos.val
  if pos < 0 || n < 0 || n > r.buf.length() - pos {
    raise UnexpectedEof
  }
  r.pos.val = pos + n
  pos
}

fn reader_f32(r : Reader) -> Float raise WeightError {
  let off = reader_take(r, 4)
  rd_f32(r.buf, off)
}

fn reader_u32(r : Reader) -> Int raise WeightError {
  let off = reader_take(r, 4)
  rd_u32(r.buf, off)
}

fn reader_vec_f32(r : Reader, n : Int) -> FixedArray[Float] raise WeightError {
  let out = f32_zeros(n)
  if r.vec_f16 {
    let off = reader_take(r, n * 2)
    for i = 0; i < n; i = i + 1 {
      out.unsafe_set(i, f16_to_f32(rd_u16(r.buf, off + i * 2)))
    }
    return out
  }
  let off = reader_take(r, n * 4)
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, rd_f32(r.buf, off + i * 4))
  }
  out
}

fn reader_vec_f16(r : Reader, n : Int) -> FixedArray[Float] raise WeightError {
  let out = f32_zeros(n)
  let off = reader_take(r, n * 2)
  for i = 0; i < n; i = i + 1 {
    out.unsafe_set(i, f16_to_f32(rd_u16(r.buf, off + i * 2)))
  }
  out
}

fn reader_vec_small(r : Reader, n : Int, small_f16 : Bool) -> FixedArray[Float] raise WeightError {
  if !small_f16 {
    return reader_vec_f32(r, n)
  }
  reader_vec_f16(r, n)
}

fn reader_matrix(
  r : Reader,
  rows : Int,
  cols : Int,
  i8_mode : Bool,
) -> FixedArray[Float] raise WeightError {
  let n = rows * cols
  if r.i4 {
    let group = if r.i4_group < 1 { 1 } else { r.i4_group }
    let n_groups = (n + group - 1) / group
    let scale_off = reader_take(r, n_groups * 2)
    let scales = f32_zeros(n_groups)
    for i = 0; i < n_groups; i = i + 1 {
      scales.unsafe_set(i, f16_to_f32(rd_u16(r.buf, scale_off + i * 2)))
    }
    let packed_off = reader_take(r, (n + 1) / 2)
    let out = f32_zeros(n)
    for i = 0; i < n; i = i + 1 {
      let byte = r.buf.unsafe_get(packed_off + (i >> 1)).to_int()
      let nib = if (i & 1) == 0 { byte & 0x0f } else { byte >> 4 }
      out.unsafe_set(i, Float::from_int(nib - 8) * scales.unsafe_get(i / group))
    }
    return out
  }
  if !i8_mode {
    return reader_vec_f32(r, n)
  }
  let scales = reader_vec_f32(r, rows)
  let raw_off = reader_take(r, n)
  let out = f32_zeros(n)
  for row = 0; row < rows; row = row + 1 {
    let scale = scales.unsafe_get(row)
    for col = 0; col < cols; col = col + 1 {
      let bv = r.buf.unsafe_get(raw_off + row * cols + col).to_int()
      let signed = if bv >= 128 { bv - 256 } else { bv }
      out.unsafe_set(row * cols + col, Float::from_int(signed) * scale)
    }
  }
  out
}

fn reader_noise_bank(r : Reader, n : Int, i8_mode : Bool) -> FixedArray[Float] raise WeightError {
  if !i8_mode {
    return reader_vec_f32(r, n)
  }
  let scale = reader_f32(r)
  let raw_off = reader_take(r, n)
  let out = f32_zeros(n)
  for i = 0; i < n; i = i + 1 {
    let bv = r.buf.unsafe_get(raw_off + i).to_int()
    let signed = if bv >= 128 { bv - 256 } else { bv }
    out.unsafe_set(i, Float::from_int(signed) * scale)
  }
  out
}

fn reader_norm(r : Reader, dim : Int) -> NormW raise WeightError {
  let w = reader_vec_f32(r, dim)
  let b = reader_vec_f32(r, dim)
  { w: w, b: b }
}

fn reader_looped_block(
  r : Reader,
  dim : Int,
  heads : Int,
  loops : Int,
  mat_i8 : Bool,
  small_f16 : Bool,
) -> LoopW raise WeightError {
  let head_dim = dim / heads
  let sink_n = loops * heads * NUM_SINKS * head_dim
  let loop_emb = reader_vec_small(r, loops * dim, small_f16)
  let sink_k = reader_vec_small(r, sink_n, small_f16)
  let sink_v = reader_vec_small(r, sink_n, small_f16)
  let norm1 = reader_norm(r, dim)
  let qkv_w = reader_matrix(r, 3 * dim, dim, mat_i8)
  let qkv_b = reader_vec_f32(r, 3 * dim)
  let out_w = reader_matrix(r, dim, dim, mat_i8)
  let out_b = reader_vec_f32(r, dim)
  let norm2 = reader_norm(r, dim)
  let ffn_gu_w = reader_matrix(r, 4 * dim, dim, mat_i8)
  let ffn_gu_b = reader_vec_f32(r, 4 * dim)
  let ffn_dn_w = reader_matrix(r, dim, 2 * dim, mat_i8)
  let ffn_dn_b = reader_vec_f32(r, dim)
  {
    loop_emb: loop_emb,
    sink_k: sink_k,
    sink_v: sink_v,
    norm1: norm1,
    qkv_w: qkv_w,
    qkv_b: qkv_b,
    out_w: out_w,
    out_b: out_b,
    norm2: norm2,
    ffn_gu_w: ffn_gu_w,
    ffn_gu_b: ffn_gu_b,
    ffn_dn_w: ffn_dn_w,
    ffn_dn_b: ffn_dn_b,
  }
}

fn reader_convnext_block(r : Reader, mat_i8 : Bool, small_f16 : Bool) -> ConvW raise WeightError {
  let dw_w = reader_vec_small(r, 7 * VOC_DIM, small_f16)
  let dw_b = reader_vec_f32(r, VOC_DIM)
  let norm = reader_norm(r, VOC_DIM)
  let pw1_w = reader_matrix(r, VOC_MID_DIM, VOC_DIM, mat_i8)
  let pw1_b = reader_vec_f32(r, VOC_MID_DIM)
  let pw2_w = reader_matrix(r, VOC_DIM, VOC_MID_DIM, mat_i8)
  let pw2_b = reader_vec_f32(r, VOC_DIM)
  {
    dw_w: dw_w,
    dw_b: dw_b,
    norm: norm,
    pw1_w: pw1_w,
    pw1_b: pw1_b,
    pw2_w: pw2_w,
    pw2_b: pw2_b,
  }
}

fn weights_from_bytes(bytes : FixedArray[Byte]) -> Weights raise WeightError {
  if bytes.length() < 4 {
    raise UnexpectedEof
  }
  if bytes.unsafe_get(0).to_int() != CTTS_MAGIC_0 ||
    bytes.unsafe_get(1).to_int() != CTTS_MAGIC_1 ||
    bytes.unsafe_get(2).to_int() != CTTS_MAGIC_2 ||
    bytes.unsafe_get(3).to_int() != CTTS_MAGIC_3 {
    raise InvalidMagic
  }
  if bytes.length() < 12 {
    raise UnexpectedEof
  }
  let version = rd_u32(bytes, 4)
  if version != CTTS_VERSION {
    raise UnsupportedVersion
  }
  let flags = rd_u32(bytes, 8)
  let mat_i8 = (flags & FLAG_MATRIX_I8) != 0
  let mat_i4 = (flags & FLAG_MATRIX_I4) != 0
  if mat_i8 && mat_i4 {
    raise MatrixFlagsExclusive
  }
  let mut pos0 = 12
  let mut i4_group = 0
  if mat_i4 {
    if bytes.length() < 16 {
      raise UnexpectedEof
    }
    i4_group = rd_u32(bytes, 12)
    if i4_group == 0 || i4_group > (1 << 20) {
      raise InvalidGroupSize
    }
    pos0 = 16
  }
  let small_f16 = (flags & FLAG_SMALL_F16) != 0
  let vec_f16 = (flags & FLAG_VEC_F16) != 0
  let creak_frames = if (flags & FLAG_CREAK_32) != 0 { 32 } else { NOISE_FRAMES }
  let noise_i8 = (flags & FLAG_NOISE_I8) != 0
  let r : Reader = {
    buf: bytes,
    pos: @ref.Ref(pos0),
    i4: mat_i4,
    i4_group: i4_group,
    vec_f16: vec_f16,
  }

  let lf0_mean = reader_f32(r)
  let lf0_std = reader_f32(r)
  let mcep_mean = reader_vec_f32(r, N_MCEP)
  let mcep_std = reader_vec_f32(r, N_MCEP)

  let emb = reader_matrix(r, VOCAB_SIZE, ENC_DIM, mat_i8)
  let encoder = reader_looped_block(r, ENC_DIM, ENC_HEADS, ENC_LOOPS, mat_i8, small_f16)
  let dur0_w = reader_vec_small(r, 32 * ENC_DIM, small_f16)
  let dur0_b = reader_vec_f32(r, 32)
  let dur1_w = reader_vec_f32(r, 32)
  let dur1_b = reader_f32(r)

  let dec_in_w = reader_matrix(r, DEC_DIM, ENC_DIM + N_POS_FEAT, mat_i8)
  let dec_in_b = reader_vec_f32(r, DEC_DIM)
  let dec_spk_w = reader_matrix(r, DEC_DIM, DEC_SPK_DIM, mat_i8)
  let dec_spk_b = reader_vec_f32(r, DEC_DIM)
  let dec_film0_w = reader_vec_small(r, FILM_HIDDEN * DEC_SPK_DIM, small_f16)
  let dec_film0_b = reader_vec_f32(r, FILM_HIDDEN)
  let dec_film1_w = reader_matrix(r, DEC_LOOPS * 2 * DEC_DIM, FILM_HIDDEN, mat_i8)
  let dec_film1_b = reader_vec_f32(r, DEC_LOOPS * 2 * DEC_DIM)
  let decoder = reader_looped_block(r, DEC_DIM, DEC_HEADS, DEC_LOOPS, mat_i8, small_f16)
  let out_head_w = reader_matrix(r, VOC_IN_DIM, DEC_DIM, mat_i8)
  let out_head_b = reader_vec_f32(r, VOC_IN_DIM)

  let stem_w = reader_matrix(r, VOC_DIM, VOC_IN_DIM * 5, mat_i8)
  let stem_b = reader_vec_f32(r, VOC_DIM)
  let stem_norm = reader_norm(r, VOC_DIM)
  let b0 = reader_convnext_block(r, mat_i8, small_f16)
  let b1 = reader_convnext_block(r, mat_i8, small_f16)
  let b2 = reader_convnext_block(r, mat_i8, small_f16)
  let b3 = reader_convnext_block(r, mat_i8, small_f16)
  let blocks : FixedArray[ConvW] = [b0, b1, b2, b3]
  let voc_film0_w = reader_vec_small(r, FILM_HIDDEN * DEC_SPK_DIM, small_f16)
  let voc_film0_b = reader_vec_f32(r, FILM_HIDDEN)
  let voc_film1_w = reader_matrix(r, 4 * 2 * VOC_DIM, FILM_HIDDEN, mat_i8)
  let voc_film1_b = reader_vec_f32(r, 4 * 2 * VOC_DIM)
  let out_norm = reader_norm(r, VOC_DIM)
  let tilt_w = reader_vec_f32(r, VOC_DIM)
  let tilt_b = reader_f32(r)
  let head0_w = reader_matrix(r, VOC_HEAD_MID, VOC_DIM, mat_i8)
  let head0_b = reader_vec_f32(r, VOC_HEAD_MID)
  let creak_w = reader_vec_f32(r, VOC_HEAD_MID)
  let creak_b = reader_f32(r)
  let head2_w = reader_matrix(r, 3 * N_BINS, VOC_HEAD_MID, mat_i8)
  let head2_b = reader_vec_f32(r, 3 * N_BINS)
  let min_phase_scale = reader_f32(r)

  let noise_re = reader_noise_bank(r, NOISE_FRAMES * N_BINS, noise_i8)
  let noise_im = reader_noise_bank(r, NOISE_FRAMES * N_BINS, noise_i8)
  let creak_re = reader_noise_bank(r, creak_frames * N_BINS, noise_i8)
  let creak_im = reader_noise_bank(r, creak_frames * N_BINS, noise_i8)

  if r.pos.val != bytes.length() {
    raise TrailingBytes
  }

  let fft = fft512_new()
  let w_sqrt = make_w_sqrt()
  let phi_fused = make_phi_fused(fft)
  let bap_mat = make_bap_matrix()
  let ln_10k = ln_fast(10000.0F)
  let enc_inv_freq = f32_zeros(ENC_HEAD_DIM / 2)
  for i = 0; i < ENC_HEAD_DIM / 2; i = i + 1 {
    enc_inv_freq.unsafe_set(
      i,
      exp_fast(-ln_10k * (Float::from_int(2 * i) / Float::from_int(ENC_HEAD_DIM))),
    )
  }
  let dec_inv_freq = f32_zeros(DEC_HEAD_DIM / 2)
  for i = 0; i < DEC_HEAD_DIM / 2; i = i + 1 {
    dec_inv_freq.unsafe_set(
      i,
      exp_fast(-ln_10k * (Float::from_int(2 * i) / Float::from_int(DEC_HEAD_DIM))),
    )
  }

  {
    lf0_mean: lf0_mean,
    lf0_std: lf0_std,
    mcep_mean: mcep_mean,
    mcep_std: mcep_std,
    emb: emb,
    encoder: encoder,
    dur0_w: dur0_w,
    dur0_b: dur0_b,
    dur1_w: dur1_w,
    dur1_b: dur1_b,
    dec_in_w: dec_in_w,
    dec_in_b: dec_in_b,
    dec_spk_w: dec_spk_w,
    dec_spk_b: dec_spk_b,
    dec_film0_w: dec_film0_w,
    dec_film0_b: dec_film0_b,
    dec_film1_w: dec_film1_w,
    dec_film1_b: dec_film1_b,
    decoder: decoder,
    out_head_w: out_head_w,
    out_head_b: out_head_b,
    stem_w: stem_w,
    stem_b: stem_b,
    stem_norm: stem_norm,
    blocks: blocks,
    voc_film0_w: voc_film0_w,
    voc_film0_b: voc_film0_b,
    voc_film1_w: voc_film1_w,
    voc_film1_b: voc_film1_b,
    out_norm: out_norm,
    tilt_w: tilt_w,
    tilt_b: tilt_b,
    head0_w: head0_w,
    head0_b: head0_b,
    creak_w: creak_w,
    creak_b: creak_b,
    head2_w: head2_w,
    head2_b: head2_b,
    min_phase_scale: min_phase_scale,
    noise_re: noise_re,
    noise_im: noise_im,
    creak_frames: creak_frames,
    creak_re: creak_re,
    creak_im: creak_im,
    w_sqrt: w_sqrt,
    phi_fused: phi_fused,
    bap_mat: bap_mat,
    enc_inv_freq: enc_inv_freq,
    dec_inv_freq: dec_inv_freq,
    fft: fft,
  }
}

fn make_w_sqrt() -> FixedArray[Float] {
  let w = FixedArray::make(N_FFT, 1.0F)
  for i = 0; i < OLA_TAIL; i = i + 1 {
    let (_, c) = sin_cos_fast(PI * (Float::from_int(i) + 0.5F) / Float::from_int(OLA_TAIL))
    let ramp = 0.5F * (1.0F - c)
    w.unsafe_set(i, ramp)
    w.unsafe_set(N_FFT - 1 - i, ramp)
  }
  for i = 0; i < N_FFT; i = i + 1 {
    w.unsafe_set(i, w.unsafe_get(i).sqrt())
  }
  w
}

fn hz_to_mel(hz : Float) -> Float {
  2595.0F * log10_fast(1.0F + hz / 700.0F)
}

fn make_phi_fused(fft : Fft512) -> FixedArray[Float] {
  let out = f32_zeros(N_MCEP * 2 * N_BINS)
  let nyq = FS * 0.5F
  let mel_max = hz_to_mel(nyq)
  let u = f32_zeros(N_BINS)
  for k = 0; k < N_BINS; k = k + 1 {
    let hz = nyq * Float::from_int(k) / Float::from_int(N_BINS - 1)
    u.unsafe_set(k, hz_to_mel(hz) / mel_max)
  }

  let row_re = f32_zeros(N_BINS)
  let zero_im = f32_zeros(N_BINS)
  let ceps = f32_zeros(N_FFT)
  let spec_re = f32_zeros(N_BINS)
  let spec_im = f32_zeros(N_BINS)
  let scratch_re = f32_zeros(N_FFT)
  let scratch_im = f32_zeros(N_FFT)

  for m = 0; m < N_MCEP; m = m + 1 {
    for k = 0; k < N_BINS; k = k + 1 {
      let (_, c) = sin_cos_fast(PI * Float::from_int(m) * u.unsafe_get(k))
      row_re.unsafe_set(k, c)
    }
    irfft(fft, row_re, 0, zero_im, 0, ceps, 0, scratch_re, scratch_im)
    for i = 1; i < N_FFT / 2; i = i + 1 {
      ceps.unsafe_set(i, ceps.unsafe_get(i) * 2.0F)
    }
    for i = N_FFT / 2 + 1; i < N_FFT; i = i + 1 {
      ceps.unsafe_set(i, 0.0F)
    }
    rfft(fft, ceps, 0, spec_re, 0, spec_im, 0, scratch_re, scratch_im)
    let dst = m * (2 * N_BINS)
    for k = 0; k < N_BINS; k = k + 1 {
      out.unsafe_set(dst + k, row_re.unsafe_get(k))
    }
    for k = 0; k < N_BINS; k = k + 1 {
      out.unsafe_set(dst + N_BINS + k, -spec_im.unsafe_get(k))
    }
  }
  out
}

fn clamp_f64(x : Double, lo : Double, hi : Double) -> Double {
  if x < lo {
    lo
  } else if x > hi {
    hi
  } else {
    x
  }
}

fn make_bap_matrix() -> FixedArray[Float] {
  let nyq : Double = 12000.0
  let edges : FixedArray[Double] = [0.0, 1000.0, 2000.0, 4000.0, 8000.0, nyq]
  let centers : FixedArray[Double] = FixedArray::make(N_BAP, 0.0)
  for i = 0; i < N_BAP; i = i + 1 {
    centers.unsafe_set(i, 0.5 * (edges.unsafe_get(i) + edges.unsafe_get(i + 1)))
  }
  let mat : FixedArray[Double] = FixedArray::make(N_BAP * N_BINS, 0.0)
  let col_sum : FixedArray[Double] = FixedArray::make(N_BINS, 0.0)
  for i = 0; i < N_BAP; i = i + 1 {
    let left : Double = if i > 0 { centers.unsafe_get(i - 1) } else { -1.0 }
    let mid = centers.unsafe_get(i)
    let right : Double = if i + 1 < N_BAP { centers.unsafe_get(i + 1) } else { 24000.0 }
    for k = 0; k < N_BINS; k = k + 1 {
      let f = nyq * k.to_double() / (N_BINS - 1).to_double()
      let denom_l = if mid - left > 1.0e-8 { mid - left } else { 1.0e-8 }
      let denom_r = if right - mid > 1.0e-8 { right - mid } else { 1.0e-8 }
      let up : Double = if i == 0 {
        1.0
      } else {
        clamp_f64((f - left) / denom_l, 0.0, 1.0)
      }
      let dn : Double = if i == N_BAP - 1 {
        1.0
      } else {
        clamp_f64((right - f) / denom_r, 0.0, 1.0)
      }
      let v = if up < dn { up } else { dn }
      mat.unsafe_set(i * N_BINS + k, v)
      col_sum.unsafe_set(k, col_sum.unsafe_get(k) + v)
    }
  }
  let out = f32_zeros(N_BAP * N_BINS)
  for i = 0; i < N_BAP; i = i + 1 {
    for k = 0; k < N_BINS; k = k + 1 {
      let cs = col_sum.unsafe_get(k)
      let denom = if cs > 1.0e-8 { cs } else { 1.0e-8 }
      out.unsafe_set(i * N_BINS + k, Float::from_double(mat.unsafe_get(i * N_BINS + k) / denom))
    }
  }
  out
}
