// Stateful streaming Chotu-TTS v0.3 inference engine, ported from
// crates/chotu-tts-core/src/engine.rs.

let engine_ref : @ref.Ref[Engine?] = @ref.Ref(None)
let pcm_out : @ref.Ref[FixedArray[Float]] = @ref.Ref(f32_zeros(1))

priv struct StreamState {
  enc_kv : FixedArray[Float]
  dec_kv : FixedArray[Float]
  enc_pos : @ref.Ref[Int]
  dec_pos : @ref.Ref[Int]
  stem_buf : FixedArray[Float]
  conv_buf : FixedArray[Float]
  phase_state : @ref.Ref[Float]
  ola_tail : FixedArray[Float]
  noise_pos : @ref.Ref[Int]
}

priv struct Engine {
  w : Weights
  st : StreamState
}

fn stream_state_new() -> StreamState {
  {
    enc_kv: FixedArray::make(
            ENC_LOOPS * 2 * ENC_HEADS * ENC_WINDOW * ENC_HEAD_DIM,
            0.0F,
          ),
    dec_kv: FixedArray::make(
            DEC_LOOPS * 2 * DEC_HEADS * DEC_WINDOW * DEC_HEAD_DIM,
            0.0F,
          ),
    enc_pos: @ref.Ref(0),
    dec_pos: @ref.Ref(0),
    stem_buf: f32_zeros(STEM_PAD_LEFT * VOC_IN_DIM),
    conv_buf: f32_zeros(CONV_BUF_LEN * VOC_DIM),
    phase_state: @ref.Ref(0.0F),
    ola_tail: f32_zeros(OLA_TAIL),
    noise_pos: @ref.Ref(0),
  }
}

fn stream_state_reset(st : StreamState) -> Unit {
  st.enc_kv.fill(0.0F)
  st.dec_kv.fill(0.0F)
  st.enc_pos.val = 0
  st.dec_pos.val = 0
  st.stem_buf.fill(0.0F)
  st.conv_buf.fill(0.0F)
  st.phase_state.val = 0.0F
  st.ola_tail.fill(0.0F)
  st.noise_pos.val = 0
}

fn set_f32(dst : FixedArray[Float], dst_off : Int, src : FixedArray[Float], src_off : Int, n : Int) -> Unit {
  for i = 0; i < n; i = i + 1 {
    dst.unsafe_set(dst_off + i, src.unsafe_get(src_off + i))
  }
}

fn fill_f32(dst : FixedArray[Float], off : Int, n : Int, v : Float) -> Unit {
  for i = 0; i < n; i = i + 1 {
    dst.unsafe_set(off + i, v)
  }
}

fn engine_step(
  eng : Engine,
  phoneme : FixedArray[Int],
  phoneme_len : Int,
  voice : FixedArray[Float],
  commit_len : Int,
) -> Int {
  if phoneme_len <= 0 {
    return -ERR_EMPTY_CHUNK
  }
  if commit_len <= 0 || commit_len > phoneme_len {
    return -ERR_COMMIT_LEN
  }
  if voice.length() != VOICE_DIM {
    return -ERR_VOICE_LEN
  }

  let w = eng.w
  let st = eng.st
  let chunk_len = phoneme_len

  // 1. Phoneme embedding + encoder speaker vector -> 4-loop streaming encoder.
  let x_enc = f32_zeros(chunk_len * ENC_DIM)
  for ti = 0; ti < chunk_len; ti = ti + 1 {
    let tok = phoneme.unsafe_get(ti)
    let id = if tok < 0 || tok > PAD_ID { PAD_ID } else { tok }
    let src = id * ENC_DIM
    let dst = ti * ENC_DIM
    for c = 0; c < ENC_DIM; c = c + 1 {
      x_enc.unsafe_set(dst + c, w.emb.unsafe_get(src + c) + voice.unsafe_get(c))
    }
  }
  run_looped_block_step(
    w.encoder,
    w.enc_inv_freq,
    ENC_DIM,
    ENC_HEADS,
    ENC_LOOPS,
    ENC_WINDOW,
    ENC_LOOKAHEAD,
    x_enc,
    chunk_len,
    st.enc_kv,
    st.enc_pos,
    commit_len,
    None,
  )

  // 2. Duration head -> integer 80 Hz frame counts.
  let durs = FixedArray::make(chunk_len, 0)
  let mut t_all = 0
  let mut t_commit = 0
  let dur_hid = f32_zeros(32)
  for ti = 0; ti < chunk_len; ti = ti + 1 {
    let h_off = ti * ENC_DIM
    linear_vec(x_enc, h_off, ENC_DIM, w.dur0_w, 32, w.dur0_b, dur_hid, 0)
    for v = 0; v < 32; v = v + 1 {
      dur_hid.unsafe_set(v, silu(dur_hid.unsafe_get(v)))
    }
    let log_dur = dot_f32(w.dur1_w, 0, dur_hid, 0, 32) + w.dur1_b
    let d_f = round_ties_even(exp_fast(clamp_f32(log_dur, 0.0F, 4.5F)))
    let d_max = if d_f > 1.0F { d_f } else { 1.0F }
    let d = d_max.to_int()
    durs.unsafe_set(ti, d)
    t_all = t_all + d
    if ti < commit_len {
      t_commit = t_commit + d
    }
  }

  // 3. Decoder speaker bias & per-loop FiLM [DEC_LOOPS, 2, DEC_DIM].
  let dec_spk_bias = f32_zeros(DEC_DIM)
  linear_vec(
    voice,
    ENC_DIM,
    DEC_SPK_DIM,
    w.dec_spk_w,
    DEC_DIM,
    w.dec_spk_b,
    dec_spk_bias,
    0,
  )
  let film_hid = f32_zeros(FILM_HIDDEN)
  linear_vec(
    voice,
    ENC_DIM,
    DEC_SPK_DIM,
    w.dec_film0_w,
    FILM_HIDDEN,
    w.dec_film0_b,
    film_hid,
    0,
  )
  for v = 0; v < FILM_HIDDEN; v = v + 1 {
    film_hid.unsafe_set(v, silu(film_hid.unsafe_get(v)))
  }
  let dec_film = f32_zeros(DEC_LOOPS * 2 * DEC_DIM)
  linear_vec(
    film_hid,
    0,
    FILM_HIDDEN,
    w.dec_film1_w,
    DEC_LOOPS * 2 * DEC_DIM,
    w.dec_film1_b,
    dec_film,
    0,
  )

  // Expand encoder states + 6 positional features -> batch dec_in.
  let dec_in_dim = ENC_DIM + N_POS_FEAT
  let dec_in_all = f32_zeros(t_all * dec_in_dim)
  let mut f_idx = 0
  for pi_ = 0; pi_ < chunk_len; pi_ = pi_ + 1 {
    let d = durs.unsafe_get(pi_)
    let enc_row = pi_ * ENC_DIM
    let dur_f = Float::from_int(d)
    let log_d = ln_fast(dur_f)
    let inv_dm1 = if d > 1 { 1.0F / (dur_f - 1.0F) } else { 0.0F }
    for j = 0; j < d; j = j + 1 {
      let jf = Float::from_int(j)
      let frac = if d > 1 { jf * inv_dm1 } else { 0.5F }
      let jf10 = if jf < 10.0F { jf } else { 10.0F }
      let pos_start = jf10 * 0.1F
      let tail = dur_f - 1.0F - jf
      let tail10 = if tail < 10.0F { tail } else { 10.0F }
      let pos_end = tail10 * 0.1F
      let t_abs = Float::from_int(f_idx) + Float::from_int(st.dec_pos.val)
      let stream_pos = tanh_fast(t_abs / 300.0F)
      let dst = f_idx * dec_in_dim
      for c = 0; c < ENC_DIM; c = c + 1 {
        dec_in_all.unsafe_set(dst + c, x_enc.unsafe_get(enc_row + c))
      }
      dec_in_all.unsafe_set(dst + ENC_DIM, frac)
      dec_in_all.unsafe_set(dst + ENC_DIM + 1, frac * frac)
      dec_in_all.unsafe_set(dst + ENC_DIM + 2, pos_start)
      dec_in_all.unsafe_set(dst + ENC_DIM + 3, pos_end)
      dec_in_all.unsafe_set(dst + ENC_DIM + 4, log_d)
      dec_in_all.unsafe_set(dst + ENC_DIM + 5, stream_pos)
      f_idx = f_idx + 1
    }
  }
  let dec_in_bias = f32_zeros(DEC_DIM)
  for c = 0; c < DEC_DIM; c = c + 1 {
    dec_in_bias.unsafe_set(c, w.dec_in_b.unsafe_get(c) + dec_spk_bias.unsafe_get(c))
  }
  let h_dec = f32_zeros(t_all * DEC_DIM)
  linear_batch(
    dec_in_all,
    0,
    dec_in_dim,
    t_all,
    dec_in_dim,
    w.dec_in_w,
    DEC_DIM,
    dec_in_bias,
    h_dec,
    0,
    false,
  )

  // 4. 4-loop streaming frame decoder.
  run_looped_block_step(
    w.decoder,
    w.dec_inv_freq,
    DEC_DIM,
    DEC_HEADS,
    DEC_LOOPS,
    DEC_WINDOW,
    DEC_LOOKAHEAD,
    h_dec,
    t_all,
    st.dec_kv,
    st.dec_pos,
    t_commit,
    Some(dec_film),
  )

  // 5. Batch out_head for need_frames = min(t_commit + 1, t_all).
  let need_frames = if t_commit + 1 < t_all { t_commit + 1 } else { t_all }
  let raw_all = f32_zeros(need_frames * VOC_IN_DIM)
  linear_batch(
    h_dec,
    0,
    DEC_DIM,
    need_frames,
    DEC_DIM,
    w.out_head_w,
    VOC_IN_DIM,
    w.out_head_b,
    raw_all,
    0,
    false,
  )

  let lf0 = f32_zeros(t_commit)
  let voi = f32_zeros(t_commit)
  let mcep = f32_zeros(t_commit * N_MCEP)
  let bap = f32_zeros(t_commit * N_BAP)
  let s_cat = f32_zeros((STEM_PAD_LEFT + t_commit + 1) * VOC_IN_DIM)
  set_f32(s_cat, 0, st.stem_buf, 0, STEM_PAD_LEFT * VOC_IN_DIM)

  for t = 0; t < need_frames; t = t + 1 {
    let raw_off = t * VOC_IN_DIM
    let lf0_v = clamp_f32(
      raw_all.unsafe_get(raw_off) * w.lf0_std + w.lf0_mean,
      3.85F,
      6.2F,
    )
    let voi_v = clamp_f32(sigmoid(raw_all.unsafe_get(raw_off + 1)), 0.0F, 1.0F)
    let dst = (STEM_PAD_LEFT + t) * VOC_IN_DIM
    s_cat.unsafe_set(dst, (lf0_v - 5.2F) * 2.5F)
    s_cat.unsafe_set(dst + 1, voi_v)

    for m = 0; m < N_MCEP; m = m + 1 {
      let mv = raw_all.unsafe_get(raw_off + 2 + m) *
        w.mcep_std.unsafe_get(m) +
        w.mcep_mean.unsafe_get(m)
      s_cat.unsafe_set(dst + 2 + m, mv * 0.25F)
      if t < t_commit {
        mcep.unsafe_set(t * N_MCEP + m, mv)
      }
    }
    for b = 0; b < N_BAP; b = b + 1 {
      let bv = 0.03F + 0.97F * sigmoid(raw_all.unsafe_get(raw_off + 2 + N_MCEP + b))
      s_cat.unsafe_set(dst + 2 + N_MCEP + b, bv)
      if t < t_commit {
        bap.unsafe_set(t * N_BAP + b, bv)
      }
    }
    let lat_off = 2 + N_MCEP + N_BAP
    for i = 0; i < N_LATENT; i = i + 1 {
      s_cat.unsafe_set(dst + lat_off + i, raw_all.unsafe_get(raw_off + lat_off + i))
    }
    s_cat.unsafe_set(dst + VOC_IN_DIM - 1, raw_all.unsafe_get(raw_off + VOC_IN_DIM - 1))

    if t < t_commit {
      lf0.unsafe_set(t, lf0_v)
      voi.unsafe_set(t, voi_v)
    }
  }

  let new_stem_start = t_commit * VOC_IN_DIM
  set_f32(st.stem_buf, 0, s_cat, new_stem_start, STEM_PAD_LEFT * VOC_IN_DIM)

  let audio = run_vocoder_stream(eng, t_commit, s_cat, lf0, voi, mcep, bap, voice)
  pcm_out.val = audio
  audio.length()
}

fn run_vocoder_stream(
  eng : Engine,
  t_syn : Int,
  s_cat : FixedArray[Float],
  lf0 : FixedArray[Float],
  voi : FixedArray[Float],
  mcep : FixedArray[Float],
  bap : FixedArray[Float],
  voice : FixedArray[Float],
) -> FixedArray[Float] {
  let w = eng.w
  let st = eng.st

  // 1. Batch zero-copy unfolded Stem Conv1d(88->120, k=5) + ChannelNorm1d.
  let h = f32_zeros(t_syn * VOC_DIM)
  linear_batch(
    s_cat,
    0,
    VOC_IN_DIM,
    t_syn,
    5 * VOC_IN_DIM,
    w.stem_w,
    VOC_DIM,
    w.stem_b,
    h,
    0,
    false,
  )
  for t = 0; t < t_syn; t = t + 1 {
    layer_norm_inplace(h, t * VOC_DIM, VOC_DIM, w.stem_norm.w, w.stem_norm.b, LN_EPS)
  }

  // 2. Vocoder FiLM [4, 2, VOC_DIM].
  let vfilm_hid = f32_zeros(FILM_HIDDEN)
  linear_vec(
    voice,
    ENC_DIM,
    DEC_SPK_DIM,
    w.voc_film0_w,
    FILM_HIDDEN,
    w.voc_film0_b,
    vfilm_hid,
    0,
  )
  for v = 0; v < FILM_HIDDEN; v = v + 1 {
    vfilm_hid.unsafe_set(v, silu(vfilm_hid.unsafe_get(v)))
  }
  let voc_film = f32_zeros(4 * 2 * VOC_DIM)
  linear_vec(
    vfilm_hid,
    0,
    FILM_HIDDEN,
    w.voc_film1_w,
    4 * 2 * VOC_DIM,
    w.voc_film1_b,
    voc_film,
    0,
  )

  // 3. 4 CausalConvNeXt1dBlockFiLM blocks with batch pw1 and pw2.
  let x_cat = f32_zeros((48 + t_syn) * VOC_DIM)
  let dw_all = f32_zeros(t_syn * VOC_DIM)
  let mid_all = f32_zeros(t_syn * VOC_MID_DIM)
  let mut buf_off = 0

  for bi = 0; bi < 4; bi = bi + 1 {
    let blk = w.blocks.unsafe_get(bi)
    let dil = if bi == 0 { 1 } else if bi == 1 { 2 } else if bi == 2 { 4 } else { 8 }
    let pad_l = if bi == 0 { 6 } else if bi == 1 { 12 } else if bi == 2 { 24 } else { 48 }
    let sc_off = (bi * 2) * VOC_DIM
    let sh_off = (bi * 2 + 1) * VOC_DIM

    set_f32(x_cat, 0, st.conv_buf, buf_off * VOC_DIM, pad_l * VOC_DIM)
    set_f32(x_cat, pad_l * VOC_DIM, h, 0, t_syn * VOC_DIM)
    let new_buf_start = t_syn * VOC_DIM
    set_f32(st.conv_buf, buf_off * VOC_DIM, x_cat, new_buf_start, pad_l * VOC_DIM)
    buf_off = buf_off + pad_l

    for t = 0; t < t_syn; t = t + 1 {
      let dst = t * VOC_DIM
      set_f32(dw_all, dst, blk.dw_b, 0, VOC_DIM)
      for k = 0; k < 7; k = k + 1 {
        let src = (t + k * dil) * VOC_DIM
        fma_slice(dw_all, dst, x_cat, src, blk.dw_w, k * VOC_DIM, VOC_DIM)
      }
      layer_norm_inplace(dw_all, dst, VOC_DIM, blk.norm.w, blk.norm.b, LN_EPS)
      for c = 0; c < VOC_DIM; c = c + 1 {
        let v = dw_all.unsafe_get(dst + c)
        dw_all.unsafe_set(
          dst + c,
          v * (1.0F + voc_film.unsafe_get(sc_off + c)) + voc_film.unsafe_get(sh_off + c),
        )
      }
    }

    linear_batch(
      dw_all,
      0,
      VOC_DIM,
      t_syn,
      VOC_DIM,
      blk.pw1_w,
      VOC_MID_DIM,
      blk.pw1_b,
      mid_all,
      0,
      false,
    )
    for i = 0; i < t_syn * VOC_MID_DIM; i = i + 1 {
      mid_all.unsafe_set(i, silu(mid_all.unsafe_get(i)))
    }
    linear_batch(
      mid_all,
      0,
      VOC_MID_DIM,
      t_syn,
      VOC_MID_DIM,
      blk.pw2_w,
      VOC_DIM,
      blk.pw2_b,
      h,
      0,
      true,
    )
  }

  // 4. Out norm + batch head0 + GELU + batch head2.
  for t = 0; t < t_syn; t = t + 1 {
    layer_norm_inplace(h, t * VOC_DIM, VOC_DIM, w.out_norm.w, w.out_norm.b, LN_EPS)
  }
  let h48_all = f32_zeros(t_syn * VOC_HEAD_MID)
  linear_batch(
    h,
    0,
    VOC_DIM,
    t_syn,
    VOC_DIM,
    w.head0_w,
    VOC_HEAD_MID,
    w.head0_b,
    h48_all,
    0,
    false,
  )
  for i = 0; i < t_syn * VOC_HEAD_MID; i = i + 1 {
    h48_all.unsafe_set(i, gelu_exact(h48_all.unsafe_get(i)))
  }
  let head2_all = f32_zeros(t_syn * 3 * N_BINS)
  linear_batch(
    h48_all,
    0,
    VOC_HEAD_MID,
    t_syn,
    VOC_HEAD_MID,
    w.head2_w,
    3 * N_BINS,
    w.head2_b,
    head2_all,
    0,
    false,
  )

  // 5. DSP harmonic + noise synthesis + 512-pt RFFT/IRFFT + continuous overlap-add.
  let audio = f32_zeros(t_syn * HOP_80HZ)
  let h_frame = f32_zeros(N_FFT)
  let xh_re = f32_zeros(N_BINS)
  let xh_im = f32_zeros(N_BINS)
  let mcep_proj = f32_zeros(2 * N_BINS)
  let aper = f32_zeros(N_BINS)
  let y_re = f32_zeros(N_BINS)
  let y_im = f32_zeros(N_BINS)
  let y_frame = f32_zeros(N_FFT)
  let scratch_re = f32_zeros(N_FFT)
  let scratch_im = f32_zeros(N_FFT)
  let prev_tail = f32_zeros(OLA_TAIL)
  set_f32(prev_tail, 0, st.ola_tail, 0, OLA_TAIL)

  let mut phase = st.phase_state.val

  for t = 0; t < t_syn; t = t + 1 {
    let h_t = t * VOC_DIM
    let h48 = t * VOC_HEAD_MID
    let head2_out = t * 3 * N_BINS
    let raw_r = dot_f32(w.tilt_w, 0, h, h_t, VOC_DIM) + w.tilt_b
    let creak_logit = dot_f32(w.creak_w, 0, h48_all, h48, VOC_HEAD_MID) + w.creak_b

    let f0_s = exp_fast(clamp_f32(lf0.unsafe_get(t), 3.85F, 6.2F))
    let v_c = clamp_f32(voi.unsafe_get(t), 0.0F, 1.0F)
    let p_start = phase - TAU * (phase / TAU).floor()
    let dphi_raw = (TAU / FS) * f0_s * Float::from_int(HOP_80HZ)
    let dphi = dphi_raw - TAU * (dphi_raw / TAU).floor()
    phase = p_start + dphi

    let omega = (TAU / FS) * f0_s
    let k_nyq_f = ((0.45F * FS) / f0_s).floor()
    let k_nyq = if k_nyq_f > 1.0F { k_nyq_f } else { 1.0F }
    let kp1 = k_nyq + 1.0F
    let r = 0.55F + 0.435F * sigmoid(raw_r + 1.5F)
    let r2 = r * r
    let rk = powi_fast(r, k_nyq.to_int())
    let rms = (0.5F * r2 * (1.0F - rk * rk) / (1.0F - r2) + 1.0e-8F).sqrt()
    let v_over_rms = v_c / rms
    let rk_r = rk * r
    let rk_r2 = rk * r2

    let (sw1, cw1) = sin_cos_fast(omega)
    let (swk, cwk) = sin_cos_fast(k_nyq * omega)
    let (swp, cwp) = sin_cos_fast(kp1 * omega)

    let mut blk_start = 0
    while blk_start < N_FFT {
      let th0 = p_start + omega * Float::from_int(blk_start)
      let (s1_0, c1_0) = sin_cos_fast(th0)
      let mut s1 = s1_0
      let mut c1 = c1_0
      let (sk0, ck0) = sin_cos_fast(k_nyq * th0)
      let mut sk = sk0
      let mut ck = ck0
      let (sp0, cp0) = sin_cos_fast(kp1 * th0)
      let mut sp = sp0
      let mut cp = cp0
      for j = 0; j < 64; j = j + 1 {
        let n = blk_start + j
        let num = r * c1 - r2 - rk_r * cp + rk_r2 * ck
        let denom = 1.0F - 2.0F * r * c1 + r2
        h_frame.unsafe_set(n, (num / denom) * v_over_rms * w.w_sqrt.unsafe_get(n))

        let nc1 = c1 * cw1 - s1 * sw1
        s1 = s1 * cw1 + c1 * sw1
        c1 = nc1

        let nck = ck * cwk - sk * swk
        sk = sk * cwk + ck * swk
        ck = nck

        let ncp = cp * cwp - sp * swp
        sp = sp * cwp + cp * swp
        cp = ncp
      }
      blk_start = blk_start + 64
    }

    rfft(w.fft, h_frame, 0, xh_re, 0, xh_im, 0, scratch_re, scratch_im)

    let base_idx = (st.noise_pos.val + t) * 7
    let n_idx = base_idx % NOISE_FRAMES
    let c_idx = base_idx % w.creak_frames
    let xn_off = n_idx * N_BINS
    let creak_g = 0.15F * sigmoid(creak_logit) * v_c
    if creak_g > 0.0F {
      let cr_off = c_idx * N_BINS
      axpy_f32(xh_re, 0, w.creak_re, cr_off, N_BINS, creak_g)
      axpy_f32(xh_im, 0, w.creak_im, cr_off, N_BINS, creak_g)
    }

    fill_f32(mcep_proj, 0, 2 * N_BINS, 0.0F)
    let m_row = t * N_MCEP
    for m = 0; m < N_MCEP; m = m + 1 {
      axpy_f32(
        mcep_proj,
        0,
        w.phi_fused,
        m * (2 * N_BINS),
        2 * N_BINS,
        mcep.unsafe_get(m_row + m),
      )
    }
    let gate = sigmoid(
      (mcep.unsafe_get(m_row) - SILENCE_GATE_THRESH) * SILENCE_GATE_SLOPE,
    )

    fill_f32(aper, 0, N_BINS, 0.0F)
    let b_row = t * N_BAP
    for b = 0; b < N_BAP; b = b + 1 {
      axpy_f32(aper, 0, w.bap_mat, b * N_BINS, N_BINS, bap.unsafe_get(b_row + b))
    }

    let g_re_d = head2_out
    let g_im_d = head2_out + N_BINS
    let log_n_d = head2_out + 2 * N_BINS
    let mp_scale = w.min_phase_scale

    for k = 0; k < N_BINS; k = k + 1 {
      let env_mag = exp_fast(clamp_f32(mcep_proj.unsafe_get(k), -12.0F, 6.0F)) * gate
      let phi_min = mcep_proj.unsafe_get(N_BINS + k) * mp_scale
      let gr0 = env_mag * (1.0F + head2_all.unsafe_get(g_re_d + k))
      let gi0 = env_mag * head2_all.unsafe_get(g_im_d + k)
      let (sp, cp) = sin_cos_fast(phi_min)
      let g_re = gr0 * cp - gi0 * sp
      let g_im = gr0 * sp + gi0 * cp

      let ap = clamp_f32(aper.unsafe_get(k), 0.03F, 1.0F)
      let n_mag = env_mag *
        (1.0F - v_c * (1.0F - ap)) *
        exp_fast(clamp_f32(head2_all.unsafe_get(log_n_d + k), -4.0F, 3.0F))

      y_re.unsafe_set(
        k,
        xh_re.unsafe_get(k) * g_re -
        xh_im.unsafe_get(k) * g_im +
        w.noise_re.unsafe_get(xn_off + k) * n_mag,
      )
      y_im.unsafe_set(
        k,
        xh_re.unsafe_get(k) * g_im +
        xh_im.unsafe_get(k) * g_re +
        w.noise_im.unsafe_get(xn_off + k) * n_mag,
      )
    }

    irfft(w.fft, y_re, 0, y_im, 0, y_frame, 0, scratch_re, scratch_im)
    for n = 0; n < N_FFT; n = n + 1 {
      y_frame.unsafe_set(n, y_frame.unsafe_get(n) * w.w_sqrt.unsafe_get(n))
    }

    let out_slice = t * HOP_80HZ
    for n = 0; n < OLA_TAIL; n = n + 1 {
      audio.unsafe_set(
        out_slice + n,
        clamp_f32(y_frame.unsafe_get(n) + prev_tail.unsafe_get(n), -0.99F, 0.99F),
      )
    }
    for n = OLA_TAIL; n < HOP_80HZ; n = n + 1 {
      audio.unsafe_set(out_slice + n, clamp_f32(y_frame.unsafe_get(n), -0.99F, 0.99F))
    }
    for n = 0; n < OLA_TAIL; n = n + 1 {
      prev_tail.unsafe_set(n, y_frame.unsafe_get(HOP_80HZ + n))
    }
  }

  st.phase_state.val = phase - TAU * (phase / TAU).floor()
  set_f32(st.ola_tail, 0, prev_tail, 0, OLA_TAIL)
  st.noise_pos.val = st.noise_pos.val + t_syn
  audio
}

fn run_looped_block_step(
  blk : LoopW,
  inv_freq : FixedArray[Float],
  dim : Int,
  heads : Int,
  loops : Int,
  window : Int,
  lookahead : Int,
  h : FixedArray[Float],
  chunk_len : Int,
  kv_cache : FixedArray[Float],
  pos_offset : @ref.Ref[Int],
  commit_len : Int,
  film : FixedArray[Float]?,
) -> Unit {
  let head_dim = dim / heads
  let half_hd = head_dim / 2
  let scale = 1.0F / Float::from_int(head_dim).sqrt()
  let pos_off = pos_offset.val
  let hidden = 2 * dim

  let cos_tab = f32_zeros(chunk_len * half_hd)
  let sin_tab = f32_zeros(chunk_len * half_hd)
  for t = 0; t < chunk_len; t = t + 1 {
    let p = Float::from_int(pos_off + t)
    for i = 0; i < half_hd; i = i + 1 {
      let (s, c) = sin_cos_fast(p * inv_freq.unsafe_get(i))
      cos_tab.unsafe_set(t * half_hd + i, c)
      sin_tab.unsafe_set(t * half_hd + i, s)
    }
  }

  let kv_len = NUM_SINKS + window + chunk_len
  let h_in_all = f32_zeros(chunk_len * dim)
  let qkv_all = f32_zeros(chunk_len * 3 * dim)
  let q_buf = f32_zeros(heads * chunk_len * head_dim)
  let k_buf = f32_zeros(heads * chunk_len * head_dim)
  let v_buf = f32_zeros(heads * chunk_len * head_dim)
  let scores = f32_zeros(kv_len)
  let y_head = f32_zeros(DEC_HEAD_DIM)
  let z_all = f32_zeros(chunk_len * dim)
  let gu_all = f32_zeros(chunk_len * 4 * dim)
  let swiglu_all = f32_zeros(chunk_len * hidden)

  let cache_layer_stride = 2 * heads * window * head_dim
  let cache_kv_stride = heads * window * head_dim
  let cache_head_stride = window * head_dim
  let sink_layer_stride = heads * NUM_SINKS * head_dim

  for loop_idx = 0; loop_idx < loops; loop_idx = loop_idx + 1 {
    let loop_emb_off = loop_idx * dim
    let film_sc_off = (loop_idx * 2) * dim
    let film_sh_off = (loop_idx * 2 + 1) * dim

    // 1. Pre-norm + loop embedding + FiLM -> batch QKV GEMM -> RoPE.
    for t = 0; t < chunk_len; t = t + 1 {
      let src = t * dim
      let dst = t * dim
      for c = 0; c < dim; c = c + 1 {
        h_in_all.unsafe_set(dst + c, h.unsafe_get(src + c) + blk.loop_emb.unsafe_get(loop_emb_off + c))
      }
      layer_norm_inplace(h_in_all, dst, dim, blk.norm1.w, blk.norm1.b, LN_EPS)
      match film {
        Some(f) =>
          for c = 0; c < dim; c = c + 1 {
            h_in_all.unsafe_set(
              dst + c,
              h_in_all.unsafe_get(dst + c) * (1.0F + f.unsafe_get(film_sc_off + c)) +
              f.unsafe_get(film_sh_off + c),
            )
          }
        None => ()
      }
    }
    linear_batch(
      h_in_all,
      0,
      dim,
      chunk_len,
      dim,
      blk.qkv_w,
      3 * dim,
      blk.qkv_b,
      qkv_all,
      0,
      false,
    )

    for t = 0; t < chunk_len; t = t + 1 {
      let qkv_row = t * 3 * dim
      let cos_t = t * half_hd
      let sin_t = t * half_hd
      for hd = 0; hd < heads; hd = hd + 1 {
        let q_src = qkv_row + hd * head_dim
        let k_src = qkv_row + dim + hd * head_dim
        let v_src = qkv_row + 2 * dim + hd * head_dim
        let dst_off = (hd * chunk_len + t) * head_dim
        for i = 0; i < half_hd; i = i + 1 {
          let c = cos_tab.unsafe_get(cos_t + i)
          let s = sin_tab.unsafe_get(sin_t + i)
          let q1 = qkv_all.unsafe_get(q_src + i)
          let q2 = qkv_all.unsafe_get(q_src + i + half_hd)
          q_buf.unsafe_set(dst_off + i, q1 * c - q2 * s)
          q_buf.unsafe_set(dst_off + i + half_hd, q1 * s + q2 * c)

          let k1 = qkv_all.unsafe_get(k_src + i)
          let k2 = qkv_all.unsafe_get(k_src + i + half_hd)
          k_buf.unsafe_set(dst_off + i, k1 * c - k2 * s)
          k_buf.unsafe_set(dst_off + i + half_hd, k1 * s + k2 * c)
        }
        for i = 0; i < head_dim; i = i + 1 {
          v_buf.unsafe_set(dst_off + i, qkv_all.unsafe_get(v_src + i))
        }
      }
    }

    // 2. Sliding-window + 2-sink attention + XSA projection.
    let layer_base = loop_idx * cache_layer_stride
    for hd = 0; hd < heads; hd = hd + 1 {
      let sk_base = loop_idx * sink_layer_stride + hd * NUM_SINKS * head_dim
      let kc_base = layer_base + hd * cache_head_stride
      let vc_base = layer_base + cache_kv_stride + hd * cache_head_stride

      for t = 0; t < chunk_len; t = t + 1 {
        let q_pos = pos_off + t
        let min_pos = q_pos - window + 1
        let max_pos = q_pos + lookahead
        let q_off = (hd * chunk_len + t) * head_dim

        let mut max_s : Float = -3.4028235e38F
        for s_i = 0; s_i < NUM_SINKS; s_i = s_i + 1 {
          let k_off = sk_base + s_i * head_dim
          let sc = dot_f32(q_buf, q_off, blk.sink_k, k_off, head_dim) * scale
          scores.unsafe_set(s_i, sc)
          if sc > max_s {
            max_s = sc
          }
        }
        for j = 0; j < window; j = j + 1 {
          let kp = pos_off - window + j
          let idx = NUM_SINKS + j
          if kp >= 0 && kp >= min_pos && kp <= max_pos {
            let k_off = kc_base + j * head_dim
            let sc = dot_f32(q_buf, q_off, kv_cache, k_off, head_dim) * scale
            scores.unsafe_set(idx, sc)
            if sc > max_s {
              max_s = sc
            }
          } else {
            scores.unsafe_set(idx, -1000000000.0F)
          }
        }
        for j = 0; j < chunk_len; j = j + 1 {
          let kp = pos_off + j
          let idx = NUM_SINKS + window + j
          if kp >= min_pos && kp <= max_pos {
            let k_off = (hd * chunk_len + j) * head_dim
            let sc = dot_f32(q_buf, q_off, k_buf, k_off, head_dim) * scale
            scores.unsafe_set(idx, sc)
            if sc > max_s {
              max_s = sc
            }
          } else {
            scores.unsafe_set(idx, -1000000000.0F)
          }
        }

        let mut sum_exp = 0.0F
        for idx = 0; idx < kv_len; idx = idx + 1 {
          let sc = scores.unsafe_get(idx)
          if sc <= -100000000.0F {
            scores.unsafe_set(idx, 0.0F)
          } else {
            let e = exp_fast(sc - max_s)
            scores.unsafe_set(idx, e)
            sum_exp = sum_exp + e
          }
        }
        let inv_sum = if sum_exp > 0.0F { 1.0F / sum_exp } else { 0.0F }

        fill_f32(y_head, 0, head_dim, 0.0F)
        for s_i = 0; s_i < NUM_SINKS; s_i = s_i + 1 {
          let w_a = scores.unsafe_get(s_i) * inv_sum
          if w_a > 0.0F {
            axpy_f32(y_head, 0, blk.sink_v, sk_base + s_i * head_dim, head_dim, w_a)
          }
        }
        for j = 0; j < window; j = j + 1 {
          let w_a = scores.unsafe_get(NUM_SINKS + j) * inv_sum
          if w_a > 0.0F {
            axpy_f32(y_head, 0, kv_cache, vc_base + j * head_dim, head_dim, w_a)
          }
        }
        for j = 0; j < chunk_len; j = j + 1 {
          let w_a = scores.unsafe_get(NUM_SINKS + window + j) * inv_sum
          if w_a > 0.0F {
            axpy_f32(
              y_head,
              0,
              v_buf,
              (hd * chunk_len + j) * head_dim,
              head_dim,
              w_a,
            )
          }
        }

        let v_self = (hd * chunk_len + t) * head_dim
        let v_norm = dot_f32(v_buf, v_self, v_buf, v_self, head_dim).sqrt() + 1.0e-6F
        let coef = dot_f32(y_head, 0, v_buf, v_self, head_dim) / (v_norm * v_norm)
        let z_dst = t * dim + hd * head_dim
        for i = 0; i < head_dim; i = i + 1 {
          z_all.unsafe_set(
            z_dst + i,
            y_head.unsafe_get(i) - coef * v_buf.unsafe_get(v_self + i),
          )
        }
      }
    }

    // 3. Batch output projection residual + LayerNorm + batch SwiGLU FFN residual.
    linear_batch(z_all, 0, dim, chunk_len, dim, blk.out_w, dim, blk.out_b, h, 0, true)
    set_f32(h_in_all, 0, h, 0, chunk_len * dim)
    for t = 0; t < chunk_len; t = t + 1 {
      layer_norm_inplace(h_in_all, t * dim, dim, blk.norm2.w, blk.norm2.b, LN_EPS)
    }
    linear_batch(
      h_in_all,
      0,
      dim,
      chunk_len,
      dim,
      blk.ffn_gu_w,
      4 * dim,
      blk.ffn_gu_b,
      gu_all,
      0,
      false,
    )
    for t = 0; t < chunk_len; t = t + 1 {
      let gu = t * 4 * dim
      let sw = t * hidden
      for i = 0; i < hidden; i = i + 1 {
        swiglu_all.unsafe_set(
          sw + i,
          silu(gu_all.unsafe_get(gu + i)) * gu_all.unsafe_get(gu + hidden + i),
        )
      }
    }
    linear_batch(
      swiglu_all,
      0,
      hidden,
      chunk_len,
      hidden,
      blk.ffn_dn_w,
      dim,
      blk.ffn_dn_b,
      h,
      0,
      true,
    )

    // 4. Update sliding KV cache for committed slice 0..commit_len.
    for hd = 0; hd < heads; hd = hd + 1 {
      let kc_base = layer_base + hd * cache_head_stride
      let vc_base = layer_base + cache_kv_stride + hd * cache_head_stride
      let kb_base = hd * chunk_len * head_dim
      if commit_len >= window {
        let src_start = (commit_len - window) * head_dim
        set_f32(
          kv_cache,
          kc_base,
          k_buf,
          kb_base + src_start,
          cache_head_stride,
        )
        set_f32(
          kv_cache,
          vc_base,
          v_buf,
          kb_base + src_start,
          cache_head_stride,
        )
      } else {
        let shift = commit_len * head_dim
        let keep = (window - commit_len) * head_dim
        for i = 0; i < keep; i = i + 1 {
          kv_cache.unsafe_set(kc_base + i, kv_cache.unsafe_get(kc_base + shift + i))
        }
        for i = 0; i < shift; i = i + 1 {
          kv_cache.unsafe_set(kc_base + keep + i, k_buf.unsafe_get(kb_base + i))
        }
        for i = 0; i < keep; i = i + 1 {
          kv_cache.unsafe_set(vc_base + i, kv_cache.unsafe_get(vc_base + shift + i))
        }
        for i = 0; i < shift; i = i + 1 {
          kv_cache.unsafe_set(vc_base + keep + i, v_buf.unsafe_get(kb_base + i))
        }
      }
    }
  }

  pos_offset.val = pos_offset.val + commit_len
}
