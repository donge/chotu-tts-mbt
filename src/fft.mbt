// 512-point radix-2 RFFT / IRFFT, ported from fft.rs.

priv struct Fft512 {
  bitrev : FixedArray[Int]
  tw_re : FixedArray[Float]
  tw_im : FixedArray[Float]
}

fn fft512_new() -> Fft512 {
  let bitrev = FixedArray::make(N_FFT, 0)
  for i = 0; i < N_FFT; i = i + 1 {
    let mut x = i
    let mut r = 0
    for _ in 0..<9 {
      r = (r << 1) | (x & 1)
      x = x >> 1
    }
    bitrev.unsafe_set(i, r)
  }
  let tw_re = f32_zeros(N_FFT / 2)
  let tw_im = f32_zeros(N_FFT / 2)
  for k = 0; k < N_FFT / 2; k = k + 1 {
    let ang = -2.0F * PI * Float::from_int(k) / Float::from_int(N_FFT)
    let (s, c) = sin_cos_fast(ang)
    tw_re.unsafe_set(k, c)
    tw_im.unsafe_set(k, s)
  }
  { bitrev: bitrev, tw_re: tw_re, tw_im: tw_im }
}

fn fft_inplace(fft : Fft512, re : FixedArray[Float], im : FixedArray[Float], inverse : Bool) -> Unit {
  for i = 0; i < N_FFT; i = i + 1 {
    let j = fft.bitrev.unsafe_get(i)
    if i < j {
      let tr = re.unsafe_get(i)
      re.unsafe_set(i, re.unsafe_get(j))
      re.unsafe_set(j, tr)
      let ti = im.unsafe_get(i)
      im.unsafe_set(i, im.unsafe_get(j))
      im.unsafe_set(j, ti)
    }
  }
  let im_sign = if inverse { -1.0F } else { 1.0F }
  let mut len = 2
  while len <= N_FFT {
    let half = len >> 1
    let step = N_FFT / len
    let mut start = 0
    while start < N_FFT {
      let mut tw_idx = 0
      for j = 0; j < half; j = j + 1 {
        let wr = fft.tw_re.unsafe_get(tw_idx)
        let wi = fft.tw_im.unsafe_get(tw_idx) * im_sign
        let u_idx = start + j
        let v_idx = u_idx + half
        let vr = re.unsafe_get(v_idx)
        let vi = im.unsafe_get(v_idx)
        let tr = wr * vr - wi * vi
        let ti = wr * vi + wi * vr
        let ur = re.unsafe_get(u_idx)
        let ui = im.unsafe_get(u_idx)
        re.unsafe_set(u_idx, ur + tr)
        im.unsafe_set(u_idx, ui + ti)
        re.unsafe_set(v_idx, ur - tr)
        im.unsafe_set(v_idx, ui - ti)
        tw_idx = tw_idx + step
      }
      start = start + len
    }
    len = len << 1
  }
  if inverse {
    let inv_n = 1.0F / Float::from_int(N_FFT)
    for i = 0; i < N_FFT; i = i + 1 {
      re.unsafe_set(i, re.unsafe_get(i) * inv_n)
      im.unsafe_set(i, im.unsafe_get(i) * inv_n)
    }
  }
}

fn rfft(
  fft : Fft512,
  input : FixedArray[Float],
  in_off : Int,
  out_re : FixedArray[Float],
  out_re_off : Int,
  out_im : FixedArray[Float],
  out_im_off : Int,
  re : FixedArray[Float],
  im : FixedArray[Float],
) -> Unit {
  for i = 0; i < N_FFT; i = i + 1 {
    re.unsafe_set(i, input.unsafe_get(in_off + i))
    im.unsafe_set(i, 0.0F)
  }
  fft_inplace(fft, re, im, false)
  for i = 0; i < N_BINS; i = i + 1 {
    out_re.unsafe_set(out_re_off + i, re.unsafe_get(i))
    out_im.unsafe_set(out_im_off + i, im.unsafe_get(i))
  }
}

fn irfft(
  fft : Fft512,
  in_re : FixedArray[Float],
  in_re_off : Int,
  in_im : FixedArray[Float],
  in_im_off : Int,
  output : FixedArray[Float],
  out_off : Int,
  re : FixedArray[Float],
  im : FixedArray[Float],
) -> Unit {
  for i = 0; i < N_FFT; i = i + 1 {
    re.unsafe_set(i, 0.0F)
    im.unsafe_set(i, 0.0F)
  }
  for i = 0; i < N_BINS; i = i + 1 {
    re.unsafe_set(i, in_re.unsafe_get(in_re_off + i))
    im.unsafe_set(i, in_im.unsafe_get(in_im_off + i))
  }
  for k = 1; k < N_FFT / 2; k = k + 1 {
    re.unsafe_set(N_FFT - k, in_re.unsafe_get(in_re_off + k))
    im.unsafe_set(N_FFT - k, -in_im.unsafe_get(in_im_off + k))
  }
  fft_inplace(fft, re, im, true)
  for i = 0; i < N_FFT; i = i + 1 {
    output.unsafe_set(out_off + i, re.unsafe_get(i))
  }
}
