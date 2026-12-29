// Math kernels ported from crates/chotu-tts-core/src/simd.rs.
// Uses MoonBit's experimental @simd f32x4 operations to preserve the exact lane-wise
// accumulation order of the Rust SIMD path.

fn clamp_f32(x : Float, lo : Float, hi : Float) -> Float {
  if x < lo {
    lo
  } else if x > hi {
    hi
  } else {
    x
  }
}

fn round_ties_even(x : Float) -> Float {
  let f = x.floor()
  let d = x - f
  if d < 0.5F {
    return f
  }
  if d > 0.5F {
    return f + 1.0F
  }
  let half = (f * 0.5F).floor()
  if f == half * 2.0F {
    f
  } else {
    f + 1.0F
  }
}

fn exp_fast(x : Float) -> Float {
  let xc = clamp_f32(x, -88.0F, 88.0F)
  let kf = round_ties_even(xc * LOG2_E)
  let k = kf.to_int()
  let r = (xc - kf * 0.69311523F) - kf * 3.1946183e-5F
  let poly = 1.0F +
    r *
    (1.0F +
    r *
    (0.5F +
    r *
    (0.16666667F + r * (0.041666668F + r * (0.008333334F + r * 0.0013888889F)))))
  let bits = (k + 127) << 23
  let pow2 = Float::reinterpret_from_int(bits)
  poly * pow2
}

fn ln_fast(x : Float) -> Float {
  let bits = x.reinterpret_as_int()
  let mut e = ((bits >> 23) & 0xff) - 127
  let mut m = Float::reinterpret_from_int((bits & 0x7fffff) | 0x3f800000)
  if m > 1.4142135F {
    m = m * 0.5F
    e = e + 1
  }
  let t = (m - 1.0F) / (m + 1.0F)
  let t2 = t * t
  let poly = 2.0F *
    t *
    (1.0F + t2 * (0.33333334F + t2 * (0.2F + t2 * (0.14285715F + t2 * 0.11111111F))))
  Float::from_int(e) * LN_2 + poly
}

fn log10_fast(x : Float) -> Float {
  ln_fast(x) * LOG10_E
}

fn tanh_fast(x : Float) -> Float {
  let xc = clamp_f32(x, -9.0F, 9.0F)
  let e2 = exp_fast(2.0F * xc)
  (e2 - 1.0F) / (e2 + 1.0F)
}

fn powi_fast(base_in : Float, exp_in : Int) -> Float {
  let mut base = base_in
  let mut exp = exp_in
  let mut acc = 1.0F
  while exp > 0 {
    if (exp & 1) != 0 {
      acc = acc * base
    }
    base = base * base
    exp = exp >> 1
  }
  acc
}

fn sin_cos_fast(x : Float) -> (Float, Float) {
  let qf = round_ties_even(x * FRAC_2_PI)
  let q = qf.to_int()
  let r = (x - qf * 1.5707964F) + qf * 4.371139e-8F
  let r2 = r * r
  let s = r * (1.0F + r2 * (-0.16666667F + r2 * (0.008333334F - r2 * 0.0001984127F)))
  let c = 1.0F +
    r2 * (-0.5F + r2 * (0.041666668F + r2 * (-0.0013888889F + r2 * 2.4801587e-5F)))
  match q & 3 {
    0 => (s, c)
    1 => (c, -s)
    2 => (-s, -c)
    _ => (-c, s)
  }
}

fn sigmoid(x : Float) -> Float {
  1.0F / (1.0F + exp_fast(-x))
}

fn silu(x : Float) -> Float {
  x * sigmoid(x)
}

fn erf_f32(x : Float) -> Float {
  let sign = if x < 0.0F { -1.0F } else { 1.0F }
  let ax = x.abs()
  let t = 1.0F / (1.0F + 0.3275911F * ax)
  let y = 1.0F -
    (((((1.0614054F * t - 1.4531521F) * t) + 1.4214137F) * t - 0.28449672F) * t +
    0.2548296F) *
    t *
    exp_fast(-ax * ax)
  sign * y
}

fn gelu_exact(x : Float) -> Float {
  let z = x * FRAC_1_SQRT_2
  0.5F * x * (1.0F + erf_f32(z))
}

fn f16_to_f32(bits : Int) -> Float {
  let sign = (bits >> 15) << 31
  let exp = (bits >> 10) & 0x1f
  let mant = bits & 0x03ff
  let f_bits = if exp == 0 {
    if mant == 0 {
      sign
    } else {
      let mut m = mant
      let mut e = -14
      while (m & 0x0400) == 0 {
        m = m << 1
        e = e - 1
      }
      m = m & 0x03ff
      sign | ((e + 127) << 23) | (m << 13)
    }
  } else if exp == 31 {
    sign | 0x7f800000 | (mant << 13)
  } else {
    sign | ((exp + 112) << 23) | (mant << 13)
  }
  Float::reinterpret_from_int(f_bits)
}

fn dot_f32(a : FixedArray[Float], a_off : Int, b : FixedArray[Float], b_off : Int, n : Int) -> Float {
  let mut acc = @simd.f32x4_splat(0.0F)
  let mut i = 0
  while i + 4 <= n {
    let va = @simd.f32x4_const(
      a.unsafe_get(a_off + i),
      a.unsafe_get(a_off + i + 1),
      a.unsafe_get(a_off + i + 2),
      a.unsafe_get(a_off + i + 3),
    )
    let vb = @simd.f32x4_const(
      b.unsafe_get(b_off + i),
      b.unsafe_get(b_off + i + 1),
      b.unsafe_get(b_off + i + 2),
      b.unsafe_get(b_off + i + 3),
    )
    acc = @simd.f32x4_add(acc, @simd.f32x4_mul(va, vb))
    i = i + 4
  }
  let mut sum = @simd.f32x4_extract_lane(acc, 0) +
    @simd.f32x4_extract_lane(acc, 1) +
    @simd.f32x4_extract_lane(acc, 2) +
    @simd.f32x4_extract_lane(acc, 3)
  while i < n {
    sum = sum + a.unsafe_get(a_off + i) * b.unsafe_get(b_off + i)
    i = i + 1
  }
  sum
}

fn linear_vec(
  x : FixedArray[Float],
  x_off : Int,
  in_dim : Int,
  w : FixedArray[Float],
  out_dim : Int,
  bias : FixedArray[Float],
  out : FixedArray[Float],
  out_off : Int,
) -> Unit {
  let mut r = 0
  while r < out_dim {
    out.unsafe_set(out_off + r, dot_f32(w, r * in_dim, x, x_off, in_dim) + bias.unsafe_get(r))
    r = r + 1
  }
}

fn linear_batch(
  x : FixedArray[Float],
  x_off : Int,
  x_stride : Int,
  t_len : Int,
  in_dim : Int,
  w : FixedArray[Float],
  out_dim : Int,
  bias : FixedArray[Float],
  out : FixedArray[Float],
  out_off : Int,
  accumulate : Bool,
) -> Unit {
  let mut t = 0
  while t + 4 <= t_len {
    let x0 = x_off + t * x_stride
    let x1 = x_off + (t + 1) * x_stride
    let x2 = x_off + (t + 2) * x_stride
    let x3 = x_off + (t + 3) * x_stride
    let o0 = out_off + t * out_dim
    let o1 = out_off + (t + 1) * out_dim
    let o2 = out_off + (t + 2) * out_dim
    let o3 = out_off + (t + 3) * out_dim

    let mut r = 0
    while r + 4 <= out_dim {
      let w0 = r * in_dim
      let w1 = (r + 1) * in_dim
      let w2 = (r + 2) * in_dim
      let w3 = (r + 3) * in_dim

      let mut a00 = @simd.f32x4_splat(0.0F)
      let mut a01 = @simd.f32x4_splat(0.0F)
      let mut a02 = @simd.f32x4_splat(0.0F)
      let mut a03 = @simd.f32x4_splat(0.0F)
      let mut a10 = @simd.f32x4_splat(0.0F)
      let mut a11 = @simd.f32x4_splat(0.0F)
      let mut a12 = @simd.f32x4_splat(0.0F)
      let mut a13 = @simd.f32x4_splat(0.0F)
      let mut a20 = @simd.f32x4_splat(0.0F)
      let mut a21 = @simd.f32x4_splat(0.0F)
      let mut a22 = @simd.f32x4_splat(0.0F)
      let mut a23 = @simd.f32x4_splat(0.0F)
      let mut a30 = @simd.f32x4_splat(0.0F)
      let mut a31 = @simd.f32x4_splat(0.0F)
      let mut a32 = @simd.f32x4_splat(0.0F)
      let mut a33 = @simd.f32x4_splat(0.0F)

      let m = in_dim / 4
      let mut bi = 0
      while bi < m {
        let off = bi * 4
        let vx0 = @simd.f32x4_const(
          x.unsafe_get(x0 + off), x.unsafe_get(x0 + off + 1), x.unsafe_get(x0 + off + 2), x.unsafe_get(x0 + off + 3),
        )
        let vx1 = @simd.f32x4_const(
          x.unsafe_get(x1 + off), x.unsafe_get(x1 + off + 1), x.unsafe_get(x1 + off + 2), x.unsafe_get(x1 + off + 3),
        )
        let vx2 = @simd.f32x4_const(
          x.unsafe_get(x2 + off), x.unsafe_get(x2 + off + 1), x.unsafe_get(x2 + off + 2), x.unsafe_get(x2 + off + 3),
        )
        let vx3 = @simd.f32x4_const(
          x.unsafe_get(x3 + off), x.unsafe_get(x3 + off + 1), x.unsafe_get(x3 + off + 2), x.unsafe_get(x3 + off + 3),
        )

        let vw0 = @simd.f32x4_const(
          w.unsafe_get(w0 + off), w.unsafe_get(w0 + off + 1), w.unsafe_get(w0 + off + 2), w.unsafe_get(w0 + off + 3),
        )
        a00 = @simd.f32x4_add(a00, @simd.f32x4_mul(vw0, vx0))
        a01 = @simd.f32x4_add(a01, @simd.f32x4_mul(vw0, vx1))
        a02 = @simd.f32x4_add(a02, @simd.f32x4_mul(vw0, vx2))
        a03 = @simd.f32x4_add(a03, @simd.f32x4_mul(vw0, vx3))

        let vw1 = @simd.f32x4_const(
          w.unsafe_get(w1 + off), w.unsafe_get(w1 + off + 1), w.unsafe_get(w1 + off + 2), w.unsafe_get(w1 + off + 3),
        )
        a10 = @simd.f32x4_add(a10, @simd.f32x4_mul(vw1, vx0))
        a11 = @simd.f32x4_add(a11, @simd.f32x4_mul(vw1, vx1))
        a12 = @simd.f32x4_add(a12, @simd.f32x4_mul(vw1, vx2))
        a13 = @simd.f32x4_add(a13, @simd.f32x4_mul(vw1, vx3))

        let vw2 = @simd.f32x4_const(
          w.unsafe_get(w2 + off), w.unsafe_get(w2 + off + 1), w.unsafe_get(w2 + off + 2), w.unsafe_get(w2 + off + 3),
        )
        a20 = @simd.f32x4_add(a20, @simd.f32x4_mul(vw2, vx0))
        a21 = @simd.f32x4_add(a21, @simd.f32x4_mul(vw2, vx1))
        a22 = @simd.f32x4_add(a22, @simd.f32x4_mul(vw2, vx2))
        a23 = @simd.f32x4_add(a23, @simd.f32x4_mul(vw2, vx3))

        let vw3 = @simd.f32x4_const(
          w.unsafe_get(w3 + off), w.unsafe_get(w3 + off + 1), w.unsafe_get(w3 + off + 2), w.unsafe_get(w3 + off + 3),
        )
        a30 = @simd.f32x4_add(a30, @simd.f32x4_mul(vw3, vx0))
        a31 = @simd.f32x4_add(a31, @simd.f32x4_mul(vw3, vx1))
        a32 = @simd.f32x4_add(a32, @simd.f32x4_mul(vw3, vx2))
        a33 = @simd.f32x4_add(a33, @simd.f32x4_mul(vw3, vx3))
        bi = bi + 1
      }

      let mut sr00 = @simd.f32x4_extract_lane(a00, 0) + @simd.f32x4_extract_lane(a00, 1) + @simd.f32x4_extract_lane(a00, 2) + @simd.f32x4_extract_lane(a00, 3)
      let mut sr01 = @simd.f32x4_extract_lane(a01, 0) + @simd.f32x4_extract_lane(a01, 1) + @simd.f32x4_extract_lane(a01, 2) + @simd.f32x4_extract_lane(a01, 3)
      let mut sr02 = @simd.f32x4_extract_lane(a02, 0) + @simd.f32x4_extract_lane(a02, 1) + @simd.f32x4_extract_lane(a02, 2) + @simd.f32x4_extract_lane(a02, 3)
      let mut sr03 = @simd.f32x4_extract_lane(a03, 0) + @simd.f32x4_extract_lane(a03, 1) + @simd.f32x4_extract_lane(a03, 2) + @simd.f32x4_extract_lane(a03, 3)
      let mut sr10 = @simd.f32x4_extract_lane(a10, 0) + @simd.f32x4_extract_lane(a10, 1) + @simd.f32x4_extract_lane(a10, 2) + @simd.f32x4_extract_lane(a10, 3)
      let mut sr11 = @simd.f32x4_extract_lane(a11, 0) + @simd.f32x4_extract_lane(a11, 1) + @simd.f32x4_extract_lane(a11, 2) + @simd.f32x4_extract_lane(a11, 3)
      let mut sr12 = @simd.f32x4_extract_lane(a12, 0) + @simd.f32x4_extract_lane(a12, 1) + @simd.f32x4_extract_lane(a12, 2) + @simd.f32x4_extract_lane(a12, 3)
      let mut sr13 = @simd.f32x4_extract_lane(a13, 0) + @simd.f32x4_extract_lane(a13, 1) + @simd.f32x4_extract_lane(a13, 2) + @simd.f32x4_extract_lane(a13, 3)
      let mut sr20 = @simd.f32x4_extract_lane(a20, 0) + @simd.f32x4_extract_lane(a20, 1) + @simd.f32x4_extract_lane(a20, 2) + @simd.f32x4_extract_lane(a20, 3)
      let mut sr21 = @simd.f32x4_extract_lane(a21, 0) + @simd.f32x4_extract_lane(a21, 1) + @simd.f32x4_extract_lane(a21, 2) + @simd.f32x4_extract_lane(a21, 3)
      let mut sr22 = @simd.f32x4_extract_lane(a22, 0) + @simd.f32x4_extract_lane(a22, 1) + @simd.f32x4_extract_lane(a22, 2) + @simd.f32x4_extract_lane(a22, 3)
      let mut sr23 = @simd.f32x4_extract_lane(a23, 0) + @simd.f32x4_extract_lane(a23, 1) + @simd.f32x4_extract_lane(a23, 2) + @simd.f32x4_extract_lane(a23, 3)
      let mut sr30 = @simd.f32x4_extract_lane(a30, 0) + @simd.f32x4_extract_lane(a30, 1) + @simd.f32x4_extract_lane(a30, 2) + @simd.f32x4_extract_lane(a30, 3)
      let mut sr31 = @simd.f32x4_extract_lane(a31, 0) + @simd.f32x4_extract_lane(a31, 1) + @simd.f32x4_extract_lane(a31, 2) + @simd.f32x4_extract_lane(a31, 3)
      let mut sr32 = @simd.f32x4_extract_lane(a32, 0) + @simd.f32x4_extract_lane(a32, 1) + @simd.f32x4_extract_lane(a32, 2) + @simd.f32x4_extract_lane(a32, 3)
      let mut sr33 = @simd.f32x4_extract_lane(a33, 0) + @simd.f32x4_extract_lane(a33, 1) + @simd.f32x4_extract_lane(a33, 2) + @simd.f32x4_extract_lane(a33, 3)

      let rem_start = m * 4
      let mut j = rem_start
      while j < in_dim {
        let rx0 = x.unsafe_get(x0 + j)
        let rx1 = x.unsafe_get(x1 + j)
        let rx2 = x.unsafe_get(x2 + j)
        let rx3 = x.unsafe_get(x3 + j)
        let rw0 = w.unsafe_get(w0 + j)
        sr00 = sr00 + rw0 * rx0
        sr01 = sr01 + rw0 * rx1
        sr02 = sr02 + rw0 * rx2
        sr03 = sr03 + rw0 * rx3
        let rw1 = w.unsafe_get(w1 + j)
        sr10 = sr10 + rw1 * rx0
        sr11 = sr11 + rw1 * rx1
        sr12 = sr12 + rw1 * rx2
        sr13 = sr13 + rw1 * rx3
        let rw2 = w.unsafe_get(w2 + j)
        sr20 = sr20 + rw2 * rx0
        sr21 = sr21 + rw2 * rx1
        sr22 = sr22 + rw2 * rx2
        sr23 = sr23 + rw2 * rx3
        let rw3 = w.unsafe_get(w3 + j)
        sr30 = sr30 + rw3 * rx0
        sr31 = sr31 + rw3 * rx1
        sr32 = sr32 + rw3 * rx2
        sr33 = sr33 + rw3 * rx3
        j = j + 1
      }

      let b0 = bias.unsafe_get(r)
      let b1 = bias.unsafe_get(r + 1)
      let b2 = bias.unsafe_get(r + 2)
      let b3 = bias.unsafe_get(r + 3)
      if accumulate {
        out.unsafe_set(o0 + r, out.unsafe_get(o0 + r) + (sr00 + b0))
        out.unsafe_set(o0 + r + 1, out.unsafe_get(o0 + r + 1) + (sr10 + b1))
        out.unsafe_set(o0 + r + 2, out.unsafe_get(o0 + r + 2) + (sr20 + b2))
        out.unsafe_set(o0 + r + 3, out.unsafe_get(o0 + r + 3) + (sr30 + b3))
        out.unsafe_set(o1 + r, out.unsafe_get(o1 + r) + (sr01 + b0))
        out.unsafe_set(o1 + r + 1, out.unsafe_get(o1 + r + 1) + (sr11 + b1))
        out.unsafe_set(o1 + r + 2, out.unsafe_get(o1 + r + 2) + (sr21 + b2))
        out.unsafe_set(o1 + r + 3, out.unsafe_get(o1 + r + 3) + (sr31 + b3))
        out.unsafe_set(o2 + r, out.unsafe_get(o2 + r) + (sr02 + b0))
        out.unsafe_set(o2 + r + 1, out.unsafe_get(o2 + r + 1) + (sr12 + b1))
        out.unsafe_set(o2 + r + 2, out.unsafe_get(o2 + r + 2) + (sr22 + b2))
        out.unsafe_set(o2 + r + 3, out.unsafe_get(o2 + r + 3) + (sr32 + b3))
        out.unsafe_set(o3 + r, out.unsafe_get(o3 + r) + (sr03 + b0))
        out.unsafe_set(o3 + r + 1, out.unsafe_get(o3 + r + 1) + (sr13 + b1))
        out.unsafe_set(o3 + r + 2, out.unsafe_get(o3 + r + 2) + (sr23 + b2))
        out.unsafe_set(o3 + r + 3, out.unsafe_get(o3 + r + 3) + (sr33 + b3))
      } else {
        out.unsafe_set(o0 + r, sr00 + b0)
        out.unsafe_set(o0 + r + 1, sr10 + b1)
        out.unsafe_set(o0 + r + 2, sr20 + b2)
        out.unsafe_set(o0 + r + 3, sr30 + b3)
        out.unsafe_set(o1 + r, sr01 + b0)
        out.unsafe_set(o1 + r + 1, sr11 + b1)
        out.unsafe_set(o1 + r + 2, sr21 + b2)
        out.unsafe_set(o1 + r + 3, sr31 + b3)
        out.unsafe_set(o2 + r, sr02 + b0)
        out.unsafe_set(o2 + r + 1, sr12 + b1)
        out.unsafe_set(o2 + r + 2, sr22 + b2)
        out.unsafe_set(o2 + r + 3, sr32 + b3)
        out.unsafe_set(o3 + r, sr03 + b0)
        out.unsafe_set(o3 + r + 1, sr13 + b1)
        out.unsafe_set(o3 + r + 2, sr23 + b2)
        out.unsafe_set(o3 + r + 3, sr33 + b3)
      }
      r = r + 4
    }

    while r < out_dim {
      let b = bias.unsafe_get(r)
      let v0 = dot_f32(w, r * in_dim, x, x0, in_dim) + b
      let v1 = dot_f32(w, r * in_dim, x, x1, in_dim) + b
      let v2 = dot_f32(w, r * in_dim, x, x2, in_dim) + b
      let v3 = dot_f32(w, r * in_dim, x, x3, in_dim) + b
      if accumulate {
        out.unsafe_set(o0 + r, out.unsafe_get(o0 + r) + v0)
        out.unsafe_set(o1 + r, out.unsafe_get(o1 + r) + v1)
        out.unsafe_set(o2 + r, out.unsafe_get(o2 + r) + v2)
        out.unsafe_set(o3 + r, out.unsafe_get(o3 + r) + v3)
      } else {
        out.unsafe_set(o0 + r, v0)
        out.unsafe_set(o1 + r, v1)
        out.unsafe_set(o2 + r, v2)
        out.unsafe_set(o3 + r, v3)
      }
      r = r + 1
    }
    t = t + 4
  }

  while t < t_len {
    let xt = x_off + t * x_stride
    let ot = out_off + t * out_dim
    let mut r = 0
    while r < out_dim {
      let v = dot_f32(w, r * in_dim, x, xt, in_dim) + bias.unsafe_get(r)
      if accumulate {
        out.unsafe_set(ot + r, out.unsafe_get(ot + r) + v)
      } else {
        out.unsafe_set(ot + r, v)
      }
      r = r + 1
    }
    t = t + 1
  }
}

fn axpy_f32(
  dst : FixedArray[Float],
  dst_off : Int,
  src : FixedArray[Float],
  src_off : Int,
  n : Int,
  alpha : Float,
) -> Unit {
  let av = @simd.f32x4_splat(alpha)
  let mut i = 0
  while i + 4 <= n {
    let dv = @simd.f32x4_const(
      dst.unsafe_get(dst_off + i),
      dst.unsafe_get(dst_off + i + 1),
      dst.unsafe_get(dst_off + i + 2),
      dst.unsafe_get(dst_off + i + 3),
    )
    let sv = @simd.f32x4_const(
      src.unsafe_get(src_off + i),
      src.unsafe_get(src_off + i + 1),
      src.unsafe_get(src_off + i + 2),
      src.unsafe_get(src_off + i + 3),
    )
    let r = @simd.f32x4_add(dv, @simd.f32x4_mul(av, sv))
    dst.unsafe_set(dst_off + i, @simd.f32x4_extract_lane(r, 0))
    dst.unsafe_set(dst_off + i + 1, @simd.f32x4_extract_lane(r, 1))
    dst.unsafe_set(dst_off + i + 2, @simd.f32x4_extract_lane(r, 2))
    dst.unsafe_set(dst_off + i + 3, @simd.f32x4_extract_lane(r, 3))
    i = i + 4
  }
  while i < n {
    dst.unsafe_set(dst_off + i, dst.unsafe_get(dst_off + i) + alpha * src.unsafe_get(src_off + i))
    i = i + 1
  }
}

fn fma_slice(
  dst : FixedArray[Float],
  dst_off : Int,
  a : FixedArray[Float],
  a_off : Int,
  b : FixedArray[Float],
  b_off : Int,
  n : Int,
) -> Unit {
  let mut i = 0
  while i + 4 <= n {
    let dv = @simd.f32x4_const(
      dst.unsafe_get(dst_off + i),
      dst.unsafe_get(dst_off + i + 1),
      dst.unsafe_get(dst_off + i + 2),
      dst.unsafe_get(dst_off + i + 3),
    )
    let av = @simd.f32x4_const(
      a.unsafe_get(a_off + i),
      a.unsafe_get(a_off + i + 1),
      a.unsafe_get(a_off + i + 2),
      a.unsafe_get(a_off + i + 3),
    )
    let bv = @simd.f32x4_const(
      b.unsafe_get(b_off + i),
      b.unsafe_get(b_off + i + 1),
      b.unsafe_get(b_off + i + 2),
      b.unsafe_get(b_off + i + 3),
    )
    let r = @simd.f32x4_add(dv, @simd.f32x4_mul(av, bv))
    dst.unsafe_set(dst_off + i, @simd.f32x4_extract_lane(r, 0))
    dst.unsafe_set(dst_off + i + 1, @simd.f32x4_extract_lane(r, 1))
    dst.unsafe_set(dst_off + i + 2, @simd.f32x4_extract_lane(r, 2))
    dst.unsafe_set(dst_off + i + 3, @simd.f32x4_extract_lane(r, 3))
    i = i + 4
  }
  while i < n {
    dst.unsafe_set(dst_off + i, dst.unsafe_get(dst_off + i) + a.unsafe_get(a_off + i) * b.unsafe_get(b_off + i))
    i = i + 1
  }
}

fn layer_norm_inplace(x : FixedArray[Float], off : Int, n : Int, w : FixedArray[Float], b : FixedArray[Float], eps : Float) -> Unit {
  if n == 0 {
    return
  }
  let inv_n = 1.0F / Float::from_int(n)
  let mut sum = 0.0F
  let mut i = 0
  while i < n {
    sum = sum + x.unsafe_get(off + i)
    i = i + 1
  }
  let mean = sum * inv_n
  let mut var_sum = 0.0F
  i = 0
  while i < n {
    let d = x.unsafe_get(off + i) - mean
    var_sum = var_sum + d * d
    i = i + 1
  }
  let inv_std = 1.0F / (var_sum * inv_n + eps).sqrt()
  i = 0
  while i < n {
    x.unsafe_set(off + i, (x.unsafe_get(off + i) - mean) * inv_std * w.unsafe_get(i) + b.unsafe_get(i))
    i = i + 1
  }
}
