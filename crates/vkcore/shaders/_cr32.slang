// Correctly rounded float32 e^x and ln x (#54, docs/log/M141), on any GPU:
// no float64, no FMA (the shaders are compiled with -fp-mode precise, so the
// error-free transformations of _math32.slang are not reassociated), and
// float32 addition and multiplication are correctly rounded in Vulkan.
//
// Each has a fast path in double-float arithmetic (hi + lo, about 2^-47
// relative) followed by Ziv's rounding test: the result is returned if the
// value plus or minus the error bound rounds to the same float. Otherwise
// (about 1 input in 2^19) a slow path redoes the evaluation in triple-float
// arithmetic (about 2^-66) and rounds that. tests/python/test_cr32.py and
// tools/dev/cr32_check.py check every float32 input against a reference
// rounded from float64 (and mpmath where float64 is not enough).
//
// The constants (2^(j/64), ln of the reciprocal table, ln 2, 1/k, 1/k!) are
// tools/dev/cr32_tables.py's, as float bits.

#pragma once
#include "_cr32_tables.slang"

float cr32_f(uint b) { return bit_cast<float>(b); }
float2 cr32_f2(uint a, uint b) { return float2(bit_cast<float>(a), bit_cast<float>(b)); }
float3 cr32_f3(uint a, uint b, uint c) { return float3(bit_cast<float>(a), bit_cast<float>(b), bit_cast<float>(c)); }

// ---------------------------------------------------------------- double-float

// a + b exactly, for |a| >= |b| (or a == 0)
float2 cr32_fast_two_sum(float a, float b)
{
    float s = a + b;
    return float2(s, b - (s - a));
}

float2 ff_add(float2 a, float2 b)
{
    float2 s = two_sum32(a.x, b.x);
    float2 t = two_sum32(a.y, b.y);
    s.y += t.x;
    s = cr32_fast_two_sum(s.x, s.y);
    s.y += t.y;
    return cr32_fast_two_sum(s.x, s.y);
}

float2 ff_mul(float2 a, float2 b)
{
    float2 p = two_prod32(a.x, b.x);
    p.y += a.x * b.y + a.y * b.x;
    return cr32_fast_two_sum(p.x, p.y);
}

// ---------------------------------------------------------------- triple-float

// a + b + c (exactly) as hi + mid + lo
float3 tf_renorm(float a, float b, float c)
{
    float2 t = two_sum32(b, c);
    float2 u = two_sum32(a, t.x);
    float2 v = two_sum32(u.y, t.y);
    float2 w = two_sum32(u.x, v.x);
    return float3(w.x, w.y, v.y);
}

float3 tf_add(float3 a, float3 b)
{
    float2 s = two_sum32(a.x, b.x);
    float2 t = two_sum32(a.y, b.y);
    float2 m = two_sum32(s.y, t.x);
    float lo = ((a.z + b.z) + t.y) + m.y;
    return tf_renorm(s.x, m.x, lo);
}

float3 tf_mul(float3 a, float3 b)
{
    float2 p00 = two_prod32(a.x, b.x);
    float2 p01 = two_prod32(a.x, b.y);
    float2 p10 = two_prod32(a.y, b.x);
    float lo = ((a.x * b.z + a.z * b.x) + a.y * b.y) + (p01.y + p10.y);
    float2 m = two_sum32(p01.x, p10.x);
    float2 m2 = two_sum32(m.x, p00.y);
    lo += m.y + m2.y;
    return tf_renorm(p00.x, m2.x, lo);
}

float3 tf_of(float2 a) { return float3(a.x, a.y, 0.0f); }

// 1/k (k = 1..16) and 1/k! (k = 0..8) from the tables
float3 cr32_inv_k(int k) { return cr32_f3(CR32_INV_K[3 * k - 3], CR32_INV_K[3 * k - 2], CR32_INV_K[3 * k - 1]); }
float3 cr32_inv_fact(int k) { return cr32_f3(CR32_INV_FACT[3 * k], CR32_INV_FACT[3 * k + 1], CR32_INV_FACT[3 * k + 2]); }

// ---------------------------------------------------------------- rounding

// hi + mid + lo rounded to the nearest float, for a slow path's exact-enough
// value: (mid, lo) renormalised so |lo| <= ulp(mid)/2, hi + mid then rounds
// as the whole sum does unless it is exactly halfway between two floats,
// where lo's sign decides (hi + mid - a halfway point is a nonzero multiple
// of ulp(mid) otherwise, more than lo can move it).
float cr32_round3(float hi, float mid, float lo)
{
    float2 ml = two_sum32(mid, lo);
    float2 s = two_sum32(hi, ml.x);
    lo = ml.y;
    if (s.y == 0.0f) return s.x;
    uint b = bit_cast<uint>(s.x);
    bool away = (s.y > 0.0f) == (s.x > 0.0f);  // s.y points away from 0
    float nb = bit_cast<float>(away ? b + 1u : b - 1u);  // s.x's neighbour on s.y's side
    if (nb - s.x == 2.0f * s.y && lo != 0.0f && (lo > 0.0f) == (s.y > 0.0f))
        return nb;  // halfway, and lo is past it
    return s.x;
}

// y 2^e rounded to the nearest float, subnormals included. Fast path (eps >
// 0): y = hi + mid within eps y of the exact value, ok = false where that
// bound does not decide the rounding. Slow path (eps = 0): y = hi + mid + lo
// taken as exact.
float cr32_round(float3 y, int e, float eps, out bool ok)
{
    ok = true;
    if (y.x >= 2.0f)
    {
        y *= 0.5f;
        e += 1;
    }
    else if (y.x < 1.0f)
    {
        y *= 2.0f;
        e -= 1;
    }
    if (e >= -125)
    {
        float c;
        if (eps > 0.0f)
        {
            // Ziv's test: hi + (mid +- eps) round alike (each sum rounds once,
            // and rounding is monotonic, so every value in between does too)
            c = y.x + (y.y + eps);
            if (c != y.x + (y.y - eps))
            {
                ok = false;
                return c;
            }
        }
        else
            c = cr32_round3(y.x, y.y, y.z);
        if (e > 127) return f32_inf();
        return c * bit_cast<float>(uint(e + 127) << 23);  // (exact: the result is normal)
    }
    // Results under 2^-125 are multiples of 2^-149: Y = y 2^(e + 149) (< 2^24)
    // rounded to an integer by the exact distance to the half.
    float s = bit_cast<float>(uint(e + 149 + 127) << 23);
    float yh = y.x * s, yl = y.y * s, yz = y.z * s;
    float n = floor(yh + 0.5f);
    float2 f = two_sum32(yh - n, yl);  // (yh - n is exact)
    float sgn = f.x < 0.0f ? -1.0f : 1.0f;
    float d = ((abs(f.x) - 0.5f) + sgn * f.y) + sgn * yz;  // |f| - 1/2, its sign exact
    if (eps > 0.0f && abs(d) <= eps * yh + 1e-30f)
        ok = false;
    if (d > 0.0f)
        n += sgn;
    // n 2^-149 as (n 2^-23) 2^-126: no subnormal constant (some drivers flush those)
    return (n * 1.1920928955078125e-7f) * bit_cast<float>(0x00800000u);
}

// ---------------------------------------------------------------- e^x

// x = k ln2/64 + r: r as hi + lo (fast path) or hi + mid + lo (slow path)
float2 cr32_exp_reduce(float x, float kf, out float3 rt, bool slow)
{
    float c1 = cr32_f(CR32_EXP_C[0]), c2 = cr32_f(CR32_EXP_C[1]);
    float c3 = cr32_f(CR32_EXP_C[2]), c4 = cr32_f(CR32_EXP_C[3]);
    float a = x - kf * c1;  // exact: k c1 has 24 bits for |k| < 2^14, and is near x
    float2 p2 = two_prod32(kf, c2);
    rt = float3(0.0f, 0.0f, 0.0f);
    if (slow)
    {
        float2 p3 = two_prod32(kf, c3);
        rt = tf_add(float3(a, 0.0f, 0.0f), float3(-p2.x, -p2.y, 0.0f));
        rt = tf_add(rt, float3(-p3.x, -p3.y, -(kf * c4)));
        return float2(rt.x, rt.y);
    }
    float2 s = two_sum32(a, -p2.x);
    return two_sum32(s.x, (s.y - p2.y) - kf * c3);
}

// e^r as a triple, for r as a triple (the slow path, |r| < 0.0055)
float3 cr32_exp_w(float3 r)
{
    // exp(r) by Horner, |r| < 0.0055: 1/8!..1/6! in float, 1/5! and 1/4! in
    // double-float, the rest in triple-float
    float v = cr32_f(CR32_INV_FACT[18]) + r.x * (cr32_f(CR32_INV_FACT[21]) + r.x * cr32_f(CR32_INV_FACT[24]));
    float2 r2 = r.xy;
    float2 w = ff_add(cr32_inv_fact(5).xy, ff_mul(r2, float2(v, 0.0f)));
    w = ff_add(cr32_inv_fact(4).xy, ff_mul(r2, w));
    float3 wt = tf_add(cr32_inv_fact(3), tf_mul(r, tf_of(w)));
    wt = tf_add(cr32_inv_fact(2), tf_mul(r, wt));
    wt = tf_add(float3(1.0f, 0.0f, 0.0f), tf_mul(r, wt));
    return tf_add(float3(1.0f, 0.0f, 0.0f), tf_mul(r, wt));
}

// 2^(j/64 + e) e^r for r as a triple (the slow path)
float cr32_exp_tail_slow(float3 r, int j, int e)
{
    float3 t = cr32_f3(CR32_EXP_T[3 * j], CR32_EXP_T[3 * j + 1], CR32_EXP_T[3 * j + 2]);
    float3 y = tf_mul(t, cr32_exp_w(r));
    bool ok;
    return cr32_round(y, e, 0.0f, ok);
}

float cr32_exp_slow(float x, float kf, int j, int e)
{
    float3 r;
    cr32_exp_reduce(x, kf, r, true);
    return cr32_exp_tail_slow(r, j, e);
}

// e^r - 1 for r = hi + lo, |r| < 0.0055 (the fast path): r + r^2 (1/2 + t),
// t = r/6 + r^2/24 + ... in float
float2 cr32_exp_q(float2 r)
{
    float rh = r.x;
    float t = rh * (cr32_f(CR32_INV_FACT[9]) + rh * (cr32_f(CR32_INV_FACT[12]) + rh * (cr32_f(CR32_INV_FACT[15])
                                                                                       + rh * cr32_f(CR32_INV_FACT[18]))));
    return ff_add(r, ff_mul(ff_mul(r, r), two_sum32(0.5f, t)));
}

// M284's fast path, shared (M287): x = k ln2/256 + r, r as rh + rl with
// |r| <= ln2/512 (plus a little, for erfc's x^2 low part); k as a float
float2 cr32_exp256_reduce(float x, float kf)
{
    float a = x - kf * cr32_f(CR32_EXP256_C[0]);  // exact: C1 has 8 bits, |k| < 2^16
    float2 p2 = two_prod32(kf, cr32_f(CR32_EXP256_C[1]));
    float2 s = two_sum32(a, -p2.x);
    return two_sum32(s.x, (s.y - p2.y) - kf * cr32_f(CR32_EXP256_C[2]));
}

// 2^(j/256) e^r as a normalised hi + lo, within 2^-41.8 relative (emulated on
// a sample; M284): e^r = 1 + q, q = rh + (rl (1 + rh) + rh^2 (1/2 + rh/6 +
// rh^2/24)), the second part in float (under 2^-19), T = 2^(j/256) as hi +
// lo, T rh exact
float2 cr32_exp256_y(float2 r, int j)
{
    float rh = r.x;
    float p = rh * rh * (0.5f + rh * (0.166666672f + rh * 0.0416666679f));
    float ql = (r.y + r.y * rh) + p;
    float th = cr32_f(CR32_EXP256[2 * j]), tl = cr32_f(CR32_EXP256[2 * j + 1]);
    float2 ph = two_prod32(th, rh);
    float yh = th + ph.x;  // (|ph| < th: exact error below)
    return cr32_fast_two_sum(yh, (ph.x - (yh - th)) + (ph.y + (th * ql + (tl + tl * rh))));
}

float exp_cr32(float x)
{
    if (isnan(x)) return x + x;
    if (x > 88.72283172607421875f) return f32_inf();  // (0x42b17217: the largest x below MAX's rounding boundary)
    if (x < -103.972076416015625f) return 0.0f;     // (0xc2cff1b4: the smallest x rounding up to 2^-149)
    if (abs(x) < 2.98023223876953125e-8f) return 1.0f;  // |x| < 2^-25
    // Fast path (M284): x = k ln2/256 + r, |r| <= ln2/512, with r as rh + rl;
    // e^x = 2^(j/256 + e) (1 + q), q = rh + (rl (1 + rh) + rh^2 (1/2 + rh/6 + rh^2/24)),
    // the second part in float (under 2^-19), and T = 2^(j/256) as hi + lo.
    float kf = floor(x * cr32_f(CR32_EXP256_C[3]) + 0.5f);
    int k = int(kf);
    float2 y = cr32_exp256_y(cr32_exp256_reduce(x, kf), k & 255);
    int e = k >> 8;
    bool ok;
    float res = cr32_round(float3(y.x, y.y, 0.0f), e, 9.094947018e-13f, ok);  // 2^-40 (the subnormal case needs y normalised)
    if (ok) return res;
    // slow path, as before: x = k ln2/64 + r
    kf = floor(x * cr32_f(CR32_EXP_INV) + 0.5f);
    k = int(kf);
    return cr32_exp_slow(x, kf, k & 63, k >> 6);
}

// 2^x = 2^(k/64) 2^r, r = x - k/64 (exact), 2^r = e^(r ln 2)
float exp2_cr32(float x)
{
    if (isnan(x)) return x + x;
    if (x >= 128.0f) return f32_inf();
    if (x <= -150.0f) return 0.0f;  // (2^-150 is half of 2^-149: to even)
    if (abs(x) < 2.98023223876953125e-8f) return 1.0f;  // |x| < 2^-25
    float3 l = cr32_f3(CR32_LN2_T[0], CR32_LN2_T[1], CR32_LN2_T[2]);
    bool ok;
    {
        // fast path (M287): 2^(k/256) e^(r ln2), r = x - k/256 exact (|r| <= 2^-9)
        float kf = floor(x * 256.0f + 0.5f);
        int k = int(kf);
        float r = x - kf * 0.00390625f;
        if (r == 0.0f && (k & 255) == 0)  // 2^e, exact (normal or subnormal)
            return cr32_round(float3(1.0f, 0.0f, 0.0f), k >> 8, 0.0f, ok);
        float2 p = two_prod32(r, l.x);
        float2 y = cr32_exp256_y(cr32_fast_two_sum(p.x, p.y + r * l.y), k & 255);
        float res = cr32_round(float3(y.x, y.y, 0.0f), k >> 8, 9.094947018e-13f, ok);  // 2^-40
        if (ok) return res;
    }
    float kf = floor(x * 64.0f + 0.5f);
    int k = int(kf);
    int j = k & 63, e = k >> 6;
    float r = x - kf * 0.015625f;  // exact (|r| <= 1/128, a multiple of x's ulp)
    float2 p = two_prod32(r, l.x);
    float2 q = two_prod32(r, l.y);
    float3 rt = tf_add(float3(p.x, p.y, 0.0f), float3(q.x, q.y, r * l.z));
    return cr32_exp_tail_slow(rt, j, e);
}

// ---------------------------------------------------------------- ln x

// ln(1 + z) for z = hi + lo (exact), |z| < 2^-6 (fast: double-float, about
// 2^-47 relative to z; slow: triple-float)
float2 cr32_log1p_fast(float2 z)
{
    // ln(1 + z) = z + z^2 u, u = -1/2 + z/3 - z^2/4 + ...: 1/5 .. 1/10 in
    // float, 1/4 .. 1/2 in double-float
    float zh = z.x;
    float v = cr32_f(CR32_INV_K[12]) + zh * (-cr32_f(CR32_INV_K[15]) + zh * (cr32_f(CR32_INV_K[18]) + zh * (
                  -cr32_f(CR32_INV_K[21]) + zh * (cr32_f(CR32_INV_K[24]) - zh * cr32_f(CR32_INV_K[27])))));
    float2 w = ff_add(-cr32_inv_k(4).xy, ff_mul(z, float2(v, 0.0f)));
    w = ff_add(cr32_inv_k(3).xy, ff_mul(z, w));
    w = ff_add(float2(-0.5f, 0.0f), ff_mul(z, w));
    return ff_add(z, ff_mul(ff_mul(z, z), w));
}

float3 cr32_log1p_slow(float2 z)
{
    float zh = z.x;
    // 1/9 .. 1/14 in float, 1/5 .. 1/8 in double-float, 1/2 .. 1/4 in triple
    float v = 0.0f;
    [ForceUnroll]
    for (int k = 14; k >= 9; k--)
    {
        float c = cr32_f(CR32_INV_K[3 * k - 3]);
        v = ((k & 1) != 0 ? c : -c) + zh * v;
    }
    float2 w = float2(v, 0.0f);
    [ForceUnroll]
    for (int k = 8; k >= 5; k--)
    {
        float2 c = cr32_inv_k(k).xy;
        w = ff_add((k & 1) != 0 ? c : -c, ff_mul(z, w));
    }
    float3 zt = tf_of(z);
    float3 wt = tf_of(w);
    wt = tf_add(-cr32_inv_k(4), tf_mul(zt, wt));
    wt = tf_add(cr32_inv_k(3), tf_mul(zt, wt));
    wt = tf_add(float3(-0.5f, 0.0f, 0.0f), tf_mul(zt, wt));
    return tf_add(zt, tf_mul(tf_mul(zt, zt), wt));
}

// e ln 2 (|e| < 2^8): e ln2_1 exact (16 bits), the rest by exact products
float3 cr32_e_ln2(float ef)
{
    float a = ef * cr32_f(CR32_LN2[0]);
    float2 b = two_prod32(ef, cr32_f(CR32_LN2[1]));
    float2 c = two_prod32(ef, cr32_f(CR32_LN2[2]));
    float3 s = tf_add(float3(a, 0.0f, 0.0f), float3(b.x, b.y, 0.0f));
    return tf_add(s, float3(c.x, c.y, ef * cr32_f(CR32_LN2[3])));
}

// the rounding test for a result s = hi + lo within eps |s| (any magnitude)
float cr32_round_any(float2 s, float eps, out bool ok)
{
    float b = bit_cast<float>(bit_cast<uint>(s.x) & 0x7f800000u) * eps;  // 2^floor(log2 |hi|) eps
    float c = s.x + (s.y + b);
    ok = c == s.x + (s.y - b);
    return c;
}

// ln x for a finite x > 0, x != 1: a double-float (slow = false, about
// 2^-47 relative) or a triple-float (slow = true, about 2^-66)
float3 cr32_ln(float x, bool slow)
{
    uint u = bit_cast<uint>(x);
    int e = int(u >> 23);
    uint mant = u & 0x7fffffu;
    if (e == 0)  // subnormal: normalised on the bits
    {
        int shift = 23 - firstbithigh(mant);
        mant = (mant << uint(shift)) & 0x7fffffu;
        e = 1 - shift;
    }
    e -= 127;
    // m in [0.75, 1.5) (halved from [1.5, 2)), c ~ 1/m from the bin of m's
    // top 7 bits; ln x = e ln 2 - ln c + ln(1 + z), z = m c - 1 exact. In
    // the bins either side of 1, c = 1 and e = 0: ln x = ln(1 + z) alone,
    // accurate relative to itself, with no branch for x near 1 (M143).
    uint i = mant >> 16;
    float m = bit_cast<float>(mant | 0x3f800000u);
    if (i >= 64u)
    {
        m *= 0.5f;
        e += 1;
    }
    float c = cr32_f(CR32_LOG_T[4 * i]);
    float2 p = two_prod32(m, c);
    float2 z = two_sum32(p.x - 1.0f, p.y);  // (p.x - 1 exact: p.x is within 2^-7 of 1)
    float3 lt = cr32_f3(CR32_LOG_T[4 * i + 1], CR32_LOG_T[4 * i + 2], CR32_LOG_T[4 * i + 3]);
    float ef = float(e);
    if (slow)
        return tf_add(tf_add(cr32_e_ln2(ef), lt), cr32_log1p_slow(z));
    // e ln 2 as a double-float: two exact products (16-bit parts, |e| < 2^8)
    // and a rounded third
    float2 el = two_sum32(ef * cr32_f(CR32_LN2_16[0]), ef * cr32_f(CR32_LN2_16[1]));
    el = cr32_fast_two_sum(el.x, el.y + ef * cr32_f(CR32_LN2_16[2]));
    return tf_of(ff_add(ff_add(el, lt.xy), cr32_log1p_fast(z)));
}

// ln x (k = 0), log2 x (k = 1) or log10 x (k = 2): ln x times 1/ln 2 or
// 1/ln 10 (double-float on the fast path, triple-float on the slow one)
float cr32_log_k(float x, int k)
{
    uint u = bit_cast<uint>(x);
    if (u == 0x7f800000u || (u & 0x7fffffffu) > 0x7f800000u) return x + x;  // +inf, NaN
    if ((u & 0x7fffffffu) == 0u) return -f32_inf();
    if ((u >> 31) != 0u) return f32_nan();
    if (u == 0x3f800000u) return 0.0f;
    if (k == 1)  // log2 of a power of 2, exact
    {
        uint mant = u & 0x7fffffu;
        if (u >= 0x00800000u && mant == 0u) return float(int(u >> 23) - 127);
        if (u < 0x00800000u && (mant & (mant - 1u)) == 0u) return float(int(firstbithigh(mant)) - 149);
    }
    float3 kt = k == 1 ? cr32_f3(CR32_INV_LN2[0], CR32_INV_LN2[1], CR32_INV_LN2[2])
                       : cr32_f3(CR32_INV_LN10[0], CR32_INV_LN10[1], CR32_INV_LN10[2]);
    bool ok;
    float2 s = cr32_ln(x, false).xy;
    if (k != 0) s = ff_mul(s, kt.xy);
    float res = cr32_round_any(s, 2.273736754e-13f, ok);  // 2^-42
    if (ok) return res;
    float3 st = cr32_ln(x, true);
    if (k != 0) st = tf_mul(st, kt);
    return cr32_round3(st.x, st.y, st.z);
}

float log_cr32(float x) { return cr32_log_k(x, 0); }
float log2_cr32(float x) { return cr32_log_k(x, 1); }
float log10_cr32(float x) { return cr32_log_k(x, 2); }

// ln(1 + x): 1 + x = a + b exactly (two-sum), ln(a + b) = ln a + ln(1 + d),
// d = b / a (|d| <= 2^-24) as a double-float, ln(1 + d) = d - d^2/2 (to 2^-72
// for |x| >= 2^-6, and 2^-49 relative to the result below that, where ln a
// is ln(1 + z) on the exact z = a - 1). The slow path takes the series on x
// itself for |x| < 2^-6. One fast path for every x: no divergence.
float log1p_cr32(float x)
{
    if (isnan(x)) return x + x;
    if (x == -1.0f) return -f32_inf();
    if (x < -1.0f) return f32_nan();
    if (x == f32_inf()) return x;
    if (abs(x) < 2.98023223876953125e-8f) return x;  // |x| < 2^-25: x - x^2/2 rounds to x
    bool ok;
    float2 a = two_sum32(1.0f, x);
    float q = a.y / a.x;
    float q2 = 0.0f;  // (for a > 2^60, |d| < 2^-60: its float is plenty, and Dekker's split would overflow)
    if (a.x < 1.152921504606846976e18f)
    {
        float2 pq = two_prod32(q, a.x);
        q2 = ((a.y - pq.x) - pq.y) / a.x;  // (a.y - pq.x exact: pq.x is within an ulp of a.y)
    }
    float2 d = cr32_fast_two_sum(q, q2 - 0.5f * q * q);
    float res = cr32_round_any(ff_add(cr32_ln(a.x, false).xy, d), 2.273736754e-13f, ok);
    if (ok) return res;
    // the slow path: for |x| < 2^-6 the series on x itself (d - d^2/2 is not
    // enough there relative to the result)
    float3 st = abs(x) < 0.015625f ? cr32_log1p_slow(float2(x, 0.0f))
                                   : tf_add(cr32_ln(a.x, true), float3(d.x, d.y, 0.0f));
    return cr32_round3(st.x, st.y, st.z);
}

// e^x - 1 for |x| < 2^-5 in triple-float (the slow path): x + x^2 w,
// w = 1/2 + x/6 + ...: 1/9!..1/11! in float, 1/5!..1/8! double, the rest triple
float3 cr32_expm1_slow(float x)
{
    float v = cr32_f(CR32_INV_FACT[27]) + x * (cr32_f(CR32_INV_FACT[30]) + x * cr32_f(CR32_INV_FACT[33]));
    float2 xx = float2(x, 0.0f);
    float2 w = float2(v, 0.0f);
    [ForceUnroll]
    for (int k = 8; k >= 5; k--)
        w = ff_add(cr32_inv_fact(k).xy, ff_mul(xx, w));
    float3 xt = float3(x, 0.0f, 0.0f);
    float3 wt = tf_of(w);
    [ForceUnroll]
    for (int k = 4; k >= 2; k--)
        wt = tf_add(cr32_inv_fact(k), tf_mul(xt, wt));
    return tf_add(xt, tf_mul(tf_of(two_prod32(x, x)), wt));
}

// e^r - 1 for r = hi + lo, |r| < 0.0055, about 2^-48 relative to itself:
// r + r^2 w, w = 1/2 + r/6 + r^2 v, with r/6 as a double-float (exp's q
// rounds r/6 to a float, about 2^-41 relative to e^r - 1 for |r| near 0.0054:
// fine for e^r, not for e^x - 1 as small as r)
float2 cr32_expm1_q(float2 r)
{
    float rh = r.x;
    float v = cr32_f(CR32_INV_FACT[12]) + rh * (cr32_f(CR32_INV_FACT[15]) + rh * (cr32_f(CR32_INV_FACT[18])
                                                                               + rh * cr32_f(CR32_INV_FACT[21])));
    float2 s6 = two_prod32(rh, cr32_f(CR32_INV_FACT[9]));
    float2 w = two_sum32(0.5f, s6.x);
    w = cr32_fast_two_sum(w.x, w.y + (s6.y + (rh * cr32_f(CR32_INV_FACT[10]) + (rh * rh) * v)));
    return ff_add(r, ff_mul(ff_mul(r, r), w));
}

// e^x - 1: x = k ln2/64 + r as for exp, e^x - 1 = 2^e (T (1 + q) - 2^-e),
// T = 2^(j/64): T - 2^-e by a two-sum (exact), so the cancellation for x
// near 0 loses nothing (for k = 0 the result is q itself). One fast path for
// every x; the slow path takes the series on x for |x| < 2^-5.
float expm1_cr32(float x)
{
    if (isnan(x)) return x + x;
    if (x > 88.72283172607421875f) return f32_inf();  // (as exp: the -1 cannot move it)
    if (x < -17.5f) return -1.0f;                       // e^x < 2^-25: -1 + e^x rounds to -1
    if (abs(x) < 2.98023223876953125e-8f) return x;    // |x| < 2^-25: x + x^2/2 rounds to x
    bool ok;
    float kf = floor(x * cr32_f(CR32_EXP_INV) + 0.5f);
    int k = int(kf);
    int j = k & 63, e = k >> 6;  // e in [-26, 128]
    // 2^-e (0 for e > 126, where it is below 2^-126 of the rest: harmless)
    float sub = e <= 126 ? bit_cast<float>(uint(127 - e) << 23) : 0.0f;
    // 2^e as two factors, each a normal float (e up to 128)
    float p1 = bit_cast<float>(uint(127 + e / 2) << 23), p2 = bit_cast<float>(uint(127 + e - e / 2) << 23);
    float3 tt = cr32_f3(CR32_EXP_T[3 * j], CR32_EXP_T[3 * j + 1], CR32_EXP_T[3 * j + 2]);
    float3 unused;
    float2 q = cr32_expm1_q(cr32_exp_reduce(x, kf, unused, false));
    float2 d = ff_add(ff_add(two_sum32(tt.x, -sub), tt.yz), ff_mul(tt.xy, q));
    float res = cr32_round_any(d, 2.273736754e-13f, ok);
    if (ok) return (res * p1) * p2;  // (exact: the result is normal)
    // the slow path: for |x| < 2^-5 the series on x itself (T e^r - 1 in
    // triple-float is not accurate enough relative to a small result)
    if (abs(x) < 0.03125f)
    {
        float3 st = cr32_expm1_slow(x);
        return cr32_round3(st.x, st.y, st.z);
    }
    float3 rt;
    cr32_exp_reduce(x, kf, rt, true);
    float3 st = tf_add(tf_mul(tt, cr32_exp_w(rt)), float3(-sub, 0.0f, 0.0f));
    return (cr32_round3(st.x, st.y, st.z) * p1) * p2;
}

// ---------------------------------------------------------------- sinh, cosh, tanh

// a / b for double-floats, b > 0, about 2^-45 relative: a.x / b.x from the
// GPU's reciprocal (Vulkan allows 2.5 ulp, so a few ulps off), corrected by
// its residual, then a second term from the residual left (a.x - p.x is
// exact: p.x is within a few ulps of a.x). One division, not three.
float2 ff_div(float2 a, float2 b)
{
    float rb = 1.0f / b.x;
    float q = a.x * rb;
    float2 p = two_prod32(q, b.x);
    q += ((((a.x - p.x) - p.y) + a.y) - q * b.y) * rb;
    p = two_prod32(q, b.x);
    float r = (((a.x - p.x) - p.y) + a.y) - q * b.y;
    return cr32_fast_two_sum(q, r * rb);
}

// a / b for triple-floats, b > 0, about 2^-66 relative: four quotient terms,
// each from the exact-enough residual of the ones before
float3 tf_div(float3 a, float3 b)
{
    float q0 = a.x / b.x;
    float3 r = tf_add(a, -tf_mul(float3(q0, 0.0f, 0.0f), b));
    float q1 = r.x / b.x;
    r = tf_add(r, -tf_mul(float3(q1, 0.0f, 0.0f), b));
    float q2 = r.x / b.x;
    r = tf_add(r, -tf_mul(float3(q2, 0.0f, 0.0f), b));
    return tf_add(tf_renorm(q0, q1, q2), float3(r.x / b.x, 0.0f, 0.0f));
}

// e^x - 1 for 2^-12 <= x <= 20 as a double-float, about 2^-47 relative:
// expm1's fast path, 2^e (T (1 + q) - 2^-e), with the scaling by 2^e (e <= 28)
// done before rounding
float2 cr32_expm1_ff(float x)
{
    float kf = floor(x * cr32_f(CR32_EXP_INV) + 0.5f);
    int k = int(kf);
    int j = k & 63, e = k >> 6;
    float sub = bit_cast<float>(uint(127 - e) << 23), s = bit_cast<float>(uint(127 + e) << 23);
    float3 tt = cr32_f3(CR32_EXP_T[3 * j], CR32_EXP_T[3 * j + 1], CR32_EXP_T[3 * j + 2]);
    float3 unused;
    float2 q = cr32_expm1_q(cr32_exp_reduce(x, kf, unused, false));
    float2 d = ff_add(ff_add(two_sum32(tt.x, -sub), tt.yz), ff_mul(tt.xy, q));
    return d * s;
}

// the same as a triple-float, about 2^-60 relative (the series on x for
// x < 2^-5, where T e^r - 1 cancels)
float3 cr32_expm1_tf(float x)
{
    if (x < 0.03125f) return cr32_expm1_slow(x);
    float kf = floor(x * cr32_f(CR32_EXP_INV) + 0.5f);
    int k = int(kf);
    int j = k & 63, e = k >> 6;
    float sub = bit_cast<float>(uint(127 - e) << 23), s = bit_cast<float>(uint(127 + e) << 23);
    float3 tt = cr32_f3(CR32_EXP_T[3 * j], CR32_EXP_T[3 * j + 1], CR32_EXP_T[3 * j + 2]);
    float3 rt;
    cr32_exp_reduce(x, kf, rt, true);
    return tf_add(tf_mul(tt, cr32_exp_w(rt)), float3(-sub, 0.0f, 0.0f)) * s;
}

// (e^a + sgn e^-a) / 2 for 17.5 < a <= 89.5: e^a / 2 by exp's paths, with
// e^a 2^-e = y. e^-a / 2 is under 2^-50 of e^a / 2, inside the fast path's
// rounding test; the slow path adds it, as sgn / (y 2^2e) next to y, since a
// value of e^a / 2 within 2^-50 of a rounding boundary is not ruled out.
float cr32_exp_half(float a, float sgn)
{
    bool ok;
    {
        // fast path on M284's (M287)
        float kf = floor(a * cr32_f(CR32_EXP256_C[3]) + 0.5f);
        int k = int(kf);
        float2 y = cr32_exp256_y(cr32_exp256_reduce(a, kf), k & 255);
        float res = cr32_round(float3(y.x, y.y, 0.0f), (k >> 8) - 1, 9.094947018e-13f, ok);  // 2^-40
        if (ok) return res;
    }
    float kf = floor(a * cr32_f(CR32_EXP_INV) + 0.5f);
    int k = int(kf);
    int j = k & 63, e = k >> 6;  // e in [25, 129]
    float3 rt;
    cr32_exp_reduce(a, kf, rt, true);
    float3 t = cr32_f3(CR32_EXP_T[3 * j], CR32_EXP_T[3 * j + 1], CR32_EXP_T[3 * j + 2]);
    float3 y = tf_mul(t, cr32_exp_w(rt));
    if (e <= 60)  // (beyond, 2^-2e is far below the triple's precision)
        y = tf_add(y, float3(sgn * (1.0f / y.x) * bit_cast<float>(uint(127 - 2 * e) << 23), 0.0f, 0.0f));
    return cr32_round(y, e - 1, 0.0f, ok);
}

// sinh x = (u + u / (1 + u)) / 2, u = e^|x| - 1: every term positive, so no
// cancellation for small x. |x| < 2^-12 gives x (x^3/6 is under half an ulp),
// and |x| > 17.5 goes to cr32_exp_half. One fast path below 17.5; the slow
// path redoes it in triple-float.
float sinh_cr32(float x)
{
    float a = abs(x);
    if (isnan(x)) return x + x;
    if (a < 2.44140625e-4f) return x;  // |x| < 2^-12
    float r;
    if (a > 89.5f) r = f32_inf();
    else if (a > 17.5f) r = cr32_exp_half(a, -1.0f);
    else
    {
        float2 u = cr32_expm1_ff(a);
        float2 s = ff_add(u, ff_div(u, ff_add(float2(1.0f, 0.0f), u)));
        bool ok;
        r = cr32_round_any(s * 0.5f, 2.273736754e-13f, ok);  // 2^-42
        if (!ok)
        {
            float3 ut = cr32_expm1_tf(a);
            float3 st = tf_add(ut, tf_div(ut, tf_add(float3(1.0f, 0.0f, 0.0f), ut))) * 0.5f;
            r = cr32_round3(st.x, st.y, st.z);
        }
    }
    return x < 0.0f ? -r : r;
}

// cosh x = (w + 1/w) / 2, w = e^|x| = 1 + u; |x| < 2^-12 gives 1 (x^2/2 is
// under half an ulp of 1)
float cosh_cr32(float x)
{
    float a = abs(x);
    if (isnan(x)) return x + x;
    if (a < 2.44140625e-4f) return 1.0f;  // |x| < 2^-12
    if (a > 89.5f) return f32_inf();
    if (a > 17.5f) return cr32_exp_half(a, 1.0f);
    float2 w = ff_add(float2(1.0f, 0.0f), cr32_expm1_ff(a));
    float2 s = ff_add(w, ff_div(float2(1.0f, 0.0f), w));
    bool ok;
    float r = cr32_round_any(s * 0.5f, 2.273736754e-13f, ok);  // 2^-42
    if (ok) return r;
    float3 wt = tf_add(float3(1.0f, 0.0f, 0.0f), cr32_expm1_tf(a));
    float3 st = tf_add(wt, tf_div(float3(1.0f, 0.0f, 0.0f), wt)) * 0.5f;
    return cr32_round3(st.x, st.y, st.z);
}

// a / b for double-floats, b > 0, about 2^-42 relative: ff_div with one
// correction (tanh's fast path, M211)
float2 ff_div1(float2 a, float2 b)
{
    float rb = 1.0f / b.x;
    float q = a.x * rb;
    float2 p = two_prod32(q, b.x);
    float r = (((a.x - p.x) - p.y) + a.y) - q * b.y;  // (a.x - p.x is exact)
    return cr32_fast_two_sum(q, r * rb);
}

// e^x - 1 for 2^-11 <= x <= 18.2 as a double-float, about 2^-41.5 relative:
// cr32_expm1_ff with exp's q (r/6 rounded to a float) in place of expm1's
// (tanh's fast path, M211)
float2 cr32_tanh_u(float x)
{
    float kf = floor(x * cr32_f(CR32_EXP_INV) + 0.5f);
    int k = int(kf);
    int j = k & 63, e = k >> 6;
    float sub = bit_cast<float>(uint(127 - e) << 23), s = bit_cast<float>(uint(127 + e) << 23);
    float3 tt = cr32_f3(CR32_EXP_T[3 * j], CR32_EXP_T[3 * j + 1], CR32_EXP_T[3 * j + 2]);
    float3 unused;
    float2 q = cr32_exp_q(cr32_exp_reduce(x, kf, unused, false));
    float2 d = ff_add(ff_add(two_sum32(tt.x, -sub), tt.yz), ff_mul(tt.xy, q));
    return d * s;
}

// tanh x = u / (u + 2), u = e^2|x| - 1; |x| < 2^-12 gives x (x^3/3 is under
// half an ulp), |x| >= 9.1 gives 1 (1 - tanh x < 2^-25 from 9.0109). The
// fast path is within about 2^-40.3 (u to 2^-41.5, the division to 2^-42
// with a reciprocal 2.5 ulps off), so its rounding test is 2^-39 (M211); the
// slow path is triple-float.
float tanh_cr32(float x)
{
    float a = abs(x);
    if (isnan(x)) return x + x;
    if (a < 2.44140625e-4f) return x;  // |x| < 2^-12
    float r = 1.0f;
    if (a < 9.1f)
    {
        float2 u = cr32_tanh_u(a + a);
        bool ok;
        r = cr32_round_any(ff_div1(u, ff_add(float2(2.0f, 0.0f), u)), 1.818989404e-12f, ok);  // 2^-39
        if (!ok)
        {
            float3 ut = cr32_expm1_tf(a + a);
            float3 st = tf_div(ut, tf_add(float3(2.0f, 0.0f, 0.0f), ut));
            r = cr32_round3(st.x, st.y, st.z);
        }
    }
    return x < 0.0f ? -r : r;
}

// ---------------------------------------------------------------- asinh, acosh, atanh

// sqrt(w) for a double-float w > 0, about 2^-47 relative: w.x times the
// GPU's 1/sqrt (Vulkan allows 2 ulps), then two Newton steps on exact
// residuals (w.x - p.x is exact: p = s^2 is within a factor of 2 of w.x),
// multiplying by that 1/sqrt halved rather than dividing by 2s
float2 ff_sqrt(float2 w)
{
    float r = rsqrt(w.x);
    float h = 0.5f * r;
    float s = w.x * r;
    float2 p = two_prod32(s, s);
    s += (((w.x - p.x) - p.y) + w.y) * h;
    p = two_prod32(s, s);
    return cr32_fast_two_sum(s, (((w.x - p.x) - p.y) + w.y) * h);
}

// sqrt(w) for a double-float w > 0, about 2^-43 relative: ff_sqrt with one
// Newton step (the GPU's 1/sqrt within 2 ulps leaves s and the halved 1/sqrt
// about 2^-22 off each; the step on the exact residual leaves about their
// product)
float2 ff_sqrt1(float2 w)
{
    float r = rsqrt(w.x);
    float s = w.x * r;
    float2 p = two_prod32(s, s);
    return cr32_fast_two_sum(s, (((w.x - p.x) - p.y) + w.y) * (0.5f * r));
}

// sqrt(w) for a triple-float w > 0, about 2^-66: one more step, on the
// residual in triple-float
float3 tf_sqrt(float3 w)
{
    float2 s = ff_sqrt(w.xy);
    float3 st = tf_of(s);
    float3 r = tf_add(w, -tf_mul(st, st));
    return tf_add(st, float3(r.x / (s.x + s.x), 0.0f, 0.0f));
}

// ln(s + r) for a float s > 1 and a double-float r, |r| <= ulp(s): ln s +
// ln(1 + d), d = r / s (|d| <= 2^-23) as a double-float from one reciprocal
// and a correction on the exact residual, ln(1 + d) = d - d^2/2 (d^3/3 is
// under 2^-70, against a result of at least 2^-13): about 2^-46 relative
float2 cr32_ln_pair(float s, float2 r)
{
    float rs = 1.0f / s;
    float q = r.x * rs;
    float2 pq = two_prod32(q, s);
    float q2 = (((r.x - pq.x) - pq.y) + r.y) * rs;  // (r.x - pq.x exact: pq.x is within a few ulps of r.x)
    return ff_add(cr32_ln(s, false).xy, cr32_fast_two_sum(q, q2 - 0.5f * q * q));
}

// ln(1 + z) for a double-float z >= 2^-13 (|z.y| <= ulp(z.x) / 2): 1 + z =
// s + r, s = 1 + z.x rounded, r its rounding error plus z.y (exact). As
// log1p_cr32 with z exact.
float2 cr32_ln1p_ff(float2 z)
{
    float2 s = two_sum32(1.0f, z.x);
    return cr32_ln_pair(s.x, two_sum32(s.y, z.y));
}

// the same for a triple-float z, about 2^-65: d - d^2/2 + d^3/3 (d^4/4 is
// under 2^-92)
float3 cr32_ln1p_tf(float3 z)
{
    float2 s = two_sum32(1.0f, z.x);
    float3 d = tf_div(tf_renorm(s.y, z.y, z.z), float3(s.x, 0.0f, 0.0f));
    float2 d2 = ff_mul(d.xy, d.xy);
    float3 c = tf_of(ff_add(d2 * -0.5f, float2(d.x * d2.x * 0.3333333433f, 0.0f)));
    return tf_add(cr32_ln(s.x, true), tf_add(d, c));
}

// asinh (kind 0), acosh (1) or atanh (2), correctly rounded. Each is
// ln(1 + z), atanh's halved, for a positive z formed in double-float on the
// fast path (about 2^-44 in all) and in triple-float on the slow one:
//   asinh a = ln(1 + z), z = a + a^2 / (1 + sqrt(1 + a^2)), a = |x|
//   acosh x = ln(1 + z), z = t + sqrt(t (t + 2)), t = x - 1 (exact below 2^24)
//   atanh a = ln(1 + z) / 2, z = 2a / (1 - a) (1 - a exact as a pair)
// Every term is positive: no cancellation, and z's relative error carries
// over to ln(1 + z) no larger. asinh and atanh of |x| < 2^-12 are x (a^3/6
// and a^3/3 are under half an ulp); acosh's smallest result is 2^-11
// (x = 1 + 2^-23). asinh and acosh of a >= 2^12 are ln a + ln 2 + 1/(4a^2)
// - 3/(32a^4) and ln a + ln 2 - 1/(4a^2) - 3/(32a^4) (the next term is
// under 2^-75). One call site for the three (M175).
float ahyp_cr32(float x, int kind)
{
    float a = abs(x);
    if (isnan(x)) return x + x;
    if (kind == 1)
    {
        if (x < 1.0f) return f32_nan();
        if (x == 1.0f) return 0.0f;
    }
    else if (a < 2.44140625e-4f) return x;  // |x| < 2^-12
    if (kind == 2 && a >= 1.0f) return a == 1.0f ? (x > 0.0f ? f32_inf() : -f32_inf()) : f32_nan();
    if (a == f32_inf()) return x;
    float r;
    bool ok;
    if (a >= 4096.0f)  // asinh, acosh of a >= 2^12
    {
        float sg = kind == 0 ? 1.0f : -1.0f;
        float i = 1.0f / a;
        float2 s = ff_add(cr32_ln(a, false).xy, cr32_e_ln2(1.0f).xy);
        r = cr32_round_any(ff_add(s, float2(sg * 0.25f * i * i, 0.0f)), 4.547473509e-13f, ok);  // 2^-41
        if (!ok)
        {
            float3 c = float3(0.0f, 0.0f, 0.0f);  // (for a >= 2^40, 1/(4a^2) < 2^-82: none)
            if (a < 1.099511627776e12f)  // (and ff_div's products would overflow near the largest float)
            {
                float2 inv = ff_div(float2(1.0f, 0.0f), float2(a, 0.0f));
                float2 i2 = ff_mul(inv, inv) * 0.25f;  // 1/(4a^2)
                c = tf_of(ff_add(i2 * sg, float2(-1.5f * i2.x * i2.x, 0.0f)));
            }
            float3 st = tf_add(tf_add(cr32_ln(a, true), cr32_e_ln2(1.0f)), c);
            r = cr32_round3(st.x, st.y, st.z);
        }
    }
    else
    {
        float2 one = float2(1.0f, 0.0f);
        float2 s;
        if (kind == 0)
        {
            // (one formula for every a: a branch to ln(a + sqrt(1 + a^2)) for
            // a >= 1/2, without the division, took 45% longer on the HD 530,
            // whose SIMD lanes then run both sides)
            float2 a2 = two_prod32(a, a);
            s = cr32_ln1p_ff(ff_add(float2(a, 0.0f), ff_div(a2, ff_add(one, ff_sqrt(ff_add(one, a2))))));
        }
        else if (kind == 1)
        {
            float2 t = float2(x - 1.0f, 0.0f);
            s = cr32_ln1p_ff(ff_add(t, ff_sqrt(ff_mul(t, ff_add(t, float2(2.0f, 0.0f))))));
        }
        else
            s = cr32_ln1p_ff(ff_div(float2(a + a, 0.0f), two_sum32(1.0f, -a)));
        if (kind == 2) s *= 0.5f;
        r = cr32_round_any(s, 4.547473509e-13f, ok);  // 2^-41
        if (!ok)
        {
            float3 one3 = float3(1.0f, 0.0f, 0.0f);
            float3 zt;
            if (kind == 0)
            {
                float3 a2 = tf_of(two_prod32(a, a));
                zt = tf_add(float3(a, 0.0f, 0.0f), tf_div(a2, tf_add(one3, tf_sqrt(tf_add(one3, a2)))));
            }
            else if (kind == 1)
            {
                float3 t = float3(x - 1.0f, 0.0f, 0.0f);
                zt = tf_add(t, tf_sqrt(tf_mul(t, tf_add(t, float3(2.0f, 0.0f, 0.0f)))));
            }
            else
                zt = tf_div(float3(a + a, 0.0f, 0.0f), tf_of(two_sum32(1.0f, -a)));
            float3 st = cr32_ln1p_tf(zt);
            if (kind == 2) st *= 0.5f;
            r = cr32_round3(st.x, st.y, st.z);
        }
    }
    return kind != 1 && x < 0.0f ? -r : r;
}

// For the erf series' fast path (M285): y t for a float t, and a + b
// without the exact sum of the low parts (Dekker's add: its error is about
// 2^-47 of |a| + |b|, against ff_add's 2^-47 of |a + b|; in the series each
// step's sum is dominated by the coefficient or damped by later powers of t)
float2 ff_mul_f(float2 a, float b)
{
    float2 p = two_prod32(a.x, b);
    return cr32_fast_two_sum(p.x, p.y + a.y * b);
}
float2 ff_add_fast(float2 a, float2 b)
{
    float2 s = two_sum32(a.x, b.x);
    return cr32_fast_two_sum(s.x, s.y + (a.y + b.y));
}

// ---------------------------------------------------------------- erf

// erf a for 0 <= a <= 3.9192 by its Taylor series at c = i/8, the nearest
// (|t| = |a - c| <= 1/16, t exact): the terms fall by about 2^-7 a degree
// (M149). Fast path: f_10..f_6 in float, f_5..f_0 in double-float (inside
// the rounding test's 2^-42); slow path: f_15..f_11 in float, f_10..f_6
// double-float, f_5..f_0 triple-float (about 2^-70). CR32_ERF holds each
// i's coefficients (33 floats: triples for k <= 5, pairs for 6..10, floats
// for 11..15); the fast path reads CR32_ERF4 instead (M285).
float erf_cr32(float x)
{
    if (isnan(x)) return x + x;
    float a = abs(x);
    float r;
    bool ok;
    if (a > 3.919205665588379f)  // (0x407ad444: the largest a with erf a below 1 - 2^-25)
        r = 1.0f;
    else if (a < 1.220703125e-4f)  // a < 2^-13: (2/sqrt(pi)) a (1 - a^2/3), the next term under 2^-54
    {
        if (a == 0.0f) return x;
        // a = m 2^e, m in [1, 2) (subnormal a scaled by 2^24 first, exactly)
        bool sub = a < 1.17549435e-38f;
        uint ab = bit_cast<uint>(sub ? a * 16777216.0f : a);
        int e = int(ab >> 23) - 127 - (sub ? 24 : 0);
        float m = bit_cast<float>((ab & 0x007fffffu) | 0x3f800000u);
        float a2 = a * a;  // (under 2^-26; 0 for the smallest a, where it no longer matters)
        float2 y = ff_mul(ff_mul(cr32_f2(CR32_ERF[3], CR32_ERF[4]), float2(m, 0.0f)), two_sum32(1.0f, -a2 * 0.333333343f));
        r = cr32_round(float3(y.x, y.y, 0.0f), e, 2.273736754e-13f, ok);  // 2^-42
        if (!ok)
        {
            float3 q = tf_mul(tf_of(two_prod32(a, a)), cr32_inv_k(3));  // a^2 / 3
            float3 w = tf_add(tf_add(float3(1.0f, 0.0f, 0.0f), -q), float3((a2 * a2) * 0.100000001f, 0.0f, 0.0f));
            float3 yt = tf_mul(tf_mul(cr32_f3(CR32_ERF[3], CR32_ERF[4], CR32_ERF[5]), float3(m, 0.0f, 0.0f)), w);
            r = cr32_round(yt, e, 0.0f, ok);
        }
    }
    else
    {
        // the nearest i/8, so |t| <= 1/16 and t is exact: from a 16 (exact),
        // not round(a 8), whose + 0.5 rounds a just under 1/16 up to i = 1
        int i = (int(a * 16.0f) + 1) >> 1;
        float t = a - float(i) * 0.125f;
        int b = 33 * i;  // k <= 5 at b + 3k, 6..10 at b + 18 + 2(k - 6), 11..15 at b + 28 + k - 11
        float2 y = cr32_erf_series(i, t);
        r = cr32_round_any(y, 2.273736754e-13f, ok);  // 2^-42
        if (!ok)
        {
            float pt = cr32_f(CR32_ERF[b + 32]);
            [ForceUnroll]
            for (int k = 14; k >= 11; k--)
                pt = cr32_f(CR32_ERF[b + 28 + k - 11]) + t * pt;
            float2 d = float2(pt, 0.0f);
            [ForceUnroll]
            for (int k = 10; k >= 6; k--)
                d = ff_add(cr32_f2(CR32_ERF[b + 18 + 2 * (k - 6)], CR32_ERF[b + 19 + 2 * (k - 6)]), ff_mul(d, float2(t, 0.0f)));
            float3 yt = tf_of(d);
            [ForceUnroll]
            for (int k = 5; k >= 0; k--)
                yt = tf_add(cr32_f3(CR32_ERF[b + 3 * k], CR32_ERF[b + 3 * k + 1], CR32_ERF[b + 3 * k + 2]),
                            tf_mul(yt, float3(t, 0.0f, 0.0f)));
            r = cr32_round3(yt.x, yt.y, yt.z);
        }
    }
    return x < 0.0f ? -r : r;
}

// ---------------------------------------------------------------- erfc

// Taylor series at a row in t, |t| <= 1/16. Fast (cr32_erf_series): row
// `row` of CR32_ERF4 (5 uint4: f_0..f_5 as hi, lo pairs, f_6..f_10 as
// floats, 3 zeros; M285), f_10..f_6 in float, f_5..f_0 in double-float
// (inside the rounding test's 2^-42); slow (cr32_erf_series3): row b of
// CR32_ERF (33 floats: f_0..f_5 as triples, f_6..f_10 as pairs, f_11..f_15
// as floats), f_15..f_11 in float, f_10..f_6 double-float, f_5..f_0
// triple-float (about 2^-70).
float2 cr32_erf_series(int row, float t)
{
    // the row's fast-path coefficients as 5 vector loads (CR32_ERF4, M285)
    uint4 c0 = CR32_ERF4[5 * row], c1 = CR32_ERF4[5 * row + 1], c2 = CR32_ERF4[5 * row + 2];
    uint4 c3 = CR32_ERF4[5 * row + 3], c4 = CR32_ERF4[5 * row + 4];
    float p = cr32_f(c4.x);
    p = cr32_f(c3.w) + t * p;
    p = cr32_f(c3.z) + t * p;
    p = cr32_f(c3.y) + t * p;
    p = cr32_f(c3.x) + t * p;
    float2 y = float2(p, 0.0f);
    y = ff_add_fast(cr32_f2(c2.z, c2.w), ff_mul_f(y, t));
    y = ff_add_fast(cr32_f2(c2.x, c2.y), ff_mul_f(y, t));
    y = ff_add_fast(cr32_f2(c1.z, c1.w), ff_mul_f(y, t));
    y = ff_add_fast(cr32_f2(c1.x, c1.y), ff_mul_f(y, t));
    y = ff_add_fast(cr32_f2(c0.z, c0.w), ff_mul_f(y, t));
    return ff_add_fast(cr32_f2(c0.x, c0.y), ff_mul_f(y, t));
}

float3 cr32_erf_series3(int b, float t)
{
    float pt = cr32_f(CR32_ERF[b + 32]);
    [ForceUnroll]
    for (int k = 14; k >= 11; k--)
        pt = cr32_f(CR32_ERF[b + 28 + k - 11]) + t * pt;
    float2 d = float2(pt, 0.0f);
    [ForceUnroll]
    for (int k = 10; k >= 6; k--)
        d = ff_add(cr32_f2(CR32_ERF[b + 18 + 2 * (k - 6)], CR32_ERF[b + 19 + 2 * (k - 6)]), ff_mul(d, float2(t, 0.0f)));
    float3 yt = tf_of(d);
    [ForceUnroll]
    for (int k = 5; k >= 0; k--)
        yt = tf_add(cr32_f3(CR32_ERF[b + 3 * k], CR32_ERF[b + 3 * k + 1], CR32_ERF[b + 3 * k + 2]),
                    tf_mul(yt, float3(t, 0.0f, 0.0f)));
    return yt;
}

// y 2^e as y' 2^e' with y'.x in [1, 2) (y.x > 0, normal), exactly
float3 cr32_norm(float3 y, inout int e)
{
    int ex = int(bit_cast<uint>(y.x) >> 23) - 127;
    e += ex;
    return y * bit_cast<float>(uint(127 - ex) << 23);
}

// erfc x (M209), apart from erf so that erf and gelu keep their speed (one
// body for both cost them 5 and 11 %). For a = |x|:
// - x > 10.054194: 0; x < -3.8325067: 2;
// - x <= 1/2: 1 -+ erf a, erf a by erf's series (rows 0..31): at least
//   0.4795, so nothing cancels;
// - x > 1/2: e^(-x^2) erfcx(x), erfcx = e^(x^2) erfc by its Taylor series at
//   the nearest i/8 (rows 32..108), e^(-x^2) as exp_cr32's 2^(j/64 + e) e^r
//   from x^2 exactly (hi + lo): no cancellation, and the result's exponent
//   (down to the subnormals) is e's.
float erfc_cr32(float x)
{
    if (isnan(x)) return x + x;
    if (x > 10.054194450378418f) return 0.0f;  // (0x4120ddfb: the largest x with erfc x >= 2^-150)
    if (x < -3.8325066566467285f) return 2.0f;  // (0xc07547ca: below, 2 - erfc x = erfc a < 2^-24)
    float a = abs(x);
    bool big = x > 0.5f;
    // the nearest i/8, so |t| <= 1/16 and t is exact (as in erf_cr32)
    int i = (int(a * 16.0f) + 1) >> 1;
    float t = a - float(i) * 0.125f;
    int b = 33 * (big ? i + 28 : i);
    float2 y = cr32_erf_series(big ? i + 28 : i, t);
    int e = 0;
    if (big)
    {
        // e^(-x^2) = 2^(j/256 + e) e^r, -x^2 = -(s.x + s.y) = k ln2/256 + r (M287:
        // M284's fast path; x^2 < 102, so |k| < 2^16)
        float2 s = two_prod32(x, x);
        float kf = floor(-s.x * cr32_f(CR32_EXP256_C[3]) + 0.5f);
        int k = int(kf);
        e = k >> 8;
        float2 r = cr32_exp256_reduce(-s.x, kf);
        y = ff_mul(y, cr32_exp256_y(ff_add(r, float2(-s.y, 0.0f)), k & 255));
    }
    else
        y = ff_add(float2(1.0f, 0.0f), x < 0.0f ? y : -y);
    bool ok;
    // (2^-40 with e^(-x^2), as exp's fast path; 2^-42 without)
    float r = cr32_round(cr32_norm(float3(y.x, y.y, 0.0f), e), e, big ? 9.094947018e-13f : 2.273736754e-13f, ok);
    if (!ok)
    {
        float3 yt = cr32_erf_series3(b, t);
        e = 0;
        if (big)
        {
            float2 s = two_prod32(x, x);
            float kf = floor(-s.x * cr32_f(CR32_EXP_INV) + 0.5f);
            int k = int(kf);
            int j = k & 63;
            e = k >> 6;
            float ar = -s.x - kf * cr32_f(CR32_EXP_C[0]);
            float2 p2 = two_prod32(kf, cr32_f(CR32_EXP_C[1])), p3 = two_prod32(kf, cr32_f(CR32_EXP_C[2]));
            float3 rt = tf_add(float3(ar, 0.0f, 0.0f), float3(-p2.x, -p2.y, 0.0f));
            rt = tf_add(rt, float3(-p3.x, -p3.y, -(kf * cr32_f(CR32_EXP_C[3]))));
            rt = tf_add(rt, float3(-s.y, 0.0f, 0.0f));
            float3 tt = cr32_f3(CR32_EXP_T[3 * j], CR32_EXP_T[3 * j + 1], CR32_EXP_T[3 * j + 2]);
            yt = tf_mul(yt, tf_mul(tt, cr32_exp_w(rt)));
        }
        else
            yt = tf_add(float3(1.0f, 0.0f, 0.0f), x < 0.0f ? yt : -yt);
        r = cr32_round(cr32_norm(yt, e), e, 0.0f, ok);
    }
    return r;
}

// ---------------------------------------------------------------- sin, cos

// a + b as double-floats for |b.x| <= |a.x| (or a == 0): one two-sum fewer
// than ff_add, about 2^-47 relative while b does not cancel much of a
float2 ff_add_small(float2 a, float2 b)
{
    float2 s = cr32_fast_two_sum(a.x, b.x);
    return cr32_fast_two_sum(s.x, s.y + (a.y + b.y));
}

// |x| = j pi/64 + f pi/64 for a finite |x| >= 2^-12 (Payne-Hanek, M213):
// |x| 64/pi mod 128 in fixed point, from the 160 bits of 64/pi that x's
// exponent picks (those of weight 2^7 and over in the product are multiples
// of 128), as 128 bits with 121 after the point, exact but for the 64/pi bits
// left out (under 2^-120). j = the nearest integer (mod 128); f in [-1/2,
// 1/2] as three floats of 24 bits each (not renormalised; their sum is f to
// 2^-71 relative plus 2^-120, however close x comes to a multiple of
// pi/64). In 32-bit words: no 64-bit integers, which Mali GPUs lack.
float3 cr32_trig_reduce(float a, out int j)
{
    uint b = bit_cast<uint>(a);
    uint e = max(b >> 23, 115u);
    uint m = (b & 0x7fffffu) | 0x800000u;  // |x| = m 2^(e - 150)
    uint p = e - 92u, i = p >> 5, s = p & 31u;  // the window's first bit: weight 2^(156 - e)
    uint t0 = CR32_64PI[i], t1 = CR32_64PI[i + 1], t2 = CR32_64PI[i + 2];
    uint t3 = CR32_64PI[i + 3], t4 = CR32_64PI[i + 4], t5 = CR32_64PI[i + 5];
    uint w4 = s == 0u ? t0 : (t0 << s) | (t1 >> (32u - s));
    uint w3 = s == 0u ? t1 : (t1 << s) | (t2 >> (32u - s));
    uint w2 = s == 0u ? t2 : (t2 << s) | (t3 >> (32u - s));
    uint w1 = s == 0u ? t3 : (t3 << s) | (t4 >> (32u - s));
    uint w0 = s == 0u ? t4 : (t4 << s) | (t5 >> (32u - s));
    // R = floor(m W / 2^32) mod 2^128 (words r3..r0): |x| 64/pi = R 2^-121
    // mod 128, R's top 7 bits the integer part
    uint2 p0 = mul_wide32(m, w0), p1 = mul_wide32(m, w1), p2 = mul_wide32(m, w2), p3 = mul_wide32(m, w3);
    uint r0 = p1.x + p0.y;
    uint h = p1.y + (r0 < p0.y ? 1u : 0u);  // (m < 2^24: no overflow)
    uint r1 = p2.x + h;
    h = p2.y + (r1 < h ? 1u : 0u);
    uint r2 = p3.x + h;
    h = p3.y + (r2 < h ? 1u : 0u);
    uint r3 = m * w4 + h;
    // the nearest integer: a fraction F of 1/2 or more rounds up, leaving
    // f = -(2^121 - F) 2^-121 (~R + 1, mod 2^121)
    uint up = (r3 >> 24) & 1u;
    j = int(((r3 >> 25) + up) & 127u);
    uint mask = 0u - up;
    uint m0 = (r0 ^ mask) + up;
    uint c = m0 < up ? 1u : 0u;
    uint m1 = (r1 ^ mask) + c;
    c = m1 < c ? 1u : 0u;
    uint m2 = (r2 ^ mask) + c;
    c = m2 < c ? 1u : 0u;
    uint m3 = ((r3 ^ mask) + c) & 0x1ffffffu;  // |f| 2^121 = m3..m0 (<= 2^120)
    // normalised: whole words, then bits, to f's top bit at bit 127
    bool z3 = m3 == 0u, z2 = z3 && m2 == 0u;
    uint s3 = z2 ? m1 : z3 ? m2 : m3;
    uint s2 = z2 ? m0 : z3 ? m1 : m2;
    uint s1 = z2 ? 0u : z3 ? m0 : m1;
    uint s0 = z3 ? 0u : m0;
    uint sh = 31u - firstbithigh(s3 | 1u);
    uint u3 = sh == 0u ? s3 : (s3 << sh) | (s2 >> (32u - sh));
    uint u2 = sh == 0u ? s2 : (s2 << sh) | (s1 >> (32u - sh));
    uint u1 = sh == 0u ? s1 : (s1 << sh) | (s0 >> (32u - sh));
    int lz = (z2 ? 64 : z3 ? 32 : 0) + int(sh);
    // f = u 2^(-121 - lz): its bits 127..104, 103..80 and 79..56, exact as
    // floats, times 2^(-17 - lz), 2^(-41 - lz) and 2^(-65 - lz)
    float sc = bit_cast<float>(uint(110 - lz) << 23);
    sc = up != 0u ? -sc : sc;
    float c0 = float(u3 >> 8) * sc;
    float c1 = float(((u3 & 0xffu) << 16) | (u2 >> 16)) * (sc * 5.9604644775390625e-8f);  // 2^-24
    float c2 = float(((u2 & 0xffffu) << 8) | (u1 >> 24)) * (sc * 3.5527136788005009e-15f);  // 2^-48
    return float3(c0, c1, c2);
}

// sin(q pi/2 + i pi/64 + r) = +-(A cos r + B sin r) for j = 32 q + i (mod
// 128): (A, B) = (S_i, C_i) for even q and (C_i, -S_i) for odd q, S_i =
// sin(i pi/64) and C_i = cos(i pi/64) = S_(32 - i) from the table (rows ia
// and ib, B's sign bs), the whole negated for q >= 2 (sg, with sin's odd
// symmetry folded in)
void cr32_trig_rows(int j, int kind, float x, out int ia, out int ib, out float bs, out float sg)
{
    bool odd = (j & 32) != 0;
    int i = j & 31;
    ia = odd ? 32 - i : i;
    ib = odd ? i : 32 - i;
    bs = odd ? -1.0f : 1.0f;
    sg = ((j & 64) != 0) != (kind == 0 && x < 0.0f) ? -1.0f : 1.0f;
}

// the slow path of trig_cr32, in triple-floats (about 2^-66), from
// Payne-Hanek's reduction whichever the fast path took
float cr32_trig_slow(float x, int kind)
{
    int j;
    float3 c = cr32_trig_reduce(abs(x), j);
    j += 32 * kind;
    int ia, ib;
    float bs, sg;
    cr32_trig_rows(j, kind, x, ia, ib, bs, sg);
    float3 rt = tf_mul(tf_renorm(c.x, c.y, c.z), cr32_f3(CR32_PI64[0], CR32_PI64[1], CR32_PI64[2]));
    float3 zt = tf_mul(rt, rt);
    float2 h = ff_add_small(cr32_f2(CR32_INV_FACT[15], CR32_INV_FACT[16]),
                            float2(zt.x * (zt.x * cr32_f(CR32_INV_FACT[27]) - cr32_f(CR32_INV_FACT[21])), 0.0f));
    float3 q = tf_add(-cr32_inv_fact(3), tf_of(ff_mul(zt.xy, h)));  // w / z
    float3 st = tf_add(rt, tf_mul(rt, tf_mul(zt, q)));
    float2 h2 = ff_add_small(cr32_f2(CR32_INV_FACT[18], CR32_INV_FACT[19]), float2(-zt.x * cr32_f(CR32_INV_FACT[24]), 0.0f));
    h2 = ff_add_small(cr32_f2(CR32_INV_FACT[12], CR32_INV_FACT[13]), -ff_mul(zt.xy, h2));
    float3 vt = tf_mul(zt, tf_add(float3(-0.5f, 0.0f, 0.0f), tf_of(ff_mul(zt.xy, h2))));
    float3 At = cr32_f3(CR32_SINPI64[3 * ia], CR32_SINPI64[3 * ia + 1], CR32_SINPI64[3 * ia + 2]);
    float3 Bt = bs * cr32_f3(CR32_SINPI64[3 * ib], CR32_SINPI64[3 * ib + 1], CR32_SINPI64[3 * ib + 2]);
    float3 yt = tf_add(At, tf_add(tf_mul(Bt, st), tf_mul(At, vt)));
    return sg * cr32_round3(yt.x, yt.y, yt.z);
}

// sin x (kind 0) or cos x (kind 1), correctly rounded (M213). |x| = j pi/64
// + r (cos: j + 32, as cos x = sin(x + pi/2)), |r| <= pi/128 (a little over
// where k below rounds the other way), and cr32_trig_rows' reconstruction.
// The reduction: below 2^14, k = |x| 64/pi rounded (< 2^19) and r = |x| -
// k pi/64 with pi/64 in four floats (96 bits), each product exact (Dekker)
// and summed in double-floats (|x| - k P1 exact, by Sterbenz): r to 2^-47
// relative plus 2^-81 absolute, so an r under 2^-32 goes to the
// slow path; Payne-Hanek (cr32_trig_reduce) above 2^14 and on the slow path.
// cos r = 1 + v, v = -r^2/2 + r^4/4! - r^6/6!, and sin r = r + r w, w =
// -r^2/3! + r^4/5! - r^6/7! (to 2^-47; the slow path adds r^8/8! and
// r^8/9!). A cos r + B sin r = A + (B sin r + A v), each sum with its larger
// term first: A = 0 (the sin r of i = 0, the only results under
// sin(pi/128), so accurate relative to themselves) or A >= sin(pi/64) >
// |B sin r + A v|, and |A v| <= |B sin r| / 4 where B != 0.
float trig_cr32(float x, int kind)
{
    float a = abs(x);
    if (isnan(x)) return x + x;
    if (isinf(x)) return f32_nan();
    if (a < 2.44140625e-4f) return kind == 0 ? x : 1.0f;  // |x| < 2^-12: x - x^3/6 rounds to x, 1 - x^2/2 to 1
    int j;
    float2 r;
    bool ok = true;
    if (a < 16384.0f)
    {
        float kf = round(a * 20.371832715762604f);  // 64/pi
        j = int(kf) & 127;
        float2 p1 = two_prod32(kf, cr32_f(CR32_PI64[0]));
        float2 p2 = two_prod32(kf, cr32_f(CR32_PI64[1]));
        float2 p3 = two_prod32(kf, cr32_f(CR32_PI64[2]));
        r = ff_add(ff_add(two_sum32(a - p1.x, -p1.y), -p2), -p3);
        r = cr32_fast_two_sum(r.x, r.y - kf * cr32_f(CR32_PI64[3]));
        ok = abs(r.x) >= 2.3283064365386963e-10f;  // 2^-32
    }
    else
    {
        float3 c = cr32_trig_reduce(a, j);
        float2 f = cr32_fast_two_sum(c.x, c.y);
        f.y += c.z;
        r = ff_mul(f, cr32_f2(CR32_PI64[0], CR32_PI64[1]));
    }
    j += 32 * kind;
    int ia, ib;
    float bs, sg;
    cr32_trig_rows(j, kind, x, ia, ib, bs, sg);
    // the fast path, in double-floats
    float2 z = ff_mul(r, r);
    float zz = z.x * z.x;
    float2 w = ff_mul(z, cr32_f2(CR32_INV_FACT[9], CR32_INV_FACT[10]));  // z/3!
    w = cr32_fast_two_sum(-w.x, zz * (cr32_f(CR32_INV_FACT[15]) - z.x * cr32_f(CR32_INV_FACT[21])) - w.y);
    float2 sr = ff_add_small(r, ff_mul(r, w));
    float2 v = cr32_fast_two_sum(-0.5f * z.x, zz * (cr32_f(CR32_INV_FACT[12]) - z.x * cr32_f(CR32_INV_FACT[18])) - 0.5f * z.y);
    float2 A = cr32_f2(CR32_SINPI64[3 * ia], CR32_SINPI64[3 * ia + 1]);
    float2 B = bs * cr32_f2(CR32_SINPI64[3 * ib], CR32_SINPI64[3 * ib + 1]);
    float2 y = ff_add_small(A, ff_add_small(ff_mul(B, sr), ff_mul(A, v)));
    bool fine;
    float res = cr32_round_any(y, 4.547473509e-13f, fine);  // 2^-41
    if (ok && fine) return sg * res;
    return cr32_trig_slow(x, kind);
}

// ---------------------------------------------------------------- atan

// pi/2 as a triple-float: 32 pi/64 (each part scaled exactly)
float3 cr32_pio2() { return 32.0f * cr32_f3(CR32_PI64[0], CR32_PI64[1], CR32_PI64[2]); }

// atan(p/q) in [0, pi/2] for triple-floats p, q >= 0, not both 0, about
// 2^-66: the slow path of atan2_ff below, with atan t through t^11/11
float3 cr32_atan2_tf(float3 p, float3 q)
{
    bool inv = p.x > q.x;
    float3 n = inv ? q : p, d = inv ? p : q;
    int k = int(round(n.x / d.x * 64.0f));
    float3 c = float3(float(k) * 0.015625f, 0.0f, 0.0f);
    float3 t = tf_div(tf_add(n, -tf_mul(d, c)), tf_add(d, tf_mul(n, c)));
    float3 z = tf_mul(t, t);
    float2 s2 = ff_add_small(cr32_f2(CR32_INV_K[12], CR32_INV_K[13]),  // 1/5 - z/7 + z^2/9 - z^3/11
                             float2(z.x * (-cr32_f(CR32_INV_K[18]) + z.x * (cr32_f(CR32_INV_K[24]) - z.x * cr32_f(CR32_INV_K[30]))), 0.0f));
    float3 s = tf_add(-cr32_inv_k(3), tf_of(ff_mul(z.xy, s2)));
    float3 at = tf_add(t, tf_mul(t, tf_mul(z, s)));
    float3 y = tf_add(cr32_f3(CR32_ATAN64[3 * k], CR32_ATAN64[3 * k + 1], CR32_ATAN64[3 * k + 2]), at);
    if (inv) y = tf_add(cr32_pio2(), -y);
    return y;
}

// atan(p/q) in [0, pi/2] for double-floats p, q >= 0, not both 0, about
// 2^-44 relative (M216, M217). With (n, d) = (p, q), or (q, p) for p > q
// (atan(p/q) = pi/2 - atan(q/p), >= pi/4), u = n/d <= 1, c = k/64 the
// nearest, atan u = atan(k/64) + atan t with t = (n - d c) / (d + n c), |t|
// <= 2^-7: numerator and denominator from exact products and two-sums (what
// cancels in the numerator's high parts is exact; the low parts' rounding is
// about 2^-48 of d, against atan u >= atan(1/64) for k >= 1, and no
// cancellation for k = 0), t by ff_div (about 2^-45), atan t = t + t w, w =
// -z/3 + z^2/5 - z^3/7 (z = t^2, the first term in double-floats), the
// table's atan(k/64) (>= 2 |atan t| for k >= 1, 0 for k = 0), then pi/2
// minus that for p > q.
float2 cr32_atan2_ff(float2 p, float2 q)
{
    bool inv = p.x > q.x;
    float2 n = inv ? q : p, d = inv ? p : q;
    int k = int(round(n.x / d.x * 64.0f));
    float c = float(k) * 0.015625f;
    float2 dc = two_prod32(d.x, c), nc = two_prod32(n.x, c);
    float2 num = two_sum32(n.x, -dc.x);
    num = cr32_fast_two_sum(num.x, num.y + (n.y - (dc.y + d.y * c)));
    float2 den = two_sum32(d.x, nc.x);
    den = cr32_fast_two_sum(den.x, den.y + (d.y + (nc.y + n.y * c)));
    float2 t = ff_div(num, den);
    float2 z = ff_mul(t, t);
    float2 w = ff_mul(z, cr32_f2(CR32_INV_K[6], CR32_INV_K[7]));  // z/3
    w = cr32_fast_two_sum(-w.x, z.x * z.x * (cr32_f(CR32_INV_K[12]) - z.x * cr32_f(CR32_INV_K[18])) - w.y);
    float2 y = ff_add_small(cr32_f2(CR32_ATAN64[3 * k], CR32_ATAN64[3 * k + 1]), ff_add_small(t, ff_mul(t, w)));
    if (inv) y = ff_add_small(cr32_pio2().xy, -y);
    return y;
}

// atan x, correctly rounded (M216). For a = |x|: below 2^-12, x (atan x = x
// - x^3/3 + ... rounds to x, keeping the sign of zero); from 2^26, pi/2 as a
// float (pi/2 - 1/a is then within half an ulp of it); otherwise atan2(a, 1)
// above, against a rounding test at 2^-41, and in triple-floats if that
// fails.
float atan_cr32(float x)
{
    float a = abs(x);
    if (isnan(x)) return x + x;
    if (a < 2.44140625e-4f) return x;
    float sg = x < 0.0f ? -1.0f : 1.0f;
    if (a >= 67108864.0f) return sg * cr32_pio2().x;  // 2^26 (and inf)
    float2 y = cr32_atan2_ff(float2(a, 0.0f), float2(1.0f, 0.0f));
    bool fine;
    float res = cr32_round_any(y, 4.547473509e-13f, fine);  // 2^-41 (atan)
    if (fine) return sg * res;
    float3 yt = cr32_atan2_tf(float3(a, 0.0f, 0.0f), float3(1.0f, 0.0f, 0.0f));
    return sg * cr32_round3(yt.x, yt.y, yt.z);
}

// ---------------------------------------------------------------- asin, acos

// asin x (kind 0) or acos x (kind 1), correctly rounded (M217). For a = |x|
// < 1 and s = sqrt(1 - a^2): asin a = atan2(a, s), acos a = atan2(s, a), and
// acos x = pi - acos a for x < 0 (>= pi/2: no cancellation). 1 - a^2 is exact
// as three floats (a^2 as two by an exact product; 1 - its high part is
// exact from a^2 >= 1/2, and a two-sum below), two of them for the fast path
// (the third's rounding is under 2^-48 of the result), s by ff_sqrt1 (2^-43;
// its error moves atan2 by at most as much relatively); then atan2_ff
// against a rounding test at 2^-41, and in triple-floats (tf_sqrt, atan2_tf)
// if that fails. asin x rounds to x below 2^-12 (asin x = x + x^3/6 + ...),
// acos x to pi/2 below 2^-26; asin +-1 = +-pi/2, acos 1 = 0, acos -1 = pi.
// asin and acos of non-zero floats are transcendental: no exact cases.
float acs_cr32(float x, int kind)
{
    float a = abs(x);
    if (isnan(x)) return x + x;
    if (a > 1.0f) return f32_nan();
    bool is_asin = kind == 0;
    float sg = is_asin && x < 0.0f ? -1.0f : 1.0f;
    float3 pio2 = cr32_pio2();
    if (is_asin ? a < 2.44140625e-4f : a < 1.490116119384765625e-8f) return is_asin ? x : pio2.x;
    if (a == 1.0f) return is_asin ? sg * pio2.x : x > 0.0f ? 0.0f : 2.0f * pio2.x;
    bool neg = !is_asin && x < 0.0f;  // acos x = pi - acos |x|
    float2 a2 = two_prod32(a, a);
    float2 h = two_sum32(1.0f, -a2.x);
    float2 s = ff_sqrt1(cr32_fast_two_sum(h.x, h.y - a2.y));
    float2 y = cr32_atan2_ff(is_asin ? float2(a, 0.0f) : s, is_asin ? s : float2(a, 0.0f));
    if (neg) y = ff_add_small(2.0f * pio2.xy, -y);
    bool fine;
    float res = cr32_round_any(y, 4.547473509e-13f, fine);  // 2^-41 (asin, acos)
    if (fine) return sg * res;
    float3 st = tf_sqrt(tf_renorm(h.x, h.y, -a2.y));
    float3 at = float3(a, 0.0f, 0.0f);
    float3 yt = cr32_atan2_tf(is_asin ? at : st, is_asin ? st : at);
    if (neg) yt = tf_add(2.0f * pio2, -yt);
    return sg * cr32_round3(yt.x, yt.y, yt.z);
}

// ---------------------------------------------------------------- atan2

// a finite a > 0 as m 2^e, m in [1, 2) (subnormals normalised on the bits)
float cr32_frexp(float a, out int e)
{
    uint u = bit_cast<uint>(a);
    e = int(u >> 23);
    uint mant = u & 0x7fffffu;
    if (e == 0)
    {
        int shift = 23 - firstbithigh(mant);
        mant = (mant << uint(shift)) & 0x7fffffu;
        e = 1 - shift;
    }
    e -= 127;
    return bit_cast<float>(mant | 0x3f800000u);
}

// atan2(y, x), correctly rounded (M218). The special values as IEEE 754 (and
// m_atan2): NaN for a NaN; +-0 and +-pi for y = +-0; +-pi/2 for x = +-0 or y
// = +-inf; +-0 and +-pi for x = +-inf, +-pi/4 and +-3pi/4 for both infinite.
// Otherwise |y| = m 2^ey, |x| = n 2^ex (m, n in [1, 2)), de = ey - ex:
//
// - de >= 31: +-pi/2 as a float (|x/y| < 2^-30, and pi/2 +- that is within
//   half an ulp of the float nearest pi/2, 4.37e-8 off, for either sign of x);
// - de <= -31, x < 0: +-pi as a float (pi - |y/x|, the float 8.74e-8 above pi,
//   half an ulp 1.19e-7);
// - de <= -31, x > 0: r = |y/x| < 2^-30, atan r = r - r^3/3 + ..., rounded by
//   cr32_round from (m/n) 2^de, subnormals included (+-0 from de <= -151: r
//   < 2^-150, at most half the least subnormal). r^3/3 (under 2^-60 of r)
//   never moves r across a halfway point: a quotient of 24-bit significands
//   is either exactly such a point (possible for subnormal results only) or
//   at least about 2^-49 of r from it. At one, atan r is just below it, so
//   the slow path takes away 2^-80 of r (the same side, and no more than the
//   distance otherwise);
// - otherwise cr32_atan2_ff(m 2^min(de, 0), n 2^min(-de, 0)) (exact floats from
//   2^-30 up to 2, so its products neither overflow nor leave the normal
//   range) in [0, pi/2], pi minus that for x < 0 (no cancellation), the sign
//   of y, against a rounding test at 2^-41, and cr32_atan2_tf if that fails.
//   atan of a non-zero rational is transcendental: no exact cases.
float atan2_cr32(float y, float x)
{
    if (isnan(x) || isnan(y)) return x + y;
    bool xneg = (bit_cast<uint>(x) >> 31) != 0u;
    float sy = (bit_cast<uint>(y) >> 31) != 0u ? -1.0f : 1.0f;
    float3 pio2 = cr32_pio2();
    if (isinf(x) && isinf(y)) return sy * (xneg ? cr32_f(0x4016cbe4u) : 0.5f * pio2.x);  // 3pi/4, pi/4
    if (y == 0.0f) return xneg ? sy * 2.0f * pio2.x : y;
    if (x == 0.0f || isinf(y)) return sy * pio2.x;
    // a zero with y's sign from its bits: a product with a literal 0 can be
    // folded to +0 (lavapipe in CI did)
    float zy = bit_cast<float>(bit_cast<uint>(y) & 0x80000000u);
    if (isinf(x)) return xneg ? sy * 2.0f * pio2.x : zy;
    int ey, ex;
    float m = cr32_frexp(abs(y), ey), n = cr32_frexp(abs(x), ex);
    int de = ey - ex;
    if (de >= 31) return sy * pio2.x;
    if (de <= -31)
    {
        if (xneg) return sy * 2.0f * pio2.x;
        if (de <= -151) return zy;  // r < 2^-150, half the least subnormal (and cr32_round's range)
        bool ok;
        float2 q = ff_div(float2(m, 0.0f), float2(n, 0.0f));
        float res = cr32_round(float3(q.x, q.y, 0.0f), de, 4.547473509e-13f, ok);  // 2^-41 (atan2, tiny)
        if (ok) return sy * res;
        float3 qt = tf_div(float3(m, 0.0f, 0.0f), float3(n, 0.0f, 0.0f));
        qt = tf_add(qt, float3(-qt.x * 8.271806125530277e-25f, 0.0f, 0.0f));  // - 2^-80 r
        return sy * cr32_round(qt, de, 0.0f, ok);
    }
    // 2^de as a float (|de| <= 30), for the smaller operand
    float s = bit_cast<float>(uint(127 - abs(de)) << 23);
    float p = de < 0 ? m * s : m, q = de > 0 ? n * s : n;
    float2 th = cr32_atan2_ff(float2(p, 0.0f), float2(q, 0.0f));
    if (xneg) th = ff_add_small(2.0f * pio2.xy, -th);
    bool fine;
    float res = cr32_round_any(th, 4.547473509e-13f, fine);  // 2^-41 (atan2)
    if (fine) return sy * res;
    float3 tt = cr32_atan2_tf(float3(p, 0.0f, 0.0f), float3(q, 0.0f, 0.0f));
    if (xneg) tt = tf_add(2.0f * pio2, -tt);
    return sy * cr32_round3(tt.x, tt.y, tt.z);
}

// ---------------------------------------------------------------- tan

// the slow path of tan_cr32: cr32_trig_slow's sin r and cos r - 1 from
// Payne-Hanek's reduction, both reconstructions, and their quotient, in
// triple-floats (about 2^-65)
float cr32_tan_slow(float x)
{
    int j;
    float3 c = cr32_trig_reduce(abs(x), j);
    int sa, sb, ca, cb;
    float sbs, ssg, cbs, csg;
    cr32_trig_rows(j, 0, x, sa, sb, sbs, ssg);
    cr32_trig_rows(j + 32, 1, x, ca, cb, cbs, csg);
    float3 rt = tf_mul(tf_renorm(c.x, c.y, c.z), cr32_f3(CR32_PI64[0], CR32_PI64[1], CR32_PI64[2]));
    float3 zt = tf_mul(rt, rt);
    float2 h = ff_add_small(cr32_f2(CR32_INV_FACT[15], CR32_INV_FACT[16]),
                            float2(zt.x * (zt.x * cr32_f(CR32_INV_FACT[27]) - cr32_f(CR32_INV_FACT[21])), 0.0f));
    float3 q = tf_add(-cr32_inv_fact(3), tf_of(ff_mul(zt.xy, h)));
    float3 st = tf_add(rt, tf_mul(rt, tf_mul(zt, q)));
    float2 h2 = ff_add_small(cr32_f2(CR32_INV_FACT[18], CR32_INV_FACT[19]), float2(-zt.x * cr32_f(CR32_INV_FACT[24]), 0.0f));
    h2 = ff_add_small(cr32_f2(CR32_INV_FACT[12], CR32_INV_FACT[13]), -ff_mul(zt.xy, h2));
    float3 vt = tf_mul(zt, tf_add(float3(-0.5f, 0.0f, 0.0f), tf_of(ff_mul(zt.xy, h2))));
    float3 As = cr32_f3(CR32_SINPI64[3 * sa], CR32_SINPI64[3 * sa + 1], CR32_SINPI64[3 * sa + 2]);
    float3 Bs = sbs * cr32_f3(CR32_SINPI64[3 * sb], CR32_SINPI64[3 * sb + 1], CR32_SINPI64[3 * sb + 2]);
    float3 Ac = cr32_f3(CR32_SINPI64[3 * ca], CR32_SINPI64[3 * ca + 1], CR32_SINPI64[3 * ca + 2]);
    float3 Bc = cbs * cr32_f3(CR32_SINPI64[3 * cb], CR32_SINPI64[3 * cb + 1], CR32_SINPI64[3 * cb + 2]);
    float3 ys = tf_add(As, tf_add(tf_mul(Bs, st), tf_mul(As, vt)));
    float3 yc = tf_add(Ac, tf_add(tf_mul(Bc, st), tf_mul(Ac, vt)));
    float sg = ssg * csg;
    if (yc.x < 0.0f) { yc = -yc; sg = -sg; }
    float3 t = tf_div(ys, yc);
    return sg * cr32_round3(t.x, t.y, t.z);
}

// tan x, correctly rounded (M215): sin x / cos x, both from trig_cr32's
// reduction of |x| and its reconstruction (cos with j + 32), sharing r's
// sin r and cos r - 1; each is accurate relative to itself (about 2^-44),
// and their quotient (ff_div) to about 2^-42.5, against a rounding test at
// 2^-40. Below 2^-12, tan x = x + x^3/3 + ... rounds to x.
float tan_cr32(float x)
{
    float a = abs(x);
    if (isnan(x)) return x + x;
    if (isinf(x)) return f32_nan();
    if (a < 2.44140625e-4f) return x;
    int j;
    float2 r;
    bool ok = true;
    if (a < 16384.0f)
    {
        float kf = round(a * 20.371832715762604f);  // 64/pi
        j = int(kf) & 127;
        float2 p1 = two_prod32(kf, cr32_f(CR32_PI64[0]));
        float2 p2 = two_prod32(kf, cr32_f(CR32_PI64[1]));
        float2 p3 = two_prod32(kf, cr32_f(CR32_PI64[2]));
        r = ff_add(ff_add(two_sum32(a - p1.x, -p1.y), -p2), -p3);
        r = cr32_fast_two_sum(r.x, r.y - kf * cr32_f(CR32_PI64[3]));
        ok = abs(r.x) >= 2.3283064365386963e-10f;  // 2^-32
    }
    else
    {
        float3 c = cr32_trig_reduce(a, j);
        float2 f = cr32_fast_two_sum(c.x, c.y);
        f.y += c.z;
        r = ff_mul(f, cr32_f2(CR32_PI64[0], CR32_PI64[1]));
    }
    int sa, sb, ca, cb;
    float sbs, ssg, cbs, csg;
    cr32_trig_rows(j, 0, x, sa, sb, sbs, ssg);
    cr32_trig_rows(j + 32, 1, x, ca, cb, cbs, csg);
    float2 z = ff_mul(r, r);
    float zz = z.x * z.x;
    float2 w = ff_mul(z, cr32_f2(CR32_INV_FACT[9], CR32_INV_FACT[10]));  // z/3!
    w = cr32_fast_two_sum(-w.x, zz * (cr32_f(CR32_INV_FACT[15]) - z.x * cr32_f(CR32_INV_FACT[21])) - w.y);
    float2 sr = ff_add_small(r, ff_mul(r, w));
    float2 v = cr32_fast_two_sum(-0.5f * z.x, zz * (cr32_f(CR32_INV_FACT[12]) - z.x * cr32_f(CR32_INV_FACT[18])) - 0.5f * z.y);
    float2 As = cr32_f2(CR32_SINPI64[3 * sa], CR32_SINPI64[3 * sa + 1]);
    float2 Bs = sbs * cr32_f2(CR32_SINPI64[3 * sb], CR32_SINPI64[3 * sb + 1]);
    float2 Ac = cr32_f2(CR32_SINPI64[3 * ca], CR32_SINPI64[3 * ca + 1]);
    float2 Bc = cbs * cr32_f2(CR32_SINPI64[3 * cb], CR32_SINPI64[3 * cb + 1]);
    float2 ys = ff_add_small(As, ff_add_small(ff_mul(Bs, sr), ff_mul(As, v)));
    float2 yc = ff_add_small(Ac, ff_add_small(ff_mul(Bc, sr), ff_mul(Ac, v)));
    float sg = ssg * csg;
    if (yc.x < 0.0f) { yc = -yc; sg = -sg; }
    bool fine;
    float res = cr32_round_any(ff_div(ys, yc), 9.094947017729282e-13f, fine);  // 2^-40
    if (ok && fine) return sg * res;
    return cr32_tan_slow(x);
}
