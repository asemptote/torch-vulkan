// Correctly rounded float64 e^x and ln x (#54, docs/log/M144), as _cr32.slang
// does for float32: no FMA (the shaders are compiled with -fp-mode precise,
// so Dekker's products and the two-sums are not reassociated), and float64
// addition and multiplication are correctly rounded in Vulkan.
//
// Each has a fast path in double-double arithmetic (hi + lo, about 2^-76
// relative) followed by Ziv's rounding test; otherwise (about 1 input in
// 2^20) a slow path redoes the evaluation in triple-double arithmetic (about
// 2^-140) and rounds that. tests/python/test_cr64.py and tools/dev/
// cr64_check.py compare samples with mpmath.
//
// The constants are tools/dev/cr64_tables.py's, as double bits.

#pragma once
#include "_cr64_tables.slang"

double cr64_d(uint64_t b) { return bit_cast<double>(b); }
double2 cr64_d2(uint64_t a, uint64_t b) { return double2(bit_cast<double>(a), bit_cast<double>(b)); }
double3 cr64_d3(uint64_t a, uint64_t b, uint64_t c)
{
    return double3(bit_cast<double>(a), bit_cast<double>(b), bit_cast<double>(c));
}

// ---------------------------------------------------------------- double-double

double2 cr64_two_sum(double a, double b)
{
    double s = a + b, bb = s - a;
    return double2(s, (a - (s - bb)) + (b - bb));
}

// a + b exactly, for |a| >= |b| (or a == 0)
double2 cr64_fast_two_sum(double a, double b)
{
    double s = a + b;
    return double2(s, b - (s - a));
}

// a b exactly (Dekker), for |a|, |b| < 2^995
double2 cr64_two_prod(double a, double b)
{
    double p = a * b;
    double ca = 134217729.0l * a, cb = 134217729.0l * b;  // 2^27 + 1
    double ah = ca - (ca - a), al = a - ah;
    double bh = cb - (cb - b), bl = b - bh;
    return double2(p, ((ah * bh - p) + ah * bl + al * bh) + al * bl);
}

// a b exactly, for b with at most 26 significant bits (only a is split)
double2 cr64_two_prod_short(double a, double b)
{
    double p = a * b;
    double ca = 134217729.0l * a;
    double ah = ca - (ca - a), al = a - ah;
    return double2(p, (ah * b - p) + al * b);
}

double2 dd_add(double2 a, double2 b)
{
    double2 s = cr64_two_sum(a.x, b.x);
    double2 t = cr64_two_sum(a.y, b.y);
    s.y += t.x;
    s = cr64_fast_two_sum(s.x, s.y);
    s.y += t.y;
    return cr64_fast_two_sum(s.x, s.y);
}

// a + b with one two-sum: about 2^-105 (|a| + |b|), fine where a and b do
// not cancel much
double2 dd_add_quick(double2 a, double2 b)
{
    double2 s = cr64_two_sum(a.x, b.x);
    return cr64_fast_two_sum(s.x, s.y + (a.y + b.y));
}

double2 dd_mul(double2 a, double2 b)
{
    double2 p = cr64_two_prod(a.x, b.x);
    p.y += a.x * b.y + a.y * b.x;
    return cr64_fast_two_sum(p.x, p.y);
}

// ---------------------------------------------------------------- triple-double

// a + b + c (exactly) as hi + mid + lo
double3 td_renorm(double a, double b, double c)
{
    double2 t = cr64_two_sum(b, c);
    double2 u = cr64_two_sum(a, t.x);
    double2 v = cr64_two_sum(u.y, t.y);
    double2 w = cr64_two_sum(u.x, v.x);
    return double3(w.x, w.y, v.y);
}

double3 td_add(double3 a, double3 b)
{
    double2 s = cr64_two_sum(a.x, b.x);
    double2 t = cr64_two_sum(a.y, b.y);
    double2 m = cr64_two_sum(s.y, t.x);
    double lo = ((a.z + b.z) + t.y) + m.y;
    return td_renorm(s.x, m.x, lo);
}

double3 td_mul(double3 a, double3 b)
{
    double2 p00 = cr64_two_prod(a.x, b.x);
    double2 p01 = cr64_two_prod(a.x, b.y);
    double2 p10 = cr64_two_prod(a.y, b.x);
    double lo = ((a.x * b.z + a.z * b.x) + a.y * b.y) + (p01.y + p10.y);
    double2 m = cr64_two_sum(p01.x, p10.x);
    double2 m2 = cr64_two_sum(m.x, p00.y);
    lo += m.y + m2.y;
    return td_renorm(p00.x, m2.x, lo);
}

double3 td_of(double2 a) { return double3(a.x, a.y, 0.0l); }

// 1/k (k = 1..24) and 1/k! (k = 0..15) from the tables
double3 cr64_inv_k(int k) { return cr64_d3(CR64_INV_K[3 * k - 3], CR64_INV_K[3 * k - 2], CR64_INV_K[3 * k - 1]); }
double3 cr64_inv_fact(int k)
{
    return cr64_d3(CR64_INV_FACT[3 * k], CR64_INV_FACT[3 * k + 1], CR64_INV_FACT[3 * k + 2]);
}

// ---------------------------------------------------------------- rounding

// hi + mid + lo rounded to the nearest double (as cr32_round3)
double cr64_round3(double hi, double mid, double lo)
{
    double2 ml = cr64_two_sum(mid, lo);
    double2 s = cr64_two_sum(hi, ml.x);
    lo = ml.y;
    if (s.y == 0.0l) return s.x;
    uint64_t b = bit_cast<uint64_t>(s.x);
    bool away = (s.y > 0.0l) == (s.x > 0.0l);  // s.y points away from 0
    double nb = bit_cast<double>(away ? b + 1ull : b - 1ull);  // s.x's neighbour on s.y's side
    if (nb - s.x == 2.0l * s.y && lo != 0.0l && (lo > 0.0l) == (s.y > 0.0l))
        return nb;  // halfway, and lo is past it
    return s.x;
}

// y 2^e rounded to the nearest double, subnormals included (as cr32_round).
// Fast path (eps > 0): y = hi + mid within eps y of the exact value, ok =
// false where that bound does not decide the rounding. Slow path (eps = 0):
// y = hi + mid + lo taken as exact.
double cr64_round(double3 y, int e, double eps, out bool ok)
{
    ok = true;
    if (y.x >= 2.0l)
    {
        y *= 0.5l;
        e += 1;
    }
    else if (y.x < 1.0l)
    {
        y *= 2.0l;
        e -= 1;
    }
    if (e >= -1021)
    {
        double c;
        if (eps > 0.0l)
        {
            c = y.x + (y.y + eps);
            if (c != y.x + (y.y - eps))
            {
                ok = false;
                return c;
            }
        }
        else
            c = cr64_round3(y.x, y.y, y.z);
        if (e > 1023) return f64_inf();
        return c * bit_cast<double>(uint64_t(e + 1023) << 52);  // (exact: the result is normal)
    }
    // Results under 2^-1021 are multiples of 2^-1074: Y = y 2^(e + 1074)
    // (< 2^53) rounded to an integer by the exact distance to the half.
    double s = bit_cast<double>(uint64_t(e + 1074 + 1023) << 52);
    double yh = y.x * s, yl = y.y * s, yz = y.z * s;
    double n = floor(yh + 0.5l);
    double2 f = cr64_two_sum(yh - n, yl);  // (yh - n is exact)
    double sgn = f.x < 0.0l ? -1.0l : 1.0l;
    double d = ((abs(f.x) - 0.5l) + sgn * f.y) + sgn * yz;  // |f| - 1/2, its sign exact
    if (eps > 0.0l && abs(d) <= eps * yh + 1e-300l)
        ok = false;
    if (d > 0.0l)
        n += sgn;
    // n 2^-1074 as (n 2^-52) 2^-1022: no subnormal constant (some drivers flush those)
    return (n * 2.220446049250313080847e-16l) * bit_cast<double>(0x0010000000000000ull);
}

// s = hi + lo rounded, for s within eps |hi| of the exact value (any
// magnitude, never subnormal)
double cr64_round_any(double2 s, double eps, out bool ok)
{
    double b = bit_cast<double>(bit_cast<uint64_t>(s.x) & 0x7ff0000000000000ull) * eps;  // 2^floor(log2 |hi|) eps
    double c = s.x + (s.y + b);
    ok = c == s.x + (s.y - b);
    return c;
}

// ---------------------------------------------------------------- e^x

// e^r for r = hi + mid + lo (the slow path, |r| < 2^-13.5): Horner with
// 1/7!..1/9! in double, 1/4!..1/6! in double-double, the rest triple
double3 cr64_exp_w(double3 r)
{
    double rh = r.x;
    double v = cr64_d(CR64_INV_FACT[3 * 7]) + rh * (cr64_d(CR64_INV_FACT[3 * 8]) + rh * cr64_d(CR64_INV_FACT[3 * 9]));
    double2 w = double2(v, 0.0l);
    [ForceUnroll]
    for (int k = 6; k >= 4; k--)
        w = dd_add(cr64_inv_fact(k).xy, dd_mul(r.xy, w));
    double3 wt = td_of(w);
    [ForceUnroll]
    for (int k = 3; k >= 0; k--)
        wt = td_add(cr64_inv_fact(k), td_mul(r, wt));
    return wt;
}

double exp_cr64(double x)
{
    if (isnan(x)) return x + x;
    if (x > 709.782712893383973096l) return f64_inf();  // (0x40862e42fefa39ef: the largest x with a finite e^x)
    if (x < -745.2l) return 0.0l;                       // (e^x < 2^-1075, half the smallest subnormal)
    if (abs(x) < 5.5511151231257827e-17l) return 1.0l;  // |x| < 2^-54
    // x = k ln2/4096 + r, k = 4096 e + 64 j1 + j2, |r| <= ln2/8192 (2^-13.5)
    double kf = floor(x * cr64_d(CR64_EXP_C[4]) + 0.5l);
    int k = int(kf);
    int j2 = k & 63, j1 = (k >> 6) & 63, e = k >> 12;
    double a = x - kf * cr64_d(CR64_EXP_C[0]);  // exact: k C1 has 53 bits (|k| < 2^23), and is near x
    double kc2 = kf * cr64_d(CR64_EXP_C[1]);    // exact
    double2 r = cr64_two_sum(a, -kc2);
    r = cr64_two_sum(r.x, r.y - kf * cr64_d(CR64_EXP_C[2]));
    // q = e^r - 1 = r + p, p = r^2/2 + r^3/6 + ... (< 2^-28) in double: its
    // rounding is under 2^-80
    double rh = r.x;
    double p = (rh * rh) * (0.5l + rh * (cr64_d(CR64_INV_FACT[3 * 3]) + rh * (cr64_d(CR64_INV_FACT[3 * 4])
                                                                             + rh * cr64_d(CR64_INV_FACT[3 * 5]))));
    double2 q = cr64_fast_two_sum(rh, r.y + p);
    // y = T (1 + q) = T + T q, T = 2^(j1/64) 2^(j2/4096) to 2^-104
    double2 t = dd_mul(cr64_d2(CR64_EXP_T1[3 * j1], CR64_EXP_T1[3 * j1 + 1]),
                       cr64_d2(CR64_EXP_T2[3 * j2], CR64_EXP_T2[3 * j2 + 1]));
    double2 tq = dd_mul(t, q);
    double2 y = cr64_two_sum(t.x, tq.x);
    y = cr64_fast_two_sum(y.x, (y.y + tq.y) + t.y);
    bool ok;
    double res = cr64_round(double3(y.x, y.y, 0.0l), e, 5.29395592033937977e-23l, ok);  // 2^-74 (the error is under 2^-78)
    if (ok) return res;
    // the slow path: r and T as triples
    double2 p3 = cr64_two_prod(kf, cr64_d(CR64_EXP_C[2]));
    double3 rt = td_add(double3(a, 0.0l, 0.0l), double3(-kc2, 0.0l, 0.0l));
    rt = td_add(rt, double3(-p3.x, -p3.y, -(kf * cr64_d(CR64_EXP_C[3]))));
    double3 tt = td_mul(cr64_d3(CR64_EXP_T1[3 * j1], CR64_EXP_T1[3 * j1 + 1], CR64_EXP_T1[3 * j1 + 2]),
                        cr64_d3(CR64_EXP_T2[3 * j2], CR64_EXP_T2[3 * j2 + 1], CR64_EXP_T2[3 * j2 + 2]));
    return cr64_round(td_mul(tt, cr64_exp_w(rt)), e, 0.0l, ok);
}

// ---------------------------------------------------------------- ln x

// the slow path's ln(1 + z): 1/14 .. 1/21 in double, 1/5 .. 1/13 in
// double-double, 1/2 .. 1/4 in triple (about 2^-140 relative to z)
double3 cr64_log1p_slow(double2 z)
{
    double zh = z.x;
    double v = 0.0l;
    [ForceUnroll]
    for (int k = 21; k >= 14; k--)
    {
        double c = cr64_d(CR64_INV_K[3 * k - 3]);
        v = ((k & 1) != 0 ? c : -c) + zh * v;
    }
    double2 w = double2(v, 0.0l);
    [ForceUnroll]
    for (int k = 13; k >= 5; k--)
    {
        double2 c = cr64_inv_k(k).xy;
        w = dd_add((k & 1) != 0 ? c : -c, dd_mul(z, w));
    }
    double3 zt = td_of(z);
    double3 wt = td_of(w);
    wt = td_add(-cr64_inv_k(4), td_mul(zt, wt));
    wt = td_add(cr64_inv_k(3), td_mul(zt, wt));
    wt = td_add(double3(-0.5l, 0.0l, 0.0l), td_mul(zt, wt));
    return td_add(zt, td_mul(td_mul(zt, zt), wt));
}

// ln x for finite x > 0 as a double-double (slow = false, about 2^-78
// relative) or a triple-double (slow = true, about 2^-135): x = m 2^e,
// m in [0.75, 1.5), c1 ~ 1/m from the bin of m's top 7 bits, z1 = m c1 - 1
// (exact, |z1| < 2^-7), c2 ~ 1/(1 + z1) from z1's bin of width 2^-14, and
// ln x = e ln 2 - ln c1 - ln c2 + ln(1 + z), 1 + z = (1 + z1) c2 (exact,
// |z| < 2^-14.9). c1 and c2 have 26 bits, so the products need only one
// operand split. Near 1, c1 = c2 = 1 and e = 0: ln x = ln(1 + z) alone,
// accurate relative to itself.
double3 cr64_ln(double x, bool slow)
{
    uint64_t u = bit_cast<uint64_t>(x);
    int e = int(u >> 52);
    if (e == 0)  // subnormal: scaled by 2^54 (exact)
    {
        u = bit_cast<uint64_t>(x * 18014398509481984.0l);
        e = int(u >> 52) - 54;
    }
    e -= 1023;
    uint64_t mant = u & 0x000fffffffffffffull;
    uint i = uint(mant >> 45);
    double m = bit_cast<double>(mant | 0x3ff0000000000000ull);
    if (i >= 64u)
    {
        m *= 0.5l;
        e += 1;
    }
    double c1 = cr64_d(CR64_LOG_T1[4 * i]);
    double2 p = cr64_two_prod_short(m, c1);
    double2 z1 = cr64_two_sum(p.x - 1.0l, p.y);  // (p.x - 1 exact: p.x is within 2^-7 of 1)
    int k = int(floor(z1.x * 16384.0l + 0.5l));
    uint i2 = uint(k + 128);
    double c2 = cr64_d(CR64_LOG_T2[4 * i2]);
    // z = z1 c2 + (c2 - 1): c2 - 1 exact, z1.hi c2 exact as two doubles
    double2 pz = cr64_two_prod_short(z1.x, c2);
    double2 zs = cr64_two_sum(c2 - 1.0l, pz.x);
    double2 z = cr64_fast_two_sum(zs.x, zs.y + (pz.y + z1.y * c2));
    double3 lt1 = cr64_d3(CR64_LOG_T1[4 * i + 1], CR64_LOG_T1[4 * i + 2], CR64_LOG_T1[4 * i + 3]);
    double3 lt2 = cr64_d3(CR64_LOG_T2[4 * i2 + 1], CR64_LOG_T2[4 * i2 + 2], CR64_LOG_T2[4 * i2 + 3]);
    double ef = double(e);
    double el1 = ef * cr64_d(CR64_LN2[0]), el2 = ef * cr64_d(CR64_LN2[1]);  // exact (|e| < 2^11)
    if (slow)
    {
        double2 p3 = cr64_two_prod(ef, cr64_d(CR64_LN2[2]));
        double3 el = td_add(td_renorm(el1, el2, 0.0l), double3(p3.x, p3.y, ef * cr64_d(CR64_LN2[3])));
        return td_add(td_add(el, td_add(lt1, lt2)), cr64_log1p_slow(z));
    }
    double2 el = cr64_fast_two_sum(el1, el2);
    el = cr64_fast_two_sum(el.x, el.y + ef * cr64_d(CR64_LN2[2]));
    // ln(1 + z) = z - z^2/2 + z^3 (1/3 - z/4 + z^2/5 - z^3/6): z^2/2 as a
    // double-double (exact but for zh zl's rounding), the rest in double
    double zh = z.x;
    double2 s2 = cr64_two_prod(zh, zh);
    double v = cr64_d(CR64_INV_K[3 * 3 - 3]) + zh * (-cr64_d(CR64_INV_K[3 * 4 - 3]) + zh * (cr64_d(CR64_INV_K[3 * 5 - 3])
                   - zh * cr64_d(CR64_INV_K[3 * 6 - 3])));
    double2 t = cr64_two_sum(zh, -0.5l * s2.x);
    double2 lp = cr64_fast_two_sum(t.x, t.y + ((z.y - (0.5l * s2.y + zh * z.y)) + (zh * s2.x) * v));
    // (the terms cancel by a factor of at most about 4: c1 = c2 = 1 near 1)
    return td_of(dd_add_quick(dd_add_quick(el, dd_add_quick(lt1.xy, lt2.xy)), lp));
}

double log_cr64(double x)
{
    if (isnan(x) || x == f64_inf()) return x + x;
    if (x == 0.0l) return -f64_inf();
    if (x < 0.0l) return f64_nan();
    if (x == 1.0l) return 0.0l;
    bool ok;
    double res = cr64_round_any(cr64_ln(x, false).xy, 2.11758236813575e-22l, ok);  // 2^-72
    if (ok) return res;
    double3 st = cr64_ln(x, true);
    return cr64_round3(st.x, st.y, st.z);
}
