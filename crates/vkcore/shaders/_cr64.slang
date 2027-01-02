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

// 2^(j1/64) 2^(j2/4096) as a double-double (to 2^-104) and as a triple
double2 cr64_exp_t(int j1, int j2)
{
    return dd_mul(cr64_d2(CR64_EXP_T1[3 * j1], CR64_EXP_T1[3 * j1 + 1]),
                  cr64_d2(CR64_EXP_T2[3 * j2], CR64_EXP_T2[3 * j2 + 1]));
}

double3 cr64_exp_t3(int j1, int j2)
{
    return td_mul(cr64_d3(CR64_EXP_T1[3 * j1], CR64_EXP_T1[3 * j1 + 1], CR64_EXP_T1[3 * j1 + 2]),
                  cr64_d3(CR64_EXP_T2[3 * j2], CR64_EXP_T2[3 * j2 + 1], CR64_EXP_T2[3 * j2 + 2]));
}

// 2^(k/4096) e^r for r = hi + lo, |r| < 2^-13.4 (the fast path, with Ziv's
// test): e^r - 1 = r + p, p = r^2/2 + ... + r^5/120 (< 2^-28) in double, its
// rounding under 2^-80; y = T (1 + q) = T + T q
double cr64_exp_tail(double2 r, int k, out bool ok)
{
    double rh = r.x;
    double p = (rh * rh) * (0.5l + rh * (cr64_d(CR64_INV_FACT[3 * 3]) + rh * (cr64_d(CR64_INV_FACT[3 * 4])
                                                                             + rh * cr64_d(CR64_INV_FACT[3 * 5]))));
    double2 q = cr64_fast_two_sum(rh, r.y + p);
    double2 t = cr64_exp_t((k >> 6) & 63, k & 63);
    double2 tq = dd_mul(t, q);
    double2 y = cr64_two_sum(t.x, tq.x);
    y = cr64_fast_two_sum(y.x, (y.y + tq.y) + t.y);
    return cr64_round(double3(y.x, y.y, 0.0l), k >> 12, 5.29395592033937977e-23l, ok);  // 2^-74 (the error is under 2^-78)
}

// the same for r as a triple (the slow path)
double cr64_exp_tail_slow(double3 r, int k)
{
    bool ok;
    return cr64_round(td_mul(cr64_exp_t3((k >> 6) & 63, k & 63), cr64_exp_w(r)), k >> 12, 0.0l, ok);
}

// x = k ln2/4096 + r, k = 4096 e + 64 j1 + j2, |r| <= ln2/8192 (2^-13.5):
// r as hi + lo (slow = false) or as a triple. ln2/4096 = C1 + C2 + C3 + C4,
// C1 and C2 with 30 bits: k C1 and k C2 are exact (|k| < 2^23), and x - k C1
// is exact (k C1 is near x).
double3 cr64_exp_reduce(double x, double kf, bool slow)
{
    double a = x - kf * cr64_d(CR64_EXP_C[0]);
    double kc2 = kf * cr64_d(CR64_EXP_C[1]);
    if (slow)
    {
        double2 p3 = cr64_two_prod(kf, cr64_d(CR64_EXP_C[2]));
        double3 rt = td_add(double3(a, 0.0l, 0.0l), double3(-kc2, 0.0l, 0.0l));
        return td_add(rt, double3(-p3.x, -p3.y, -(kf * cr64_d(CR64_EXP_C[3]))));
    }
    double2 r = cr64_two_sum(a, -kc2);
    return td_of(cr64_two_sum(r.x, r.y - kf * cr64_d(CR64_EXP_C[2])));
}

double exp_cr64(double x)
{
    if (isnan(x)) return x + x;
    if (x > 709.782712893383973096l) return f64_inf();  // (0x40862e42fefa39ef: the largest x with a finite e^x)
    if (x < -745.2l) return 0.0l;                       // (e^x < 2^-1075, half the smallest subnormal)
    if (abs(x) < 5.5511151231257827e-17l) return 1.0l;  // |x| < 2^-54
    double kf = floor(x * cr64_d(CR64_EXP_C[4]) + 0.5l);
    int k = int(kf);
    bool ok;
    double res = cr64_exp_tail(cr64_exp_reduce(x, kf, false).xy, k, ok);
    if (ok) return res;
    return cr64_exp_tail_slow(cr64_exp_reduce(x, kf, true), k);
}

// 2^x = 2^(k/4096) e^(r' ln 2), r' = x - k/4096 (exact, |r'| <= 2^-13)
double exp2_cr64(double x)
{
    if (isnan(x)) return x + x;
    if (x >= 1024.0l) return f64_inf();
    if (x <= -1075.0l) return 0.0l;  // (2^-1075 is half of 2^-1074: to even)
    if (abs(x) < 5.5511151231257827e-17l) return 1.0l;  // |x| < 2^-54
    double kf = floor(x * 4096.0l + 0.5l);
    int k = int(kf);
    double rp = x - kf * 2.44140625e-4l;  // exact
    double3 l = cr64_d3(CR64_LN2_T[0], CR64_LN2_T[1], CR64_LN2_T[2]);
    double2 p = cr64_two_prod(rp, l.x);
    bool ok;
    double res = cr64_exp_tail(cr64_fast_two_sum(p.x, p.y + rp * l.y), k, ok);
    if (ok) return res;
    return cr64_exp_tail_slow(td_mul(double3(rp, 0.0l, 0.0l), l), k);
}

// e^r - 1 for r = hi + lo, |r| < 2^-13.4, accurate relative to itself (about
// 2^-80): r + r^2/2 as a double-double, r^3 (1/6 + r/24 + r^2/120 + r^3/720)
// in double
double2 cr64_expm1_q(double2 r)
{
    double rh = r.x;
    double2 s2 = cr64_two_prod(rh, rh);
    double p3 = (rh * s2.x) * (cr64_d(CR64_INV_FACT[3 * 3]) + rh * (cr64_d(CR64_INV_FACT[3 * 4])
                    + rh * (cr64_d(CR64_INV_FACT[3 * 5]) + rh * cr64_d(CR64_INV_FACT[3 * 6]))));
    double2 t = cr64_two_sum(rh, 0.5l * s2.x);
    return cr64_fast_two_sum(t.x, t.y + ((r.y + (0.5l * s2.y + rh * r.y)) + p3));
}

// e^x - 1 for |x| < 2^-10 as a triple (the slow path): x + x^2 w,
// w = 1/2 + x/6 + ...: 1/8!..1/13! in double, 1/4!..1/7! double-double,
// 1/2 and 1/3! triple
double3 cr64_expm1_slow(double x)
{
    double v = 0.0l;
    [ForceUnroll]
    for (int k = 13; k >= 8; k--)
        v = cr64_d(CR64_INV_FACT[3 * k]) + x * v;
    double2 w = double2(v, 0.0l);
    double2 xx = double2(x, 0.0l);
    [ForceUnroll]
    for (int k = 7; k >= 4; k--)
        w = dd_add(cr64_inv_fact(k).xy, dd_mul(xx, w));
    double3 xt = double3(x, 0.0l, 0.0l);
    double3 wt = td_of(w);
    wt = td_add(cr64_inv_fact(3), td_mul(xt, wt));
    wt = td_add(cr64_inv_fact(2), td_mul(xt, wt));
    return td_add(xt, td_mul(td_of(cr64_two_prod(x, x)), wt));
}

// e^x - 1 = 2^e (T (1 + q) - 2^-e), T = 2^(j1/64) 2^(j2/4096): T - 2^-e by
// a two-sum (exact), so the cancellation near 0 loses nothing (for k = 0 the
// result is q itself). The slow path takes the series on x for |x| < 2^-10,
// where T e^r - 1 in triple-double is not accurate enough relative to the
// result.
double expm1_cr64(double x)
{
    if (isnan(x)) return x + x;
    if (x > 709.782712893383973096l) return f64_inf();  // (as exp: the -1 cannot move it)
    if (x < -37.5l) return -1.0l;                       // e^x < 2^-54: -1 + e^x rounds to -1
    if (abs(x) < 5.5511151231257827e-17l) return x;     // |x| < 2^-54: x + x^2/2 rounds to x
    double kf = floor(x * cr64_d(CR64_EXP_C[4]) + 0.5l);
    int k = int(kf);
    int e = k >> 12;  // e in [-55, 1023]
    // 2^-e (dropped for e > 1021, where it is below 2^-1021 of the rest)
    double sub = e <= 1021 ? bit_cast<double>(uint64_t(1023 - e) << 52) : 0.0l;
    // 2^e as two factors, each a normal double
    double p1 = bit_cast<double>(uint64_t(1023 + e / 2) << 52), p2 = bit_cast<double>(uint64_t(1023 + e - e / 2) << 52);
    double2 t = cr64_exp_t((k >> 6) & 63, k & 63);
    double2 q = cr64_expm1_q(cr64_exp_reduce(x, kf, false).xy);
    // (T - 2^-e and T q cancel by a factor of at most about 3)
    double2 d = dd_add_quick(dd_add_quick(cr64_two_sum(t.x, -sub), double2(t.y, 0.0l)), dd_mul(t, q));
    bool ok;
    double res = cr64_round_any(d, 5.29395592033937977e-23l, ok);  // 2^-74
    if (ok) return (res * p1) * p2;  // (exact: the result is normal)
    if (abs(x) < 9.765625e-4l)  // (e^x - 1 itself: no 2^e to scale by)
    {
        double3 st = cr64_expm1_slow(x);
        return cr64_round3(st.x, st.y, st.z);
    }
    double3 st = td_add(td_mul(cr64_exp_t3((k >> 6) & 63, k & 63), cr64_exp_w(cr64_exp_reduce(x, kf, true))),
                        double3(-sub, 0.0l, 0.0l));
    return (cr64_round3(st.x, st.y, st.z) * p1) * p2;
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

// ln x (k = 0), log2 x (k = 1) or log10 x (k = 2): ln x times 1/ln 2 or
// 1/ln 10 (double-double on the fast path, triple-double on the slow one)
double cr64_log_k(double x, int k)
{
    if (isnan(x) || x == f64_inf()) return x + x;
    if (x == 0.0l) return -f64_inf();
    if (x < 0.0l) return f64_nan();
    if (x == 1.0l) return 0.0l;
    double3 kt = k == 1 ? cr64_d3(CR64_INV_LN2[0], CR64_INV_LN2[1], CR64_INV_LN2[2])
                        : cr64_d3(CR64_INV_LN10[0], CR64_INV_LN10[1], CR64_INV_LN10[2]);
    bool ok;
    double2 s = cr64_ln(x, false).xy;
    if (k != 0) s = dd_mul(s, kt.xy);
    double res = cr64_round_any(s, 2.11758236813575e-22l, ok);  // 2^-72
    if (ok) return res;
    double3 st = cr64_ln(x, true);
    if (k != 0) st = td_mul(st, kt);
    return cr64_round3(st.x, st.y, st.z);
}

double log_cr64(double x) { return cr64_log_k(x, 0); }

// ---------------------------------------------------------------- x^y

// pow's slow path: y ln x and e^t in triple-double. A call, not inlined: with
// it inlined the fast path ran 4 times slower on the HD 530 (M288).
[noinline] double pow_cr64_slow(double x, double y, double kf, int k)
{
    double3 lt = cr64_ln(x, true);
    double3 tt3 = td_mul(double3(y, 0.0l, 0.0l), lt);
    double3 rt = td_add(cr64_exp_reduce(tt3.x, kf, true), double3(tt3.y, tt3.z, 0.0l));
    return cr64_exp_tail_slow(rt, k);
}

// x^y for finite x > 0 and finite y != 0 (#391, M288): e^(y ln x) with ln x
// as a double-double (about 2^-78 relative) and y ln x = t as a double-double
// (y exact): |t| <= 745 gives t within 2^-68 absolute, so the fast path's
// result is within about 2^-67 relative, and Ziv's test at 2^-64 decides it
// or the slow path redoes it in triple-double (ln x to about 2^-135). A
// result exactly halfway between two doubles (x^n for some x of 27 bits or
// fewer) is left to the slow path's nearest, as the CPU's pow.
double pow_cr64(double x, double y)
{
    if (x == 1.0l) return 1.0l;  // (also (-1)^y for even y, after the caller's negation)
    if (abs(y) > 1.180591620717411303424e21l)  // |y| > 2^70: |y ln x| > 2^17 for x != 1
        return (x > 1.0l) == (y > 0.0l) ? f64_inf() : 0.0l;
    double2 l = cr64_ln(x, false).xy;
    double2 t = cr64_two_prod(y, l.x);
    t = cr64_fast_two_sum(t.x, t.y + y * l.y);
    if (t.x > 709.79l) return f64_inf();  // (e^t overflows from 709.7827)
    if (t.x < -745.2l) return 0.0l;      // (under half the smallest subnormal from -745.1332)
    double kf = floor(t.x * cr64_d(CR64_EXP_C[4]) + 0.5l);
    int k = int(kf);
    double2 r = dd_add(cr64_exp_reduce(t.x, kf, false).xy, double2(t.y, 0.0l));
    double rh = r.x;
    double p = (rh * rh) * (0.5l + rh * (cr64_d(CR64_INV_FACT[3 * 3]) + rh * (cr64_d(CR64_INV_FACT[3 * 4])
                                                                             + rh * cr64_d(CR64_INV_FACT[3 * 5]))));
    double2 q = cr64_fast_two_sum(rh, r.y + p);
    double2 tt = cr64_exp_t((k >> 6) & 63, k & 63);
    double2 tq = dd_mul(tt, q);
    double2 yv = cr64_two_sum(tt.x, tq.x);
    yv = cr64_fast_two_sum(yv.x, (yv.y + tq.y) + tt.y);
    bool ok;
    double res = cr64_round(double3(yv.x, yv.y, 0.0l), k >> 12, 5.42101086242752217e-20l, ok);  // 2^-64
    if (ok) return res;
    return pow_cr64_slow(x, y, kf, k);
}
double log2_cr64(double x) { return cr64_log_k(x, 1); }
double log10_cr64(double x) { return cr64_log_k(x, 2); }

// ln(1 + x): 1 + x = a + b exactly (two-sum), ln(a + b) = ln a + ln(1 + d),
// d = b / a (|d| <= 2^-53) as a double-double, ln(1 + d) = d - d^2/2. The
// slow path takes the series on x itself for |x| < 2^-7 (d - d^2/2 is not
// accurate enough there relative to the result).
double log1p_cr64(double x)
{
    if (isnan(x)) return x + x;
    if (x == -1.0l) return -f64_inf();
    if (x < -1.0l) return f64_nan();
    if (x == f64_inf()) return x;
    if (abs(x) < 5.5511151231257827e-17l) return x;  // |x| < 2^-54: x - x^2/2 rounds to x
    double2 a = cr64_two_sum(1.0l, x);
    double q = a.y / a.x;
    double q2 = 0.0l;  // (for a > 2^995, |d| < 2^-995: its double is plenty, and Dekker's split would overflow)
    if (a.x < 4.0e299l)
    {
        double2 pq = cr64_two_prod(q, a.x);
        q2 = ((a.y - pq.x) - pq.y) / a.x;  // (a.y - pq.x exact: pq.x is within a few ulps of a.y)
    }
    double2 d = cr64_fast_two_sum(q, q2 - 0.5l * q * q);
    bool ok;
    // (ln a and d cancel by a factor of at most about 2)
    double res = cr64_round_any(dd_add_quick(cr64_ln(a.x, false).xy, d), 2.11758236813575e-22l, ok);  // 2^-72
    if (ok) return res;
    double3 st = abs(x) < 0.0078125l ? cr64_log1p_slow(double2(x, 0.0l))
                                     : td_add(cr64_ln(a.x, true), double3(d.x, d.y, 0.0l));
    return cr64_round3(st.x, st.y, st.z);
}

// ---------------------------------------------------------------- sinh, cosh, tanh

// a / b for double-doubles, b > 0, about 2^-100 relative: a.x / b.x from the
// GPU's reciprocal (a few ulps off), then a second term from the residual
// (a.x - p.x is exact: p.x is within a few ulps of a.x)
double2 dd_div(double2 a, double2 b)
{
    double rb = 1.0l / b.x;
    double q = a.x * rb;
    double2 p = cr64_two_prod(q, b.x);
    double r = (((a.x - p.x) - p.y) + a.y) - q * b.y;
    return cr64_fast_two_sum(q, r * rb);
}

// a / b for triple-doubles, b > 0, about 2^-150 relative: four quotient
// terms, each from the exact-enough residual of the ones before
double3 td_div(double3 a, double3 b)
{
    double q0 = a.x / b.x;
    double3 r = td_add(a, -td_mul(double3(q0, 0.0l, 0.0l), b));
    double q1 = r.x / b.x;
    r = td_add(r, -td_mul(double3(q1, 0.0l, 0.0l), b));
    double q2 = r.x / b.x;
    r = td_add(r, -td_mul(double3(q2, 0.0l, 0.0l), b));
    return td_add(td_renorm(q0, q1, q2), double3(r.x / b.x, 0.0l, 0.0l));
}

// e^x - 1 for 2^-27 <= x <= 40 as a double-double, about 2^-78 relative:
// expm1's fast path, 2^e (T (1 + q) - 2^-e), with the scaling by 2^e (e <= 58)
// done before rounding
double2 cr64_expm1_dd(double x)
{
    double kf = floor(x * cr64_d(CR64_EXP_C[4]) + 0.5l);
    int k = int(kf);
    int e = k >> 12;
    double sub = bit_cast<double>(uint64_t(1023 - e) << 52), s = bit_cast<double>(uint64_t(1023 + e) << 52);
    double2 t = cr64_exp_t((k >> 6) & 63, k & 63);
    double2 q = cr64_expm1_q(cr64_exp_reduce(x, kf, false).xy);
    double2 d = dd_add_quick(dd_add_quick(cr64_two_sum(t.x, -sub), double2(t.y, 0.0l)), dd_mul(t, q));
    return d * s;
}

// the same as a triple-double, about 2^-130 relative (the series on x for
// x < 2^-10, where T e^r - 1 cancels)
double3 cr64_expm1_td(double x)
{
    if (x < 9.765625e-4l) return cr64_expm1_slow(x);
    double kf = floor(x * cr64_d(CR64_EXP_C[4]) + 0.5l);
    int k = int(kf);
    int e = k >> 12;
    double sub = bit_cast<double>(uint64_t(1023 - e) << 52), s = bit_cast<double>(uint64_t(1023 + e) << 52);
    double3 y = td_mul(cr64_exp_t3((k >> 6) & 63, k & 63), cr64_exp_w(cr64_exp_reduce(x, kf, true)));
    return td_add(y, double3(-sub, 0.0l, 0.0l)) * s;
}

// (e^a + sgn e^-a) / 2 for 40 < a <= 711: e^a / 2 by exp's paths (k - 4096:
// the exponent one less), with e^a 2^-e = y. e^-a / 2 is under 2^-115 of
// e^a / 2, inside the fast path's rounding test; the slow path adds it, as
// sgn / (y 2^2e) next to y, since a value of e^a / 2 that close to a
// rounding boundary is not ruled out.
double cr64_exp_half(double a, double sgn)
{
    double kf = floor(a * cr64_d(CR64_EXP_C[4]) + 0.5l);
    int k = int(kf);
    int e = k >> 12;  // e in [57, 1025]
    bool ok;
    double res = cr64_exp_tail(cr64_exp_reduce(a, kf, false).xy, k - 4096, ok);
    if (ok) return res;
    double3 y = td_mul(cr64_exp_t3((k >> 6) & 63, k & 63), cr64_exp_w(cr64_exp_reduce(a, kf, true)));
    if (e <= 80)  // (beyond, 2^-2e is far below the triple's precision)
        y = td_add(y, double3(sgn * (1.0l / y.x) * bit_cast<double>(uint64_t(1023 - 2 * e) << 52), 0.0l, 0.0l));
    return cr64_round(y, e - 1, 0.0l, ok);
}

// sinh (kind 0), cosh (1) and tanh (2) in one body, as _cr32.slang's three
// (M147, M148), with u = e^b - 1, b = |x| (2|x| for tanh), w = 1 + u:
//   sinh = (u + u / w) / 2, cosh = (w + 1 / w) / 2, tanh = u / (u + 2),
// that is P + N / D, halved for sinh and cosh. One body, not three: every
// call is inlined whole, and the AMD driver's compile time grows with the
// whole module, whichever op a pipeline runs (M148). |x| < 2^-27 gives x
// (sinh, tanh) or 1 (cosh); sinh and cosh beyond 40 go to cr64_exp_half;
// tanh from 19.1 is 1 (1 - tanh x < 2^-54 from 19.06).
double hyp_cr64(double x, int kind)
{
    double a = abs(x);
    if (isnan(x)) return x + x;
    if (a < 7.450580596923828125e-9l) return kind == 1 ? 1.0l : x;  // x^3/6, x^3/3, x^2/2: under half an ulp
    double r;
    if (kind == 2 && a >= 19.1l) r = 1.0l;
    else if (kind != 2 && a > 711.0l) r = f64_inf();
    else if (kind != 2 && a > 40.0l) r = cr64_exp_half(a, kind == 1 ? 1.0l : -1.0l);
    else
    {
        double b = kind == 2 ? a + a : a;
        double h = kind == 2 ? 1.0l : 0.5l;
        double2 u = cr64_expm1_dd(b);
        double2 w = dd_add(double2(1.0l, 0.0l), u);
        double2 n = kind == 1 ? double2(1.0l, 0.0l) : u;
        double2 d = kind == 2 ? dd_add(double2(2.0l, 0.0l), u) : w;
        double2 q = dd_div(n, d);
        double2 s = kind == 2 ? q : dd_add(kind == 0 ? u : w, q);
        bool ok;
        r = cr64_round_any(s * h, 5.29395592033937977e-23l, ok);  // 2^-74
        if (!ok)
        {
            double3 ut = cr64_expm1_td(b);
            double3 wt = td_add(double3(1.0l, 0.0l, 0.0l), ut);
            double3 nt = kind == 1 ? double3(1.0l, 0.0l, 0.0l) : ut;
            double3 dt = kind == 2 ? td_add(double3(2.0l, 0.0l, 0.0l), ut) : wt;
            double3 qt = td_div(nt, dt);
            double3 st = (kind == 2 ? qt : td_add(kind == 0 ? ut : wt, qt)) * h;
            r = cr64_round3(st.x, st.y, st.z);
        }
    }
    return kind == 1 || x >= 0.0l ? r : -r;
}

double sinh_cr64(double x) { return hyp_cr64(x, 0); }
double cosh_cr64(double x) { return hyp_cr64(x, 1); }
double tanh_cr64(double x) { return hyp_cr64(x, 2); }

// ---------------------------------------------------------------- erf

// erf x (M210), as erf_cr32 (M149) in double-double and triple-double. For
// a = |x|:
// - a > 5.9215872 (0x4017afb48dc96626, the largest a with erf a below
//   1 - 2^-54): 1;
// - a < 2^-27: (2/sqrt(pi)) a (1 - a^2/3), and a^4/10 on the slow path,
//   with a = m 2^e so that subnormal results round as the rest;
// - otherwise erf's Taylor series at the nearest c = i/8 (|t| = |a - c| <=
//   1/16, t exact), term k under about 2^(-5.5 k) of the result: fast path
//   f_16..f_8 in double, f_7..f_0 double-double (about 2^-80); slow path
//   f_26..f_18 in double, f_17..f_8 double-double, f_7..f_0 triple-double
//   (about 2^-135). CR64_ERF holds each i's 53 doubles: triples for k <= 7
//   (at 3k), pairs for 8..17 (at 24 + 2(k - 8)), doubles for 18..26 (at 44 +
//   k - 18).
double erf_cr64(double x)
{
    if (isnan(x)) return x + x;
    double a = abs(x);
    double r;
    bool ok;
    if (a > 5.9215871957945065l)  // (0x4017afb48dc96626)
        r = 1.0l;
    else if (a < 7.450580596923828125e-9l)  // a < 2^-27: the next term, a^4/10, under 2^-108
    {
        if (a == 0.0l) return x;
        // a = m 2^e, m in [1, 2) (subnormal a scaled by 2^53 first, exactly)
        bool sub = a < 2.2250738585072014e-308l;
        uint64_t ab = bit_cast<uint64_t>(sub ? a * 9007199254740992.0l : a);
        int e = int(ab >> 52) - 1023 - (sub ? 53 : 0);
        double m = bit_cast<double>((ab & 0x000fffffffffffffull) | 0x3ff0000000000000ull);
        double a2 = a * a;  // (under 2^-54; 0 for the smallest a, where it no longer matters)
        double2 y = dd_mul(dd_mul(cr64_d2(CR64_ERF[3], CR64_ERF[4]), double2(m, 0.0l)),
                           cr64_two_sum(1.0l, -a2 * 0.33333333333333331l));
        r = cr64_round(double3(y.x, y.y, 0.0l), e, 5.29395592033937977e-23l, ok);  // 2^-74
        if (!ok)
        {
            double3 q = td_mul(td_of(cr64_two_prod(a, a)), cr64_inv_k(3));  // a^2 / 3
            double3 w = td_add(td_add(double3(1.0l, 0.0l, 0.0l), -q), double3((a2 * a2) * 0.10000000000000001l, 0.0l, 0.0l));
            double3 yt = td_mul(td_mul(cr64_d3(CR64_ERF[3], CR64_ERF[4], CR64_ERF[5]), double3(m, 0.0l, 0.0l)), w);
            r = cr64_round(yt, e, 0.0l, ok);
        }
    }
    else
    {
        // the nearest i/8, from a 16 (exact), as in erf_cr32
        int i = (int(a * 16.0l) + 1) >> 1;
        double t = a - double(i) * 0.125l;
        int b = 53 * i;
        double p = cr64_d(CR64_ERF[b + 40]);  // f_16's hi
        [ForceUnroll]
        for (int k = 15; k >= 8; k--)
            p = cr64_d(CR64_ERF[b + 24 + 2 * (k - 8)]) + t * p;
        double2 y = double2(p, 0.0l);
        [ForceUnroll]
        for (int k = 7; k >= 0; k--)
            y = dd_add(cr64_d2(CR64_ERF[b + 3 * k], CR64_ERF[b + 3 * k + 1]), dd_mul(y, double2(t, 0.0l)));
        r = cr64_round_any(y, 5.29395592033937977e-23l, ok);  // 2^-74
        if (!ok)
        {
            double pt = cr64_d(CR64_ERF[b + 52]);
            for (int k = 25; k >= 18; k--)
                pt = cr64_d(CR64_ERF[b + 44 + k - 18]) + t * pt;
            double2 d = double2(pt, 0.0l);
            for (int k = 17; k >= 8; k--)
                d = dd_add(cr64_d2(CR64_ERF[b + 24 + 2 * (k - 8)], CR64_ERF[b + 25 + 2 * (k - 8)]), dd_mul(d, double2(t, 0.0l)));
            double3 yt = td_of(d);
            for (int k = 7; k >= 0; k--)
                yt = td_add(cr64_d3(CR64_ERF[b + 3 * k], CR64_ERF[b + 3 * k + 1], CR64_ERF[b + 3 * k + 2]),
                            td_mul(yt, double3(t, 0.0l, 0.0l)));
            r = cr64_round3(yt.x, yt.y, yt.z);
        }
    }
    return x < 0.0l ? -r : r;
}
