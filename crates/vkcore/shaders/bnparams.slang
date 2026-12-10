// axis T: f32=float f64=double f16=float bf16=float
//
// Batch norm's per-channel arithmetic in one launch, one thread per channel
// (normalization.cpp's batch_norm_impl did it in a dozen element-wise
// launches, #161). From the statistics (TRAIN: the batch's mean and biased
// variance, in T; else the running ones) and the optional weight and bias:
//   invstd = 1 / sqrt(var + eps)
//   TRAIN: running_mean = mean m + running_mean keep,
//          running_var = var factor m + running_var keep (factor = n / (n - 1))
//   ROUND16 (TRAIN, a 16-bit input without float32 parameters): mean and
//          invstd rounded to the 16-bit type
//   save_mean = mean, save_invstd = invstd
//   scale = invstd weight, shift = bias - mean scale (no bias: -(mean scale))
// Each operation rounded as the separate launches rounded it (the shaders
// are compiled with -fp-mode precise: no fused multiply-adds), so the
// results are the bits those gave, which match the CPU's.
//
// f16 and bf16: the parameters and running statistics are 16-bit tensors,
// read as float32 and the running statistics rounded once; everything else
// is the float32 kernel's.

#if defined(T_f16) || defined(T_bf16)
#define T_f32 1
#include "_store16.slang"
typedef S16 P;  // weight, bias, running statistics
#define LOAD(v) load16(v)
#define STORE(v) store16(v)
#else
typedef T P;
#define LOAD(v) (v)
#define STORE(v) (v)
#endif
#include "_fmath.slang"

struct Params
{
    T* mean;      // 0   [C] TRAIN: the batch mean
    T* var;       // 8   [C] TRAIN: the batch's biased variance
    P* rmean;     // 16  [C] running mean (HAS_RMEAN)
    P* rvar;      // 24  [C] running variance (HAS_RVAR)
    P* weight;    // 32  [C] (HAS_W)
    P* bias;      // 40  [C] (HAS_B)
    T* scale;     // 48  [C] outputs
    T* shift;     // 56
    T* smean;     // 64  save_mean
    T* sinvstd;   // 72  save_invstd
    uint2 eps;    // 80  scalars: T's bits (float: the low word)
    uint2 m;      // 88  momentum
    uint2 keep;   // 96  1 - momentum
    uint2 factor; // 104 n / (n - 1)
    uint C;       // 112
    uint flags;   // 116 HAS_RMEAN 1, HAS_RVAR 2, HAS_W 4, HAS_B 8, ROUND16 16
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)] const int TRAIN = 1;

T scalar(uint2 w)
{
#if defined(T_f64)
    return asdouble(w.x, w.y);
#else
    return asfloat(w.x);
#endif
}

#if defined(T_f16) || defined(T_bf16)
T round16(T v) { return load16(store16(v)); }
#else
T round16(T v) { return v; }
#endif

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    uint c = id.x;
    if (c >= p.C)
        return;
    uint f = p.flags;
    T eps = scalar(p.eps);
    T mean, invstd;
    if (TRAIN != 0)
    {
        mean = p.mean[c];
        T var = p.var[c];
        invstd = m_div(T(1), m_sqrt(var + eps));
        T m = scalar(p.m), keep = scalar(p.keep);
        if ((f & 1u) != 0)
        {
            T a = mean * m;
            T b = T(LOAD(p.rmean[c])) * keep;
            p.rmean[c] = STORE(a + b);
        }
        if ((f & 2u) != 0)
        {
            T unbiased = var * scalar(p.factor);
            T a = unbiased * m;
            T b = T(LOAD(p.rvar[c])) * keep;
            p.rvar[c] = STORE(a + b);
        }
        if ((f & 16u) != 0)
        {
            mean = round16(mean);
            invstd = round16(invstd);
        }
    }
    else
    {
        mean = T(LOAD(p.rmean[c]));
        T var = T(LOAD(p.rvar[c]));
        invstd = m_div(T(1), m_sqrt(var + eps));
    }
    T scale = invstd;
    if ((f & 4u) != 0)
        scale = invstd * T(LOAD(p.weight[c]));
    T ms = mean * scale;
    T shift = (f & 8u) != 0 ? T(LOAD(p.bias[c])) - ms : -ms;
    p.scale[c] = scale;
    p.shift[c] = shift;
    p.smean[c] = mean;
    p.sinvstd[c] = invstd;
}
