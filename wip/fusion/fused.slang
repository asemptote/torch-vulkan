// axis T: f32=float f16=float bf16=float
//
// Element-wise ops fused into one launch (torch.compile's backend "vk":
// python/torch_vulkan/_fusion.py; docs/log/M151). A chain such as GPT-2's
// tanh GELU, x * sigmoid(x) or a residual add after a bias is a small
// program over registers, run for each element: the inputs are read once,
// the outputs written once, and nothing in between goes through memory.
//
// The ops are unary.slang's and binary.slang's own (_unary_op.slang,
// _binary_op.slang), so each gives the bits its own kernel gives; compare
// and where work on 1.0 / 0.0. Everything is float32 inside; f16 and bf16
// read and write 16-bit tensors (_store16.slang), as the 16-bit element-wise
// kernels do. Inputs and outputs have the kernel's dtype.
//
// The program, uint words in device memory (copied to shared memory by each
// workgroup):
//   0  inputs, ops, outputs, -
//   4  per input (8): mode, inner, len (mode 0: element i; 1: element 0, a
//      scalar; 2: element (i / inner) % len, a vector broadcast along the
//      other dims, such as a bias or a per-channel scale)
//   28 per output (4): its register
//   32 per op (up to MAX_OPS): kind, code, dst, a, b, c, alpha, beta, gamma
//      (kind 0: unary op `code` of r[a]; 1: binary op `code` of r[a], r[b];
//      2: compare `code` of r[a], r[b] as 1.0 / 0.0; 3: r[a] != 0 ? r[b] :
//      r[c]; 4: the constant alpha. alpha, beta, gamma: float bits.)
// Inputs start in registers 0.. (inputs - 1).

#if defined(T_f16) || defined(T_bf16)
#define T_f32 1
#include "_store16.slang"
#define ST S16
#define LOAD(x) load16(x)
#define STORE(x) store16(x)
#else
#define ST float
#define LOAD(x) (x)
#define STORE(x) (x)
#endif
#include "_types.slang"
#include "opcodes.slang"

#define IS_FLOAT 1
#include "_fmath.slang"

static const int B_SCALAR = 1;  // (binary ops take b as it is: the host folds alpha into a multiply)

// The op's scalar parameters, for _unary_op.slang and _binary_op.slang.
static float s_alpha = 0.0;
static float s_beta = 0.0;
static float s_gamma = 0.0;
float alpha() { return s_alpha; }
float beta() { return s_beta; }
float gamma() { return s_gamma; }

#include "_unary_op.slang"
#include "_binary_op.slang"

struct Params
{
    ST* out0;
    ST* out1;
    ST* out2;
    ST* out3;
    uint* prog;
    ST* in0;
    ST* in1;
    ST* in2;
    ST* in3;
    ST* in4;
    ST* in5;
    ST* in6;
    ST* in7;
    uint n;
    uint stride;
};

[[vk::push_constant]] ConstantBuffer<Params> p;

static const uint MAX_OPS = 48;
static const uint PROG_WORDS = 32 + 9 * MAX_OPS;
static const uint REGS = 16;

groupshared uint prog[PROG_WORDS];

// (the pointers by a switch, not an array: Intel's Windows driver misreads
// dynamically indexed arrays in push constants)
float load_input(uint k, uint e)
{
    switch (k)
    {
    case 0: return LOAD(p.in0[e]);
    case 1: return LOAD(p.in1[e]);
    case 2: return LOAD(p.in2[e]);
    case 3: return LOAD(p.in3[e]);
    case 4: return LOAD(p.in4[e]);
    case 5: return LOAD(p.in5[e]);
    case 6: return LOAD(p.in6[e]);
    default: return LOAD(p.in7[e]);
    }
}

void store_output(uint k, uint i, float v)
{
    switch (k)
    {
    case 0: p.out0[i] = STORE(v); break;
    case 1: p.out1[i] = STORE(v); break;
    case 2: p.out2[i] = STORE(v); break;
    default: p.out3[i] = STORE(v); break;
    }
}

float compare(int code, float a, float b)
{
    switch (code)
    {
    case COMPARE_EQ: return a == b ? 1.0 : 0.0;
    case COMPARE_NE: return a != b ? 1.0 : 0.0;
    case COMPARE_LT: return a < b ? 1.0 : 0.0;
    case COMPARE_LE: return a <= b ? 1.0 : 0.0;
    case COMPARE_GT: return a > b ? 1.0 : 0.0;
    case COMPARE_GE: return a >= b ? 1.0 : 0.0;
    case COMPARE_LOGICAL_AND: return (a != 0.0 && b != 0.0) ? 1.0 : 0.0;
    case COMPARE_LOGICAL_OR: return (a != 0.0 || b != 0.0) ? 1.0 : 0.0;
    case COMPARE_LOGICAL_NOT: return a == 0.0 ? 1.0 : 0.0;
    case COMPARE_ISNAN: return isnan(a) ? 1.0 : 0.0;
    default: return 0.0;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID, uint3 lid: SV_GroupThreadID)
{
    for (uint w = lid.x; w < PROG_WORDS; w += 64)
        prog[w] = p.prog[w];
    GroupMemoryBarrierWithGroupSync();
    uint ninputs = prog[0], nops = prog[1], noutputs = prog[2];

    for (uint i = id.x; i < p.n; i += p.stride)
    {
        float r[REGS];
        for (uint k = 0; k < ninputs; ++k)
        {
            uint mode = prog[4 + 3 * k];
            uint e = mode == 0 ? i : (mode == 1 ? 0 : (i / prog[5 + 3 * k]) % prog[6 + 3 * k]);
            r[k] = load_input(k, e);
        }
        for (uint o = 0; o < nops; ++o)
        {
            uint at = 32 + 9 * o;
            uint kind = prog[at], code = prog[at + 1], dst = prog[at + 2];
            float a = r[prog[at + 3]], b = r[prog[at + 4]], c = r[prog[at + 5]];
            s_alpha = asfloat(prog[at + 6]);
            s_beta = asfloat(prog[at + 7]);
            s_gamma = asfloat(prog[at + 8]);
            float v;
            switch (kind)
            {
            case 0: v = unary_op(int(code), a); break;
            case 1: v = binary_op(int(code), a, b); break;
            case 2: v = compare(int(code), a, b); break;
            case 3: v = a != 0.0 ? b : c; break;
            default: v = s_alpha; break;
            }
            r[dst] = v;
        }
        for (uint k = 0; k < noutputs; ++k)
            store_output(k, i, r[prog[28 + k]]);
    }
}
