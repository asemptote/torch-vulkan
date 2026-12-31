// Shared by shaders/fused.slang and fused_reduce.slang: element-wise ops
// run as a small program for each element (torch.compile's backend "vk":
// python/torch_vulkan/_fusion.py; docs/log/M151, M152). The including
// file has the T axis (f32, f16, bf16).
//
// The ops are unary.slang's and binary.slang's own (_unary_op.slang,
// _binary_op.slang), so each gives the bits its own kernel gives; compare
// and where work on 1.0 / 0.0. Everything is float32 inside; f16 and bf16
// read and write 16-bit tensors (_store16.slang), as the 16-bit element-wise
// kernels do. Inputs and outputs have the kernel's dtype.
//
// The program, uint words in device memory (csrc/fusion.cpp uploads the
// words the pass made; each workgroup copies them to shared memory), is
// interpreted (PROG=interp): one kernel for every program, each pipeline
// specialised to the program's set of ops (U_OPS, B_OPS below). Each op
// costs some decoding and register traffic on top of its arithmetic (about
// a fifth of a pass over memory: docs/log/M151), so a long chain no longer
// runs at memory speed, but well under the ops' separate kernels. On AMD
// GPUs a pipeline is instead specialised to the whole program (PROG=spec,
// below; docs/log/M208), with the same per-element arithmetic.
//   0  NIN, NOPS, NOUT         inputs (1..8), ops (0..32), outputs (1..4)
//   3  OUTREG0..3              each output's register
//   7  MODE0..7                per input: 0 element i; 1 element 0 (a
//                              scalar); 2 element (i / INNER) % LEN (a
//                              tensor broadcast along the other dims: a
//                              bias, a per-channel scale, a row's mean)
//   15 INNER0..7, 23 LEN0..7   (mode 2)
//   31 NCONST                  ops 0..NCONST-1 are constants (KIND 4), set
//                              once per thread: their registers are theirs
//   32 per op k (32 + 9 k)     KIND, CODE, DST, A, B, C (registers),
//                              ALPHA, BETA, GAMMA (float bits). KIND 0:
//                              unary op CODE of r[A]; 1: binary op CODE of
//                              r[A], r[B]; 2: compare CODE of r[A], r[B] as
//                              1.0 / 0.0; 3: r[A] != 0 ? r[B] : r[C]; 4: the
//                              constant ALPHA.
// Input k starts in register k.


#pragma once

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

static const int B_SCALAR = 1;  // (binary ops take b as it is: the pass folds alpha into a multiply)

// The op's scalar parameters, for _unary_op.slang and _binary_op.slang.
static float s_alpha = 0.0;
static float s_beta = 0.0;
static float s_gamma = 0.0;
float alpha() { return s_alpha; }
float beta() { return s_beta; }
float gamma() { return s_gamma; }

#include "_unary_op.slang"
#include "_binary_op.slang"

// The ops a pipeline runs (docs/log/M199): bit c of U_OPS0..2 for unary op
// code c, of B_OPS0..2 for binary op code c, specialisation constants
// csrc/fusion.cpp sets from the program. The driver removes every other
// op's code, so a program of a few cheap ops gets a kernel with the
// registers and the size those ops need, not those of every op (the
// correctly rounded functions among them). Unset: every op.
[vk::constant_id(0)] const uint U_OPS0 = 0xFFFFFFFFu;
[vk::constant_id(1)] const uint U_OPS1 = 0xFFFFFFFFu;
[vk::constant_id(2)] const uint U_OPS2 = 0xFFFFFFFFu;
[vk::constant_id(3)] const uint B_OPS0 = 0xFFFFFFFFu;
[vk::constant_id(4)] const uint B_OPS1 = 0xFFFFFFFFu;
[vk::constant_id(5)] const uint B_OPS2 = 0xFFFFFFFFu;

bool has_unary(uint c)
{
    return ((c < 32 ? U_OPS0 : (c < 64 ? U_OPS1 : U_OPS2)) >> (c & 31) & 1) != 0;
}

bool has_binary(uint c)
{
    return ((c < 32 ? B_OPS0 : (c < 64 ? B_OPS1 : B_OPS2)) >> (c & 31) & 1) != 0;
}

#define U_CASE(c) case c: if (has_unary(c)) return unary_op(c, x); break
#define B_CASE(c) case c: if (has_binary(c)) return binary_op(c, a, b); break

struct Params
{
    ST* out0;
    ST* out1;
    ST* out2;
    ST* out3;
    ST* in0;
    ST* in1;
    ST* in2;
    ST* in3;
    ST* in4;
    ST* in5;
    ST* in6;
    ST* in7;
    uint* prog;
    ST* red;    // (fused_reduce.slang: the reduced values)
    uint n;     // elements (fused_reduce.slang: rows x len)
    uint stride;  // grid stride: threads (fused_reduce.slang: workgroups)
    uint len;   // (fused_reduce.slang: elements reduced per row)
    uint red_spec;  // (fused_reduce.slang: register | kind << 8)
};

[[vk::push_constant]] ConstantBuffer<Params> p;

static const uint MAX_OPS = 32;
#if defined(PROG_spec)
[vk::constant_id(9)] const uint S_RED = 0u;  // (fused_reduce.slang's register)
#endif
static const uint REGS = 16;

groupshared uint prog[32 + 9 * MAX_OPS];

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

// The ops fusion takes (python/torch_vulkan/_fusion.py's table): each case
// is unary_op's own with its code a constant, so only these ops are
// compiled in (fewer registers than the whole switch: more threads in flight),
// and of those, only the program's in each pipeline (U_CASE, B_CASE).
#if defined(PROG_spec)
[noinline]
#endif
float fused_unary(uint code, float x)
{
    switch (code)
    {
    U_CASE(UNARY_NEG);
    U_CASE(UNARY_ABS);
    U_CASE(UNARY_RELU);
    U_CASE(UNARY_SQRT);
    U_CASE(UNARY_RSQRT);
    U_CASE(UNARY_RECIPROCAL);
    U_CASE(UNARY_EXP);
    U_CASE(UNARY_EXP2);
    U_CASE(UNARY_EXPM1);
    U_CASE(UNARY_LOG);
    U_CASE(UNARY_LOG2);
    U_CASE(UNARY_LOG1P);
    U_CASE(UNARY_SIN);
    U_CASE(UNARY_COS);
    U_CASE(UNARY_TANH);
    U_CASE(UNARY_SIGMOID);
    U_CASE(UNARY_ERF);
    U_CASE(UNARY_ERFC);
    U_CASE(UNARY_FLOOR);
    U_CASE(UNARY_CEIL);
    U_CASE(UNARY_TRUNC);
    U_CASE(UNARY_SILU);
    U_CASE(UNARY_MISH);
    U_CASE(UNARY_HARDSWISH);
    U_CASE(UNARY_HARDSIGMOID);
    U_CASE(UNARY_GELU);
    U_CASE(UNARY_GELU_TANH);
    U_CASE(UNARY_CLAMP);
    U_CASE(UNARY_HARDTANH);
    U_CASE(UNARY_LEAKY_RELU);
    default: break;
    }
    return x;
}

#if defined(PROG_spec)
[noinline]
#endif
float fused_binary(uint code, float a, float b)
{
    switch (code)
    {
    B_CASE(BINARY_ADD);
    B_CASE(BINARY_SUB);
    B_CASE(BINARY_MUL);
    B_CASE(BINARY_DIV);
    B_CASE(BINARY_MAXIMUM);
    B_CASE(BINARY_MINIMUM);
    B_CASE(BINARY_POW);
    B_CASE(BINARY_ATAN2);
    B_CASE(BINARY_GELU_BACKWARD);
    B_CASE(BINARY_GELU_TANH_BACKWARD);
    B_CASE(BINARY_SILU_BACKWARD);
    B_CASE(BINARY_SIGMOID_BACKWARD);
    B_CASE(BINARY_TANH_BACKWARD);
    B_CASE(BINARY_MISH_BACKWARD);
    B_CASE(BINARY_HARDSWISH_BACKWARD);
    B_CASE(BINARY_HARDSIGMOID_BACKWARD);
    B_CASE(BINARY_THRESHOLD_BACKWARD);
    B_CASE(BINARY_LEAKY_RELU_BACKWARD);
    B_CASE(BINARY_HARDTANH_BACKWARD);
    default: break;
    }
    return a;
}

#if defined(PROG_spec)
[noinline]
#endif
float compare(uint code, float a, float b)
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


#if defined(PROG_spec)
// The program's structure as specialisation constants (docs/log/M208): the
// pipeline is specialised to one program, its op loop unrolled, so the
// driver folds each op's dispatch and register numbers into straight-line
// code. The words in memory still give the ops' scalars (ALPHA, BETA,
// GAMMA, the constants' values) and the inputs' INNER and LEN.
//   constant_id 6   NIN | NOPS << 4 | NOUT << 10 | NCONST << 13
//   constant_id 7   MODE0..7, 2 bits each
//   constant_id 8   OUTREG0..3, 4 bits each
//   constant_id 16 + k  op k: KIND | CODE << 3 | DST << 10 | A << 14 |
//                       B << 18 | C << 22
[vk::constant_id(6)] const uint S_HEAD = 0u;
[vk::constant_id(7)] const uint S_MODES = 0u;
[vk::constant_id(8)] const uint S_OUTS = 0u;
#define S_OP(n) [vk::constant_id(16 + n)] const uint S_OP##n = 0u;
S_OP(0) S_OP(1) S_OP(2) S_OP(3) S_OP(4) S_OP(5) S_OP(6) S_OP(7)
S_OP(8) S_OP(9) S_OP(10) S_OP(11) S_OP(12) S_OP(13) S_OP(14) S_OP(15)
S_OP(16) S_OP(17) S_OP(18) S_OP(19) S_OP(20) S_OP(21) S_OP(22) S_OP(23)
S_OP(24) S_OP(25) S_OP(26) S_OP(27) S_OP(28) S_OP(29) S_OP(30) S_OP(31)

uint spec_op(uint o)
{
    switch (o)
    {
    case 0: return S_OP0; case 1: return S_OP1; case 2: return S_OP2; case 3: return S_OP3;
    case 4: return S_OP4; case 5: return S_OP5; case 6: return S_OP6; case 7: return S_OP7;
    case 8: return S_OP8; case 9: return S_OP9; case 10: return S_OP10; case 11: return S_OP11;
    case 12: return S_OP12; case 13: return S_OP13; case 14: return S_OP14; case 15: return S_OP15;
    case 16: return S_OP16; case 17: return S_OP17; case 18: return S_OP18; case 19: return S_OP19;
    case 20: return S_OP20; case 21: return S_OP21; case 22: return S_OP22; case 23: return S_OP23;
    case 24: return S_OP24; case 25: return S_OP25; case 26: return S_OP26; case 27: return S_OP27;
    case 28: return S_OP28; case 29: return S_OP29; case 30: return S_OP30; default: return S_OP31;
    }
}

[ForceInline]
void fused_setup(uint lid, inout float r[REGS])
{
    uint words = 32 + 9 * min(p.prog[1], MAX_OPS);
    for (uint w = lid; w < words; w += 64)
        prog[w] = p.prog[w];
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint k = 0; k < REGS; ++k)
        r[k] = 0.0;
    uint nconst = (S_HEAD >> 13) & 63u;
    [ForceUnroll]
    for (uint o = 0; o < MAX_OPS; ++o)
    {
        if (o < nconst)
            r[(spec_op(o) >> 10) & 15u] = asfloat(prog[38 + 9 * o]);
    }
}

[ForceInline]
void fused_element(uint i, inout float r[REGS])
{
    uint nin = S_HEAD & 15u, nops = (S_HEAD >> 4) & 63u, nout = (S_HEAD >> 10) & 7u;
    uint nconst = (S_HEAD >> 13) & 63u;
    [ForceUnroll]
    for (uint k = 0; k < 8; ++k)
    {
        if (k < nin)
        {
            uint mode = (S_MODES >> (2 * k)) & 3u;
            uint e = i;
            if (mode == 1)
                e = 0;
            else if (mode == 2)
                e = (i / prog[15 + k]) % prog[23 + k];
            r[k] = load_input(k, e);
        }
    }
    // (a plain loop over the program's ops: its bounds are specialisation
    // constants, so a driver that unrolls it folds each op's dispatch and
    // registers, as AMD's does. Unrolled here, over MAX_OPS slots, each
    // slot cost pipeline creation time whether the program used it or not:
    // about 0.7 s on AMD, 0.18 s on the HD 530. Mesa leaves the loop rolled,
    // so Intel GPUs keep the interpreter; docs/log/M208.)
    [loop]
    for (uint o = nconst; o < nops; ++o)
    {
        {
            uint w = spec_op(o);
            uint kind = w & 7u, code = (w >> 3) & 127u;
            float a = r[(w >> 14) & 15u], b = r[(w >> 18) & 15u], c = r[(w >> 22) & 15u];
            uint at = 32 + 9 * o;
            s_alpha = asfloat(prog[at + 6]);
            s_beta = asfloat(prog[at + 7]);
            s_gamma = asfloat(prog[at + 8]);
            float v;
            switch (kind)
            {
            case 0: v = fused_unary(code, a); break;
            case 1: v = fused_binary(code, a, b); break;
            case 2: v = compare(code, a, b); break;
            case 3: v = a != 0.0 ? b : c; break;
            default: v = s_alpha; break;
            }
            r[(w >> 10) & 15u] = v;
        }
    }
    [ForceUnroll]
    for (uint k = 0; k < 4; ++k)
    {
        if (k < nout)
            store_output(k, i, r[(S_OUTS >> (4 * k)) & 15u]);
    }
}
#else
// Copies the program to shared memory (every thread of the workgroup calls
// it), then sets the constants' registers (ops 0..NCONST-1, once per thread:
// their registers are theirs alone).
//
// (Indexed by register numbers from the program, the registers are an array:
// it may live in scratch memory, which makes an op cost about twice a
// fixed-register one, but switches over named registers or registers in
// shared memory measured no faster.)
[ForceInline]
void fused_setup(uint lid, inout float r[REGS])
{
    uint words = 32 + 9 * min(p.prog[1], MAX_OPS);  // (the program's own words only)
    for (uint w = lid; w < words; w += 64)
        prog[w] = p.prog[w];
    GroupMemoryBarrierWithGroupSync();
    for (uint k = 0; k < REGS; ++k)
        r[k] = 0.0;
    for (uint o = 0; o < prog[31]; ++o)
        r[prog[34 + 9 * o]] = asfloat(prog[38 + 9 * o]);
}

// Runs the program on element i: loads its inputs, runs the ops, stores its
// outputs; the registers keep the values.
[ForceInline]
void fused_element(uint i, inout float r[REGS])
{
    uint nin = prog[0], nops = prog[1], nout = prog[2];
    for (uint k = 0; k < nin; ++k)
    {
        uint mode = prog[7 + k], inner = prog[15 + k], len = prog[23 + k];
        r[k] = load_input(k, mode == 0 ? i : (mode == 1 ? 0 : (i / inner) % len));
    }
    for (uint o = prog[31]; o < nops; ++o)
    {
        uint at = 32 + 9 * o;
        uint kind = prog[at], code = prog[at + 1];
        float a = r[prog[at + 3]], b = r[prog[at + 4]], c = r[prog[at + 5]];
        s_alpha = asfloat(prog[at + 6]);
        s_beta = asfloat(prog[at + 7]);
        s_gamma = asfloat(prog[at + 8]);
        float v;
        switch (kind)
        {
        case 0: v = fused_unary(code, a); break;
        case 1: v = fused_binary(code, a, b); break;
        case 2: v = compare(code, a, b); break;
        case 3: v = a != 0.0 ? b : c; break;
        default: v = s_alpha; break;
        }
        r[prog[at + 2]] = v;
    }
    for (uint k = 0; k < nout; ++k)
        store_output(k, i, r[prog[3 + k]]);
}
#endif
