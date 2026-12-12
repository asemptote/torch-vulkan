// Shared by shaders/fused.slang, fused_reduce.slang and fused_norm.slang:
// element-wise ops run as a small program for each element (torch.compile's
// backend "vk": python/torch_vulkan/_fusion.py; docs/log/M151-M153). The including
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
// interpreted: one kernel for every program. Each op costs some decoding
// and register traffic on top of its arithmetic (about a fifth of a pass
// over memory: docs/log/M151), so a long chain no longer runs at memory
// speed, but well under the ops' separate kernels.
//   0  NIN, NOPS, NOUT         inputs (1..8), ops (0..32), outputs (1..4)
//   3  OUTREG0..3              each output's register, | 256 if the
//                              second phase stores it, | 512 if it is a
//                              row's value (fused_norm.slang)
//   7  MODE0..7                per input: 0 element i; 1 element 0 (a
//                              scalar); 2 element (i / INNER) % LEN (a
//                              tensor broadcast along the other dims: a
//                              bias, a per-channel scale, a row's mean);
//                              | 256: not read in the first phase, | 512:
//                              not in the second, | 2048: not by the ops
//                              on a row's values (fused_norm.slang's two
//                              passes over a row; the others have one)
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
    uint red_spec;  // (fused_reduce.slang: register | kind << 8;
                    // fused_norm.slang: its own, there)
};

[[vk::push_constant]] ConstantBuffer<Params> p;

static const uint MAX_OPS = 32;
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
// compiled in (fewer registers than the whole switch: more threads in flight).
float fused_unary(uint code, float x)
{
    switch (code)
    {
    case UNARY_NEG: return unary_op(UNARY_NEG, x);
    case UNARY_ABS: return unary_op(UNARY_ABS, x);
    case UNARY_RELU: return unary_op(UNARY_RELU, x);
    case UNARY_SQRT: return unary_op(UNARY_SQRT, x);
    case UNARY_RSQRT: return unary_op(UNARY_RSQRT, x);
    case UNARY_RECIPROCAL: return unary_op(UNARY_RECIPROCAL, x);
    case UNARY_EXP: return unary_op(UNARY_EXP, x);
    case UNARY_EXP2: return unary_op(UNARY_EXP2, x);
    case UNARY_EXPM1: return unary_op(UNARY_EXPM1, x);
    case UNARY_LOG: return unary_op(UNARY_LOG, x);
    case UNARY_LOG2: return unary_op(UNARY_LOG2, x);
    case UNARY_LOG1P: return unary_op(UNARY_LOG1P, x);
    case UNARY_SIN: return unary_op(UNARY_SIN, x);
    case UNARY_COS: return unary_op(UNARY_COS, x);
    case UNARY_TANH: return unary_op(UNARY_TANH, x);
    case UNARY_SIGMOID: return unary_op(UNARY_SIGMOID, x);
    case UNARY_ERF: return unary_op(UNARY_ERF, x);
    case UNARY_ERFC: return unary_op(UNARY_ERFC, x);
    case UNARY_FLOOR: return unary_op(UNARY_FLOOR, x);
    case UNARY_CEIL: return unary_op(UNARY_CEIL, x);
    case UNARY_TRUNC: return unary_op(UNARY_TRUNC, x);
    case UNARY_SILU: return unary_op(UNARY_SILU, x);
    case UNARY_MISH: return unary_op(UNARY_MISH, x);
    case UNARY_HARDSWISH: return unary_op(UNARY_HARDSWISH, x);
    case UNARY_HARDSIGMOID: return unary_op(UNARY_HARDSIGMOID, x);
    case UNARY_GELU: return unary_op(UNARY_GELU, x);
    case UNARY_GELU_TANH: return unary_op(UNARY_GELU_TANH, x);
    case UNARY_CLAMP: return unary_op(UNARY_CLAMP, x);
    case UNARY_HARDTANH: return unary_op(UNARY_HARDTANH, x);
    case UNARY_LEAKY_RELU: return unary_op(UNARY_LEAKY_RELU, x);
    default: return x;
    }
}

float fused_binary(uint code, float a, float b)
{
    switch (code)
    {
    case BINARY_ADD: return binary_op(BINARY_ADD, a, b);
    case BINARY_SUB: return binary_op(BINARY_SUB, a, b);
    case BINARY_MUL: return binary_op(BINARY_MUL, a, b);
    case BINARY_DIV: return binary_op(BINARY_DIV, a, b);
    case BINARY_MAXIMUM: return binary_op(BINARY_MAXIMUM, a, b);
    case BINARY_MINIMUM: return binary_op(BINARY_MINIMUM, a, b);
    case BINARY_POW: return binary_op(BINARY_POW, a, b);
    case BINARY_ATAN2: return binary_op(BINARY_ATAN2, a, b);
    case BINARY_GELU_BACKWARD: return binary_op(BINARY_GELU_BACKWARD, a, b);
    case BINARY_GELU_TANH_BACKWARD: return binary_op(BINARY_GELU_TANH_BACKWARD, a, b);
    case BINARY_SILU_BACKWARD: return binary_op(BINARY_SILU_BACKWARD, a, b);
    case BINARY_SIGMOID_BACKWARD: return binary_op(BINARY_SIGMOID_BACKWARD, a, b);
    case BINARY_TANH_BACKWARD: return binary_op(BINARY_TANH_BACKWARD, a, b);
    case BINARY_MISH_BACKWARD: return binary_op(BINARY_MISH_BACKWARD, a, b);
    case BINARY_HARDSWISH_BACKWARD: return binary_op(BINARY_HARDSWISH_BACKWARD, a, b);
    case BINARY_HARDSIGMOID_BACKWARD: return binary_op(BINARY_HARDSIGMOID_BACKWARD, a, b);
    case BINARY_THRESHOLD_BACKWARD: return binary_op(BINARY_THRESHOLD_BACKWARD, a, b);
    case BINARY_LEAKY_RELU_BACKWARD: return binary_op(BINARY_LEAKY_RELU_BACKWARD, a, b);
    case BINARY_HARDTANH_BACKWARD: return binary_op(BINARY_HARDTANH_BACKWARD, a, b);
    default: return a;
    }
}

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

// Runs ops first..last-1 of the program on element i, in phase 0 or 1:
// loads the inputs the phase reads, runs the ops, stores the phase's
// outputs (phase 1 also its rows' values, at the row's first element); the
// registers keep the values. Phase 3 (fused_norm.slang's ops on a row's
// values, once per row) loads the inputs it reads and stores nothing.
[ForceInline]
void fused_element(uint i, uint phase, uint first, uint last, inout float r[REGS])
{
    uint nin = prog[0], nout = phase == 3 ? 0 : prog[2];
    for (uint k = 0; k < nin; ++k)
    {
        uint mode = prog[7 + k], inner = prog[15 + k], len = prog[23 + k];
        if ((mode & (256u << phase)) != 0)
            continue;
        mode &= 255u;
        r[k] = load_input(k, mode == 0 ? i : (mode == 1 ? 0 : (i / inner) % len));
    }
    for (uint o = first; o < last; ++o)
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
    {
        uint w = prog[3 + k], at = w >> 8;
        if (at == phase)
            store_output(k, i, r[w & 255u]);
        else if (at == 2 && phase == 1 && i % p.len == 0)
            store_output(k, i / p.len, r[w & 255u]);
    }
}
