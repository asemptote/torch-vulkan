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
// interpreted: one kernel for every program (each pipeline specialised to
// the program's set of ops: U_OPS, B_OPS below). Each op costs some decoding
// and register traffic on top of its arithmetic (about a fifth of a pass
// over memory: docs/log/M151), so a long chain no longer runs at memory
// speed, but well under the ops' separate kernels.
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
