// axis T: f32=float f16=float bf16=float
// axis PROG: slots=2
//
// A reduction over each row fused with the element-wise ops on both sides
// of it, as RMSNorm's `x * rsqrt(mean(x * x) + eps) * w` (torch.compile's
// backend "vk": python/torch_vulkan/_fusion.py; docs/log/M251). One
// program (_fused.slang's words and slots) in three phases, by op index:
//
//   ops NCONST .. P_END   per element, the prologue: what the reduction
//                         reads (register S_RED), as fused_reduce.slang
//                         runs it;
//   ops P_END .. S_END    once per row, on the row's scalars: the
//                         reduced value (register RED_DST), the row's
//                         element of inputs with one per row (IN_S: an
//                         RMSNorm backward's saved rsqrt) and what is
//                         made from them (`+ eps`, rsqrt);
//   ops S_END .. NOPS     per element again, the epilogue, which reads the
//                         row's scalars from their registers.
//
// Each workgroup takes a row at a time. The reduction is
// fused_reduce.slang's, in the same order (thread t adds elements t, t +
// 64, ..., then a tree over the 64 threads), and the reduced value and the
// scalars the epilogue reads are rounded to the dtype as the separate
// kernels' stores round them: the row kernel gives the bits fused_reduce
// and the two element-wise kernels after it give. Each phase loads only its
// own inputs; the epilogue reads the row's elements again (from the cache,
// mostly) rather than keeping them.
//
// Outputs: per output, where it is made (2 bits): 0 the epilogue, 1 the
// prologue (both one element each), 2 the row (one value per row, written
// after the scalar phase, as the reduced tensor of fused_reduce is).

#include "_fused.slang"

//   constant_id 10  P_END | S_END << 6 | RED_DST << 12 | KIND << 16 |
//                   IN_S << 20 (KIND: 0 sum, 1 mean, 2 maximum; IN_S:
//                   the inputs the scalar phase reads, one per row or
//                   one in all)
//   constant_id 11  inputs the prologue reads (8 bits) | the epilogue's
//                   << 8 | each output's phase (2 bits) << 16
//   constant_id 12  registers rounded to the dtype after the scalar phase
//                   (16 bits) | the prologue's outputs the epilogue reads
//                   back, into their registers (4 bits) << 16
[vk::constant_id(10)] const uint S_ROW = 0u;
[vk::constant_id(11)] const uint S_ROWIO = 0u;
[vk::constant_id(12)] const uint S_ROUND = 0u;
static const uint P_END = S_ROW & 63u;
static const uint S_END = (S_ROW >> 6) & 63u;
static const uint RED_DST = (S_ROW >> 12) & 15u;
static const uint KIND = (S_ROW >> 16) & 3u;
static const uint IN_S = (S_ROW >> 20) & 255u;
static const uint IN_P = S_ROWIO & 255u;
static const uint IN_E = (S_ROWIO >> 8) & 255u;
#define WHERE(k) ((S_ROWIO >> (16 + 2 * k)) & 3u)

groupshared float partial[64];

float combine(uint kind, float a, float b)
{
    if (kind == 2)
        return (isnan(a) || a > b) ? a : (isnan(b) ? b : max(a, b));
    return a + b;
}

#define ROW_SLOT(n) \
    if (n >= NCONST && n >= lo && n < hi && n < NOPS) \
        SLOT_BODY(n)

// Ops lo .. hi of the program.
[ForceInline]
void row_ops(inout float r[REGS], uint lo, uint hi)
{
    ROW_SLOT(0) ROW_SLOT(1) ROW_SLOT(2) ROW_SLOT(3) ROW_SLOT(4) ROW_SLOT(5) ROW_SLOT(6) ROW_SLOT(7)
    ROW_SLOT(8) ROW_SLOT(9) ROW_SLOT(10) ROW_SLOT(11) ROW_SLOT(12) ROW_SLOT(13) ROW_SLOT(14) ROW_SLOT(15)
    ROW_SLOT(16) ROW_SLOT(17) ROW_SLOT(18) ROW_SLOT(19) ROW_SLOT(20) ROW_SLOT(21) ROW_SLOT(22) ROW_SLOT(23)
    ROW_SLOT(24) ROW_SLOT(25) ROW_SLOT(26) ROW_SLOT(27) ROW_SLOT(28) ROW_SLOT(29) ROW_SLOT(30) ROW_SLOT(31)
}

#define ROW_IN(k) \
    if (IN##k && ((mask >> k) & 1u) != 0) \
        r[k] = load_input(k, MODE##k == 0 ? i : (MODE##k == 1 ? 0 : (i / prog[15 + k]) % prog[23 + k]));

// The inputs in `mask`, for element i.
[ForceInline]
void row_inputs(uint i, inout float r[REGS], uint mask)
{
    ROW_IN(0) ROW_IN(1) ROW_IN(2) ROW_IN(3) ROW_IN(4) ROW_IN(5) ROW_IN(6) ROW_IN(7)
}

#define ROW_IN_S(k) \
    if (IN##k && ((IN_S >> k) & 1u) != 0) \
        r[k] = load_input(k, MODE##k == 1 ? 0 : row);

// The scalar phase's inputs, for the row: element `row` of a tensor with
// one per row (mode 2 to the epilogue), element 0 of a scalar.
[ForceInline]
void row_scalar_inputs(uint row, inout float r[REGS])
{
    ROW_IN_S(0) ROW_IN_S(1) ROW_IN_S(2) ROW_IN_S(3) ROW_IN_S(4) ROW_IN_S(5) ROW_IN_S(6) ROW_IN_S(7)
}

#define ROW_OUT(k) \
    if (OUT##k && WHERE(k) == phase) \
        store_output(k, i, r[OUTREG##k]);

// The outputs made in `phase`, at index i (an element's, or the row's).
[ForceInline]
void row_outputs(uint i, inout float r[REGS], uint phase)
{
    ROW_OUT(0) ROW_OUT(1) ROW_OUT(2) ROW_OUT(3)
}

#define ROW_RELOAD(k) \
    if (OUT##k && ((S_ROUND >> (16 + k)) & 1u) != 0) \
        r[OUTREG##k] = load_output(k, i);

// Output k's element i: what this thread stored there in the prologue (the
// same thread, the same index: program order makes it visible), rounded
// as the separate kernels' store and load round it.
[ForceInline]
float load_output(uint k, uint i)
{
    switch (k)
    {
    case 0: return LOAD(p.out0[i]);
    case 1: return LOAD(p.out1[i]);
    case 2: return LOAD(p.out2[i]);
    default: return LOAD(p.out3[i]);
    }
}

#define ROUND_REG(k) \
    if (((S_ROUND >> k) & 1u) != 0) \
        r[k] = LOAD(STORE(r[k]));

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID)
{
    float r[REGS];
    fused_setup(lid.x, r);
    uint rows = p.n / p.len;
    for (uint row = gid.x; row < rows; row += p.stride)
    {
        // the prologue and the reduction (fused_reduce.slang's order)
        float acc = KIND == 2 ? -1.0 / 0.0 : 0.0;
        for (uint j = lid.x; j < p.len; j += 64)
        {
            uint i = row * p.len + j;
            row_inputs(i, r, IN_P);
            row_ops(r, NCONST, P_END);
            row_outputs(i, r, 1);
            acc = combine(KIND, acc, r[S_RED]);
        }
        partial[lid.x] = acc;
        GroupMemoryBarrierWithGroupSync();
        for (uint s = 32; s > 0; s >>= 1)
        {
            if (lid.x < s)
                partial[lid.x] = combine(KIND, partial[lid.x], partial[lid.x + s]);
            GroupMemoryBarrierWithGroupSync();
        }
        float v = partial[0];
        GroupMemoryBarrierWithGroupSync();  // (partial is reused by the next row)
        // (as fused_reduce.slang stores it, and the next kernel reads it)
        r[RED_DST] = LOAD(STORE(KIND == 1 ? v / float(p.len) : v));

        // the row's scalars (every thread: the same values), rounded where
        // the separate kernels stored them
        row_scalar_inputs(row, r);
        row_ops(r, P_END, S_END);
        if (lid.x == 0)
            row_outputs(row, r, 2);
        ROUND_REG(0) ROUND_REG(1) ROUND_REG(2) ROUND_REG(3) ROUND_REG(4) ROUND_REG(5) ROUND_REG(6) ROUND_REG(7)
        ROUND_REG(8) ROUND_REG(9) ROUND_REG(10) ROUND_REG(11) ROUND_REG(12) ROUND_REG(13) ROUND_REG(14) ROUND_REG(15)

        // the epilogue
        for (uint j = lid.x; j < p.len; j += 64)
        {
            uint i = row * p.len + j;
            row_inputs(i, r, IN_E);
            ROW_RELOAD(0) ROW_RELOAD(1) ROW_RELOAD(2) ROW_RELOAD(3)
            row_ops(r, S_END, NOPS);
            row_outputs(i, r, 0);
        }
    }
}
