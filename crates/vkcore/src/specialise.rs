//! A module specialised to its specialisation constants before the driver
//! sees it (docs/log/M250), for the fused kernels' PROG=slots variant
//! (shaders/_fused.slang): the program's ops unrolled into 32 slots, every
//! decision (whether a slot is live, its kind and op, its registers) an
//! expression of specialisation constants. Drivers inline every slot's
//! calls before they fold those decisions, so a slot costs pipeline
//! creation time whether the program uses it or not (about 0.7 s on AMD,
//! 0.18 s on the HD 530: M208). [`specialise`] instead
//!
//! - freezes the specialisation constants (OpSpecConstant*, to OpConstant*)
//!   with the pipeline's values, evaluating OpSpecConstantOp's integer and
//!   logical operations;
//! - folds the integer and logical instructions in function bodies whose
//!   operands are known, through phis whose live predecessors agree;
//! - turns each selection whose selector or condition is known into a
//!   selection with one target: `OpSwitch %sel %chosen` (the merge kept,
//!   so the structure stays valid; an `if` becomes such a switch);
//! - removes the blocks no longer reachable (a merge or continue target
//!   still named by a live header is kept as `OpUnreachable` or a branch
//!   back to its loop), the phis' entries from them, and the functions no
//!   longer called;
//! - removes the names and decorations of the ids it removed, and the
//!   SpecId decorations of the constants it froze.
//!
//! The driver then gets the program's own ops as straight-line code. On
//! anything it does not handle (an opcode it does not know, a phi missing a
//! live predecessor, 64-bit selectors) it returns None, and the caller
//! hands the driver the module as it was.
//!
//! A [`Module`] is parsed once (kernels.rs keeps one per slots kernel) and
//! specialised to each program: the parse is about half the pass's time
//! (M250). Depends only on `std`.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

const OP_NAME: u32 = 5;
const OP_MEMBER_NAME: u32 = 6;
const OP_ENTRY_POINT: u32 = 15;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_CONSTANT_TRUE: u32 = 41;
const OP_CONSTANT_FALSE: u32 = 42;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_SPEC_CONSTANT_TRUE: u32 = 48;
const OP_SPEC_CONSTANT_FALSE: u32 = 49;
const OP_SPEC_CONSTANT: u32 = 50;
const OP_SPEC_CONSTANT_COMPOSITE: u32 = 51;
const OP_SPEC_CONSTANT_OP: u32 = 52;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_PARAMETER: u32 = 55;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_DECORATION_GROUP: u32 = 73;
const OP_GROUP_DECORATE: u32 = 74;
const OP_GROUP_MEMBER_DECORATE: u32 = 75;
const OP_PHI: u32 = 245;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_SWITCH: u32 = 251;
const OP_UNREACHABLE: u32 = 255;
const DECORATION_SPEC_ID: u32 = 1;

fn opcode(w: &[u32]) -> u32 {
    w[0] & 0xffff
}

fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
    std::iter::once(((operands.len() as u32 + 1) << 16) | op).chain(operands.iter().copied()).collect()
}

/// Block terminators.
fn is_terminator(op: u32) -> bool {
    matches!(op, 249..=255 | 4416)  // OpBranch .. OpUnreachable, OpTerminateInvocation
}

/// The id an instruction defines: Some(None) for one that defines none,
/// None for an opcode this pass does not know.
fn result_id(w: &[u32]) -> Option<Option<u32>> {
    let op = opcode(w);
    Some(match op {
        // no result
        // (OpNop, debug and mode-setting instructions, annotations, stores
        // and copies, barriers, merges and terminators)
        0 | 2..=6 | 8 | 10 | 14..=17 | 56 | 62..=64 | 71 | 72 | 74 | 75 | 99 | 224 | 225 | 228 | 246 | 247 | 249..=257
        | 317 | 330..=332 | 4416 | 5632 | 5633 => None,
        // result id first: OpString, OpExtInstImport, types, OpDecorationGroup, OpLabel
        7 | 11 | 19..=39 | 73 | 248 => Some(w[1]),
        // result type then result id: OpUndef, OpExtInst, constants,
        // functions and calls, memory, composites, conversions, arithmetic,
        // bit and relational ops, atomics, phis, subgroup ops
        1 | 12 | 41..=52 | 54 | 55 | 57 | 59..=61 | 65..=70 | 77..=84 | 109..=217 | 227 | 229..=242 | 245 | 333..=366
        | 4421..=4432 => Some(*w.get(2)?),
        _ => return None,
    })
}

/// A scalar value: an integer of `bits` bits (unsigned, in the low bits),
/// or a bool (bits = 1).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Value {
    v: u64,
    bits: u32,
}

impl Value {
    fn new(v: u64, bits: u32) -> Self {
        let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
        Value { v: v & mask, bits }
    }
    fn signed(self) -> i64 {
        if self.bits >= 64 {
            self.v as i64
        } else {
            ((self.v << (64 - self.bits)) as i64) >> (64 - self.bits)
        }
    }
}

/// `op` applied to `args`, a result of `bits` bits (1 for a bool), when
/// this pass knows the operation and it is defined there.
fn evaluate(op: u32, bits: u32, args: &[Value]) -> Option<Value> {
    let b = |v: bool| Some(Value::new(v as u64, 1));
    let n = |v: u64| Some(Value::new(v, bits));
    let shift = |s: Value| if s.v < args[0].bits as u64 { Some(s.v as u32) } else { None };
    match (op, args) {
        (83 | 124, [a]) if a.bits == bits => Some(*a),                    // OpCopyObject, OpBitcast
        (113, [a]) => n(a.v),                                             // OpUConvert
        (114, [a]) => n(a.signed() as u64),                               // OpSConvert
        (126, [a]) => n(a.v.wrapping_neg()),                              // OpSNegate
        (200, [a]) => n(!a.v),                                            // OpNot
        (168, [a]) => b(a.v == 0),                                        // OpLogicalNot
        (128, [a, c]) => n(a.v.wrapping_add(c.v)),                        // OpIAdd
        (130, [a, c]) => n(a.v.wrapping_sub(c.v)),                        // OpISub
        (132, [a, c]) => n(a.v.wrapping_mul(c.v)),                        // OpIMul
        (134, [a, c]) if c.v != 0 => n(a.v / c.v),                        // OpUDiv
        (137, [a, c]) if c.v != 0 => n(a.v % c.v),                        // OpUMod
        (135, [a, c]) if c.v != 0 => n(a.signed().wrapping_div(c.signed()) as u64), // OpSDiv
        (138, [a, c]) if c.v != 0 => n(a.signed().wrapping_rem(c.signed()) as u64), // OpSRem
        (194, [a, s]) => n(a.v >> shift(*s)?),                            // OpShiftRightLogical
        (195, [a, s]) => n((a.signed() >> shift(*s)?) as u64),            // OpShiftRightArithmetic
        (196, [a, s]) => n(a.v << shift(*s)?),                            // OpShiftLeftLogical
        (197, [a, c]) => n(a.v | c.v),                                    // OpBitwiseOr
        (198, [a, c]) => n(a.v ^ c.v),                                    // OpBitwiseXor
        (199, [a, c]) => n(a.v & c.v),                                    // OpBitwiseAnd
        (164, [a, c]) => b(a.v == c.v),                                   // OpLogicalEqual
        (165, [a, c]) => b(a.v != c.v),                                   // OpLogicalNotEqual
        (166, [a, c]) => b(a.v != 0 || c.v != 0),                         // OpLogicalOr
        (167, [a, c]) => b(a.v != 0 && c.v != 0),                         // OpLogicalAnd
        (170, [a, c]) => b(a.v == c.v),                                   // OpIEqual
        (171, [a, c]) => b(a.v != c.v),                                   // OpINotEqual
        (172, [a, c]) => b(a.v > c.v),                                    // OpUGreaterThan
        (173, [a, c]) => b(a.signed() > c.signed()),                      // OpSGreaterThan
        (174, [a, c]) => b(a.v >= c.v),                                   // OpUGreaterThanEqual
        (175, [a, c]) => b(a.signed() >= c.signed()),                     // OpSGreaterThanEqual
        (176, [a, c]) => b(a.v < c.v),                                    // OpULessThan
        (177, [a, c]) => b(a.signed() < c.signed()),                      // OpSLessThan
        (178, [a, c]) => b(a.v <= c.v),                                   // OpULessThanEqual
        (179, [a, c]) => b(a.signed() <= c.signed()),                     // OpSLessThanEqual
        (169, [s, a, c]) => Some(if s.v != 0 { *a } else { *c }),         // OpSelect
        _ => None,
    }
}

/// An instruction: the parsed module's own words until the pass changes it.
type Inst<'a> = Cow<'a, [u32]>;

struct Block<'a> {
    label: u32,
    insts: Vec<Inst<'a>>, // after the OpLabel, terminator last
}

impl Block<'_> {
    fn terminator(&self) -> &[u32] {
        self.insts.last().map(|w| &**w).unwrap_or(&[])
    }
    fn merge(&self) -> Option<&[u32]> {
        let n = self.insts.len();
        (n >= 2).then(|| &*self.insts[n - 2]).filter(|w| matches!(opcode(w), OP_LOOP_MERGE | OP_SELECTION_MERGE))
    }
}

struct Function<'a> {
    head: Vec<Inst<'a>>, // OpFunction and its parameters
    blocks: Vec<Block<'a>>,
    end: Inst<'a>,
}

impl Function<'_> {
    fn id(&self) -> u32 {
        self.head[0][2]
    }
}

/// A terminator's targets, given what is known: only the chosen one of a
/// branch or switch whose condition or selector is known.
fn successors(t: &[u32], known: &HashMap<u32, Value>) -> Vec<u32> {
    match opcode(t) {
        OP_BRANCH => vec![t[1]],
        OP_BRANCH_CONDITIONAL => match known.get(&t[1]) {
            Some(c) => vec![if c.v != 0 { t[2] } else { t[3] }],
            None => vec![t[2], t[3]],
        },
        OP_SWITCH => match known.get(&t[1]) {
            Some(s) => vec![switch_target(t, s.v)],
            None => std::iter::once(t[2]).chain(t[3..].chunks(2).map(|c| c[1])).collect(),
        },
        _ => vec![],
    }
}

/// The target an OpSwitch (32-bit selector) takes for `value`.
fn switch_target(t: &[u32], value: u64) -> u32 {
    t[3..].chunks(2).find(|c| c[0] as u64 == value).map(|c| c[1]).unwrap_or(t[2])
}

/// An instruction's place in [`Module::words`]: (start, length).
type At = (usize, usize);

/// A function's instructions, by place.
struct FunctionAt {
    head: Vec<At>,
    blocks: Vec<(u32, Vec<At>)>, // (label, the instructions after it)
    end: At,
}

/// A module parsed for [`Module::specialise`]: immutable, so one can serve
/// every program (and thread) of a kernel.
pub struct Module {
    words: Vec<u32>,
    globals: Vec<At>,
    functions: Vec<FunctionAt>,
    bits: HashMap<u32, u32>,     // (integer types' widths, bools' 1)
    spec_ids: HashMap<u32, u32>, // (id, SpecId)
}

/// The module specialised (above) to `values`, (SpecId, value) pairs; ids
/// not given keep their defaults, as the driver would. None if the module
/// has something the pass does not handle.
pub fn specialise(words: &[u32], values: &[(u32, u32)]) -> Option<Vec<u32>> {
    Module::parse(words.to_vec())?.specialise(values)
}

impl Module {
    /// `words` parsed; None if the pass would not handle the module.
    pub fn parse(words: Vec<u32>) -> Option<Module> {
        if words.len() < 5 {
            return None;
        }
        let mut insts: Vec<At> = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let n = (words[i] >> 16) as usize;
            if n == 0 || i + n > words.len() {
                return None;
            }
            insts.push((i, n));
            i += n;
        }
        let at = |a: &At| &words[a.0..a.0 + a.1];

        // The module's sections: everything before the first OpFunction, then
        // the functions.
        let first_fn = insts.iter().position(|a| opcode(at(a)) == OP_FUNCTION).unwrap_or(insts.len());
        let globals: Vec<At> = insts[..first_fn].to_vec();
        let mut functions: Vec<FunctionAt> = Vec::new();
        {
            let mut rest = insts[first_fn..].iter();
            while let Some(a) = rest.next() {
                if opcode(at(a)) != OP_FUNCTION {
                    return None;
                }
                let mut f = FunctionAt { head: vec![*a], blocks: Vec::new(), end: (0, 0) };
                loop {
                    let a = rest.next()?;
                    let w = at(a);
                    match opcode(w) {
                        OP_FUNCTION_PARAMETER if f.blocks.is_empty() => f.head.push(*a),
                        OP_LABEL => f.blocks.push((w[1], Vec::new())),
                        OP_FUNCTION_END => {
                            f.end = *a;
                            break;
                        }
                        _ => f.blocks.last_mut()?.1.push(*a),
                    }
                }
                if f.blocks.iter().any(|b| !b.1.last().is_some_and(|t| is_terminator(opcode(at(t))))) {
                    return None;
                }
                functions.push(f);
            }
        }
        if globals.iter().any(|a| matches!(opcode(at(a)), OP_DECORATION_GROUP | OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE)) {
            return None;
        }

        // Types: integer widths, bools.
        let mut bits: HashMap<u32, u32> = HashMap::new();
        for a in &globals {
            let w = at(a);
            match opcode(w) {
                OP_TYPE_INT => {
                    bits.insert(w[1], w[2]);
                }
                OP_TYPE_BOOL => {
                    bits.insert(w[1], 1);
                }
                _ => {}
            }
        }
        let spec_ids: HashMap<u32, u32> = globals
            .iter()
            .map(at)
            .filter(|w| opcode(w) == OP_DECORATE && w.len() >= 4 && w[2] == DECORATION_SPEC_ID)
            .map(|w| (w[1], w[3]))
            .collect();
        Some(Module { words, globals, functions, bits, spec_ids })
    }

    /// The module specialised (above) to `values`; None if the pass does
    /// not handle it.
    pub fn specialise(&self, values: &[(u32, u32)]) -> Option<Vec<u32>> {
        let words = &self.words[..];
        let at = |a: &At| -> Inst<'_> { Cow::Borrowed(&words[a.0..a.0 + a.1]) };
        let given: HashMap<u32, u32> = values.iter().copied().collect();
        let mut globals: Vec<Inst> = self.globals.iter().map(at).collect();
        let mut functions: Vec<Function> = self
            .functions
            .iter()
            .map(|f| Function {
                head: f.head.iter().map(at).collect(),
                blocks: f.blocks.iter().map(|(label, insts)| Block { label: *label, insts: insts.iter().map(at).collect() }).collect(),
                end: at(&f.end),
            })
            .collect();
        let (bits, spec_ids) = (&self.bits, &self.spec_ids);

        // Freeze the specialisation constants and evaluate what follows from them.
        let mut known: HashMap<u32, Value> = HashMap::new();
        let mut frozen: HashSet<u32> = HashSet::new();
        let mut unfrozen: HashSet<u32> = HashSet::new(); // (OpSpecConstantOp and composites left)
        let literal = |w: &[u32], b: u32| -> Option<u64> {
            match (b, w.len()) {
                (1..=32, 4) => Some(w[3] as u64),
                (33..=64, 5) => Some(w[3] as u64 | (w[4] as u64) << 32),
                _ => None,
            }
        };
        for w in globals.iter_mut() {
            let op = opcode(w);
            match op {
                OP_CONSTANT_TRUE | OP_CONSTANT_FALSE => {
                    known.insert(w[2], Value::new((op == OP_CONSTANT_TRUE) as u64, 1));
                }
                OP_CONSTANT => {
                    if let Some(&b) = bits.get(&w[1]) {
                        known.insert(w[2], Value::new(literal(w, b)?, b));
                    }
                }
                OP_SPEC_CONSTANT_TRUE | OP_SPEC_CONSTANT_FALSE => {
                    let v = match spec_ids.get(&w[2]).and_then(|s| given.get(s)) {
                        Some(&v) => v != 0,
                        None => op == OP_SPEC_CONSTANT_TRUE,
                    };
                    *w = Cow::Owned(inst(if v { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE }, &[w[1], w[2]]));
                    known.insert(w[2], Value::new(v as u64, 1));
                    frozen.insert(w[2]);
                }
                OP_SPEC_CONSTANT => {
                    if let Some(&v) = spec_ids.get(&w[2]).and_then(|s| given.get(s)) {
                        if w.len() != 4 {
                            return None; // (a 64-bit constant given 32 bits)
                        }
                        w.to_mut()[3] = v;
                    }
                    let head = (w[0] & 0xffff_0000) | OP_CONSTANT;
                    w.to_mut()[0] = head;
                    if let Some(&b) = bits.get(&w[1]) {
                        known.insert(w[2], Value::new(literal(w, b)?, b));
                    }
                    frozen.insert(w[2]);
                }
                OP_SPEC_CONSTANT_OP => {
                    let args: Option<Vec<Value>> = w[4..].iter().map(|a| known.get(a).copied()).collect();
                    let result = bits.get(&w[1]).copied().zip(args).and_then(|(b, args)| evaluate(w[3], b, &args).map(|v| (b, v)));
                    // (one this pass cannot evaluate stays an OpSpecConstantOp of
                    // constants, which the driver folds)
                    if result.is_none() {
                        unfrozen.insert(w[2]);
                    }
                    if let Some((b, v)) = result {
                        *w = Cow::Owned(match b {
                            1 => inst(if v.v != 0 { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE }, &[w[1], w[2]]),
                            2..=32 => inst(OP_CONSTANT, &[w[1], w[2], v.v as u32]),
                            _ => inst(OP_CONSTANT, &[w[1], w[2], v.v as u32, (v.v >> 32) as u32]),
                        });
                        known.insert(w[2], v);
                        frozen.insert(w[2]);
                    }
                }
                OP_SPEC_CONSTANT_COMPOSITE => {
                    if w[3..].iter().any(|a| unfrozen.contains(a)) {
                        unfrozen.insert(w[2]);
                    } else {
                        let head = (w[0] & 0xffff_0000) | OP_CONSTANT_COMPOSITE;
                        w.to_mut()[0] = head;
                        frozen.insert(w[2]);
                    }
                }
                _ => {}
            }
        }
        // (any specialisation constant left is an OpSpecConstantOp or composite
        // of frozen constants: no SpecId)
        let selector = globals
            .iter()
            .find(|w| opcode(w) == OP_CONSTANT && w.len() == 4 && bits.get(&w[1]) == Some(&32))
            .map(|w| w[2])?;

        // Fold in function bodies, given which edges can run: optimistic
        // reachability (every edge), refined as conditions become known.
        let result_bits = |w: &[u32]| -> Option<u32> { bits.get(w.get(1)?).copied() };
        for f in &functions {
            let index: HashMap<u32, usize> = f.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
            loop {
                let before = known.len();
                let live = reachable(f, &index, &known);
                let live_edges: HashSet<(u32, u32)> =
                    live.iter().flat_map(|&b| successors(f.blocks[b].terminator(), &known).into_iter().map(move |s| (b, s))).map(|(b, s)| (f.blocks[b].label, s)).collect();
                for &b in &live {
                    let block = &f.blocks[b];
                    for w in &block.insts {
                        let op = opcode(w);
                        if w.len() < 3 || known.contains_key(&w[2]) {
                            continue;
                        }
                        let Some(rb) = result_bits(w) else { continue };
                        if op == OP_PHI {
                            let incoming: Vec<Option<Value>> = w[3..]
                                .chunks(2)
                                .filter(|c| c.len() == 2 && live_edges.contains(&(c[1], block.label)))
                                .map(|c| known.get(&c[0]).copied())
                                .collect();
                            if let Some(Some(v)) = incoming.first() {
                                if incoming.iter().all(|x| *x == Some(*v)) {
                                    known.insert(w[2], *v);
                                }
                            }
                            continue;
                        }
                        if !matches!(op, 83 | 113 | 114 | 124 | 126 | 128..=138 | 164..=179 | 194..=200) {
                            continue;
                        }
                        let args: Option<Vec<Value>> = w[3..].iter().map(|a| known.get(a).copied()).collect();
                        if let Some(v) = args.and_then(|a| evaluate(op, rb, &a)) {
                            known.insert(w[2], v);
                        }
                    }
                }
                if known.len() == before {
                    break;
                }
            }
        }

        // One target for each selection whose decision is known, then the
        // blocks, phi entries and functions no longer reached.
        for f in functions.iter_mut() {
            let mut originals: HashMap<usize, Inst> = HashMap::new(); // (terminators rewritten, by block)
            for (i, b) in f.blocks.iter_mut().enumerate() {
                let n = b.insts.len();
                let t = b.insts[n - 1].clone();
                originals.insert(i, t.clone());
                let merge = b.merge().map(|m| m.to_vec());
                match opcode(&t) {
                    OP_SWITCH => {
                        if let Some(s) = known.get(&t[1]) {
                            if s.bits > 32 {
                                return None; // (64-bit case literals)
                            }
                            let target = successors(&t, &known)[0];
                            b.insts[n - 1] = Cow::Owned(inst(OP_SWITCH, &[t[1], target]));
                        }
                    }
                    OP_BRANCH_CONDITIONAL if known.contains_key(&t[1]) => {
                        let target = successors(&t, &known)[0];
                        match merge.as_deref().map(opcode) {
                            // (an if: a switch with one target keeps its construct)
                            Some(OP_SELECTION_MERGE) => b.insts[n - 1] = Cow::Owned(inst(OP_SWITCH, &[selector, target])),
                            // (a loop's own condition: left to the driver)
                            Some(_) => {}
                            // (a break, a continue or a back edge)
                            None => b.insts[n - 1] = Cow::Owned(inst(OP_BRANCH, &[target])),
                        }
                    }
                    _ => {}
                }
            }
            originals.retain(|&i, t| f.blocks[i].terminator() != &**t);
            let index: HashMap<u32, usize> = f.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
            let empty = HashMap::new();
            // A live header's merge block no longer reached (an `if` whose
            // chosen side leaves through an outer construct's merge, as slang's
            // early returns do): its predecessors' decisions are put back and
            // left to the driver. (Mesa fails to build a pipeline whose
            // selection has an unreachable merge, valid as it is.)
            loop {
                let live = reachable(f, &index, &empty);
                let live_set: HashSet<usize> = live.iter().copied().collect();
                let dead_merges: HashSet<u32> = live
                    .iter()
                    .filter_map(|&b| f.blocks[b].merge().map(|m| m[1]))
                    .filter(|m| index.get(m).is_some_and(|i| !live_set.contains(i)))
                    .collect();
                let restore: Vec<usize> = originals
                    .iter()
                    .filter(|(_, t)| successors(t, &empty).iter().any(|s| dead_merges.contains(s)))
                    .map(|(&i, _)| i)
                    .collect();
                if restore.is_empty() {
                    break;
                }
                for i in restore {
                    let t = originals.remove(&i).unwrap();
                    *f.blocks[i].insts.last_mut().unwrap() = t;
                }
            }
            let live = reachable(f, &index, &empty);
            let live_set: HashSet<usize> = live.iter().copied().collect();
            let mut keep_as: HashSet<usize> = HashSet::new(); // (dead, but a live header's merge block)
            for &b in &live {
                if let Some(m) = f.blocks[b].merge() {
                    let merge_block = *index.get(&m[1])?;
                    if !live_set.contains(&merge_block) {
                        keep_as.insert(merge_block);
                    }
                    if opcode(m) == OP_LOOP_MERGE && !live_set.contains(index.get(&m[2])?) {
                        // (its back edge's phi entries would name values from
                        // removed blocks: none in the fused kernels, whose
                        // loops' conditions are not constant)
                        return None;
                    }
                }
            }
            let mut preds: HashMap<u32, HashSet<u32>> = HashMap::new();
            for &b in &live {
                for s in successors(f.blocks[b].terminator(), &empty) {
                    preds.entry(s).or_default().insert(f.blocks[b].label);
                }
            }
            let mut blocks = Vec::new();
            for (i, mut b) in std::mem::take(&mut f.blocks).into_iter().enumerate() {
                if live_set.contains(&i) {
                    let p = preds.get(&b.label).cloned().unwrap_or_default();
                    for w in b.insts.iter_mut().filter(|w| opcode(w) == OP_PHI) {
                        let pairs: Vec<u32> = w[3..].chunks(2).filter(|c| p.contains(&c[1])).flatten().copied().collect();
                        let parents: HashSet<u32> = pairs.chunks(2).map(|c| c[1]).collect();
                        if parents != p {
                            return None; // (a live predecessor with no entry)
                        }
                        *w = Cow::Owned(inst(OP_PHI, &[&w[1..3], &pairs[..]].concat()));
                    }
                    blocks.push(b);
                } else if keep_as.contains(&i) {
                    b.insts = vec![Cow::Owned(inst(OP_UNREACHABLE, &[]))];
                    blocks.push(b);
                }
            }
            f.blocks = blocks;
        }
        let entries: Vec<u32> = globals.iter().filter(|w| opcode(w) == OP_ENTRY_POINT).map(|w| w[2]).collect();
        let by_id: HashMap<u32, usize> = functions.iter().enumerate().map(|(i, f)| (f.id(), i)).collect();
        let mut called: HashSet<u32> = HashSet::new();
        let mut stack = entries;
        while let Some(id) = stack.pop() {
            if !called.insert(id) {
                continue;
            }
            let f = &functions[*by_id.get(&id)?];
            for b in &f.blocks {
                for w in b.insts.iter().filter(|w| opcode(w) == OP_FUNCTION_CALL) {
                    stack.push(w[3]);
                }
            }
        }
        functions.retain(|f| called.contains(&f.id()));

        // Names and decorations of ids no longer defined; SpecIds of the frozen.
        let mut defined: HashSet<u32> = HashSet::new();
        for w in globals.iter().chain(functions.iter().flat_map(|f| f.head.iter())) {
            if let Some(id) = result_id(w)? {
                defined.insert(id);
            }
        }
        for f in &functions {
            for b in &f.blocks {
                defined.insert(b.label);
                for w in &b.insts {
                    if let Some(id) = result_id(w)? {
                        defined.insert(id);
                    }
                }
            }
        }
        globals.retain(|w| match opcode(w) {
            OP_NAME | OP_MEMBER_NAME | OP_MEMBER_DECORATE => defined.contains(&w[1]),
            OP_DECORATE => defined.contains(&w[1]) && !(w[2] == DECORATION_SPEC_ID && frozen.contains(&w[1])),
            _ => true,
        });
        // (an OpSpecConstantOp or composite left unevaluated keeps no SpecId: it never had one)

        let mut out = words[..5].to_vec();
        for w in &globals {
            out.extend_from_slice(w);
        }
        for f in &functions {
            for w in &f.head {
                out.extend_from_slice(w);
            }
            for b in &f.blocks {
                out.extend(inst(OP_LABEL, &[b.label]));
                for w in &b.insts {
                    out.extend_from_slice(w);
                }
            }
            out.extend_from_slice(&f.end);
        }
        Some(out)
    }
}

/// The blocks reachable from the entry, in order of discovery, given what
/// is known.
fn reachable(f: &Function, index: &HashMap<u32, usize>, known: &HashMap<u32, Value>) -> Vec<usize> {
    let mut seen = vec![false; f.blocks.len()];
    let mut order = Vec::new();
    let mut stack = vec![0usize];
    while let Some(b) = stack.pop() {
        if seen[b] {
            continue;
        }
        seen[b] = true;
        order.push(b);
        for s in successors(f.blocks[b].terminator(), known) {
            if let Some(&i) = index.get(&s) {
                stack.push(i);
            }
        }
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPCODES: &str = include_str!("../shaders/opcodes.txt");
    const FUSED: &str = include_str!("../shaders/_fused.slang");

    /// `FAMILY NAME`'s code (shaders/opcodes.txt).
    fn code(family: &str, name: &str) -> u32 {
        OPCODES
            .lines()
            .map(|l| l.split_whitespace().collect::<Vec<_>>())
            .find(|w| w.len() == 3 && w[0] == family && w[1] == name)
            .unwrap_or_else(|| panic!("{family} {name}"))[2]
            .parse()
            .unwrap()
    }

    /// The names in _fused.slang's X-macro list `list` (FUSED_UNARY, ...).
    fn listed(list: &str) -> Vec<String> {
        let start = FUSED.find(&format!("#define {list}(X)")).unwrap();
        let mut names = Vec::new();
        for line in FUSED[start..].lines() {
            let mut rest = line;
            while let Some(i) = rest.find("X(") {
                let end = rest[i..].find(')').unwrap();
                names.push(rest[i + 2..i + end].to_owned());
                rest = &rest[i + end..];
            }
            if !line.trim_end().ends_with('\\') {
                break;
            }
        }
        names
    }

    /// An op: kind (0 unary, 1 binary, 2 compare, 3 where, 4 constant),
    /// code, then registers dst, a, b, c.
    type Op = (u32, u32, u32, u32, u32, u32);

    /// csrc/fusion.cpp's program_spec: op sets (0..5), header (6), modes
    /// (7), output registers (8), the reduced register (9), ops from 16.
    fn program(nin: u32, nconst: u32, ops: &[Op], outs: &[u32], modes: &[u32]) -> Vec<(u32, u32)> {
        let mut spec = vec![0u32; 16 + 32];
        for &(kind, code, ..) in ops {
            if kind <= 1 {
                spec[(3 * kind + code / 32) as usize] |= 1 << (code % 32);
            }
        }
        spec[6] = nin | (ops.len() as u32) << 4 | (outs.len() as u32) << 10 | nconst << 13;
        for (k, m) in modes.iter().enumerate() {
            spec[7] |= m << (2 * k);
        }
        for (k, r) in outs.iter().enumerate() {
            spec[8] |= r << (4 * k);
        }
        spec[9] = *outs.last().unwrap();
        for (o, &(kind, code, dst, a, b, c)) in ops.iter().enumerate() {
            spec[16 + o] = kind | code << 3 | dst << 10 | a << 14 | b << 18 | c << 22;
        }
        spec.into_iter().enumerate().map(|(i, v)| (i as u32, v)).collect()
    }

    /// (a name, its specialisation constants, the op functions it keeps)
    type Program = (String, Vec<(u32, u32)>, Vec<String>);

    /// Representative programs, and the op functions (u_, b_, c_ names)
    /// each should keep: every fused op at least once, multi-op programs,
    /// constants, where, broadcast inputs.
    fn programs() -> Vec<Program> {
        let mut out = Vec::new();
        for (family, kind, prefix, list) in
            [("UNARY", 0, "u_", "FUSED_UNARY"), ("BINARY", 1, "b_", "FUSED_BINARY"), ("COMPARE", 2, "c_", "FUSED_COMPARE")]
        {
            let names = listed(list);
            // (a chain of every op of the family: r2 = op(r0, r1), r3 = op(r2, r1), ...)
            for chunk in names.chunks(14) {
                let ops: Vec<Op> = chunk
                    .iter()
                    .enumerate()
                    .map(|(i, n)| {
                        let c = code(family, n.strip_prefix(&format!("{family}_")).unwrap());
                        let a = if i == 0 { 0 } else { 2 + (i as u32 - 1) % 13 };
                        (kind, c, 2 + i as u32 % 13, a, 1, 0)
                    })
                    .collect();
                let last = ops.last().unwrap().2;
                let keep = chunk.iter().map(|n| format!("{prefix}{n}")).collect();
                out.push((format!("{family} chain from {}", chunk[0]), program(2, 0, &ops, &[last], &[0, 1]), keep));
            }
        }
        // GPT-2's tanh GELU of x * w: constants 0.5, 0.044715, sqrt(2 / pi), 1
        let (mul, add) = (code("BINARY", "MUL"), code("BINARY", "ADD"));
        let tanh = code("UNARY", "TANH");
        let gelu: Vec<Op> = vec![
            (4, 0, 2, 0, 0, 0),
            (4, 0, 3, 0, 0, 0),
            (4, 0, 4, 0, 0, 0),
            (4, 0, 5, 0, 0, 0),
            (1, mul, 6, 0, 1, 0),
            (1, mul, 7, 6, 6, 0),
            (1, mul, 7, 7, 6, 0),
            (1, mul, 7, 7, 3, 0),
            (1, add, 7, 7, 6, 0),
            (1, mul, 7, 7, 4, 0),
            (0, tanh, 7, 7, 0, 0),
            (1, add, 7, 7, 5, 0),
            (1, mul, 8, 6, 2, 0),
            (1, mul, 8, 8, 7, 0),
        ];
        out.push(("gelu".into(), program(2, 4, &gelu, &[8, 6], &[0, 2]), vec!["b_BINARY_MUL".into(), "b_BINARY_ADD".into(), "u_UNARY_TANH".into()]));
        // where, a scalar input, a compare, eight inputs and four outputs
        let gt = code("COMPARE", "GT");
        let mut many: Vec<Op> = vec![(4, 0, 8, 0, 0, 0), (2, gt, 9, 0, 8, 0), (3, 0, 10, 9, 1, 2)];
        many.extend((3..8).map(|k| (1, add, 10 + (k - 2), 10 + (k - 3), k, 0)));
        out.push((
            "where, eight inputs".into(),
            program(8, 1, &many, &[10, 11, 12, 15], &[0, 1, 2, 0, 0, 0, 0, 0]),
            vec!["c_COMPARE_GT".into(), "b_BINARY_ADD".into()],
        ));
        // one op, and 32, the fewest and the most a program has
        out.push(("one op".into(), program(1, 0, &[(0, code("UNARY", "EXP"), 1, 0, 0, 0)], &[1], &[0]), vec!["u_UNARY_EXP".into()]));
        let long: Vec<Op> = (0..32).map(|o| (1, if o % 2 == 0 { mul } else { add }, 1 + o % 15, o % 15, 0, 0)).collect();
        out.push(("32 ops".into(), program(1, 0, &long, &[1], &[0]), vec!["b_BINARY_MUL".into(), "b_BINARY_ADD".into()]));
        out
    }

    fn words_of(name: &str) -> Vec<u32> {
        let spirv = crate::kernels::SPIRV.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("{name}")).1;
        ash::util::read_spv(&mut std::io::Cursor::new(spirv)).unwrap()
    }

    /// The op functions (by OpName) a module defines.
    fn op_functions(words: &[u32]) -> HashSet<String> {
        let mut names: HashMap<u32, String> = HashMap::new();
        let mut functions = HashSet::new();
        let mut i = 5;
        while i < words.len() {
            let n = (words[i] >> 16) as usize;
            let w = &words[i..i + n];
            match opcode(w) {
                OP_NAME => {
                    let bytes: Vec<u8> = w[2..].iter().flat_map(|x| x.to_le_bytes()).take_while(|&b| b != 0).collect();
                    names.insert(w[1], String::from_utf8(bytes).unwrap());
                }
                OP_FUNCTION => {
                    functions.insert(w[2]);
                }
                _ => {}
            }
            i += n;
        }
        functions
            .into_iter()
            .filter_map(|f| names.get(&f))
            .filter(|n| n.starts_with("u_") || n.starts_with("b_") || n.starts_with("c_"))
            // (slang may suffix names: u_UNARY_TANH_0)
            .map(|n| match n.rsplit_once('_') {
                Some((head, tail)) if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) => head.to_owned(),
                _ => n.clone(),
            })
            .collect()
    }

    /// spirv-val, if the Vulkan SDK or PATH has one.
    fn spirv_val() -> Option<std::path::PathBuf> {
        let exe = if cfg!(windows) { "spirv-val.exe" } else { "spirv-val" };
        let candidates = std::env::var_os("SPIRV_VAL")
            .map(Into::into)
            .into_iter()
            .chain(std::env::var_os("VULKAN_SDK").into_iter().flat_map(|d| {
                let d = std::path::PathBuf::from(d);
                [d.join("Bin").join(exe), d.join("bin").join(exe)]
            }))
            .chain(std::iter::once(std::path::PathBuf::from(exe)));
        candidates.into_iter().find(|p| std::process::Command::new(p).arg("--version").output().is_ok_and(|o| o.status.success()))
    }

    fn validate(val: &std::path::Path, words: &[u32], what: &str) {
        let path = std::env::temp_dir().join(format!("vkcore-specialise-{}.spv", std::process::id()));
        std::fs::write(&path, words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let out = std::process::Command::new(val)
            .args(["--target-env", "vulkan1.1spv1.4", "--scalar-block-layout"])
            .arg(&path)
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(out.status.success(), "{what}: spirv-val: {}", String::from_utf8_lossy(&out.stderr));
    }

    /// Whether a module casts an offset pointer to an integer, an
    /// OpConvertPtrToU of an access chain (push_pointers.rs's
    /// no_cast_after_an_offset: AMD's driver drops the offset).
    fn cast_after_an_offset(words: &[u32]) -> bool {
        let mut chains = HashSet::new();
        let mut casts = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let n = (words[i] >> 16) as usize;
            let w = &words[i..i + n];
            match opcode(w) {
                65..=67 | 70 if n >= 3 => {
                    chains.insert(w[2]);
                }
                117 if n == 4 => casts.push(w[3]), // OpConvertPtrToU
                _ => {}
            }
            i += n;
        }
        casts.iter().any(|c| chains.contains(c))
    }

    /// Every slots kernel, parsed once and specialised to each
    /// representative program, then rewritten as kernels.rs does on the
    /// devices that need it (push_pointers.rs's integer pointers on AMD,
    /// wide_address.rs's 64-bit addresses for large tensors): the pass
    /// handles it, keeps exactly the program's op functions and no
    /// specialisation constant, the rewrites handle what it leaves (with
    /// no cast after an offset), and spirv-val accepts every result.
    #[test]
    fn every_slots_kernel() {
        let val = spirv_val();
        if val.is_none() {
            eprintln!("specialise: no spirv-val (VULKAN_SDK, PATH or SPIRV_VAL): modules not validated");
        }
        let names: Vec<&str> = crate::kernels::SPIRV.iter().map(|(n, _)| *n).filter(|n| n.ends_with("_slots")).collect();
        assert_eq!(names.len(), 9, "{names:?}");
        let programs = programs();
        for name in names {
            let words = words_of(name);
            let present = op_functions(&words);
            assert!(present.len() >= 50, "{name}: {} op functions", present.len());
            let module = Module::parse(words.clone()).unwrap_or_else(|| panic!("{name}: not parsed"));
            if let Some(val) = &val {
                validate(val, &words, name);
            }
            let mut times = Vec::new();
            // (the labels of blocks that are only OpUnreachable)
            let unreachable = |w: &[u32]| {
                let mut i = 5;
                let mut label = None;
                let mut found = HashSet::new();
                while i < w.len() {
                    match w[i] & 0xffff {
                        OP_LABEL => label = Some(w[i + 1]),
                        OP_UNREACHABLE => {
                            found.extend(label);
                        }
                        _ => label = None,
                    }
                    i += (w[i] >> 16) as usize;
                }
                found
            };
            for (what, values, keep) in &programs {
                let mut values = values.clone();
                if name.starts_with("fused_row") {
                    // (fused_row.slang's phases: the first ops the
                    // prologue, the next three the scalar phase, the rest
                    // the epilogue; inputs 0 and 1 read where they may be,
                    // outputs made in the epilogue, two registers rounded)
                    let get = |id: u32| values.iter().find(|v| v.0 == id).map_or(0, |v| v.1);
                    let (nops, nconst) = ((get(6) >> 4) & 63, (get(6) >> 13) & 63);
                    let p_end = (nconst + 2).min(nops);
                    let s_end = (p_end + 3).min(nops);
                    values.extend([(10, p_end | s_end << 6 | 3 << 12 | 1 << 16 | 2 << 20), (11, 3 | 3 << 8), (12, 0b1100 | 1 << 16)]);
                }
                let values = &values;
                // (with the float16 conversions the GPU does, as most
                // devices with float16 arithmetic get: kernels.rs's
                // F16_HW and F16_NARROW, constant_id 100 and 101)
                let mut f16_hw = values.clone();
                f16_hw.extend([(100, 1), (101, 1)]);
                for (values, how) in [(values, ""), (&f16_hw, " (float16 conversions)")] {
                    let t = std::time::Instant::now();
                    let pruned = module.specialise(values).unwrap_or_else(|| panic!("{name}, {what}{how}: not handled"));
                    let took = t.elapsed();
                    // (no selection left with an unreachable merge: Mesa
                    // cannot build such a pipeline)
                    assert!(unreachable(&pruned).is_subset(&unreachable(&words)), "{name}, {what}{how}: a merge made unreachable");
                    let kept = op_functions(&pruned);
                    // (slang inlines a few one-instruction ops, abs, floor,
                    // ceil and trunc, [noinline] or not)
                    let want: HashSet<String> = keep.iter().filter(|k| present.contains(*k)).cloned().collect();
                    assert_eq!(kept, want, "{name}, {what}{how}: op functions");
                    let mut i = 5;
                    while i < pruned.len() {
                        let n = (pruned[i] >> 16) as usize;
                        assert!(!matches!(opcode(&pruned[i..i + n]), 48..=52), "{name}, {what}{how}: a specialisation constant left");
                        i += n;
                    }
                    if let Some(val) = &val {
                        validate(val, &pruned, &format!("{name}, {what}{how}"));
                    }
                    // (then AMD's integer pointers, and 64-bit addresses)
                    let mut amd = pruned.clone();
                    let r = crate::push_pointers::integer_pointers(&mut amd);
                    assert_eq!(r.unresolved, 0, "{name}, {what}{how}: integer pointers: uses not handled");
                    assert!(!cast_after_an_offset(&amd), "{name}, {what}{how}: integer pointers: a cast after an offset");
                    let mut wide = amd.clone();
                    let w = crate::wide_address::integer_addresses(&mut wide);
                    assert_eq!(w.unresolved, 0, "{name}, {what}{how}: wide addresses: chains not handled");
                    let mut wide_only = pruned.clone();
                    assert_eq!(crate::wide_address::integer_addresses(&mut wide_only).unresolved, 0, "{name}, {what}{how}: wide addresses");
                    if let Some(val) = &val {
                        validate(val, &wide_only, &format!("{name}, {what}{how}, wide addresses"));
                        validate(val, &amd, &format!("{name}, {what}{how}, integer pointers"));
                        validate(val, &wide, &format!("{name}, {what}{how}, integer pointers and wide addresses"));
                    }
                    if how.is_empty() {
                        times.push((took.as_secs_f64() * 1e3, pruned.len()));
                    }
                }
            }
            // (the pass's own time per program, the module parsed once, for
            // docs/log/M250; --nocapture shows it)
            let (lo, hi) = times.iter().fold((f64::MAX, 0f64), |(lo, hi), t| (lo.min(t.0), hi.max(t.0)));
            let (small, large) = times.iter().fold((usize::MAX, 0), |(a, b), t| (a.min(t.1), b.max(t.1)));
            eprintln!("{name}: {} words, pruned to {small}..{large} in {lo:.1}..{hi:.1} ms", words.len());
        }
    }

    /// The pass's arithmetic, signed and unsigned.
    #[test]
    fn evaluates() {
        let u = |v: u64| Value::new(v, 32);
        assert_eq!(evaluate(194, 32, &[u(0x8000_0000), u(4)]), Some(u(0x0800_0000)));
        assert_eq!(evaluate(195, 32, &[u(0x8000_0000), u(4)]), Some(u(0xf800_0000)));
        assert_eq!(evaluate(194, 32, &[u(1), u(32)]), None);
        assert_eq!(evaluate(177, 1, &[u(0xffff_ffff), u(0)]), Some(Value::new(1, 1)));
        assert_eq!(evaluate(176, 1, &[u(0xffff_ffff), u(0)]), Some(Value::new(0, 1)));
        assert_eq!(evaluate(134, 32, &[u(7), u(0)]), None);
        assert_eq!(evaluate(135, 32, &[u((-7i32) as u32 as u64), u(2)]), Some(u((-3i32) as u32 as u64)));
        assert_eq!(evaluate(169, 32, &[Value::new(0, 1), u(3), u(4)]), Some(u(4)));
    }
}
