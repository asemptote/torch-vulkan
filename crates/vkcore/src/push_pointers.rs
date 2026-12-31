//! Kernels whose 8- and 16-bit device-address pointers are made from 64-bit
//! integers (docs/log/M58), for AMD's Windows driver.
//!
//! The kernels take their tensors' addresses as typed pointers in push
//! constants (`uint8_t* out`, `half* a`). AMD's Windows driver (26.1.1,
//! RDNA2) reads a push-constant member whose type is a pointer to 8- or
//! 16-bit data as garbage (a `uint8_t*` given 0x300300000 read
//! 0x3a7e40f800000000), so every kernel on bool, int8, uint8, int16, float16
//! or bfloat16 tensors loaded and stored at random addresses: wrong results,
//! then a lost device. Pointers to 32-bit data are read correctly. Its
//! compiler also crashes the process (inside vkCreateComputePipelines) on an
//! `OpBitcast` from one pointer type to a pointer to 8- or 16-bit data, as
//! slang compiles `(uint8_t*)p` for a `uint* p` (gemv4.slang); and an
//! `OpBitcast` from a `uint2` to such a pointer gives a wrong address. Only
//! OpConvertUToPtr from a 64-bit integer makes these pointers correctly.
//! (Both bugs need the pointee to be the 8- or 16-bit scalar itself, as
//! slang declares it; glslang's `buffer_reference` pointers, to a struct
//! holding an array, worked, casts included.)
//!
//! [`integer_pointers`] rewrites a module accordingly:
//!
//! ```text
//! push-constant member  %ptr_uchar            ->  %ulong
//! %pc = OpTypePointer PushConstant %ptr_uchar  ->  ... PushConstant %ulong
//! %p = OpLoad %ptr_uchar %m                    ->  %u = OpLoad %ulong %m
//!                                                   %p = OpConvertUToPtr %ptr_uchar %u
//! %q = OpBitcast %ptr_uchar %r  (a pointer)    ->  %u = OpConvertPtrToU %ulong %r
//!                                                   %q = OpConvertUToPtr %ptr_uchar %u
//! %q = OpBitcast %ptr_uchar %v  (a uint2)      ->  %u = OpBitcast %ulong %v
//!                                                   %q = OpConvertUToPtr %ptr_uchar %u
//! ```
//!
//! (The last for attention.slang, which makes pointers from uint2 words so
//! that it needs no shaderInt64 elsewhere: #164.)
//!
//! adding the Int64 capability. The push constants' layout is unchanged (a
//! uint64 and a pointer are both 8 bytes), and so are the addresses: only
//! how the shader comes by them. Depends only on `std` (and spirv_fix.rs).

use std::collections::{HashMap, HashSet};

const OP_CAPABILITY: u32 = 17;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_MEMORY_MODEL: u32 = 14;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_CONVERT_PTR_TO_U: u32 = 117;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_BITCAST: u32 = 124;
const CAP_INT64: u32 = 11;
const PUSH_CONSTANT: u32 = 9;
const PHYSICAL_STORAGE_BUFFER: u32 = 5349;

/// Instructions whose first two operands are a result type and a result id
/// (those this pass needs the types of).
fn has_result_type(op: u32) -> bool {
    matches!(op,
        1             // OpUndef
        | 55 | 57     // OpFunctionParameter, OpFunctionCall
        | 59 | 61     // OpVariable, OpLoad
        | 65..=67     // OpAccessChain, OpInBoundsAccessChain, OpPtrAccessChain
        | 70          // OpInBoundsPtrAccessChain
        | 83          // OpCopyObject
        | 117 | 120   // OpConvertPtrToU, OpConvertUToPtr
        | 124         // OpBitcast
        | 169         // OpSelect
        | 245         // OpPhi
    )
}

/// Debug and annotation instructions, which name ids without using them.
fn is_annotation(op: u32) -> bool {
    matches!(op, 2..=8 | 71..=74 | 332 | 5632 | 5633)
}

fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
    std::iter::once(((operands.len() as u32 + 1) << 16) | op).chain(operands.iter().copied()).collect()
}

/// What [`integer_pointers`] did.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Rewritten {
    /// Push-constant members retyped.
    pub members: usize,
    /// Loads of those members, each followed by a conversion.
    pub loads: usize,
    /// Pointer-to-pointer casts made two conversions.
    pub casts: usize,
    /// Uses the pass does not handle (then the module is left as it was;
    /// none in the project's kernels: a test checks).
    pub unresolved: usize,
}

/// Whether kernels are rewritten by [`integer_pointers`] on this device:
/// TORCH_VK_INT_POINTERS=1 or 0 forces it on or off; by default on AMD GPUs
/// (vendor 0x1002). Never without shaderInt64 (`int64`), which the rewritten
/// kernels need.
pub fn enabled(vendor_id: u32, int64: bool) -> bool {
    int64
        && match std::env::var("TORCH_VK_INT_POINTERS").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => vendor_id == 0x1002,
        }
}

/// Rewrites `words` (above). Leaves a module without such pointers, a
/// malformed one, or one with a use it does not handle, as it was.
pub fn integer_pointers(words: &mut Vec<u32>) -> Rewritten {
    let mut result = Rewritten::default();
    if words.len() < 5 {
        return result;
    }
    let mut insts: Vec<Vec<u32>> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        if n == 0 || i + n > words.len() {
            return result;
        }
        insts.push(words[i..i + n].to_vec());
        i += n;
    }

    // Types, and the types of the ids this pass looks at.
    let mut ints: HashMap<u32, (u32, bool)> = HashMap::new();
    let mut floats: HashMap<u32, u32> = HashMap::new();
    let mut vectors: HashMap<u32, u32> = HashMap::new();
    let mut arrays: HashMap<u32, u32> = HashMap::new();
    let mut structs: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut pointers: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut type_of: HashMap<u32, u32> = HashMap::new();
    let mut has_int64_cap = false;
    for w in &insts {
        match w[0] & 0xffff {
            OP_CAPABILITY if w.len() == 2 && w[1] == CAP_INT64 => has_int64_cap = true,
            OP_TYPE_INT if w.len() == 4 => {
                ints.insert(w[1], (w[2], w[3] != 0));
            }
            OP_TYPE_FLOAT if w.len() >= 3 => {
                floats.insert(w[1], w[2]);
            }
            OP_TYPE_VECTOR if w.len() == 4 => {
                vectors.insert(w[1], w[2]);
            }
            OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY if w.len() >= 3 => {
                arrays.insert(w[1], w[2]);
            }
            OP_TYPE_STRUCT => {
                structs.insert(w[1], w[2..].to_vec());
            }
            OP_TYPE_POINTER if w.len() == 4 => {
                pointers.insert(w[1], (w[2], w[3]));
            }
            op if has_result_type(op) && w.len() >= 3 => {
                type_of.insert(w[2], w[1]);
            }
            _ => {}
        }
    }
    // Whether type t holds 8- or 16-bit data.
    let small = |t: u32| {
        let mut todo = vec![t];
        let mut seen = HashSet::new();
        while let Some(t) = todo.pop() {
            if !seen.insert(t) {
                continue;
            }
            if ints.get(&t).is_some_and(|&(w, _)| w < 32) || floats.get(&t).is_some_and(|&w| w < 32) {
                return true;
            }
            todo.extend(vectors.get(&t));
            todo.extend(arrays.get(&t));
            todo.extend(structs.get(&t).into_iter().flatten());
        }
        false
    };
    let psb_ptr = |t: u32| pointers.get(&t).is_some_and(|&(class, _)| class == PHYSICAL_STORAGE_BUFFER);
    let small_ptr = |t: u32| psb_ptr(t) && small(pointers[&t].1);

    // The push constants' structs (and arrays), and the members to retype.
    let mut push_types: HashSet<u32> = HashSet::new();
    let mut todo: Vec<u32> = insts
        .iter()
        .filter(|w| w[0] & 0xffff == OP_VARIABLE && w.len() >= 4 && w[3] == PUSH_CONSTANT)
        .filter_map(|w| pointers.get(&w[1]).map(|p| p.1))
        .collect();
    while let Some(t) = todo.pop() {
        if (structs.contains_key(&t) || arrays.contains_key(&t)) && push_types.insert(t) {
            todo.extend(structs.get(&t).into_iter().flatten());
            todo.extend(arrays.get(&t));
        }
    }
    let targets: HashSet<u32> =
        push_types.iter().filter_map(|t| structs.get(t)).flatten().copied().filter(|&m| small_ptr(m)).collect();
    // Pointers into push constants at a target: OpTypePointer PushConstant T.
    let push_ptrs: HashSet<u32> =
        pointers.iter().filter(|(_, &(c, p))| c == PUSH_CONSTANT && targets.contains(&p)).map(|(&id, _)| id).collect();
    // Whether type t is a vector of two 32-bit integers.
    let words2 = |t: u32| {
        insts.iter().any(|w| {
            w[0] & 0xffff == OP_TYPE_VECTOR && w.len() == 4 && w[1] == t && w[3] == 2 && ints.get(&w[2]).is_some_and(|&(b, _)| b == 32)
        })
    };
    let casts: HashSet<usize> = (0..insts.len())
        .filter(|&k| {
            let w = &insts[k];
            w[0] & 0xffff == OP_BITCAST
                && w.len() == 4
                && psb_ptr(w[1])
                && type_of.get(&w[3]).is_some_and(|&t| psb_ptr(t) && (small_ptr(t) || small_ptr(w[1])))
        })
        .collect();
    let from_words: HashSet<usize> = (0..insts.len())
        .filter(|&k| {
            let w = &insts[k];
            w[0] & 0xffff == OP_BITCAST && w.len() == 4 && small_ptr(w[1]) && type_of.get(&w[3]).is_some_and(|&t| words2(t))
        })
        .collect();
    if targets.is_empty() && casts.is_empty() && from_words.is_empty() {
        return result;
    }

    // Uses not handled: the push constants' types other than through
    // PushConstant pointers and each other, and pointers to a target member
    // other than loaded.
    for w in &insts {
        let op = w[0] & 0xffff;
        if is_annotation(op) {
            continue;
        }
        match op {
            OP_TYPE_POINTER if w.len() == 4 && push_types.contains(&w[3]) && w[2] != PUSH_CONSTANT => result.unresolved += 1,
            OP_TYPE_STRUCT | OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY
                if !push_types.contains(&w[1]) && w[2..].iter().any(|m| push_types.contains(m)) =>
            {
                result.unresolved += 1
            }
            _ if has_result_type(op) && w.len() >= 3 && push_types.contains(&w[1]) => result.unresolved += 1,
            OP_LOAD if w.len() >= 4 && type_of.get(&w[3]).is_some_and(|t| push_ptrs.contains(t)) => {}
            // (any other instruction, past the types and constants, using a
            // pointer to a target member)
            _ if op > 52 && op != OP_VARIABLE => {
                let first = if has_result_type(op) { 3 } else { 1 };
                if w.len() > first && w[first..].iter().any(|id| type_of.get(id).is_some_and(|t| push_ptrs.contains(t))) {
                    result.unresolved += 1;
                }
            }
            _ => {}
        }
    }
    if result.unresolved > 0 {
        return result;
    }

    let mut bound = words[3];
    let mut fresh = || {
        bound += 1;
        bound - 1
    };
    let mut new_types: Vec<Vec<u32>> = Vec::new();
    let ulong = match ints.iter().find(|(_, &(w, s))| w == 64 && !s) {
        Some((&id, _)) => id,
        None => {
            let id = fresh();
            new_types.push(inst(OP_TYPE_INT, &[id, 64, 0]));
            id
        }
    };

    let cap_at = insts.iter().rposition(|w| w[0] & 0xffff == OP_CAPABILITY).map_or_else(
        || insts.iter().position(|w| matches!(w[0] & 0xffff, OP_EXT_INST_IMPORT | OP_MEMORY_MODEL)).unwrap_or(0),
        |k| k + 1,
    );
    let first_type = insts.iter().position(|w| matches!(w[0] & 0xffff, 19..=39)).unwrap_or(insts.len());
    let mut out: Vec<Vec<u32>> = Vec::with_capacity(insts.len() + 2 * casts.len() + 16);
    for (k, w) in insts.into_iter().enumerate() {
        if k == cap_at && !has_int64_cap {
            out.push(inst(OP_CAPABILITY, &[CAP_INT64]));
        }
        if k == first_type {
            out.append(&mut new_types);
        }
        let op = w[0] & 0xffff;
        if op == OP_TYPE_STRUCT && push_types.contains(&w[1]) {
            let mut w = w;
            for m in &mut w[2..] {
                if targets.contains(m) {
                    *m = ulong;
                    result.members += 1;
                }
            }
            out.push(w);
        } else if op == OP_TYPE_POINTER && push_ptrs.contains(&w[1]) {
            out.push(inst(OP_TYPE_POINTER, &[w[1], PUSH_CONSTANT, ulong]));
        } else if op == OP_LOAD && w.len() >= 4 && targets.contains(&w[1]) && type_of.get(&w[3]).is_some_and(|t| push_ptrs.contains(t)) {
            let u = fresh();
            out.push(inst(OP_LOAD, &[&[ulong, u][..], &w[3..]].concat()));
            out.push(inst(OP_CONVERT_U_TO_PTR, &[w[1], w[2], u]));
            result.loads += 1;
        } else if casts.contains(&k) {
            let u = fresh();
            out.push(inst(OP_CONVERT_PTR_TO_U, &[ulong, u, w[3]]));
            out.push(inst(OP_CONVERT_U_TO_PTR, &[w[1], w[2], u]));
            result.casts += 1;
        } else if from_words.contains(&k) {
            let u = fresh();
            out.push(inst(OP_BITCAST, &[ulong, u, w[3]]));
            out.push(inst(OP_CONVERT_U_TO_PTR, &[w[1], w[2], u]));
            result.casts += 1;
        } else {
            out.push(w);
        }
    }
    let mut new_words = words[..5].to_vec();
    new_words[3] = bound;
    for w in &out {
        new_words.extend_from_slice(w);
    }
    // (each type declared before its uses, wherever the new one went)
    *words = crate::spirv_fix::order_globals(&new_words).unwrap_or(new_words);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn instructions(words: &[u32]) -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let n = (words[i] >> 16) as usize;
            assert!(n > 0 && i + n <= words.len(), "malformed at word {i}");
            out.push(words[i..i + n].to_vec());
            i += n;
        }
        out
    }

    /// Every kernel's push-constant pointers and casts are understood, and
    /// afterwards none is left.
    #[test]
    fn every_kernel() {
        let (mut members, mut casts) = (0, 0);
        for (name, spirv) in crate::kernels::SPIRV {
            let mut words = ash::util::read_spv(&mut std::io::Cursor::new(spirv)).unwrap();
            let r = integer_pointers(&mut words);
            assert_eq!(r.unresolved, 0, "{name}: uses not handled");
            assert!(r.members == 0 || r.loads > 0, "{name}: {r:?}"); // (an unused operand is not loaded)
            if name.starts_with("attention_f16") || name.starts_with("attention_bf16") {
                // (grad_q, grad_k and grad_v, made from uint2 words)
                assert!(r.casts >= 3, "{name}: {r:?}");
            }
            members += r.members;
            casts += r.casts;
            assert_eq!(integer_pointers(&mut words), Rewritten::default(), "{name}: left to rewrite");
            instructions(&words);
            if let Ok(dir) = std::env::var("VKCORE_INT_POINTERS_DUMP") {
                // (for spirv-val: VKCORE_INT_POINTERS_DUMP=dir cargo test push_pointers)
                let bytes: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(format!("{dir}/{name}.spv"), bytes).unwrap();
            }
        }
        assert!(members > 200 && casts > 50, "{members} members, {casts} casts");
    }

    /// No kernel casts an 8- or 16-bit pointer after offsetting it, as
    /// `(uint4*)(p.a + off)`: rewritten, that is an OpConvertPtrToU of an
    /// OpPtrAccessChain, whose offset AMD's Windows driver (26.1.1, RDNA2)
    /// drops, so that every such load read the base's address (M207). Cast
    /// first, then offset in the wider type: `(uint4*)p.a + off / 8`.
    #[test]
    fn no_cast_after_an_offset() {
        let mut offenders = Vec::new();
        for (name, spirv) in crate::kernels::SPIRV {
            let mut words = ash::util::read_spv(&mut std::io::Cursor::new(spirv)).unwrap();
            integer_pointers(&mut words);
            let insts = instructions(&words);
            let chains: HashSet<u32> = insts
                .iter()
                .filter(|w| matches!(w[0] & 0xffff, 65..=67 | 70) && w.len() >= 3)
                .map(|w| w[2])
                .collect();
            if insts.iter().any(|w| w[0] & 0xffff == OP_CONVERT_PTR_TO_U && w.len() == 4 && chains.contains(&w[3])) {
                offenders.push(*name);
            }
        }
        assert!(offenders.is_empty(), "offset, then cast: {offenders:?}");
    }
}
