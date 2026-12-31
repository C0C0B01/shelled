//! ARM64 (A64) interpreter core: integer + scalar FP/SIMD decode/execute
//! over flat guest memory. No JIT, no executable guest pages. Unsupported
//! instructions (atomics, unsupported NEON, SVC/BRK, etc.) trap with clear
//! errors instead of misexecuting.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::rc::Rc;

use crate::bridge::{BridgeKind, BridgeTable, GuestRegs, HostClassResolverFn, HostLogFn};
use crate::macho::LoadedImage;
use crate::memory::{
    to_guest, to_offset, GuestMemory, NULL_SENTINEL_OFFSET, RETURN_SENTINEL_OFFSET, STACK_BOTTOM,
    STACK_TOP,
};
use crate::objc::ObjCClass;

extern "C" {
    #[link_name = "realloc"]
    fn host_libc_realloc(ptr: *mut core::ffi::c_void, size: usize) -> *mut core::ffi::c_void;
    #[link_name = "free"]
    fn host_libc_free(ptr: *mut core::ffi::c_void);
}

pub type StepResult = Result<(), String>;

#[derive(Clone, Copy, Debug, Default)]
pub struct GuestCallResult {
    pub x0: u64,
    pub x1: u64,
    pub v0: u128,
    pub v1: u128,
    pub v2: u128,
    pub v3: u128,
}

const GUEST_MSG_CACHE_SIZE: usize = 4096;
const GUEST_MSG_NEG_SIZE: usize = 4096;
pub const TRANS_CACHE_SIZE: usize = 4096;
const DISPATCH_ONCE_HOT_SIZE: usize = 4096;

#[derive(Clone, Copy, Default)]
struct GuestMsgSendEntry {
    class: u64,
    sel: u64,
    imp: u64,
    epoch: u32,
}

#[derive(Clone, Copy, Default)]
struct GuestMsgNegEntry {
    class: u64,
    sel: u64,
    epoch: u32,
}

const BLOCK_CACHE_SETS: usize = 4096;
const BLOCK_CACHE_WAYS: usize = 4;
const BLOCK_CACHE_SIZE: usize = BLOCK_CACHE_SETS * BLOCK_CACHE_WAYS;
const MAX_BLOCK_INSNS: usize = 256;
/// Cap decoded-block retention; caches are reset at a safe top-level boundary
/// once this many blocks have been decoded.
const MAX_DECODED_BLOCKS: usize = 32768;
const MAX_LOG_LINES: usize = 4096;

const GUEST_ALLOC_HEADER: usize = 32;
const GUEST_ALLOC_MAGIC: u32 = 0x5348_4C44; // "SHLD"
const ALLOC_FREE_FLAG: u32 = 1;
const ALLOC_BIN_COUNT: usize = 64;

pub const NZCV_N: u32 = 1 << 31;
pub const NZCV_Z: u32 = 1 << 30;
pub const NZCV_C: u32 = 1 << 29;
pub const NZCV_V: u32 = 1 << 28;
const NZCV_MASK: u32 = NZCV_N | NZCV_Z | NZCV_C | NZCV_V;

/// Precomputed A64 condition-code truth table indexed by
/// `(cond << 4) | (nzcv >> 28)`. Turns every conditional branch/select into
/// a single load instead of a chain of flag extracts and branches.
const fn build_cond_table() -> [bool; 256] {
    let mut table = [false; 256];
    let mut cond = 0usize;
    while cond < 16 {
        let mut f = 0usize;
        while f < 16 {
            let n = f & 8 != 0;
            let z = f & 4 != 0;
            let c = f & 2 != 0;
            let v = f & 1 != 0;
            let holds = match cond {
                0x0 => z,
                0x1 => !z,
                0x2 => c,
                0x3 => !c,
                0x4 => n,
                0x5 => !n,
                0x6 => v,
                0x7 => !v,
                0x8 => c && !z,
                0x9 => !c || z,
                0xA => n == v,
                0xB => n != v,
                0xC => !z && (n == v),
                0xD => z || (n != v),
                _ => true,
            };
            table[(cond << 4) | f] = holds;
            f += 1;
        }
        cond += 1;
    }
    table
}
static COND_TABLE: [bool; 256] = build_cond_table();

/// Guest image thread-local storage region. `desc_lo..desc_hi` covers the
/// image's `__thread_vars` descriptors; each thread lazily allocates one
/// guest block of `size` bytes initialized from `template_addr`.
#[derive(Clone, Debug)]
pub struct GuestTlsRegion {
    pub desc_lo: u64,
    pub desc_hi: u64,
    pub template_addr: u64,
    pub template_len: usize,
    pub size: usize,
}

fn host_thread_id() -> u64 {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering};
    thread_local! {
        static TID: Cell<u64> = const { Cell::new(0) };
    }
    static NEXT_TID: AtomicU64 = AtomicU64::new(1);
    TID.with(|c| {
        let mut v = c.get();
        if v == 0 {
            v = NEXT_TID.fetch_add(1, Ordering::Relaxed);
            c.set(v);
        }
        v
    })
}

#[derive(Clone, Copy)]
struct DecodedInsn {
    next_off: u32,
    op: DecodedOp,
}

/// AAPCS64 callee-saved state saved across nested guest invocations.
/// Caller-saved registers are free to be clobbered by a nested call.
struct InvokeSaved {
    regs: [u64; 12], // x19..x30 (x30 is LR)
    v: [u128; 8],    // v8..v15
    sp: u64,
    pc: u64,
    nzcv: u32,
}

/// A decoded block is at most MAX_BLOCK_INSNS * 12 bytes (< 4 KiB), so it
/// touches at most two guest pages. Watch pages are GOT slots referenced by
/// a stub at the block's single terminating control-flow instruction.
const MAX_BLOCK_PAGES: usize = 4;
const MAX_WATCH_PAGES: usize = 2;

struct CachedBlock {
    start_off: usize,
    end_off: usize,
    /// Page-write generations for every guest page this block covers,
    /// starting at `start_off >> 12` (only the first `page_count` valid).
    page_gens: [u32; MAX_BLOCK_PAGES],
    page_count: u8,
    /// (page, generation) pairs the block's decode depends on
    /// (import-stub GOT slots whose target classification was baked into
    /// CallHost/CallGuest/Branch).
    watch_pages: [usize; MAX_WATCH_PAGES],
    watch_gens: [u32; MAX_WATCH_PAGES],
    watch_count: u8,
    insns: Box<[DecodedInsn]>,
    /// Direct chaining to the next sequentially-executed block.
    fallthrough_next: Cell<*const CachedBlock>,
    /// Direct chaining for up to two taken targets per decoded block.
    branch_target_off: [Cell<u32>; 2],
    branch_target_ptr: [Cell<*const CachedBlock>; 2],
    /// CLOCK second-chance reference bit.
    referenced: Cell<u8>,
}

#[derive(Clone, Copy)]
enum DecodedOp {
    Nop,
    /// All guest addresses/targets are stored as u32 guest offsets from
    /// GUEST_BASE; this keeps DecodedOp at 12 bytes and DecodedInsn at 16.
    Adr {
        rd: u8,
        off: u32,
    },
    Adrp {
        rd: u8,
        off: u32,
    },
    AdrpAdd {
        rd: u8,
        off: u32,
        imm: u32,
    },
    AdrpLdr {
        base_rd: u8,
        dest_rd: u8,
        size: u8,
        off: u32,
        offset: u32,
    },
    /// Fused `adrp rd,page; add rd,rd,#imm; ldr dest,[rd]`.
    AdrpAddLdr {
        rd: u8,
        dest_rd: u8,
        size: u8,
        off: u32,
        add_imm: u32,
    },
    StubBranch {
        rt: u8,
        off: u32,
    },
    /// Fused direct `bl __stubs` call: sets LR and branches via GOT slot.
    CallStub {
        rt: u8,
        off: u32,
    },
    /// Devirtualized call to a stub whose GOT target is a guest address
    /// (guest symbols / special sentinels); avoids loading the GOT number twice.
    CallGuest {
        target: u32,
    },
    /// Devirtualized call to a bridge sentinel, indexed directly.
    CallSentinel {
        idx: u32,
    },
    /// Devirtualized call to a resolved host function pointer. `full` selects
    /// the full GP+FP ABI path; `argc` is the known GP arity for GP-only calls.
    CallHost {
        idx: u32,
        full: u8,
        argc: u8,
    },
    /// Devirtualized tail call (`b __stub`) to a resolved host function.
    TailCallHost {
        idx: u32,
        full: u8,
        argc: u8,
    },
    AddImm {
        rd: u8,
        rn: u8,
        flags: u8,
        imm: u32,
    },
    /// Non-flag-setting ADD/SUB immediate (includes SP forms).
    AddImmPlain {
        rd: u8,
        rn: u8,
        flags: u8,
        imm: u32,
    },
    /// Non-flag-setting ADD/SUB shifted register with no shift (`add/sub xD,xN,xM`).
    AddReg {
        rd: u8,
        rn: u8,
        rm: u8,
        flags: u8,
    },
    /// Fused `adds/subs rd,rn,#imm; b.cond target`. `cond_flags` packs
    /// cond in bits 0..3, sf in bit 4, sub in bit 5.
    AddImmBranch {
        target: u32,
        imm: u32,
        rd: u8,
        rn: u8,
        cond_flags: u8,
    },
    /// Fused `cmp rn,rm; b.cond target` (SUBS xzr,rn,rm with no shift).
    CmpBranch {
        target: u32,
        rn: u8,
        rm: u8,
        cond: u8,
        flags: u8,
    },
    /// Fused `ldr rt,[rn,#imm12]; cmp rt,#imm12; b.cond target`.
    /// `flags`: bits0-1 ldr size, bit2 cmp sf, bit3 cmp sh, bits4-7 cond.
    LdrCmpBranch {
        target: u32,
        rt: u8,
        rn: u8,
        flags: u8,
        ldr_imm12: u16,
        cmp_imm12: u16,
    },
    /// Alias `mov xD, xM` / `mov wD, wM` (ORR rd, xzr, rm).
    MovReg {
        rd: u8,
        rm: u8,
        flags: u8,
    },
    /// Split 64-bit mask + packed rd/rn/opc/sf in 16 bits.
    LogicalImm {
        mask_lo: u32,
        mask_hi: u32,
        regs: u16,
    },
    MovWide {
        rd: u8,
        opc: u8,
        hw: u8,
        flags: u8,
        imm16: u16,
    },
    LogicalShifted {
        rd: u8,
        rn: u8,
        rm: u8,
        opc: u8,
        shift_type: u8,
        imm6: u8,
        flags: u8,
    },
    AddSubShifted {
        rd: u8,
        rn: u8,
        rm: u8,
        option: u8,
        imm3: u8,
        shift_type: u8,
        imm6: u8,
        flags: u8,
    },
    LoadStoreImm {
        rt: u8,
        rn: u8,
        flags: u8,
        size_sel: u8,
        offset: u32,
    },
    /// LDUR/STUR unscaled immediate (no writeback/register offset).
    LoadStoreImm9 {
        rt: u8,
        rn: u8,
        flags: u8,
        size_sel: u8,
        imm9: i16,
    },
    LoadStoreUnscaled {
        rt: u8,
        rn: u8,
        rm: u8,
        flags: u8,
        option: u8,
        s_shift: u8,
        size_sel: u8,
        imm9: i16,
        idx_mode: u8,
    },
    LdpStp {
        rt: u8,
        rt2: u8,
        rn: u8,
        flags: u8,
        imm7: i8,
    },
    Branch {
        target: u32,
    },
    BranchLink {
        target: u32,
    },
    Ret,
    BranchCond {
        cond: u8,
        target: u32,
    },
    Cbz {
        rt: u8,
        flags: u8,
        target: u32,
    },
    Tbz {
        rt: u8,
        bit: u8,
        flags: u8,
        target: u32,
    },
    Br {
        rn: u8,
        link: bool,
    },
    Bitfield {
        rd: u8,
        rn: u8,
        opc: u8,
        flags: u8,
        immr: u8,
        imms: u8,
    },
    Extr {
        rd: u8,
        rn: u8,
        rm: u8,
        flags: u8,
        imms: u8,
    },
    LoadLiteral {
        rt: u8,
        opc: u8,
        off: u32,
    },
    AdcSbc {
        rd: u8,
        rn: u8,
        rm: u8,
        flags: u8,
    },
    CondCompare {
        rn: u8,
        rm: u8,
        cond: u8,
        nzcv_imm: u8,
        flags: u8,
    },
    CondSelect {
        rd: u8,
        rn: u8,
        rm: u8,
        op: u8,
        op2: u8,
        cond: u8,
        flags: u8,
    },
    Data2Src {
        rd: u8,
        rn: u8,
        rm: u8,
        opcode: u8,
        flags: u8,
    },
    Data1Src {
        rd: u8,
        rn: u8,
        opcode: u8,
        flags: u8,
    },
    Data3Src {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
        op31: u8,
        flags: u8,
    },
    FpLdrStr {
        rt: u8,
        rn: u8,
        opc: u8,
        size: u8,
        imm12: u16,
    },
    FpPair {
        rt: u8,
        rt2: u8,
        rn: u8,
        opc: u8,
        info: u8,
        imm7: i8,
    },
    VecMovi {
        rd: u8,
        imm8: u8,
        cmode: u8,
        flags: u8,
    },
    FpFmovImm {
        rd: u8,
        imm8: u8,
        is_double: u8,
    },
    FpData1 {
        rd: u8,
        rn: u8,
        opcode: u8,
        is_double: u8,
    },
    FpData2 {
        rd: u8,
        rn: u8,
        rm: u8,
        opcode: u8,
        is_double: u8,
    },
    FpFma {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
        flags: u8,
    },
    FpCsel {
        rd: u8,
        rn: u8,
        rm: u8,
        cond: u8,
        is_double: u8,
    },
    FpCmp {
        rn: u8,
        rm: u8,
        is_double: u8,
        zero: u8,
    },
    FpGp {
        rd: u8,
        rn: u8,
        opcode: u8,
        flags: u8,
    },
    /// Advanced SIMD integer vector add/sub (three-same), all lane widths
    /// (8B/16B, 4H/8H, 2S/4S, 2D). `sub` selects SUB; `size` is the lane
    /// log2 width (0..3); `q` selects the 128-bit form.
    VecIntArith {
        rd: u8,
        rn: u8,
        rm: u8,
        sub: bool,
        size: u8,
        q: bool,
    },
    /// Advanced SIMD integer vector multiply (three-same); sizes 0..2.
    VecMul {
        rd: u8,
        rn: u8,
        rm: u8,
        size: u8,
        q: bool,
    },
    /// EXT byte extract: `imm` bytes from the concatenation of Rn:Rn(rm)
    /// (16B vectors for q, 8B vectors otherwise; decode restricts q=0 to
    /// imm < 8).
    VecExt {
        rd: u8,
        rn: u8,
        rm: u8,
        imm: u8,
        q: bool,
    },
    /// DUP (general): broadcast a GPR into vector lanes (`lane_bytes` is
    /// 1, 2, 4 or 8, `q` selects full 128-bit vs low 64-bit).
    VecDupGen {
        rd: u8,
        rn: u8,
        lane_bytes: u8,
        q: bool,
    },
    /// Permute family: kind 0=ZIP1, 1=ZIP2, 2=UZP1, 3=UZP2; `size` 0..2.
    VecPerm {
        rd: u8,
        rn: u8,
        rm: u8,
        kind: u8,
        size: u8,
        q: bool,
    },
    /// Vector compare: kind 0=CMGT(signed), 1=CMGE(signed), 2=CMEQ; `size` 0..2.
    VecCmp {
        rd: u8,
        rn: u8,
        rm: u8,
        kind: u8,
        size: u8,
        q: bool,
    },
    /// Advanced SIMD logical register ops: 0=AND, 1=BIC, 2=ORR (MOV alias),
    /// 3=ORN, 4=EOR. `flags` bit 0 selects the 128-bit (Q=1) form.
    VecLogical {
        rd: u8,
        rn: u8,
        rm: u8,
        op: u8,
        flags: u8,
    },
    /// SSHLL/USHLL widening shift-left: source element width in bits and
    /// shift amount; `flags` bit 0 selects unsigned zero-extension.
    VecShiftLong {
        rd: u8,
        rn: u8,
        src_bits: u8,
        shift: u8,
        flags: u8,
    },
    /// Scalar SIMD FP conversion. `op`: 0=SCVTF/UCVTF, 1=FCVTZS/ZU,
    /// 2=FCVTAS/AU, 3=FCVTNS/NU, 4=FCVTPS/PU, 5=FCVTMS/MU.
    /// `flags` bit 0 = unsigned, bit 1 = double width.
    VecScalarCvt {
        rd: u8,
        rn: u8,
        op: u8,
        flags: u8,
    },
    Fp(u32),
    Raw(u32),
}

const _: () = assert!(std::mem::size_of::<DecodedOp>() <= 12);
const _: () = assert!(std::mem::size_of::<DecodedInsn>() <= 16);

#[inline]
fn is_fp_simd_word(i: u32) -> bool {
    i & 0x3F00_0000 == 0x3D00_0000
        || (((i >> 27) & 0x7) == 0b101 && ((i >> 26) & 1) == 1 && ((i >> 25) & 1) == 0)
        || i & 0x9FF8_0400 == 0x0F00_0400
        || i & 0xFFA0_1FE0 == 0x1E20_1000
        || i & 0xFFA0_7C00 == 0x1E20_4000
        || i & 0xFFA0_0C00 == 0x1E20_0800
        || (i >> 24) == 0x1F && i & 0x0080_0000 == 0
        || i & 0xFFA0_0C00 == 0x1E20_0C00
        || i & 0xFFA0_FC00 == 0x1E20_2000
        || i & 0x7FA0_FC00 == 0x1E20_0000
        // Common NEON vector ops decoded directly in the fast path.
        || i & 0xBFE0_FC00 == 0x0E00_0C00
        || i & 0xBFE0_FC00 == 0x0E00_0400
        || i & 0xBFE0_FC00 == 0x0E00_3C00
        || i & 0xBFE0_FC00 == 0x0E00_2C00
        || i & 0xFFE0_FC00 == 0x4E00_1C00
        || i & 0xBFE0_8400 == 0x2E00_0000
        || i & 0xBF20_0400 == 0x0E00_0000
        || i & 0x9F80_0400 == 0x0F00_0400
        || i & 0x9F20_0400 == 0x0E20_0400
        || i & 0xBFBF_F000 == 0x0C00_7000
}

#[inline(always)]
fn vec_get_lane(bytes: &[u8; 16], idx: usize, es: usize) -> u64 {
    match es {
        1 => bytes[idx] as u64,
        2 => u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]]) as u64,
        4 => u32::from_le_bytes([
            bytes[idx * 4],
            bytes[idx * 4 + 1],
            bytes[idx * 4 + 2],
            bytes[idx * 4 + 3],
        ]) as u64,
        _ => u64::from_le_bytes([
            bytes[idx * 8],
            bytes[idx * 8 + 1],
            bytes[idx * 8 + 2],
            bytes[idx * 8 + 3],
            bytes[idx * 8 + 4],
            bytes[idx * 8 + 5],
            bytes[idx * 8 + 6],
            bytes[idx * 8 + 7],
        ]),
    }
}

#[inline(always)]
fn vec_put_lane(bytes: &mut [u8; 16], idx: usize, es: usize, val: u64) {
    let le = val.to_le_bytes();
    let off = idx * es;
    bytes[off..off + es].copy_from_slice(&le[..es]);
}

#[inline(always)]
fn decode_adr(word: u32, insn_pc: u64) -> (u8, u64) {
    let op = word & (1 << 31) != 0;
    let immlo = ((word >> 29) & 0x3) as i64;
    let immhi = (((word >> 5) & 0x7FFFF) as i64) << 2;
    let imm = (immhi | immlo) << if op { 12 } else { 0 };
    let imm = sign_extend_imm(imm, if op { 33 } else { 21 });
    let value = if op {
        (insn_pc & !0xFFF) + (imm as u64)
    } else {
        (insn_pc as i64 + imm) as u64
    };
    ((word & 0x1F) as u8, value)
}

// Decode one instruction into the fast IR subset (or Raw fallback).
fn decode_fast_op(word: u32, insn_pc: u64) -> (DecodedOp, bool) {
    let i = word;
    let sf = i & (1 << 31) != 0;
    let sf_bit: u8 = sf as u8;
    // Load/store exclusive, acquire/release and LSE atomics are executed by
    // the raw path so they do not collide with the load/store fast decode.
    if i & 0x3F00_0000 == 0x0800_0000 || i & 0x3F20_0000 == 0x3820_0000 {
        return (DecodedOp::Raw(i), false);
    }
    // Hints (NOP etc.).
    if i & 0xFFFF_F000 == 0xD503_2000 || i & 0xFFFF_F000 == 0xD503_3000 {
        return (DecodedOp::Nop, false);
    }
    // ADR/ADRP.
    if i & 0x1F00_0000 == 0x1000_0000 {
        let (rd, value) = decode_adr(i, insn_pc);
        let Some(off) = to_offset(value) else {
            return (DecodedOp::Raw(i), false);
        };
        if i & (1 << 31) != 0 {
            return (
                DecodedOp::Adrp {
                    rd,
                    off: off as u32,
                },
                false,
            );
        }
        return (
            DecodedOp::Adr {
                rd,
                off: off as u32,
            },
            false,
        );
    }
    // ADD/SUB immediate.
    if i & 0x1F80_0000 == 0x1100_0000 {
        let sub = i & (1 << 30) != 0;
        let setflags = i & (1 << 29) != 0;
        let sh = (i >> 22) & 1;
        let imm = (((i >> 10) & 0xFFF) << (sh * 12)) as u32;
        let rn = ((i >> 5) & 0x1F) as u8;
        let rd = (i & 0x1F) as u8;
        let flags = sf_bit | ((sub as u8) << 1) | ((setflags as u8) << 2);
        if !setflags {
            return (DecodedOp::AddImmPlain { rd, rn, flags, imm }, false);
        }
        return (DecodedOp::AddImm { rd, rn, flags, imm }, false);
    }
    // Logical immediate.
    if (i >> 23) & 0x3F == 0b100100 {
        let opc = (i >> 29) & 0x3;
        let n_bit = i & (1 << 22) != 0;
        let immr = ((i >> 16) & 0x3F) as u32;
        let imms = ((i >> 10) & 0x3F) as u32;
        let rn = ((i >> 5) & 0x1F) as u8;
        let rd = (i & 0x1F) as u8;
        if let Ok((mask, _)) = decode_bitmask(sf, n_bit, immr, imms) {
            let regs = (rd as u16)
                | ((rn as u16) << 5)
                | (((opc as u16) & 3) << 10)
                | ((sf_bit as u16) << 12);
            return (
                DecodedOp::LogicalImm {
                    mask_lo: mask as u32,
                    mask_hi: (mask >> 32) as u32,
                    regs,
                },
                false,
            );
        }
        return (DecodedOp::Raw(i), false);
    }
    // MOV wide.
    if (i >> 23) & 0x3F == 0b100101 {
        let opc = (i >> 29) & 0x3;
        let hw = (i >> 21) & 0x3;
        let imm16 = ((i >> 5) & 0xFFFF) as u16;
        let rd = (i & 0x1F) as u8;
        if opc != 0b01 {
            return (
                DecodedOp::MovWide {
                    rd,
                    opc: opc as u8,
                    hw: hw as u8,
                    flags: sf_bit,
                    imm16,
                },
                false,
            );
        }
        return (DecodedOp::Raw(i), false);
    }
    // Logical shifted register.
    if (i >> 24) & 0x1F == 0b01010 {
        let opc = (i >> 29) & 0x3;
        let shift_type = (i >> 22) & 0x3;
        let neg = i & (1 << 21) != 0;
        let rm = ((i >> 16) & 0x1F) as u8;
        let imm6 = ((i >> 10) & 0x3F) as u8;
        let rn = ((i >> 5) & 0x1F) as u8;
        let rd = (i & 0x1F) as u8;
        if opc == 0b01 && rn == 31 && shift_type == 0 && imm6 == 0 && !neg {
            return (
                DecodedOp::MovReg {
                    rd,
                    rm,
                    flags: sf_bit,
                },
                false,
            );
        }
        let flags = sf_bit | ((neg as u8) << 1);
        return (
            DecodedOp::LogicalShifted {
                rd,
                rn,
                rm,
                opc: opc as u8,
                shift_type: shift_type as u8,
                imm6,
                flags,
            },
            false,
        );
    }
    // Add/sub shifted or extended register.
    if (i >> 24) & 0x1F == 0b01011 {
        let sub = i & (1 << 30) != 0;
        let setflags = i & (1 << 29) != 0;
        let rm = ((i >> 16) & 0x1F) as u8;
        let rn = ((i >> 5) & 0x1F) as u8;
        let rd = (i & 0x1F) as u8;
        let extended = i & (1 << 21) != 0;
        let flags = sf_bit | ((sub as u8) << 1) | ((setflags as u8) << 2) | ((extended as u8) << 3);
        if extended {
            let option = ((i >> 13) & 0x7) as u8;
            let imm3 = ((i >> 10) & 0x7) as u8;
            return (
                DecodedOp::AddSubShifted {
                    rd,
                    rn,
                    rm,
                    option,
                    imm3,
                    shift_type: 0,
                    imm6: 0,
                    flags,
                },
                false,
            );
        }
        let shift_type = (i >> 22) & 0x3;
        if shift_type == 3 {
            return (DecodedOp::Raw(i), false);
        }
        let imm6 = ((i >> 10) & 0x3F) as u8;
        if !setflags && shift_type == 0 && imm6 == 0 {
            let plain_flags = sf_bit | ((sub as u8) << 1);
            return (
                DecodedOp::AddReg {
                    rd,
                    rn,
                    rm,
                    flags: plain_flags,
                },
                false,
            );
        }
        return (
            DecodedOp::AddSubShifted {
                rd,
                rn,
                rm,
                option: 0,
                imm3: 0,
                shift_type: shift_type as u8,
                imm6,
                flags,
            },
            false,
        );
    }
    // Load/store unsigned immediate (GP).
    if i & 0x3F00_0000 == 0x3900_0000 {
        let size_sel = (i >> 30) & 0x3;
        let opc = (i >> 22) & 0x3;
        let imm12 = ((i >> 10) & 0xFFF) as u32;
        let rn = ((i >> 5) & 0x1F) as u8;
        let rt = (i & 0x1F) as u8;
        let flags = sf_bit | ((opc as u8) << 1);
        return (
            DecodedOp::LoadStoreImm {
                rt,
                rn,
                flags,
                size_sel: size_sel as u8,
                offset: imm12 << size_sel,
            },
            false,
        );
    }
    // Load/store unscaled / pre / post / register-offset (GP).
    if i & 0x3F00_0000 == 0x3800_0000 {
        let size_sel = (i >> 30) & 0x3;
        let opc = (i >> 22) & 0x3;
        let rn = ((i >> 5) & 0x1F) as u8;
        let rt = (i & 0x1F) as u8;
        let is_reg = i & (1 << 21) != 0;
        let flags = sf_bit | ((is_reg as u8) << 1) | ((opc as u8) << 2);
        if is_reg {
            let rm = ((i >> 16) & 0x1F) as u8;
            let option = ((i >> 13) & 0x7) as u8;
            let s_shift = ((i >> 12) & 1) as u8;
            return (
                DecodedOp::LoadStoreUnscaled {
                    rt,
                    rn,
                    rm,
                    flags,
                    option,
                    s_shift,
                    size_sel: size_sel as u8,
                    imm9: 0,
                    idx_mode: 0,
                },
                false,
            );
        }
        let imm9 = sign_extend_imm(((i >> 12) & 0x1FF) as i64, 9) as i16;
        let idx_mode = ((i >> 10) & 0x3) as u8;
        if idx_mode == 0 {
            let plain_flags = sf_bit | ((opc as u8) << 1);
            return (
                DecodedOp::LoadStoreImm9 {
                    rt,
                    rn,
                    flags: plain_flags,
                    size_sel: size_sel as u8,
                    imm9,
                },
                false,
            );
        }
        return (
            DecodedOp::LoadStoreUnscaled {
                rt,
                rn,
                rm: 0,
                flags,
                option: 0,
                s_shift: 0,
                size_sel: size_sel as u8,
                imm9,
                idx_mode,
            },
            false,
        );
    }
    // LDP/STP (GP), including LDPSW.
    if ((i >> 27) & 0x7) == 0b101 && ((i >> 26) & 1) == 0 && ((i >> 25) & 1) == 0 {
        let opc = (i >> 30) & 0x3;
        if opc != 0b11 {
            let mode = (i >> 23) & 0x3;
            let load = i & (1 << 22) != 0;
            let imm7 = sign_extend_imm(((i >> 15) & 0x7F) as i64, 7) as i8;
            let rt2 = ((i >> 10) & 0x1F) as u8;
            let rn = ((i >> 5) & 0x1F) as u8;
            let rt = (i & 0x1F) as u8;
            let flags = (opc as u8) | ((mode as u8) << 2) | ((load as u8) << 4);
            return (
                DecodedOp::LdpStp {
                    rt,
                    rt2,
                    rn,
                    flags,
                    imm7,
                },
                false,
            );
        }
        return (DecodedOp::Raw(i), false);
    }
    // Load literal.
    if i & 0x3F00_0000 == 0x1800_0000 {
        let opc = (i >> 30) & 0x3;
        let imm19 = sign_extend_imm(((i >> 5) & 0x7FFFF) as i64, 19) << 2;
        let rt = (i & 0x1F) as u8;
        let addr = (insn_pc as i64 + imm19) as u64;
        let Some(off) = to_offset(addr) else {
            return (DecodedOp::Raw(i), false);
        };
        return (
            DecodedOp::LoadLiteral {
                rt,
                opc: opc as u8,
                off: off as u32,
            },
            false,
        );
    }
    // B / BL.
    if (i >> 26) == 0b000101 || (i >> 26) == 0b100101 {
        let is_bl = (i >> 26) == 0b100101;
        let imm26 = sign_extend_imm((i & 0x3FF_FFFF) as i64, 26) << 2;
        let target = (insn_pc as i64 + imm26) as u64;
        let Some(off) = to_offset(target) else {
            return (DecodedOp::Raw(i), false);
        };
        if is_bl {
            return (DecodedOp::BranchLink { target: off as u32 }, true);
        }
        return (DecodedOp::Branch { target: off as u32 }, true);
    }
    // B.cond.
    if i & 0xFF00_0010 == 0x5400_0000 {
        let imm19 = sign_extend_imm(((i >> 5) & 0x7FFFF) as i64, 19) << 2;
        let target = (insn_pc as i64 + imm19) as u64;
        let Some(off) = to_offset(target) else {
            return (DecodedOp::Raw(i), false);
        };
        return (
            DecodedOp::BranchCond {
                cond: (i & 0xF) as u8,
                target: off as u32,
            },
            true,
        );
    }
    // CBZ / CBNZ.
    if i & 0x7F00_0000 == 0x3400_0000 || i & 0x7F00_0000 == 0x3500_0000 {
        let op = i & 0x7F00_0000 == 0x3500_0000;
        let rt = (i & 0x1F) as u8;
        let imm19 = sign_extend_imm(((i >> 5) & 0x7FFFF) as i64, 19) << 2;
        let target = (insn_pc as i64 + imm19) as u64;
        let Some(off) = to_offset(target) else {
            return (DecodedOp::Raw(i), false);
        };
        let flags = sf_bit | ((op as u8) << 1);
        return (
            DecodedOp::Cbz {
                rt,
                flags,
                target: off as u32,
            },
            true,
        );
    }
    // TBZ / TBNZ.
    if i & 0x7F00_0000 == 0x3600_0000 || i & 0x7F00_0000 == 0x3700_0000 {
        let op = i & 0x7F00_0000 == 0x3700_0000;
        let bit = ((((i >> 31) & 1) << 5) | ((i >> 19) & 0x1F)) as u8;
        // TBZ/TBNZ encode imm14 in bits 18..5, not bits 23..10.
        let imm14 = sign_extend_imm(((i >> 5) & 0x3FFF) as i64, 14) << 2;
        let rt = (i & 0x1F) as u8;
        let target = (insn_pc as i64 + imm14) as u64;
        let Some(off) = to_offset(target) else {
            return (DecodedOp::Raw(i), false);
        };
        return (
            DecodedOp::Tbz {
                rt,
                bit,
                flags: op as u8,
                target: off as u32,
            },
            true,
        );
    }
    // BR / BLR / RET.
    if i & 0xFFFF_FC1F == 0xD61F_0000
        || i & 0xFFFF_FC1F == 0xD63F_0000
        || i & 0xFFFF_FC1F == 0xD65F_0000
    {
        let rn = ((i >> 5) & 0x1F) as u8;
        let link = i & 0xFFFF_FC1F == 0xD63F_0000;
        if !link && rn == 30 {
            return (DecodedOp::Ret, true);
        }
        return (DecodedOp::Br { rn, link }, true);
    }
    // Bitfield SBFM/BFM/UBFM.
    if (i >> 23) & 0x3F == 0b100110 {
        let opc = (i >> 29) & 0x3;
        let n_bit = i & (1 << 22) != 0;
        let immr = ((i >> 16) & 0x3F) as u8;
        let imms = ((i >> 10) & 0x3F) as u8;
        if (!sf && n_bit) || (!sf && (immr >= 32 || imms >= 32)) {
            return (DecodedOp::Raw(i), false);
        }
        let rn = ((i >> 5) & 0x1F) as u8;
        let rd = (i & 0x1F) as u8;
        return (
            DecodedOp::Bitfield {
                rd,
                rn,
                opc: opc as u8,
                flags: sf_bit,
                immr,
                imms,
            },
            false,
        );
    }
    // EXTR.
    if (i >> 23) & 0x3F == 0b100111 && (i >> 21) & 1 == 0 {
        let rm = ((i >> 16) & 0x1F) as u8;
        let imms = ((i >> 10) & 0x3F) as u8;
        let rn = ((i >> 5) & 0x1F) as u8;
        let rd = (i & 0x1F) as u8;
        return (
            DecodedOp::Extr {
                rd,
                rn,
                rm,
                flags: sf_bit,
                imms,
            },
            false,
        );
    }
    // ADC/SBC.
    if i & 0x1FE0_0000 == 0x1A00_0000 {
        let sub = i & (1 << 30) != 0;
        let setflags = i & (1 << 29) != 0;
        let rm = ((i >> 16) & 0x1F) as u8;
        let rn = ((i >> 5) & 0x1F) as u8;
        let rd = (i & 0x1F) as u8;
        let flags = sf_bit | ((sub as u8) << 1) | ((setflags as u8) << 2);
        return (DecodedOp::AdcSbc { rd, rn, rm, flags }, false);
    }
    // Conditional compare.
    if i & 0x1FE0_0010 == 0x1A40_0000 || i & 0x1FE0_0010 == 0x1A40_0800 {
        let sub = i & (1 << 30) != 0;
        let cond = ((i >> 12) & 0xF) as u8;
        let nzcv_imm = (i & 0xF) as u8;
        let rn = ((i >> 5) & 0x1F) as u8;
        let is_imm = i & (1 << 11) != 0;
        let rm = ((i >> 16) & 0x1F) as u8;
        let flags = sf_bit | ((sub as u8) << 1) | ((is_imm as u8) << 2);
        return (
            DecodedOp::CondCompare {
                rn,
                rm,
                cond,
                nzcv_imm,
                flags,
            },
            false,
        );
    }
    // Conditional select family.
    if i & 0x1FE0_0000 == 0x1A80_0000 {
        let op = ((i >> 30) & 1) as u8;
        let op2 = ((i >> 10) & 0x3) as u8;
        let cond = ((i >> 12) & 0xF) as u8;
        let rm = ((i >> 16) & 0x1F) as u8;
        let rn = ((i >> 5) & 0x1F) as u8;
        let rd = (i & 0x1F) as u8;
        return (
            DecodedOp::CondSelect {
                rd,
                rn,
                rm,
                op,
                op2,
                cond,
                flags: sf_bit,
            },
            false,
        );
    }
    // Data-processing (2 source).
    if i & 0x7FE0_0000 == 0x1AC0_0000 {
        let rm = ((i >> 16) & 0x1F) as u8;
        let opcode = ((i >> 10) & 0x3F) as u8;
        let rn = ((i >> 5) & 0x1F) as u8;
        let rd = (i & 0x1F) as u8;
        return (
            DecodedOp::Data2Src {
                rd,
                rn,
                rm,
                opcode,
                flags: sf_bit,
            },
            false,
        );
    }
    // Data-processing (1 source).
    if i & 0x7FFF_0000 == 0x5AC0_0000 {
        let opcode = ((i >> 10) & 0x3F) as u8;
        let rn = ((i >> 5) & 0x1F) as u8;
        let rd = (i & 0x1F) as u8;
        return (
            DecodedOp::Data1Src {
                rd,
                rn,
                opcode,
                flags: sf_bit,
            },
            false,
        );
    }
    // Data-processing (3 source).
    if (i >> 24) & 0x1F == 0b11011 {
        let op31 = ((i >> 21) & 0x7) as u8;
        let o0 = i & (1 << 15) != 0;
        let rm = ((i >> 16) & 0x1F) as u8;
        let ra = ((i >> 10) & 0x1F) as u8;
        let rn = ((i >> 5) & 0x1F) as u8;
        let rd = (i & 0x1F) as u8;
        let flags = sf_bit | ((o0 as u8) << 1);
        return (
            DecodedOp::Data3Src {
                rd,
                rn,
                rm,
                ra,
                op31,
                flags,
            },
            false,
        );
    }
    // ---- FP/SIMD subset decoded into compact IR ----
    if i & 0x3F00_0000 == 0x3D00_0000 {
        let size = ((i >> 30) & 3) as u8;
        let opc = ((i >> 22) & 3) as u8;
        if (size == 0 && opc >= 2) || opc <= 1 {
            return (
                DecodedOp::FpLdrStr {
                    rt: (i & 0x1F) as u8,
                    rn: ((i >> 5) & 0x1F) as u8,
                    opc,
                    size,
                    imm12: ((i >> 10) & 0xFFF) as u16,
                },
                false,
            );
        }
    }
    if ((i >> 27) & 0x7) == 0b101 && ((i >> 26) & 1) == 1 && ((i >> 25) & 1) == 0 {
        let opc = (i >> 30) & 3;
        if opc <= 2 {
            let mode = ((i >> 23) & 3) as u8;
            let load = (i >> 22) & 1 != 0;
            let imm7 = sign_extend_imm(((i >> 15) & 0x7F) as i64, 7) as i8;
            let info = mode | ((load as u8) << 2);
            return (
                DecodedOp::FpPair {
                    rt: (i & 0x1F) as u8,
                    rt2: ((i >> 10) & 0x1F) as u8,
                    rn: ((i >> 5) & 0x1F) as u8,
                    opc: opc as u8,
                    info,
                    imm7,
                },
                false,
            );
        }
    }
    // Advanced SIMD modified immediate (MOVI).
    if i & 0x9FF8_0400 == 0x0F00_0400 {
        let cmode = ((i >> 12) & 0xF) as u8;
        let op = ((i >> 29) & 1) as u8;
        let supported = matches!(cmode, 0 | 2 | 4 | 6 | 8 | 10 | 14)
            && !(cmode == 14 && op == 1 && (((i >> 16) & 7) | ((i >> 5) & 0x1F)) != 0);
        if supported {
            let imm8 = ((((i >> 16) & 7) << 5) | ((i >> 5) & 0x1F)) as u8;
            return (
                DecodedOp::VecMovi {
                    rd: (i & 0x1F) as u8,
                    imm8,
                    cmode,
                    flags: (((i >> 30) & 1) | (((i >> 29) & 1) << 1)) as u8,
                },
                false,
            );
        }
        return (DecodedOp::Raw(i), false);
    }
    if i & 0xFFA0_1FE0 == 0x1E20_1000 {
        return (
            DecodedOp::FpFmovImm {
                rd: (i & 0x1F) as u8,
                imm8: ((i >> 13) & 0xFF) as u8,
                is_double: ((i >> 22) & 1) as u8,
            },
            false,
        );
    }
    if i & 0xFFA0_7C00 == 0x1E20_4000 {
        return (
            DecodedOp::FpData1 {
                rd: (i & 0x1F) as u8,
                rn: ((i >> 5) & 0x1F) as u8,
                opcode: ((i >> 15) & 0x3F) as u8,
                is_double: ((i >> 22) & 1) as u8,
            },
            false,
        );
    }
    if i & 0xFFA0_0C00 == 0x1E20_0800 {
        return (
            DecodedOp::FpData2 {
                rd: (i & 0x1F) as u8,
                rn: ((i >> 5) & 0x1F) as u8,
                rm: ((i >> 16) & 0x1F) as u8,
                opcode: ((i >> 12) & 0xF) as u8,
                is_double: ((i >> 22) & 1) as u8,
            },
            false,
        );
    }
    if (i >> 24) == 0x1F && i & 0x0080_0000 == 0 {
        let flags = (((i >> 22) & 1) as u8)
            | ((((i >> 21) & 1) as u8) << 1)
            | ((((i >> 15) & 1) as u8) << 2);
        return (
            DecodedOp::FpFma {
                rd: (i & 0x1F) as u8,
                ra: ((i >> 10) & 0x1F) as u8,
                rn: ((i >> 5) & 0x1F) as u8,
                rm: ((i >> 16) & 0x1F) as u8,
                flags,
            },
            false,
        );
    }
    if i & 0xFFA0_0C00 == 0x1E20_0C00 {
        return (
            DecodedOp::FpCsel {
                rd: (i & 0x1F) as u8,
                rn: ((i >> 5) & 0x1F) as u8,
                rm: ((i >> 16) & 0x1F) as u8,
                cond: ((i >> 12) & 0xF) as u8,
                is_double: ((i >> 22) & 1) as u8,
            },
            false,
        );
    }
    if i & 0xFFA0_FC00 == 0x1E20_2000 {
        return (
            DecodedOp::FpCmp {
                rn: ((i >> 5) & 0x1F) as u8,
                rm: ((i >> 16) & 0x1F) as u8,
                is_double: ((i >> 22) & 1) as u8,
                zero: ((i >> 3) & 1) as u8,
            },
            false,
        );
    }
    if i & 0x7FA0_FC00 == 0x1E20_0000 {
        let flags = (((i >> 31) & 1) as u8) | ((((i >> 22) & 1) as u8) << 1);
        return (
            DecodedOp::FpGp {
                rd: (i & 0x1F) as u8,
                rn: ((i >> 5) & 0x1F) as u8,
                opcode: ((i >> 16) & 0x1F) as u8,
                flags,
            },
            false,
        );
    }
    // Advanced SIMD integer vector add/sub (three-same), all lane widths.
    // ADD is U=0, SUB is U=1 with the same opcode bits; the mask keeps
    // bit21 (the fixed "1" of the three-same layout) and the opcode field.
    if i & 0x9F20_FC00 == 0x0E20_8400 {
        let q = i & (1 << 30) != 0;
        let size = ((i >> 22) & 3) as u8;
        if size == 3 && !q {
            // 1D form uses a different prefix (0Q111101...) in practice;
            // anything else here is not a supported lane layout.
            return (DecodedOp::Raw(i), false);
        }
        return (
            DecodedOp::VecIntArith {
                rd: (i & 0x1F) as u8,
                rn: ((i >> 5) & 0x1F) as u8,
                rm: ((i >> 16) & 0x1F) as u8,
                sub: i & (1 << 29) != 0,
                size,
                q,
            },
            false,
        );
    }
    // Advanced SIMD integer vector multiply (three-same): U=0, opcode 100111.
    if i & 0xBF20_FC00 == 0x0E20_9C00 {
        let size = ((i >> 22) & 3) as u8;
        if size == 3 {
            return (DecodedOp::Raw(i), false);
        }
        return (
            DecodedOp::VecMul {
                rd: (i & 0x1F) as u8,
                rn: ((i >> 5) & 0x1F) as u8,
                rm: ((i >> 16) & 0x1F) as u8,
                size,
                q: i & (1 << 30) != 0,
            },
            false,
        );
    }
    // EXT (byte extract): imm4 occupies bits 14..11 (excluded from mask).
    if i & 0xBF20_8400 == 0x2E00_0000 {
        let q = i & (1 << 30) != 0;
        let imm = ((i >> 11) & 0xF) as u8;
        if ((i >> 22) & 3) != 0 || (!q && imm >= 8) {
            return (DecodedOp::Raw(i), false);
        }
        return (
            DecodedOp::VecExt {
                rd: (i & 0x1F) as u8,
                rn: ((i >> 5) & 0x1F) as u8,
                rm: ((i >> 16) & 0x1F) as u8,
                imm,
                q,
            },
            false,
        );
    }
    // DUP (general): imm5 in bits 20..16 is the lane byte count (1/2/4/8).
    if i & 0xBF20_FC00 == 0x0E00_0C00 {
        let imm5 = (i >> 16) & 0x1F;
        let q = i & (1 << 30) != 0;
        if ((i >> 22) & 3) != 0 || !matches!(imm5, 1 | 2 | 4 | 8) || (imm5 == 8 && !q) {
            return (DecodedOp::Raw(i), false);
        }
        return (
            DecodedOp::VecDupGen {
                rd: (i & 0x1F) as u8,
                rn: ((i >> 5) & 0x1F) as u8,
                lane_bytes: imm5 as u8,
                q,
            },
            false,
        );
    }
    // Permute family: ZIP1/ZIP2/UZP1/UZP2.
    let perm = match i & 0xBF20_FC00 {
        0x0E00_3800 => Some(0u8), // ZIP1
        0x0E00_7800 => Some(1),   // ZIP2
        0x0E00_1800 => Some(2),   // UZP1
        0x0E00_5800 => Some(3),   // UZP2
        _ => None,
    };
    if let Some(kind) = perm {
        let size = ((i >> 22) & 3) as u8;
        if size == 3 {
            return (DecodedOp::Raw(i), false);
        }
        return (
            DecodedOp::VecPerm {
                rd: (i & 0x1F) as u8,
                rn: ((i >> 5) & 0x1F) as u8,
                rm: ((i >> 16) & 0x1F) as u8,
                kind,
                size,
                q: i & (1 << 30) != 0,
            },
            false,
        );
    }
    // Vector integer compares: CMGT/CMGE/CMHI/CMHS/CMEQ/CMTST.
    let cmp = match i & 0xBF20_FC00 {
        0x0E20_3400 => Some(0u8), // CMGT (signed)
        0x0E20_3C00 => Some(1),   // CMGE (signed)
        0x2E20_8C00 => Some(2),   // CMEQ (U=1)
        0x2E20_3400 => Some(3),   // CMHI (unsigned)
        0x2E20_3C00 => Some(4),   // CMHS (unsigned)
        0x0E20_8C00 => Some(5),   // CMTST
        _ => None,
    };
    if let Some(kind) = cmp {
        let size = ((i >> 22) & 3) as u8;
        if size == 3 {
            return (DecodedOp::Raw(i), false);
        }
        return (
            DecodedOp::VecCmp {
                rd: (i & 0x1F) as u8,
                rn: ((i >> 5) & 0x1F) as u8,
                rm: ((i >> 16) & 0x1F) as u8,
                kind,
                size,
                q: i & (1 << 30) != 0,
            },
            false,
        );
    }
    // Advanced SIMD vector logical (register), including `mov Vd.16b, Vn.16b`.
    if i & 0x9F00_FC00 == 0x0E00_1C00 {
        let raw_op = ((i >> 21) & 7) as u8;
        let u = (i >> 29) & 1;
        let op = match (u, raw_op) {
            (0, 1) => 0u8, // AND
            (0, 3) => 1,   // BIC
            (0, 5) => 2,   // ORR (MOV alias)
            (0, 7) => 3,   // ORN
            (1, 1) => 4,   // EOR
            _ => return (DecodedOp::Raw(i), false),
        };
        return (
            DecodedOp::VecLogical {
                rd: (i & 0x1F) as u8,
                rn: ((i >> 5) & 0x1F) as u8,
                rm: ((i >> 16) & 0x1F) as u8,
                op,
                flags: ((i >> 30) & 1) as u8,
            },
            false,
        );
    }
    // Advanced SIMD shift-left-long: SSHLL/USHLL.
    if i & 0xDF80_FC00 == 0x0F00_A400 {
        let imm7 = ((i >> 16) & 0x7F) as u8;
        let (src_bits, base) = if imm7 >= 32 {
            (32u8, 32u8)
        } else if imm7 >= 16 {
            (16u8, 16u8)
        } else if imm7 >= 8 {
            (8u8, 8u8)
        } else {
            return (DecodedOp::Raw(i), false);
        };
        return (
            DecodedOp::VecShiftLong {
                rd: (i & 0x1F) as u8,
                rn: ((i >> 5) & 0x1F) as u8,
                src_bits,
                shift: imm7 - base,
                flags: ((i >> 29) & 1) as u8,
            },
            false,
        );
    }
    // Advanced SIMD scalar FP conversions (SCVTF/UCVTF/FCVT*).
    if i & 0xDFBF_FC00 == 0x5E21_D800
        || i & 0xDFBF_FC00 == 0x5EA1_B800
        || i & 0xDFBF_FC00 == 0x5E21_C800
        || i & 0xDFBF_FC00 == 0x5E21_A800
        || i & 0xDFBF_FC00 == 0x5EA1_A800
        || i & 0xDFBF_FC00 == 0x5E21_B800
    {
        let fixed = i & 0xDFBF_FC00;
        let op = match fixed {
            0x5E21_D800 => 0u8,
            0x5EA1_B800 => 1,
            0x5E21_C800 => 2,
            0x5E21_A800 => 3,
            0x5EA1_A800 => 4,
            _ => 5,
        };
        let flags = (((i >> 29) & 1) as u8) | ((((i >> 22) & 1) as u8) << 1);
        return (
            DecodedOp::VecScalarCvt {
                rd: (i & 0x1F) as u8,
                rn: ((i >> 5) & 0x1F) as u8,
                op,
                flags,
            },
            false,
        );
    }
    if is_fp_simd_word(i) {
        return (DecodedOp::Fp(i), false);
    }
    (DecodedOp::Raw(i), false)
}

// Returns (op, consumed words, is_control_flow).
fn decode_fused(word: u32, w2: u32, w3: u32, insn_pc: u64) -> Option<(DecodedOp, usize, bool)> {
    if word & 0x9F00_0000 == 0x9000_0000 {
        let (rd, page_addr) = decode_adr(word, insn_pc);
        let Some(page) = to_offset(page_addr) else {
            return None;
        };
        let page_off = page as u32;
        if rd != 31 && w2 & 0x1F80_0000 == 0x1100_0000 {
            let sub = w2 & (1 << 30) != 0;
            let setflags = w2 & (1 << 29) != 0;
            let rn = ((w2 >> 5) & 0x1F) as usize;
            let add_rd = (w2 & 0x1F) as u8;
            if !sub && !setflags && rn == rd as usize && add_rd == rd {
                let sh = (w2 >> 22) & 1;
                let add_imm = ((((w2 >> 10) & 0xFFF) as u64) << (sh * 12)) as u32;
                // adrp + add + ldr (common address-of-global load).
                if w3 & 0x3F00_0000 == 0x3900_0000 {
                    let size_sel = (w3 >> 30) & 0x3;
                    let opc = (w3 >> 22) & 0x3;
                    let load_rn = ((w3 >> 5) & 0x1F) as u8;
                    let dest_rd = (w3 & 0x1F) as u8;
                    let imm12 = (w3 >> 10) & 0xFFF;
                    if opc == 1 && load_rn == rd && (imm12 == 0 || dest_rd == rd) {
                        let total_imm = add_imm.wrapping_add(if dest_rd == rd {
                            (imm12 << size_sel) as u32
                        } else {
                            0
                        });
                        return Some((
                            DecodedOp::AdrpAddLdr {
                                rd,
                                dest_rd,
                                size: size_sel as u8,
                                off: page_off,
                                add_imm: total_imm,
                            },
                            3,
                            false,
                        ));
                    }
                }
                return Some((
                    DecodedOp::AdrpAdd {
                        rd,
                        off: page_off,
                        imm: add_imm,
                    },
                    2,
                    false,
                ));
            }
        }
        if w2 & 0x3F00_0000 == 0x3900_0000 {
            let size_sel = (w2 >> 30) & 0x3;
            let opc = (w2 >> 22) & 0x3;
            let rn = ((w2 >> 5) & 0x1F) as usize;
            let rt = (w2 & 0x1F) as u8;
            if opc == 1 && rn == rd as usize {
                let imm12 = ((w2 >> 10) & 0xFFF) as u64;
                let offset = (imm12 << size_sel) as u32;
                if size_sel == 3
                    && rt == rd
                    && (rt == 16 || rt == 17)
                    && w3 & 0xFFFF_FC1F == 0xD61F_0000
                    && ((w3 >> 5) & 0x1F) as u8 == rt
                {
                    let Some(stub_off) = to_offset(page_addr + offset as u64) else {
                        return None;
                    };
                    return Some((
                        DecodedOp::StubBranch {
                            rt,
                            off: stub_off as u32,
                        },
                        3,
                        true,
                    ));
                }
                return Some((
                    DecodedOp::AdrpLdr {
                        base_rd: rd,
                        dest_rd: rt,
                        size: size_sel as u8,
                        off: page_off,
                        offset,
                    },
                    2,
                    false,
                ));
            }
        }
    }
    // adds/subs rd, rn, #imm; b.cond target
    if word & 0x1F80_0000 == 0x1100_0000 && word & (1 << 29) != 0 && w2 & 0xFF00_0010 == 0x5400_0000
    {
        let sf = word & (1 << 31) != 0;
        let sub = word & (1 << 30) != 0;
        let rd = (word & 0x1F) as u8;
        let sh = (word >> 22) & 1;
        let imm = ((((word >> 10) & 0xFFF) as u64) << (sh * 12)) as u32;
        let rn = ((word >> 5) & 0x1F) as u8;
        let cond = (w2 & 0xF) as u8;
        let imm19 = sign_extend_imm(((w2 >> 5) & 0x7FFFF) as i64, 19) << 2;
        let target = ((insn_pc + 4) as i64 + imm19) as u64;
        let Some(target) = to_offset(target) else {
            return None;
        };
        let cond_flags = cond | ((sf as u8) << 4) | ((sub as u8) << 5);
        return Some((
            DecodedOp::AddImmBranch {
                target: target as u32,
                imm,
                rd,
                rn,
                cond_flags,
            },
            2,
            true,
        ));
    }
    // cmp rn, rm; b.cond target (SUBS xzr, rn, rm, no shift)
    if word & 0x1F20_0000 == 0x0B00_0000
        && word & (1 << 30) != 0
        && word & (1 << 29) != 0
        && (word >> 22) & 3 == 0
        && (word >> 10) & 0x3F == 0
        && word & 0x1F == 31
        && w2 & 0xFF00_0010 == 0x5400_0000
    {
        let sf = word & (1 << 31) != 0;
        let rm = ((word >> 16) & 0x1F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let cond = (w2 & 0xF) as u8;
        let imm19 = sign_extend_imm(((w2 >> 5) & 0x7FFFF) as i64, 19) << 2;
        let target = ((insn_pc + 4) as i64 + imm19) as u64;
        let Some(target) = to_offset(target) else {
            return None;
        };
        return Some((
            DecodedOp::CmpBranch {
                target: target as u32,
                rn,
                rm,
                cond,
                flags: sf as u8,
            },
            2,
            true,
        ));
    }
    // ldr rt,[rn,#imm12]; cmp rt,#imm12; b.cond target
    if word & 0x3F00_0000 == 0x3900_0000
        && (word >> 22) & 3 == 1
        && w2 & 0x7F80_0000 == 0x7100_0000
        && w2 & 0x1F == 31
        && w3 & 0xFF00_0010 == 0x5400_0000
    {
        let rt = (word & 0x1F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        if rt != 31 && ((w2 >> 5) & 0x1F) as u8 == rt {
            let size = ((word >> 30) & 3) as u8;
            let ldr_imm12 = ((word >> 10) & 0xFFF) as u16;
            let cmp_imm12 = ((w2 >> 10) & 0xFFF) as u16;
            let sf = w2 & (1 << 31) != 0;
            let sh = (w2 >> 22) & 1;
            let cond = (w3 & 0xF) as u8;
            let imm19 = sign_extend_imm(((w3 >> 5) & 0x7FFFF) as i64, 19) << 2;
            let target = ((insn_pc + 12) as i64 + imm19) as u64;
            if let Some(target) = to_offset(target) {
                return Some((
                    DecodedOp::LdrCmpBranch {
                        target: target as u32,
                        rt,
                        rn,
                        flags: size | ((sf as u8) << 2) | ((sh as u8) << 3) | (cond << 4),
                        ldr_imm12,
                        cmp_imm12,
                    },
                    3,
                    true,
                ));
            }
        }
    }
    None
}

/// Recognize the standard arm64 import stub emitted by ld64:
/// `adrp x16/17, page; ldr x16/17, [x16/17, #off]; br x16/17`.
/// Returns (scratch reg, guest offset of the GOT slot).
fn recognize_stub(mem: &[u8], target_off: usize) -> Option<(u8, u32)> {
    if target_off.checked_add(12)? > mem.len() {
        return None;
    }
    let w1 = u32::from_le_bytes([
        mem[target_off],
        mem[target_off + 1],
        mem[target_off + 2],
        mem[target_off + 3],
    ]);
    let w2 = u32::from_le_bytes([
        mem[target_off + 4],
        mem[target_off + 5],
        mem[target_off + 6],
        mem[target_off + 7],
    ]);
    let w3 = u32::from_le_bytes([
        mem[target_off + 8],
        mem[target_off + 9],
        mem[target_off + 10],
        mem[target_off + 11],
    ]);
    if w1 & 0x9F00_0000 != 0x9000_0000 {
        return None;
    }
    let (rd, page) = decode_adr(w1, to_guest(target_off));
    if rd != 16 && rd != 17 {
        return None;
    }
    let size_sel = (w2 >> 30) & 3;
    let opc = (w2 >> 22) & 3;
    let rn = ((w2 >> 5) & 0x1F) as u8;
    let rt = (w2 & 0x1F) as u8;
    if w2 & 0x3F00_0000 != 0x3900_0000 || opc != 1 || size_sel != 3 || rn != rd || rt != rd {
        return None;
    }
    if w3 & 0xFFFF_FC1F != 0xD61F_0000 || ((w3 >> 5) & 0x1F) as u8 != rd {
        return None;
    }
    let page_off = to_offset(page)?;
    let slot = page_off.checked_add((((w2 >> 10) & 0xFFF) as usize) << 3)?;
    if slot >= crate::memory::BRIDGE_OFFSET {
        return None;
    }
    Some((rd, slot as u32))
}

pub struct Interpreter {
    pub mem: GuestMemory,
    /// Per-instance FFI lock (see InterpGuard). One mutex per interpreter
    /// so independent instances never serialize against each other.
    pub(crate) lock: std::sync::Mutex<()>,
    pub regs: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    /// Packed APSR flags N/Z/C/V in bits 31..28.
    pub nzcv: u32,
    /// FP control/status registers (rounding mode lives in FPCR[23:22]).
    pub fpcr: u32,
    pub fpsr: u32,
    /// Outstanding exclusive monitor reservation (address, size) for
    /// LDXR/STXR pairs.
    exclusive: Option<(u64, usize)>,
    /// Vector/FP registers q0..q31 (128-bit).
    pub v: [u128; 32],

    pub bridge: BridgeTable,
    pub images: Vec<LoadedImage>,
    pub dlopen_by_path: HashMap<String, u64>,
    pub heap_ptr: usize,
    /// End of the last loaded guest image (0 until the first load); used to
    /// place subsequent images at non-overlapping guest slides.
    pub image_slide_cursor: usize,
    /// Segregated intrusive free-list heads (guest header offsets, 0 = empty).
    free_bins: Vec<usize>,
    /// Header offset of the most recently bump-allocated block (for
    /// boundary-tag coalescing of the next bump block).
    heap_last_header: usize,
    pub max_steps: u64,
    pub last_error: Option<CString>,
    scratch_cstr: Option<CString>,
    pub log_lines: Vec<String>,
    log_fn: Option<(HostLogFn, *mut core::ffi::c_void)>,
    /// Host callback invoked on every `set_error` so the runtime can surface
    /// guest failures visibly (alert, UI banner) instead of failing silently.
    error_fn: Option<(HostLogFn, *mut core::ffi::c_void)>,
    class_resolver: Option<(HostClassResolverFn, *mut core::ffi::c_void)>,
    pub objc_classes: Vec<ObjCClass>,
    pub objc_protocols: HashMap<String, u64>,
    /// Guest `__cfstring` struct address -> host NSString pointer.
    pub cfstrings: HashMap<u64, u64>,
    /// Guest global block address -> materialized host block pointer.
    pub host_blocks: HashMap<u64, u64>,
    /// Host function targets referenced by decoded `CallHost` ops.
    host_call_targets: Vec<u64>,
    host_call_index: HashMap<u64, u32>,
    /// Cached host objc_retain/objc_release addresses for the storeStrong fast path.
    host_retain_addr: u64,
    host_release_addr: u64,
    /// Direct-mapped inline cache for guest-implemented ObjC methods.
    guest_msg_cache: Vec<GuestMsgSendEntry>,
    /// Negative cache of host classes proven to have no guest-implemented
    /// methods in their ancestry.
    guest_msg_neg: Vec<GuestMsgNegEntry>,
    guest_msg_epoch: u32,
    /// Host Class/Metaclass pointer -> superclass host pointer for guest classes.
    pub guest_class_super: HashMap<u64, u64>,
    pub block_cache: crate::objc::BlockSnapshotCache,
    /// Direct-mapped (addr, argc or 0xFF, epoch) cache for gp_native_argc.
    gp_argc_cache: Vec<(u64, u8, u32)>,
    /// Guest image TLS regions (descriptor ranges + template info).
    pub guest_tls_regions: Vec<GuestTlsRegion>,
    /// (host thread id, TLS region index) -> guest TLS block address.
    tls_blocks: HashMap<(u64, u32), u64>,
    /// Guest class/metaclass pointer -> registered host Class pointer.
    pub objc_class_by_ptr: HashMap<u64, u64>,
    /// Registered guest class name -> host Class pointer.
    pub objc_class_by_name: HashMap<String, u64>,
    /// Interned guest C strings used by the loader/bridge (selectors, type
    /// encodings, class names) so repeated metadata reuses one guest object.
    guest_cstr_cache: HashMap<String, u64>,
    /// Persistent host C strings for ObjC metadata passed to runtime APIs
    /// (some runtime method lists retain the type-encoding pointer).
    host_cstr_cache: HashMap<String, CString>,
    /// Interpreter-lifetime cache for process-global symbol resolutions
    /// (host dlsym results, ObjC class provider results). Local image
    /// symbols must never be cached here: they are image-relative.
    pub(crate) global_resolve_cache: HashMap<String, u64>,
    /// Guest `dispatch_once_t` addresses that have already run.
    pub dispatch_once_done: HashSet<u64>,
    /// Direct-mapped hot cache of completed dispatch_once predicates.
    dispatch_once_hot: [u64; DISPATCH_ONCE_HOT_SIZE],
    /// Direct-mapped positive cache for guest cfstring/class/global block ->
    /// host object.
    pub translation_cache: Vec<(u64, u64)>,
    /// Direct-mapped negative cache for plain guest pointers:
    /// (guest address, 32-byte header fingerprint, generation).
    translation_neg: Vec<(u64, u64, u32)>,
    translation_gen: u32,
    pub cfstring_pages: Vec<u64>,
    pub global_block_pages: Vec<u64>,
    /// Guest class/metaclass struct pages so argument translation can spot them.
    pub objc_class_pages: Vec<u64>,
    /// Known host block isa addresses: stack, global, malloc, auto, finalizing.
    pub block_isas: [u64; 8],
    ir_cache: Vec<Option<Rc<CachedBlock>>>,
    ir_cache_way: Vec<u8>,
    /// Single-entry most-recently-used block cache for the hot lookup path.
    hot_block: Option<(usize, *const CachedBlock)>,
    /// Blocks are kept alive for the interpreter lifetime so cached
    /// CachedBlock pointers can be chained directly without Rc traffic or
    /// use-after-free when a hash slot is replaced.
    decoded_arena: Vec<Rc<CachedBlock>>,
    decoded_reset_pending: bool,
    run_depth: u32,
    pending_error: Option<String>,
}

impl Interpreter {
    pub fn new() -> Self {
        Interpreter {
            mem: GuestMemory::new(),
            lock: std::sync::Mutex::new(()),
            regs: [0; 31],
            sp: 0,
            pc: 0,
            nzcv: NZCV_Z,
            fpcr: 0,
            fpsr: 0,
            exclusive: None,
            v: [0; 32],
            bridge: BridgeTable::new(),
            images: Vec::new(),
            dlopen_by_path: HashMap::new(),
            heap_ptr: 0x1000,
            image_slide_cursor: 0,
            free_bins: vec![0; ALLOC_BIN_COUNT],
            heap_last_header: 0,
            max_steps: 100_000_000,
            last_error: None,
            scratch_cstr: None,
            log_lines: Vec::new(),
            log_fn: None,
            error_fn: None,
            class_resolver: None,
            objc_classes: Vec::new(),
            objc_protocols: HashMap::new(),
            cfstrings: HashMap::new(),
            host_blocks: HashMap::new(),
            host_call_targets: Vec::new(),
            host_call_index: HashMap::new(),
            host_retain_addr: 0,
            host_release_addr: 0,
            guest_msg_cache: vec![GuestMsgSendEntry::default(); GUEST_MSG_CACHE_SIZE],
            guest_msg_neg: vec![GuestMsgNegEntry::default(); GUEST_MSG_NEG_SIZE],
            guest_msg_epoch: 1,
            guest_class_super: HashMap::new(),
            block_cache: crate::objc::BlockSnapshotCache::default(),
            gp_argc_cache: vec![(0, 0, 0); 1024],
            guest_tls_regions: Vec::new(),
            tls_blocks: HashMap::new(),
            objc_class_by_ptr: HashMap::new(),
            objc_class_by_name: HashMap::new(),
            guest_cstr_cache: HashMap::new(),
            host_cstr_cache: HashMap::new(),
            global_resolve_cache: HashMap::new(),
            dispatch_once_done: HashSet::new(),
            dispatch_once_hot: [0; DISPATCH_ONCE_HOT_SIZE],
            translation_cache: vec![(0, 0); TRANS_CACHE_SIZE],
            translation_neg: vec![(0, 0, 0); TRANS_CACHE_SIZE],
            translation_gen: 1,
            cfstring_pages: vec![0u64; 512],
            global_block_pages: vec![0u64; 512],
            objc_class_pages: vec![0u64; 512],
            block_isas: [0; 8],
            ir_cache: (0..BLOCK_CACHE_SIZE).map(|_| None).collect(),
            ir_cache_way: vec![0; BLOCK_CACHE_SETS],
            hot_block: None,
            decoded_arena: Vec::new(),
            decoded_reset_pending: false,
            run_depth: 0,
            pending_error: None,
        }
    }

    pub fn register_tls_region(&mut self, region: GuestTlsRegion) {
        self.guest_tls_regions.push(region);
    }

    #[inline]
    fn gp_native_argc_cached(&mut self, addr: u64) -> Option<u8> {
        let epoch = self.bridge.gp_epoch();
        let slot = ((addr.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 54) as usize & 1023;
        let (a, argc, e) = self.gp_argc_cache[slot];
        if e == epoch && a == addr {
            return if argc == 0xFF { None } else { Some(argc) };
        }
        let r = self.bridge.gp_native_argc(addr);
        self.gp_argc_cache[slot] = (addr, r.unwrap_or(0xFF), epoch);
        r
    }

    pub fn set_log_fn(&mut self, cb: Option<(HostLogFn, *mut core::ffi::c_void)>) {
        self.log_fn = cb;
    }

    pub fn set_class_resolver(
        &mut self,
        cb: Option<(HostClassResolverFn, *mut core::ffi::c_void)>,
    ) {
        self.class_resolver = cb;
    }

    pub fn resolve_objc_class(&mut self, name: &str) -> Option<u64> {
        // Classes defined by an earlier guest image resolve to the real
        // host Class registered for them.
        if let Some(host) = crate::objc::host_class_named(self, name) {
            return Some(host);
        }
        let (cb, ctx) = self.class_resolver?;
        let cname = CString::new(name).ok()?;
        let ptr = cb(ctx, cname.as_ptr() as *const u8);
        if ptr == 0 {
            None
        } else {
            Some(ptr)
        }
    }

    #[inline]
    fn guest_msg_slot(cls: u64, sel: u64) -> usize {
        let mut h =
            cls.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ sel.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        h ^= h >> 29;
        (h as usize) & (GUEST_MSG_CACHE_SIZE - 1)
    }

    /// Record a guest-implemented method for the objc_msgSend fast path.
    pub fn cache_guest_method(&mut self, cls: u64, sel: u64, imp: u64) {
        let Some(off) = self.mem.off(imp) else { return };
        if cls == 0 || sel == 0 || off >= crate::memory::BRIDGE_OFFSET {
            return;
        }
        let slot = Self::guest_msg_slot(cls, sel);
        self.guest_msg_cache[slot] = GuestMsgSendEntry {
            class: cls,
            sel,
            imp,
            epoch: self.guest_msg_epoch,
        };
        // A previous failed send may have poisoned the (cls, sel) negative
        // entry before this method was registered; clear it so the fast
        // path can be taken.
        let neg_slot = Self::guest_msg_neg_slot(cls, sel);
        let neg = self.guest_msg_neg[neg_slot];
        if neg.epoch == self.guest_msg_epoch && neg.class == cls && neg.sel == sel {
            self.guest_msg_neg[neg_slot] = GuestMsgNegEntry::default();
        }
    }

    fn invalidate_guest_msg_cache(&mut self) {
        self.guest_msg_epoch = self.guest_msg_epoch.wrapping_add(1);
        if self.guest_msg_epoch == 0 {
            self.guest_msg_epoch = 1;
            self.guest_msg_cache.fill(GuestMsgSendEntry::default());
        }
    }

    #[inline]
    fn guest_msg_neg_slot(cls: u64, sel: u64) -> usize {
        let mut h =
            cls.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ sel.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        h ^= h >> 29;
        (h as usize) & (GUEST_MSG_NEG_SIZE - 1)
    }

    #[inline(always)]
    fn lookup_guest_msg_imp(&mut self, cls: u64, sel: u64) -> Option<u64> {
        let neg_slot = Self::guest_msg_neg_slot(cls, sel);
        let neg = self.guest_msg_neg[neg_slot];
        if neg.epoch == self.guest_msg_epoch && neg.class == cls && neg.sel == sel {
            return None;
        }
        let mut c = cls;
        for _ in 0..64 {
            let slot = Self::guest_msg_slot(c, sel);
            let e = self.guest_msg_cache[slot];
            if e.epoch == self.guest_msg_epoch && e.class == c && e.sel == sel {
                // Path compression: cache the result under the receiver's
                // class too so inherited methods hit in one probe.
                if c != cls {
                    let rslot = Self::guest_msg_slot(cls, sel);
                    self.guest_msg_cache[rslot] = GuestMsgSendEntry {
                        class: cls,
                        sel,
                        imp: e.imp,
                        epoch: self.guest_msg_epoch,
                    };
                }
                return Some(e.imp);
            }
            let Some(&sup) = self.guest_class_super.get(&c) else {
                // The walk left the guest class hierarchy: this receiver's
                // ancestry is pure host classes and stays that way.
                self.guest_msg_neg[neg_slot] = GuestMsgNegEntry {
                    class: cls,
                    sel,
                    epoch: self.guest_msg_epoch,
                };
                return None;
            };
            if sup == 0 || sup == c {
                self.guest_msg_neg[neg_slot] = GuestMsgNegEntry {
                    class: cls,
                    sel,
                    epoch: self.guest_msg_epoch,
                };
                return None;
            }
            c = sup;
        }
        None
    }

    /// Fast path for guest -> guest objc_msgSend: if the receiver's class has
    /// a cached guest IMP for the selector, invoke the interpreter directly
    /// instead of crossing host_bridge, objc_msgSend and a trampoline.
    fn try_guest_objc_msg_send(&mut self) -> bool {
        let receiver = self.regs[0];
        if receiver == 0 {
            self.regs[0] = 0;
            self.regs[1] = 0;
            self.v[0] = 0;
            self.v[1] = 0;
            self.v[2] = 0;
            self.v[3] = 0;
            return true;
        }
        // Guest cfstrings/blocks etc. need host translation; take the normal path.
        if self.mem.off(receiver).is_some() {
            return false;
        }
        let Some(class_fn) = self.bridge.host_object_class else {
            return false;
        };
        let cls = class_fn(receiver);
        if cls == 0 {
            return false;
        }
        let sel = self.regs[1];
        let Some(imp) = self.lookup_guest_msg_imp(cls, sel) else {
            return false;
        };
        // Lean nested guest->guest call: arguments are already in x0..x8 and
        // q0..q7, so only preserve the guest caller's callee-saved register
        // state instead of copying the whole register file.
        let saved_sp = self.sp;
        let saved_pc = self.pc;
        let saved_lr = self.regs[30];
        let saved_nzcv = self.nzcv;
        let saved_csr = [
            self.regs[19],
            self.regs[20],
            self.regs[21],
            self.regs[22],
            self.regs[23],
            self.regs[24],
            self.regs[25],
            self.regs[26],
            self.regs[27],
            self.regs[28],
            self.regs[29],
        ];
        let mut saved_v8_15 = [0u128; 8];
        saved_v8_15.copy_from_slice(&self.v[8..16]);
        for r in &mut self.regs[9..19] {
            *r = 0;
        }
        self.regs[30] = self.mem.addr(RETURN_SENTINEL_OFFSET);
        if saved_sp != 0 && self.mem.off(saved_sp).is_some() {
            self.sp = saved_sp.wrapping_sub(0x200) & !0xF;
        } else {
            self.sp = self.mem.addr(STACK_TOP - 16).wrapping_sub(0x200) & !0xF;
        }
        self.pc = imp;
        self.run_depth += 1;
        let result = self.run_loop_inner();
        self.run_depth -= 1;
        let res = GuestCallResult {
            x0: self.regs[0],
            x1: self.regs[1],
            v0: self.v[0],
            v1: self.v[1],
            v2: self.v[2],
            v3: self.v[3],
        };
        self.regs[19..30].copy_from_slice(&saved_csr);
        self.v[8..16].copy_from_slice(&saved_v8_15);
        self.regs[30] = saved_lr;
        self.sp = saved_sp;
        self.pc = saved_pc;
        self.nzcv = saved_nzcv;
        match result {
            Ok(()) => {
                self.regs[0] = res.x0;
                self.regs[1] = res.x1;
                self.v[0] = res.v0;
                self.v[1] = res.v1;
                self.v[2] = res.v2;
                self.v[3] = res.v3;
                self.last_error = None;
            }
            Err(e) => {
                self.log_line(&format!("guest objc_msgSend {:#x} failed: {}", imp, e));
                self.set_error(e);
                self.regs[0] = 0;
                self.v[0] = 0;
                self.v[1] = 0;
                self.v[2] = 0;
                self.v[3] = 0;
            }
        }
        true
    }

    #[inline]
    unsafe fn call_host_1(addr: u64, a0: u64) -> u64 {
        let f: unsafe extern "C" fn(u64) -> u64 = std::mem::transmute(addr as usize);
        f(a0)
    }

    #[inline]
    unsafe fn call_host_void_1(addr: u64, a0: u64) {
        let f: unsafe extern "C" fn(u64) = std::mem::transmute(addr as usize);
        f(a0);
    }

    #[inline(always)]
    fn slot_read(&self, addr: u64) -> u64 {
        if let Some(off) = self.mem.off(addr) {
            self.mem.read_u64(off).unwrap_or(0)
        } else if addr != 0 {
            unsafe { u64::from_le(std::ptr::read_unaligned(addr as *const u64)) }
        } else {
            0
        }
    }

    #[inline(always)]
    fn slot_write(&mut self, addr: u64, val: u64) {
        if let Some(off) = self.mem.off(addr) {
            let _ = self.mem.write_u64(off, val);
        } else if addr != 0 {
            unsafe { std::ptr::write_unaligned(addr as *mut u64, val.to_le()) }
        }
    }

    /// Fast path for `objc_storeStrong(id *loc, id obj)`: translates guest
    /// cfstrings/blocks, retains/releases host objects and updates the slot
    /// without crossing the host bridge callback.
    fn handle_store_strong(&mut self) {
        let loc = self.regs[0];
        let raw_obj = self.regs[1];
        let dst_is_guest = self.mem.off(loc).is_some();
        let obj = if raw_obj != 0 {
            // Storing a guest pointer (cfstring/block/class) into guest
            // memory must keep it as a guest pointer; translation happens
            // when it crosses into the host. Only host destinations (e.g.
            // ivars of host-backed guest objects) need a translated object.
            if dst_is_guest && self.mem.off(raw_obj).is_some() {
                raw_obj
            } else {
                crate::objc::translate_for_host(self, raw_obj)
            }
        } else {
            0
        };
        let prev = self.slot_read(loc);
        if prev != obj {
            if obj != 0 && self.mem.off(obj).is_none() {
                if self.host_retain_addr == 0 {
                    if let Some(BridgeKind::NativeAddr(a)) = self.bridge.lookup("objc_retain") {
                        self.host_retain_addr = *a;
                    }
                }
                if self.host_retain_addr != 0 {
                    unsafe { Self::call_host_1(self.host_retain_addr, obj) };
                }
            }
            self.slot_write(loc, obj);
            if prev != 0 && self.mem.off(prev).is_none() {
                if self.host_release_addr == 0 {
                    if let Some(BridgeKind::NativeAddr(a)) = self.bridge.lookup("objc_release") {
                        self.host_release_addr = *a;
                    }
                }
                if self.host_release_addr != 0 {
                    unsafe { Self::call_host_void_1(self.host_release_addr, prev) };
                }
            }
        }
        self.regs[0] = 0;
    }

    fn intern_host_call(&mut self, addr: u64) -> u32 {
        if let Some(&idx) = self.host_call_index.get(&addr) {
            return idx;
        }
        let idx = self.host_call_targets.len() as u32;
        self.host_call_targets.push(addr);
        self.host_call_index.insert(addr, idx);
        idx
    }

    /// Allocate a NUL-terminated guest string once per distinct value. Used
    /// for loader metadata so selector/type/class-name strings are shared.
    pub fn intern_guest_cstr(&mut self, s: &str) -> u64 {
        if let Some(&addr) = self.guest_cstr_cache.get(s) {
            return addr;
        }
        let mut bytes = Vec::with_capacity(s.len() + 1);
        bytes.extend_from_slice(s.as_bytes());
        bytes.push(0);
        let addr = match self.guest_alloc(bytes.len(), 8) {
            Ok(a) => a,
            Err(_) => return 0,
        };
        if self.mem.write_bytes_at(addr, &bytes).is_err() {
            return 0;
        }
        self.guest_cstr_cache.insert(s.to_string(), addr);
        addr
    }

    /// Intern a host C string for the lifetime of the interpreter and return
    /// its stable pointer. Used for ObjC metadata handed to runtime APIs.
    #[inline]
    fn dispatch_once_slot(pred: u64) -> usize {
        ((((pred >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 52) as usize)
            & (DISPATCH_ONCE_HOT_SIZE - 1)
    }

    /// Remember a completed dispatch_once predicate for the fast path.
    pub fn mark_dispatch_once(&mut self, predicate: u64) {
        if predicate != 0 {
            self.dispatch_once_hot[Self::dispatch_once_slot(predicate)] = predicate;
        }
    }

    pub fn intern_host_cstr(&mut self, s: &str) -> *const core::ffi::c_char {
        if let Some(c) = self.host_cstr_cache.get(s) {
            return c.as_ptr();
        }
        let c = CString::new(s.as_bytes()).unwrap_or_else(|_| CString::new("").unwrap());
        let p = c.as_ptr();
        self.host_cstr_cache.insert(s.to_string(), c);
        p
    }

    /// Leaner host callback path for internal loader callbacks, which only
    /// consume GP arguments and never read the FP register view.
    pub fn invoke_internal_host(&mut self, name: &str, args: &[u64]) -> Option<u64> {
        let (cb, ctx, cname_ptr) = self.bridge.callback_for(name)?;
        let mut xa = [0u64; 16];
        for (i, a) in args.iter().take(16).enumerate() {
            xa[i] = *a;
        }
        let mut va = [0u64; 8];
        let mut sp = 0u64;
        let mut pc = 0u64;
        let mut nzcv = 0u32;
        let mut regs = GuestRegs {
            x: xa.as_mut_ptr(),
            v: va.as_mut_ptr(),
            sp: &mut sp as *mut u64,
            pc: &mut pc as *mut u64,
            nzcv: &mut nzcv as *mut u32,
            _pad: 0,
        };
        let ret = cb(
            ctx,
            self as *mut Interpreter as *mut core::ffi::c_void,
            cname_ptr,
            &mut regs as *mut GuestRegs,
        );
        Some(ret)
    }

    /// Invoke a host bridge callback directly (used by the loader for
    /// ObjC registration and host-symbol fallback). Returns `None` when no
    /// such callback is registered.
    pub fn invoke_host(&mut self, name: &str, args: &[u64]) -> Option<u64> {
        let (cb, ctx, cname_ptr) = self.bridge.callback_for(name)?;
        let mut xa = [0u64; 31];
        for (i, a) in args.iter().take(31).enumerate() {
            xa[i] = *a;
        }
        let mut va = [0u64; 64];
        let mut sp = 0u64;
        let mut pc = 0u64;
        let mut nzcv = 0u32;
        let mut regs = GuestRegs {
            x: xa.as_mut_ptr(),
            v: va.as_mut_ptr(),
            sp: &mut sp as *mut u64,
            pc: &mut pc as *mut u64,
            nzcv: &mut nzcv as *mut u32,
            _pad: 0,
        };
        let ret = cb(
            ctx,
            self as *mut Interpreter as *mut core::ffi::c_void,
            cname_ptr,
            &mut regs as *mut GuestRegs,
        );
        Some(ret)
    }

    /// Translate a guest class/metaclass pointer to the host Class object
    /// registered for it; host pointers pass through unchanged.
    pub fn objc_resolve_class_ptr(&self, ptr: u64) -> u64 {
        crate::objc::resolve_guest_class_ptr(self, ptr).unwrap_or(ptr)
    }

    /// Host Class for a guest-defined class name, or 0.
    pub fn objc_host_class_named(&self, name: &str) -> u64 {
        crate::objc::host_class_named(self, name).unwrap_or(0)
    }

    #[inline(always)]
    fn trans_slot(guest: u64) -> usize {
        let h = guest.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17);
        (h as usize) & (TRANS_CACHE_SIZE - 1)
    }

    #[inline(always)]
    pub fn lookup_translation(&self, guest: u64) -> u64 {
        let (g, h) = self.translation_cache[Self::trans_slot(guest)];
        if g == guest {
            h
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn cache_translation(&mut self, guest: u64, host: u64) {
        let slot = Self::trans_slot(guest);
        self.translation_cache[slot] = (guest, host);
    }

    /// Look up a plain-pointer negative translation entry. The caller must
    /// verify the guest header fingerprint still matches.
    #[inline(always)]
    pub fn lookup_plain_neg(&self, guest: u64) -> Option<u64> {
        let slot = Self::trans_slot(guest);
        let (g, fp, gen) = self.translation_neg[slot];
        if g == guest && gen == self.translation_gen {
            Some(fp)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn cache_plain_neg(&mut self, guest: u64, fp: u64) {
        let slot = Self::trans_slot(guest);
        self.translation_neg[slot] = (guest, fp, self.translation_gen);
    }

    #[inline(always)]
    pub fn invalidate_translation_cache(&mut self) {
        self.translation_gen = self.translation_gen.wrapping_add(1);
        if self.translation_gen == 0 {
            self.translation_gen = 1;
            self.translation_neg.fill((0, 0, 0));
        }
    }

    #[inline(always)]
    fn page_index(&self, guest: u64) -> Option<(usize, u64)> {
        let off = guest.wrapping_sub(self.mem.base()) as usize;
        if off >= crate::memory::MEM_SIZE {
            return None;
        }
        let page = off >> 12;
        Some((page >> 6, 1u64 << (page & 63)))
    }

    #[inline(always)]
    pub fn has_cfstring_page(&self, guest: u64) -> bool {
        Self::page_index(self, guest)
            .map(|(word, bit)| {
                self.cfstring_pages
                    .get(word)
                    .map_or(false, |w| w & bit != 0)
            })
            .unwrap_or(false)
    }

    #[inline]
    pub fn note_block_isa(&mut self, kind: usize, addr: u64) {
        if kind < self.block_isas.len() {
            self.block_isas[kind] = addr;
        }
    }

    /// 0 = unknown, 1 = stack, 2 = global, 3 = malloc, 4 = auto, 5 = finalizing.
    #[inline(always)]
    pub fn block_isa_kind(&self, isa: u64) -> u8 {
        if isa == 0 {
            return 0;
        }
        let mut i = 0usize;
        while i < self.block_isas.len() {
            if self.block_isas[i] == isa {
                return (i + 1) as u8;
            }
            i += 1;
        }
        0
    }

    #[inline(always)]
    pub fn has_class_page(&self, guest: u64) -> bool {
        Self::page_index(self, guest)
            .map(|(word, bit)| {
                self.objc_class_pages
                    .get(word)
                    .map_or(false, |w| w & bit != 0)
            })
            .unwrap_or(false)
    }

    #[inline(always)]
    pub fn mark_class_page(&mut self, guest: u64) {
        if let Some((word, bit)) = Self::page_index(self, guest) {
            if let Some(w) = self.objc_class_pages.get_mut(word) {
                if *w & bit == 0 {
                    *w |= bit;
                    self.invalidate_translation_cache();
                }
            }
        }
    }

    #[inline(always)]
    pub fn mark_cfstring_page(&mut self, guest: u64) {
        if let Some((word, bit)) = Self::page_index(self, guest) {
            if let Some(w) = self.cfstring_pages.get_mut(word) {
                if *w & bit == 0 {
                    *w |= bit;
                    self.invalidate_translation_cache();
                }
            }
        }
    }

    #[inline(always)]
    pub fn has_global_block_page(&self, guest: u64) -> bool {
        Self::page_index(self, guest)
            .map(|(word, bit)| {
                self.global_block_pages
                    .get(word)
                    .map_or(false, |w| w & bit != 0)
            })
            .unwrap_or(false)
    }

    #[inline(always)]
    pub fn mark_global_block_page(&mut self, guest: u64) {
        if let Some((word, bit)) = Self::page_index(self, guest) {
            if let Some(w) = self.global_block_pages.get_mut(word) {
                if *w & bit == 0 {
                    *w |= bit;
                    self.invalidate_translation_cache();
                }
            }
        }
    }

    pub fn log_line(&mut self, line: &str) {
        if self.log_lines.len() >= MAX_LOG_LINES {
            self.log_lines.clear();
        }
        self.log_lines.push(line.to_string());
        if let Some((cb, ctx)) = self.log_fn {
            cb(ctx, line.as_ptr(), line.len());
        }
    }

    fn clean_error(msg: String) -> String {
        if msg.as_bytes().contains(&0) {
            msg.replace('\0', "\\0")
        } else {
            msg
        }
    }

    pub fn set_error(&mut self, msg: String) {
        let clean = Self::clean_error(msg);
        self.last_error = CString::new(clean).ok();
        if let Some((cb, ctx)) = self.error_fn {
            if let Some(c) = &self.last_error {
                let bytes = c.as_bytes();
                // Trim the trailing NUL for the string-view callback.
                cb(ctx, bytes.as_ptr(), bytes.len().saturating_sub(1));
            }
        }
    }

    pub fn set_error_silent(&mut self, msg: String) {
        let clean = Self::clean_error(msg);
        self.last_error = CString::new(clean).ok();
    }

    /// Register a host callback invoked on every interpreter error
    /// (same signature as the log callback: (ctx, utf8 ptr, len)).
    pub fn set_error_fn(&mut self, cb: Option<(HostLogFn, *mut core::ffi::c_void)>) {
        self.error_fn = cb;
    }

    pub fn scratch(&mut self, s: String) -> *const core::ffi::c_char {
        self.scratch_cstr = CString::new(s).ok();
        match &self.scratch_cstr {
            Some(c) => c.as_ptr(),
            None => b"\0".as_ptr() as *const core::ffi::c_char,
        }
    }

    #[inline]
    fn alloc_bin(total: usize) -> usize {
        let x = total.max(1);
        ((usize::BITS - x.leading_zeros()) as usize).min(ALLOC_BIN_COUNT - 1)
    }

    /// Header layout (32 bytes):
    ///   +0  requested payload size (u64)
    ///   +8  tagged = MAGIC<<32 | total | (free ? 1 : 0)  (u64)
    ///   +16 distance to previous physical block header (u64)
    ///   +24 reserved
    /// Free blocks additionally store intrusive next/prev header offsets at
    /// payload +0 / +8 (payload is at least 16 bytes).
    #[inline]
    fn write_alloc_header(
        &mut self,
        header_off: usize,
        size: usize,
        total: usize,
        free: bool,
        prev_total: usize,
    ) {
        if header_off + GUEST_ALLOC_HEADER > crate::memory::MEM_SIZE {
            return;
        }
        let p = unsafe { self.mem.raw_mut_ptr().add(header_off) };
        let mut tagged = (GUEST_ALLOC_MAGIC as u64) << 32 | total as u64;
        if free {
            tagged |= ALLOC_FREE_FLAG as u64;
        }
        unsafe {
            std::ptr::write_unaligned(p as *mut u64, (size as u64).to_le());
            std::ptr::write_unaligned(p.add(8) as *mut u64, tagged.to_le());
            std::ptr::write_unaligned(p.add(16) as *mut u64, (prev_total as u64).to_le());
            std::ptr::write_unaligned(p.add(24) as *mut u64, 0u64.to_le());
        }
    }

    #[inline]
    fn read_alloc_header(&self, header_off: usize) -> Option<(usize, usize, bool, usize)> {
        if header_off.checked_add(GUEST_ALLOC_HEADER)? > crate::memory::MEM_SIZE {
            return None;
        }
        let p = unsafe { self.mem.raw_ptr().add(header_off) };
        let size = u64::from_le(unsafe { std::ptr::read_unaligned(p as *const u64) }) as usize;
        let tagged = u64::from_le(unsafe { std::ptr::read_unaligned(p.add(8) as *const u64) });
        if (tagged >> 32) as u32 != GUEST_ALLOC_MAGIC {
            return None;
        }
        let free = (tagged as u32) & ALLOC_FREE_FLAG != 0;
        let total = ((tagged as u32) & !ALLOC_FREE_FLAG) as usize;
        if total < GUEST_ALLOC_HEADER + 16
            || size > total - GUEST_ALLOC_HEADER
            || header_off.checked_add(total)? > crate::memory::MEM_SIZE
        {
            return None;
        }
        let prev_total =
            u64::from_le(unsafe { std::ptr::read_unaligned(p.add(16) as *const u64) }) as usize;
        Some((size, total, free, prev_total))
    }

    #[inline]
    fn alloc_bin_remove(&mut self, h: usize, total: usize) {
        let cls = Self::alloc_bin(total);
        let (next, prev) = unsafe {
            let p = self.mem.raw_mut_ptr().add(h);
            (
                u64::from_le(std::ptr::read_unaligned(
                    p.add(GUEST_ALLOC_HEADER) as *const u64
                )) as usize,
                u64::from_le(std::ptr::read_unaligned(
                    p.add(GUEST_ALLOC_HEADER + 8) as *const u64
                )) as usize,
            )
        };
        if prev != 0 {
            unsafe {
                let pp = self.mem.raw_mut_ptr().add(prev + GUEST_ALLOC_HEADER + 8);
                std::ptr::write_unaligned(pp as *mut u64, (next as u64).to_le());
            }
        } else {
            self.free_bins[cls] = next;
        }
        if next != 0 {
            unsafe {
                let np = self.mem.raw_mut_ptr().add(next + GUEST_ALLOC_HEADER);
                std::ptr::write_unaligned(np as *mut u64, (prev as u64).to_le());
            }
        }
    }

    #[inline]
    fn alloc_bin_insert(&mut self, h: usize, total: usize) {
        let cls = Self::alloc_bin(total);
        let head = self.free_bins[cls];
        unsafe {
            let p = self.mem.raw_mut_ptr().add(h);
            std::ptr::write_unaligned(p.add(GUEST_ALLOC_HEADER) as *mut u64, (head as u64).to_le());
            std::ptr::write_unaligned(p.add(GUEST_ALLOC_HEADER + 8) as *mut u64, 0u64.to_le());
            if head != 0 {
                let hp = self.mem.raw_mut_ptr().add(head + GUEST_ALLOC_HEADER + 8);
                std::ptr::write_unaligned(hp as *mut u64, (h as u64).to_le());
            }
        }
        self.free_bins[cls] = h;
    }

    pub fn guest_alloc(&mut self, size: usize, align: usize) -> Result<u64, String> {
        let payload_size = size.max(1);
        let align = align
            .max(1)
            .checked_next_power_of_two()
            .unwrap_or(1 << 20)
            .min(1 << 20);
        let rounded_payload = (payload_size
            .checked_add(15)
            .ok_or("oom in guest allocator")?
            & !15usize)
            .max(16);
        let need_total = GUEST_ALLOC_HEADER
            .checked_add(rounded_payload)
            .ok_or("oom in guest allocator")?;
        let align_mask = align - 1;
        let start_bin = Self::alloc_bin(need_total);
        for cls in start_bin..ALLOC_BIN_COUNT {
            let mut h = self.free_bins[cls];
            while h != 0 {
                let Some((_sz, total, free, prev_total)) = self.read_alloc_header(h) else {
                    break;
                };
                if !free {
                    break;
                }
                let next = unsafe {
                    let p = self.mem.raw_ptr().add(h + GUEST_ALLOC_HEADER);
                    u64::from_le(std::ptr::read_unaligned(p as *const u64)) as usize
                };
                if total >= need_total && ((h + GUEST_ALLOC_HEADER) & align_mask) == 0 {
                    self.alloc_bin_remove(h, total);
                    self.write_alloc_header(h, payload_size, total, false, prev_total);
                    return Ok(self.mem.addr(h + GUEST_ALLOC_HEADER));
                }
                h = next;
            }
        }
        // Bump allocate a contiguous block (payload 16-byte aligned).
        let old_heap = self.heap_ptr;
        let header_off = if align <= 16 {
            old_heap
        } else {
            let raw = old_heap
                .checked_add(GUEST_ALLOC_HEADER)
                .ok_or("oom in guest allocator")?;
            let payload_start =
                raw.checked_add(align - 1).ok_or("oom in guest allocator")? & !align_mask;
            payload_start - GUEST_ALLOC_HEADER
        };
        let end = header_off
            .checked_add(need_total)
            .ok_or("oom in guest allocator")?;
        if end >= STACK_BOTTOM {
            return Err("guest heap exhausted".to_string());
        }
        let prev_total = if header_off == old_heap && self.heap_last_header != 0 {
            match self.read_alloc_header(self.heap_last_header) {
                Some((_s, t, _f, _p)) if self.heap_last_header + t == header_off => t,
                _ => 0,
            }
        } else {
            0
        };
        self.write_alloc_header(header_off, payload_size, need_total, false, prev_total);
        self.heap_ptr = end;
        self.heap_last_header = header_off;
        Ok(self.mem.addr(header_off + GUEST_ALLOC_HEADER))
    }

    fn guest_alloc_zeroed(&mut self, size: usize, align: usize) -> Result<u64, String> {
        let payload_size = size.max(1);
        let addr = self.guest_alloc(size, align)?;
        let off = self.mem.off(addr).unwrap();
        self.mem.bytes_mut()[off..off + payload_size].fill(0);
        Ok(addr)
    }

    pub fn guest_free(&mut self, addr: u64) {
        let Some(off) = self.mem.off(addr) else {
            return;
        };
        if off < GUEST_ALLOC_HEADER {
            return;
        }
        let header_off = off - GUEST_ALLOC_HEADER;
        let Some((_size, mut total, free, mut prev_total)) = self.read_alloc_header(header_off)
        else {
            return;
        };
        if free {
            return; // double free
        }
        let mut start = header_off;
        // Coalesce with previous physical block when adjacent and free.
        if prev_total > 0 && start >= prev_total {
            let ph = start - prev_total;
            if let Some((_s, pt, true, pprev)) = self.read_alloc_header(ph) {
                self.alloc_bin_remove(ph, pt);
                start = ph;
                total += pt;
                prev_total = pprev;
            }
        }
        // Coalesce with next physical block when free.
        let nh = start + total;
        if nh
            .checked_add(GUEST_ALLOC_HEADER)
            .map_or(false, |e| e <= crate::memory::MEM_SIZE)
        {
            if let Some((_s, nt, true, _p)) = self.read_alloc_header(nh) {
                self.alloc_bin_remove(nh, nt);
                total += nt;
            }
        }
        self.write_alloc_header(start, 0, total, true, prev_total);
        self.alloc_bin_insert(start, total);
        // Update the following block's back-pointer.
        let nh2 = start + total;
        if nh2
            .checked_add(GUEST_ALLOC_HEADER)
            .map_or(false, |e| e <= crate::memory::MEM_SIZE)
        {
            if let Some((s, t, f, _p)) = self.read_alloc_header(nh2) {
                self.write_alloc_header(nh2, s, t, f, total);
            }
        }
        if start + total == self.heap_ptr {
            self.heap_last_header = start;
        }
    }

    fn guest_realloc(&mut self, old: u64, new_size: usize) -> Result<u64, String> {
        if old == 0 {
            return self.guest_alloc(new_size, 16);
        }
        let Some(off) = self.mem.off(old) else {
            return self.guest_alloc(new_size, 16);
        };
        if off < GUEST_ALLOC_HEADER {
            return self.guest_alloc(new_size, 16);
        }
        let header_off = off - GUEST_ALLOC_HEADER;
        let Some((old_size, total, _free, prev_total)) = self.read_alloc_header(header_off) else {
            return self.guest_alloc(new_size, 16);
        };
        let new_payload = new_size.max(1);
        if GUEST_ALLOC_HEADER + new_payload <= total {
            self.write_alloc_header(header_off, new_payload, total, false, prev_total);
            return Ok(old);
        }
        let new_ptr = self.guest_alloc(new_size, 16)?;
        let copy = old_size.min(new_payload);
        if copy > 0 {
            if let Err(e) = self.copy_mem(new_ptr, old, copy) {
                self.guest_free(new_ptr);
                return Err(e);
            }
        }
        self.guest_free(old);
        Ok(new_ptr)
    }

    #[inline(always)]
    fn get_reg(&self, idx: usize, sf: bool) -> u64 {
        if idx >= 31 {
            return 0;
        }
        // Decoded register fields are 5-bit (0..31); idx < 31 here.
        let v = unsafe { *self.regs.get_unchecked(idx) };
        if sf {
            v
        } else {
            v & 0xFFFF_FFFF
        }
    }

    #[inline(always)]
    fn get_sp_or_reg(&self, idx: usize, sf: bool) -> u64 {
        if idx >= 31 {
            return if sf { self.sp } else { self.sp & 0xFFFF_FFFF };
        }
        let v = unsafe { *self.regs.get_unchecked(idx) };
        if sf {
            v
        } else {
            v & 0xFFFF_FFFF
        }
    }

    #[inline(always)]
    fn set_reg(&mut self, idx: usize, sf: bool, value: u64) {
        if idx >= 31 {
            self.sp = if sf { value } else { value & 0xFFFF_FFFF };
            return;
        }
        unsafe {
            *self.regs.get_unchecked_mut(idx) = if sf { value } else { value & 0xFFFF_FFFF };
        }
    }

    #[inline(always)]
    fn set_dst(&mut self, idx: usize, sf: bool, value: u64) {
        if idx >= 31 {
            return;
        }
        unsafe {
            *self.regs.get_unchecked_mut(idx) = if sf { value } else { value & 0xFFFF_FFFF };
        }
    }

    #[inline(always)]
    fn nzcv_unpack(&mut self, packed: u32) {
        self.nzcv = packed & NZCV_MASK;
    }

    #[inline(always)]
    fn add_with_carry(&mut self, a: u64, b: u64, carry_in: bool, sf: bool, setflags: bool) -> u64 {
        if !setflags {
            // Hot path: pointer/stack arithmetic and plain adds do not need flags.
            return if sf {
                a.wrapping_add(b).wrapping_add(carry_in as u64)
            } else {
                (a as u32)
                    .wrapping_add(b as u32)
                    .wrapping_add(carry_in as u32) as u64
            };
        }
        let mask: u64 = if sf { u64::MAX } else { 0xFFFF_FFFF };
        let aa = a & mask;
        let bb = b & mask;
        let (result, carry) = if sf {
            let (s, c1) = aa.overflowing_add(bb);
            let (r, c2) = s.overflowing_add(carry_in as u64);
            (r, c1 || c2)
        } else {
            let (s, c1) = (aa as u32).overflowing_add(bb as u32);
            let (r, c2) = s.overflowing_add(carry_in as u32);
            (r as u64, c1 || c2)
        };
        let result = if sf { result } else { result & 0xFFFF_FFFF };
        let mask = if sf { u64::MAX } else { 0xFFFF_FFFF };
        let sign = if sf { 1u64 << 63 } else { 1u64 << 31 };
        let mut f = 0u32;
        if carry {
            f |= NZCV_C;
        }
        if (((aa ^ result) & (bb ^ result)) & sign) != 0 {
            f |= NZCV_V;
        }
        if result & sign != 0 {
            f |= NZCV_N;
        }
        if result & mask == 0 {
            f |= NZCV_Z;
        }
        self.nzcv = f;
        result
    }

    #[inline(always)]
    fn sub_with_carry(&mut self, a: u64, b: u64, carry_in: bool, sf: bool, setflags: bool) -> u64 {
        let borrow = (!carry_in) as u64;
        if !setflags {
            return if sf {
                a.wrapping_sub(b).wrapping_sub(borrow)
            } else {
                (a as u32)
                    .wrapping_sub(b as u32)
                    .wrapping_sub(borrow as u32) as u64
            };
        }
        let mask: u64 = if sf { u64::MAX } else { 0xFFFF_FFFF };
        let aa = a & mask;
        let bb = b & mask;
        let result = if sf {
            a.wrapping_sub(b).wrapping_sub(borrow)
        } else {
            (a as u32)
                .wrapping_sub(b as u32)
                .wrapping_sub(borrow as u32) as u64
        };
        let carry = if sf {
            let (subtrahend, overflow) = bb.overflowing_add(borrow);
            !overflow && aa >= subtrahend
        } else {
            let (subtrahend, overflow) = (bb as u32).overflowing_add(borrow as u32);
            !overflow && (aa as u32) >= subtrahend
        };
        let result = if sf { result } else { result & 0xFFFF_FFFF };
        let mask = if sf { u64::MAX } else { 0xFFFF_FFFF };
        let sign = if sf { 1u64 << 63 } else { 1u64 << 31 };
        let mut f = 0u32;
        if carry {
            f |= NZCV_C;
        }
        if (((aa ^ bb) & (aa ^ result)) & sign) != 0 {
            f |= NZCV_V;
        }
        if result & sign != 0 {
            f |= NZCV_N;
        }
        if result & mask == 0 {
            f |= NZCV_Z;
        }
        self.nzcv = f;
        result
    }

    #[inline(always)]
    fn logical_flags(&mut self, value: u64, sf: bool) {
        // Logical operations set N/Z and clear C/V (unlike arithmetic ones).
        let mask = if sf { u64::MAX } else { 0xFFFF_FFFF };
        let sign_bit = if sf { 1u64 << 63 } else { 1u64 << 31 };
        let mut f = 0u32;
        if value & sign_bit != 0 {
            f |= NZCV_N;
        }
        if value & mask == 0 {
            f |= NZCV_Z;
        }
        self.nzcv = f;
    }

    /// Execute a data-processing (3 source) instruction. Width handling is
    /// done by the caller (widening forms always write 64 bits; MADD/MSUB
    /// and the MULH forms follow `sf`).
    #[inline(always)]
    fn data3_src_exec(
        &self,
        sf: bool,
        o0: bool,
        op31: u8,
        rn: usize,
        rm: usize,
        ra: usize,
    ) -> Result<u64, String> {
        let a = self.get_reg(rn, true);
        let b = self.get_reg(rm, true);
        let acc = self.get_reg(ra, true);
        let result = match op31 {
            0b000 => {
                if sf {
                    if o0 {
                        acc.wrapping_sub(a.wrapping_mul(b))
                    } else {
                        acc.wrapping_add(a.wrapping_mul(b))
                    }
                } else {
                    let prod = (a as u32).wrapping_mul(b as u32);
                    if o0 {
                        (acc as u32).wrapping_sub(prod) as u64
                    } else {
                        (acc as u32).wrapping_add(prod) as u64
                    }
                }
            }
            0b001 => {
                // SMADDL/SMSUBL: Wn * Wm sign-extended, 64-bit accumulate.
                let prod =
                    ((a as u32 as i32 as i64).wrapping_mul(b as u32 as i32 as i64)) as u64;
                if o0 {
                    acc.wrapping_sub(prod)
                } else {
                    acc.wrapping_add(prod)
                }
            }
            0b010 => {
                // SMULH: high half of the signed product, at the operand width.
                if sf {
                    ((a as i64 as i128).wrapping_mul(b as i64 as i128) >> 64) as u64
                } else {
                    let prod = (a as u32 as i32 as i64).wrapping_mul(b as u32 as i32 as i64);
                    ((prod >> 32) as u32) as u64
                }
            }
            0b101 => {
                // UMADDL/UMSUBL: Wn * Wm zero-extended, 64-bit accumulate.
                let prod = (a as u32 as u64).wrapping_mul(b as u32 as u64);
                if o0 {
                    acc.wrapping_sub(prod)
                } else {
                    acc.wrapping_add(prod)
                }
            }
            0b110 => {
                // UMULH: high half of the unsigned product, at the operand width.
                if sf {
                    ((a as u128).wrapping_mul(b as u128) >> 64) as u64
                } else {
                    let prod = (a as u32 as u64).wrapping_mul(b as u32 as u64);
                    (prod >> 32) & 0xFFFF_FFFF
                }
            }
            _ => return Err(format!("unsupported 3-source op31 {op31:#b}")),
        };
        Ok(result)
    }

    #[inline(always)]
    fn cond_true(&self, cond: u32) -> bool {
        COND_TABLE[(((cond & 0xF) as usize) << 4) | ((self.nzcv >> 28) as usize & 0xF)]
    }

    fn check_host_addr(addr: u64) -> Result<(), String> {
        // On Apple arm64e data pointers may carry PAC/top-byte bits, so only
        // reject the low null page there; other hosts also reject values
        // outside the canonical 47-bit user VA range.
        #[cfg(any(
            target_os = "ios",
            target_os = "macos",
            target_os = "tvos",
            target_os = "watchos",
            target_os = "visionos"
        ))]
        let too_high = false;
        #[cfg(not(any(
            target_os = "ios",
            target_os = "macos",
            target_os = "tvos",
            target_os = "watchos",
            target_os = "visionos"
        )))]
        let too_high = addr > 0x0000_7FFF_FFFF_FFFF;
        if addr < 0x1000 || too_high {
            return Err(format!(
                "host memory fault: address {addr:#x} is null/unmapped"
            ));
        }
        Ok(())
    }

    #[inline(always)]
    fn ld(&self, addr: u64, size: usize) -> Result<u64, String> {
        if size == 0 || size > 8 {
            return Err("bad load size".to_string());
        }
        if self.mem.off(addr).is_some() {
            let off = self.mem.off_len(addr, size).ok_or_else(|| {
                format!("guest memory fault: load of {size} bytes at {addr:#x} crosses end of guest memory")
            })?;
            unsafe {
                let p = self.mem.raw_ptr().add(off);
                return Ok(match size {
                    1 => *p as u64,
                    2 => u16::from_le(std::ptr::read_unaligned(p as *const u16)) as u64,
                    4 => u32::from_le(std::ptr::read_unaligned(p as *const u32)) as u64,
                    _ => u64::from_le(std::ptr::read_unaligned(p as *const u64)),
                });
            }
        }
        Self::check_host_addr(addr)?;
        verify_host_range(addr, size)?;
        unsafe {
            let p = addr as *const u8;
            match size {
                1 => Ok(*p as u64),
                2 => Ok(u16::from_le(std::ptr::read_unaligned(p as *const u16)) as u64),
                4 => Ok(u32::from_le(std::ptr::read_unaligned(p as *const u32)) as u64),
                8 => Ok(u64::from_le(std::ptr::read_unaligned(p as *const u64))),
                _ => Err("bad load size".to_string()),
            }
        }
    }

    #[inline(always)]
    fn st(&mut self, addr: u64, size: usize, value: u64) -> Result<(), String> {
        if size == 0 || size > 8 {
            return Err("bad store size".to_string());
        }
        if self.mem.off(addr).is_some() {
            let off = self.mem.off_len(addr, size).ok_or_else(|| {
                format!("guest memory fault: store of {size} bytes at {addr:#x} crosses end of guest memory")
            })?;
            unsafe {
                let p = self.mem.raw_mut_ptr().add(off);
                match size {
                    1 => *p = value as u8,
                    2 => std::ptr::write_unaligned(p as *mut u16, (value as u16).to_le()),
                    4 => std::ptr::write_unaligned(p as *mut u32, (value as u32).to_le()),
                    _ => std::ptr::write_unaligned(p as *mut u64, value.to_le()),
                }
            }
            self.mem.note_write_range(off, size);
            return Ok(());
        }
        Self::check_host_addr(addr)?;
        verify_host_range(addr, size)?;
        unsafe {
            let p = addr as *mut u8;
            match size {
                1 => std::ptr::write_volatile(p, value as u8),
                2 => std::ptr::write_unaligned(p as *mut u16, (value as u16).to_le()),
                4 => std::ptr::write_unaligned(p as *mut u32, (value as u32).to_le()),
                8 => std::ptr::write_unaligned(p as *mut u64, value.to_le()),
                _ => return Err("bad store size".to_string()),
            }
        }
        Ok(())
    }

    /// Stack-allocated (no Vec) load of up to 16 bytes from guest or host memory.
    #[inline(always)]
    fn copy_mem(&mut self, dst: u64, src: u64, n: usize) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        if let (Some(doff), Some(soff)) = (self.mem.off(dst), self.mem.off(src)) {
            let fits = |off: usize| off.checked_add(n).map_or(false, |end| end <= self.mem.len());
            if fits(doff) && fits(soff) {
                unsafe {
                    let base = self.mem.bytes_mut().as_mut_ptr();
                    std::ptr::copy(base.add(soff), base.add(doff), n);
                }
                self.mem.note_write_range(doff, n);
                return Ok(());
            }
            return Err(format!(
                "guest memory fault in memcpy ({dst:#x}, {src:#x}, {n})"
            ));
        }
        if self.mem.off(dst).is_none() && self.mem.off(src).is_none() {
            Self::check_host_addr(dst)?;
            Self::check_host_addr(src)?;
            verify_host_range(dst, n)?;
            verify_host_range(src, n)?;
            unsafe {
                std::ptr::copy(src as *const u8, dst as *mut u8, n);
            }
            return Ok(());
        }
        let mut i = 0usize;
        while i < n {
            let chunk = (n - i).min(16);
            let tmp = self.ld_small(src.wrapping_add(i as u64), chunk)?;
            self.st_small(dst.wrapping_add(i as u64), &tmp[..chunk])?;
            i += chunk;
        }
        Ok(())
    }

    #[inline(always)]
    fn ld_small(&self, addr: u64, len: usize) -> Result<[u8; 16], String> {
        let mut out = [0u8; 16];
        if len > 16 {
            return Err("ld_small size > 16".to_string());
        }
        if self.mem.off(addr).is_some() {
            let off = self.mem.off_len(addr, len).ok_or_else(|| {
                format!("guest memory fault: load of {len} bytes at {addr:#x} crosses end of guest memory")
            })?;
            unsafe {
                std::ptr::copy_nonoverlapping(self.mem.raw_ptr().add(off), out.as_mut_ptr(), len);
            }
            return Ok(out);
        }
        Self::check_host_addr(addr)?;
        verify_host_range(addr, len)?;
        unsafe {
            std::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), len);
        }
        Ok(out)
    }

    #[inline(always)]
    fn st_small(&mut self, addr: u64, bytes: &[u8]) -> Result<(), String> {
        let len = bytes.len();
        if len > 16 {
            return Err("st_small size > 16".to_string());
        }
        if self.mem.off(addr).is_some() {
            let off = self.mem.off_len(addr, len).ok_or_else(|| {
                format!("guest memory fault: store of {len} bytes at {addr:#x} crosses end of guest memory")
            })?;
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.mem.raw_mut_ptr().add(off), len);
            }
            self.mem.note_write_range(off, len);
            return Ok(());
        }
        Self::check_host_addr(addr)?;
        verify_host_range(addr, len)?;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), addr as *mut u8, len);
        }
        Ok(())
    }

    fn st_bytes(&mut self, addr: u64, bytes: &[u8]) -> Result<(), String> {
        if self.mem.off(addr).is_some() {
            let off = self.mem.off_len(addr, bytes.len()).ok_or_else(|| {
                format!("guest memory fault: store of {} bytes at {addr:#x} crosses end of guest memory", bytes.len())
            })?;
            return self.mem.write(off, bytes);
        }
        Self::check_host_addr(addr)?;
        verify_host_range(addr, bytes.len())?;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), addr as *mut u8, bytes.len());
        }
        Ok(())
    }

    /// Read a NUL-terminated string from guest or host memory.
    fn read_cstr_any(&self, addr: u64) -> Result<String, String> {
        if self.mem.off(addr).is_some() {
            return self.mem.read_cstr(addr);
        }
        Self::check_host_addr(addr)?;
        let len = self.cstr_len_any(addr)?;
        let bytes = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn cstr_len_any(&self, addr: u64) -> Result<usize, String> {
        if let Some(off) = self.mem.off(addr) {
            let avail = self.mem.len() - off;
            let bytes = self.mem.read(off, avail.min(1 << 20))?;
            return Ok(bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len()));
        }
        Self::check_host_addr(addr)?;
        verify_host_range(addr, 1)?;
        let mut len = 0usize;
        unsafe {
            while len < (1 << 20) && *(addr as *const u8).add(len) != 0 {
                len += 1;
            }
        }
        Ok(len)
    }

    /// Run until the guest returns (pc hits the return sentinel).
    pub fn run_loop(&mut self) -> StepResult {
        self.run_depth += 1;
        let result = self.run_loop_inner();
        self.run_depth -= 1;
        result
    }

    fn run_loop_inner(&mut self) -> StepResult {
        let mut budget = self.max_steps;
        loop {
            let Some(off) = self.mem.off(self.pc) else {
                // Guest called a host function pointer directly (registered
                // native symbol, host block invoke, etc.).
                let lr = self.regs[30];
                let target = self.pc;
                if let Some(argc) = self.gp_native_argc_cached(target) {
                    self.call_host_gp(target, argc);
                } else {
                    self.call_host_full(target);
                }
                self.pc = lr;
                continue;
            };
            if off < crate::memory::BRIDGE_OFFSET {
                self.run_guest_blocks(&mut budget, off)?;
                continue;
            }
            if off == RETURN_SENTINEL_OFFSET {
                return Ok(());
            }
            self.dispatch_bridge_offset(off)?;
        }
    }

    /// Dispatch one guest bridge-region target (sentinel callback, rust
    /// libc, native symbol, NULL/return). Updates self.pc with the result the
    /// way the main loop does: normal calls return to LR; host callbacks may
    /// explicitly redirect pc. The caller handles RETURN_SENTINEL_OFFSET.
    #[inline(never)]
    fn dispatch_bridge_offset(&mut self, off: usize) -> StepResult {
        if off == NULL_SENTINEL_OFFSET {
            self.regs[0] = 0;
            self.pc = self.regs[30];
            return Ok(());
        }
        if let Some(imp) = self.bridge.orig_for_offset(off) {
            self.call_host_full(imp);
            self.pc = self.regs[30];
            return Ok(());
        }
        if let Some(idx) = self.bridge.sentinel_index(off) {
            return self.dispatch_sentinel_index(idx, self.pc);
        }
        Err(format!(
            "execution reached unhandled bridge address {:#x}",
            self.pc
        ))
    }

    #[inline(never)]
    fn dispatch_sentinel_index(&mut self, idx: usize, sentinel_pc: u64) -> StepResult {
        let sentinel_info = self.bridge.sentinel_at(idx).map(|e| {
            (
                e.kind,
                e.cname.as_ptr(),
                e.name.as_ptr(),
                e.name.len(),
                e.fast_msg_send,
                e.mutates_objc,
                e.fast_store_strong,
                e.fast_dispatch_once,
            )
        });
        if let Some((
            kind,
            cname_ptr,
            name_ptr,
            name_len,
            fast_msg_send,
            mutates_objc,
            fast_store_strong,
            fast_dispatch_once,
        )) = sentinel_info
        {
            match kind {
                BridgeKind::RustLibc => {
                    let lr = self.regs[30];
                    // The sentinel name lives in stable heap storage owned by
                    // BridgeTable and is not mutated while executing.
                    let name = unsafe {
                        std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                            name_ptr, name_len,
                        ))
                    };
                    let libc_result = self.handle_rust_libc(name);
                    self.pc = lr;
                    libc_result?;
                }
                BridgeKind::HostCallback { cb, ctx } => {
                    if fast_msg_send && self.try_guest_objc_msg_send() {
                        self.pc = self.regs[30];
                        return Ok(());
                    }
                    if fast_store_strong {
                        self.handle_store_strong();
                        self.pc = self.regs[30];
                        return Ok(());
                    }
                    if fast_dispatch_once {
                        let pred = self.regs[0];
                        if pred != 0
                            && self.dispatch_once_hot[Self::dispatch_once_slot(pred)] == pred
                        {
                            self.regs[0] = 0;
                            self.pc = self.regs[30];
                            return Ok(());
                        }
                    }
                    let mut row = GuestRegs {
                        x: self.regs.as_mut_ptr(),
                        v: self.v.as_mut_ptr() as *mut u64,
                        sp: &mut self.sp as *mut u64,
                        pc: &mut self.pc as *mut u64,
                        nzcv: std::ptr::addr_of_mut!(self.nzcv) as *mut u32,
                        _pad: 0,
                    };
                    let ret = cb(
                        ctx,
                        self as *mut Interpreter as *mut core::ffi::c_void,
                        cname_ptr as *const u8,
                        &mut row as *mut GuestRegs,
                    );
                    if mutates_objc {
                        self.invalidate_guest_msg_cache();
                    }
                    self.regs[0] = ret;
                    if self.pc == sentinel_pc || self.pc == 0 {
                        self.pc = self.regs[30];
                    }
                }
                BridgeKind::NativeAddr(a) => {
                    let lr = self.regs[30];
                    if let Some(argc) = self.gp_native_argc_cached(a) {
                        self.call_host_gp(a, argc);
                    } else {
                        self.call_host_full(a);
                    }
                    self.pc = lr;
                }
                BridgeKind::Null => {
                    self.regs[0] = 0;
                    self.pc = self.regs[30];
                }
            }
            return Ok(());
        }
        Err(format!(
            "execution reached unhandled bridge sentinel index {idx}"
        ))
    }

    #[inline]
    fn save_nested_state(&self) -> InvokeSaved {
        let mut regs = [0u64; 12];
        regs.copy_from_slice(&self.regs[19..31]);
        let mut v = [0u128; 8];
        v.copy_from_slice(&self.v[8..16]);
        InvokeSaved {
            regs,
            v,
            sp: self.sp,
            pc: self.pc,
            nzcv: self.nzcv,
        }
    }

    #[inline]
    fn restore_nested_state(&mut self, s: InvokeSaved) {
        self.regs[19..31].copy_from_slice(&s.regs);
        self.v[8..16].copy_from_slice(&s.v);
        self.sp = s.sp;
        self.pc = s.pc;
        self.nzcv = s.nzcv;
    }

    pub fn call_function(&mut self, addr: u64, args: &[u64]) -> Result<u64, String> {
        // Save/restore outer callee-saved state only for nested calls
        // (constructors from a guest dlopen, host-callback reentries); a
        // top-level call keeps its final registers for inspection callers.
        let nested = self.run_depth > 0;
        let saved = if nested {
            Some(self.save_nested_state())
        } else {
            None
        };
        if nested {
            for r in self.regs[0..19].iter_mut() {
                *r = 0;
            }
            for v in self.v[0..8].iter_mut() {
                *v = 0;
            }
        } else {
            self.regs = [0; 31];
            self.v = [0; 32];
        }
        self.sp = self.mem.addr(STACK_TOP - 16);
        self.nzcv = NZCV_Z;
        for (i, a) in args.iter().take(8).enumerate() {
            self.regs[i] = *a;
        }
        self.regs[30] = self.mem.addr(RETURN_SENTINEL_OFFSET);
        self.pc = addr;
        let result = self.run_loop();
        let ret = self.regs[0];
        if let Some(s) = saved {
            self.restore_nested_state(s);
        }
        result?;
        Ok(ret)
    }

    /// Result registers captured after a guest call (for the native ABI
    /// trampolines: x0/x1 and q0/q1 cover integer, FP, and small-struct
    /// returns).
    pub fn invoke_guest_full(
        &mut self,
        addr: u64,
        xargs: &[u64],
        vargs: &[u128],
    ) -> Result<GuestCallResult, String> {
        // Only preserve the outer callee-saved state when re-entering from
        // a running guest program. Host-initiated top-level calls need none.
        let nested = self.run_depth > 0;
        let saved = if nested {
            Some(self.save_nested_state())
        } else {
            None
        };
        let xn = xargs.len().min(9);
        for i in 0..xn {
            self.regs[i] = xargs[i];
        }
        let clear_end = if nested { 19 } else { 31 };
        for r in self.regs[xn.min(clear_end)..clear_end].iter_mut() {
            *r = 0;
        }
        let vn = vargs.len().min(8);
        for i in 0..8 {
            self.v[i] = if i < vn { vargs[i] } else { 0 };
        }
        if !nested {
            for v in self.v[8..].iter_mut() {
                *v = 0;
            }
        }
        let saved_sp = saved.as_ref().map(|s| s.sp).unwrap_or(0);
        let base_sp = if !nested || saved_sp == 0 || self.mem.off(saved_sp).is_none() {
            self.mem.addr(STACK_TOP - 16)
        } else {
            saved_sp
        };
        self.sp = base_sp.wrapping_sub(0x200) & !0xF;
        self.regs[30] = self.mem.addr(RETURN_SENTINEL_OFFSET);
        self.pc = addr;
        let result = self.run_loop();
        let out = GuestCallResult {
            x0: self.regs[0],
            x1: self.regs[1],
            v0: self.v[0],
            v1: self.v[1],
            v2: self.v[2],
            v3: self.v[3],
        };
        if let Some(s) = saved {
            self.restore_nested_state(s);
        }
        result?;
        Ok(out)
    }

    /// Raw-pointer variant used by the trampoline entry point: avoids
    /// stack copies of x0..x8/q0..q7 on every host->guest call.
    pub fn invoke_guest_raw(
        &mut self,
        addr: u64,
        xargs: *const u64,
        xargc: usize,
        qargs: *const u64,
        qargc: usize,
    ) -> Result<GuestCallResult, String> {
        let nested = self.run_depth > 0;
        let saved = if nested {
            Some(self.save_nested_state())
        } else {
            None
        };
        let xn = if xargs.is_null() { 0 } else { xargc.min(9) };
        for i in 0..xn {
            self.regs[i] = unsafe { *xargs.add(i) };
        }
        let clear_end = if nested { 19 } else { 31 };
        for r in self.regs[xn.min(clear_end)..clear_end].iter_mut() {
            *r = 0;
        }
        let vn = if qargs.is_null() { 0 } else { qargc.min(8) };
        for i in 0..8 {
            if i < vn {
                unsafe {
                    let p = qargs.add(i * 2);
                    self.v[i] = (*p as u128) | ((*p.add(1) as u128) << 64);
                }
            } else {
                self.v[i] = 0;
            }
        }
        if !nested {
            for v in self.v[8..].iter_mut() {
                *v = 0;
            }
        }
        let saved_sp = saved.as_ref().map(|s| s.sp).unwrap_or(0);
        let base_sp = if !nested || saved_sp == 0 || self.mem.off(saved_sp).is_none() {
            self.mem.addr(STACK_TOP - 16)
        } else {
            saved_sp
        };
        self.sp = base_sp.wrapping_sub(0x200) & !0xF;
        self.regs[30] = self.mem.addr(RETURN_SENTINEL_OFFSET);
        self.pc = addr;
        let result = self.run_loop();
        let out = GuestCallResult {
            x0: self.regs[0],
            x1: self.regs[1],
            v0: self.v[0],
            v1: self.v[1],
            v2: self.v[2],
            v3: self.v[3],
        };
        if let Some(s) = saved {
            self.restore_nested_state(s);
        }
        result?;
        Ok(out)
    }

    pub fn invoke_guest(&mut self, addr: u64, args: &[u64]) -> Result<u64, String> {
        Ok(self.invoke_guest_full(addr, args, &[])?.x0)
    }

    /// Call a host function with the guest's full ABI state (x0..x8,
    /// q0..q7), translating guest strings/blocks to host objects first and
    /// capturing GP + FP return registers afterwards.
    fn call_host_full(&mut self, addr: u64) {
        #[repr(align(16))]
        struct AlignedQ([u64; 16]);
        #[repr(align(16))]
        struct AlignedOut([u64; 12]);
        let mut xargs = [0u64; 9];
        for i in 0..9 {
            xargs[i] = self.regs[i];
        }
        for a in xargs.iter_mut() {
            if self.mem.off(*a).is_some() {
                *a = crate::objc::translate_for_host(self, *a);
            }
        }
        let mut qargs = AlignedQ([0u64; 16]);
        for i in 0..8 {
            qargs.0[i * 2] = self.v[i] as u64;
            qargs.0[i * 2 + 1] = (self.v[i] >> 64) as u64;
        }
        #[allow(unused_mut)]
        let mut out = AlignedOut([0u64; 12]);
        #[cfg(all(target_arch = "aarch64", target_os = "ios"))]
        let x0 = unsafe {
            shelled_host_call_full_guest(
                addr,
                xargs.as_ptr(),
                qargs.0.as_ptr(),
                out.0.as_mut_ptr(),
                self.regs[20],
            )
        };
        #[cfg(not(all(target_arch = "aarch64", target_os = "ios")))]
        let x0 = {
            type NativeFn = unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, u64, u64) -> u64;
            let f: NativeFn = unsafe { std::mem::transmute(addr as usize) };
            unsafe {
                f(
                    xargs[0], xargs[1], xargs[2], xargs[3], xargs[4], xargs[5], xargs[6], xargs[7],
                )
            }
        };
        self.regs[0] = x0;
        self.regs[1] = out.0[1];
        self.v[0] = (out.0[2] as u128) | ((out.0[3] as u128) << 64);
        self.v[1] = (out.0[4] as u128) | ((out.0[5] as u128) << 64);
        self.v[2] = (out.0[6] as u128) | ((out.0[7] as u128) << 64);
        self.v[3] = (out.0[8] as u128) | ((out.0[9] as u128) << 64);
    }

    #[inline(always)]
    fn block_cache_set(off: usize) -> usize {
        let x = (off as u64 >> 2) ^ (off as u64 >> 14);
        ((x ^ (x >> 7)) as usize) & (BLOCK_CACHE_SETS - 1)
    }

    /// True when no write touched the guest pages this decoded block
    /// covers since it was decoded. Guards all cached block pointers
    /// (direct lookups, fallthrough links, branch-target memos).
    #[inline(always)]
    fn block_valid(&self, b: &CachedBlock) -> bool {
        let first_page = b.start_off >> 12;
        let count = b.page_count as usize;
        for i in 0..count {
            if self.mem.page_gen(first_page + i) != b.page_gens[i] {
                return false;
            }
        }
        let wcount = b.watch_count as usize;
        for i in 0..wcount {
            if self.mem.page_gen(b.watch_pages[i]) != b.watch_gens[i] {
                return false;
            }
        }
        true
    }

    #[inline(always)]
    fn get_cached_block(&mut self, off: usize) -> *const CachedBlock {
        if let Some((hot_off, ptr)) = self.hot_block {
            if hot_off == off {
                let b = unsafe { &*ptr };
                if self.block_valid(b) {
                    return ptr;
                }
            }
        }
        let set = Self::block_cache_set(off);
        let base = set * BLOCK_CACHE_WAYS;
        for w in 0..BLOCK_CACHE_WAYS {
            if let Some(b) = self.ir_cache[base + w].as_ref() {
                if b.start_off == off && self.block_valid(b) {
                    // Second-chance bit: only write when clear to avoid a
                    // dirty cacheline on every block hit.
                    if b.referenced.get() == 0 {
                        b.referenced.set(1);
                    }
                    let ptr = Rc::as_ptr(b);
                    self.hot_block = Some((off, ptr));
                    return ptr;
                }
            }
        }
        let ptr = self.decode_block(off, set);
        self.hot_block = Some((off, ptr));
        ptr
    }

    #[inline(never)]
    fn decode_block(&mut self, off: usize, set: usize) -> *const CachedBlock {
        // The raw slice is valid for the whole decode; only caches are mutated.
        let mem = unsafe { std::slice::from_raw_parts(self.mem.raw_ptr(), self.mem.len()) };
        let mut insns: Vec<DecodedInsn> = Vec::with_capacity(16);
        let mut watch_pages = [0usize; MAX_WATCH_PAGES];
        let mut watch_count = 0usize;
        let mut cur = off;
        let mut count = 0usize;
        while count < MAX_BLOCK_INSNS && cur + 4 <= mem.len() {
            let word = u32::from_le_bytes([mem[cur], mem[cur + 1], mem[cur + 2], mem[cur + 3]]);
            let insn_pc = self.mem.addr(cur);
            if cur + 12 <= mem.len() {
                let w2 =
                    u32::from_le_bytes([mem[cur + 4], mem[cur + 5], mem[cur + 6], mem[cur + 7]]);
                let w3 =
                    u32::from_le_bytes([mem[cur + 8], mem[cur + 9], mem[cur + 10], mem[cur + 11]]);
                if let Some((op, consumed, control)) = decode_fused(word, w2, w3, insn_pc) {
                    let next = cur + consumed * 4;
                    if !matches!(op, DecodedOp::Nop) {
                        insns.push(DecodedInsn {
                            next_off: next as u32,
                            op,
                        });
                    }
                    cur = next;
                    count += 1;
                    if control {
                        break;
                    }
                    continue;
                }
            }
            let (mut op, control) = decode_fast_op(word, insn_pc);
            if control {
                match op {
                    DecodedOp::BranchLink { target } => {
                        if let Some((rt, off)) = recognize_stub(mem, target as usize) {
                            let slot = off as usize;
                            if watch_count < MAX_WATCH_PAGES {
                                watch_pages[watch_count] = slot >> 12;
                                watch_count += 1;
                            }
                            let got = if slot + 8 <= mem.len() {
                                Some(u64::from_le_bytes([
                                    mem[slot],
                                    mem[slot + 1],
                                    mem[slot + 2],
                                    mem[slot + 3],
                                    mem[slot + 4],
                                    mem[slot + 5],
                                    mem[slot + 6],
                                    mem[slot + 7],
                                ]))
                            } else {
                                None
                            };
                            if let Some(v) = got {
                                if let Some(target_off) =
                                    self.mem.off(v).filter(|&o| o < crate::memory::MEM_SIZE)
                                {
                                    if let Some(idx) = self.bridge.sentinel_index(target_off) {
                                        op = DecodedOp::CallSentinel { idx: idx as u32 };
                                    } else {
                                        op = DecodedOp::CallGuest {
                                            target: target_off as u32,
                                        };
                                    }
                                } else if v != 0 {
                                    let gp = self.bridge.gp_native_argc(v);
                                    let call_idx = self.intern_host_call(v);
                                    match gp {
                                        Some(argc) => {
                                            op = DecodedOp::CallHost {
                                                idx: call_idx,
                                                full: 0,
                                                argc,
                                            };
                                        }
                                        None => {
                                            op = DecodedOp::CallHost {
                                                idx: call_idx,
                                                full: 1,
                                                argc: 0,
                                            };
                                        }
                                    }
                                } else {
                                    op = DecodedOp::CallStub { rt, off };
                                }
                            } else {
                                op = DecodedOp::CallStub { rt, off };
                            }
                        }
                    }
                    DecodedOp::Branch { target } => {
                        if let Some((rt, off)) = recognize_stub(mem, target as usize) {
                            let slot = off as usize;
                            if watch_count < MAX_WATCH_PAGES {
                                watch_pages[watch_count] = slot >> 12;
                                watch_count += 1;
                            }
                            let got = if slot + 8 <= mem.len() {
                                Some(u64::from_le_bytes([
                                    mem[slot],
                                    mem[slot + 1],
                                    mem[slot + 2],
                                    mem[slot + 3],
                                    mem[slot + 4],
                                    mem[slot + 5],
                                    mem[slot + 6],
                                    mem[slot + 7],
                                ]))
                            } else {
                                None
                            };
                            if let Some(v) = got {
                                if let Some(target_off) =
                                    self.mem.off(v).filter(|&o| o < crate::memory::MEM_SIZE)
                                {
                                    op = DecodedOp::Branch {
                                        target: target_off as u32,
                                    };
                                } else if v != 0 {
                                    let gp = self.bridge.gp_native_argc(v);
                                    let call_idx = self.intern_host_call(v);
                                    op = match gp {
                                        Some(argc) => DecodedOp::TailCallHost {
                                            idx: call_idx,
                                            full: 0,
                                            argc,
                                        },
                                        None => DecodedOp::TailCallHost {
                                            idx: call_idx,
                                            full: 1,
                                            argc: 0,
                                        },
                                    };
                                } else {
                                    op = DecodedOp::StubBranch { rt, off };
                                }
                            } else {
                                op = DecodedOp::StubBranch { rt, off };
                            }
                        }
                    }
                    _ => {}
                }
            }
            if !matches!(op, DecodedOp::Nop) {
                insns.push(DecodedInsn {
                    next_off: (cur + 4) as u32,
                    op,
                });
            }
            cur += 4;
            count += 1;
            if control {
                break;
            }
        }
        let first_page = off >> 12;
        let last_page = cur.saturating_sub(1) >> 12;
        let mut page_gens = [0u32; MAX_BLOCK_PAGES];
        let mut page_count = 0usize;
        let mut p = first_page;
        while p <= last_page && page_count < MAX_BLOCK_PAGES {
            page_gens[page_count] = self.mem.page_gen(p);
            page_count += 1;
            p += 1;
        }
        let mut watch_gens = [0u32; MAX_WATCH_PAGES];
        for i in 0..watch_count {
            watch_gens[i] = self.mem.page_gen(watch_pages[i]);
        }
        let block = Rc::new(CachedBlock {
            start_off: off,
            end_off: cur,
            page_gens,
            page_count: page_count as u8,
            watch_pages,
            watch_gens,
            watch_count: watch_count as u8,
            insns: insns.into_boxed_slice(),
            fallthrough_next: Cell::new(std::ptr::null()),
            branch_target_off: [Cell::new(u32::MAX), Cell::new(u32::MAX)],
            branch_target_ptr: [Cell::new(std::ptr::null()), Cell::new(std::ptr::null())],
            referenced: Cell::new(0),
        });
        let ptr = Rc::as_ptr(&block);
        self.decoded_arena.push(block.clone());
        let base = set * BLOCK_CACHE_WAYS;
        let start = (self.ir_cache_way[set] as usize) % BLOCK_CACHE_WAYS;
        let mut chosen = usize::MAX;
        for k in 0..BLOCK_CACHE_WAYS {
            let w = (start + k) % BLOCK_CACHE_WAYS;
            match self.ir_cache[base + w].as_ref() {
                None => {
                    chosen = w;
                    break;
                }
                Some(b) if b.referenced.get() == 0 => {
                    chosen = w;
                    break;
                }
                _ => {}
            }
        }
        if chosen == usize::MAX {
            // All ways were referenced: clear second-chance bits and evict
            // the clock hand.
            for w in 0..BLOCK_CACHE_WAYS {
                if let Some(b) = self.ir_cache[base + w].as_ref() {
                    b.referenced.set(0);
                }
            }
            chosen = start;
        }
        self.ir_cache_way[set] = ((chosen + 1) % BLOCK_CACHE_WAYS) as u8;
        self.ir_cache[base + chosen] = Some(block);
        if self.decoded_arena.len() >= MAX_DECODED_BLOCKS {
            self.decoded_reset_pending = true;
        }
        ptr
    }

    fn reset_decoded_cache(&mut self) {
        for b in self.decoded_arena.iter() {
            b.fallthrough_next.set(std::ptr::null());
            b.branch_target_off[0].set(u32::MAX);
            b.branch_target_off[1].set(u32::MAX);
            b.branch_target_ptr[0].set(std::ptr::null());
            b.branch_target_ptr[1].set(std::ptr::null());
            b.referenced.set(0);
        }
        for slot in self.ir_cache.iter_mut() {
            *slot = None;
        }
        self.ir_cache_way.fill(0);
        self.hot_block = None;
        self.decoded_arena.clear();
        self.decoded_reset_pending = false;
    }

    /// Execute decoded basic blocks back-to-back, only returning to the
    /// outer loop when control leaves normal guest memory (bridge sentinel,
    /// host function pointer, return sentinel, etc.).
    fn run_guest_blocks(&mut self, budget: &mut u64, mut off: usize) -> StepResult {
        if self.decoded_reset_pending && self.run_depth <= 1 {
            self.reset_decoded_cache();
        }
        let mut block_ptr = self.get_cached_block(off);
        'outer: loop {
            let block = unsafe { &*block_ptr };
            if block.insns.is_empty() {
                if block.end_off == block.start_off {
                    return Err(format!("cannot fetch instruction at pc={:#x}", self.pc));
                }
                // Block contained only NOP/hint instructions; skip it.
                self.pc = self.mem.addr(block.end_off);
                off = match self.mem.off(self.pc) {
                    Some(o) if o < crate::memory::BRIDGE_OFFSET => o,
                    _ => return Ok(()),
                };
                block_ptr = self.get_cached_block(off);
                continue 'outer;
            }
            let insns = &*block.insns;
            let n = insns.len() as u64;
            let start_off = block.start_off;
            let end_off = block.end_off;
            let fallthrough_next = &block.fallthrough_next;
            let branch_target_off = &block.branch_target_off;
            let branch_target_ptr = &block.branch_target_ptr;
            // Tight self-loop (common in interpreted loops): stay on this
            // block without redoing the cache lookup/metadata.
            loop {
                let mut flowed = false;
                if *budget >= n {
                    *budget -= n;
                    for (idx, insn) in insns.iter().enumerate() {
                        match self.exec_decoded(insn.op, insn.next_off) {
                            Ok(true) => {
                                // Branch taken early: refund instructions not executed.
                                *budget += (insns.len() - idx - 1) as u64;
                                flowed = true;
                                break;
                            }
                            Ok(false) => {}
                            Err(()) => {
                                return Err(self
                                    .pending_error
                                    .take()
                                    .unwrap_or_else(|| "guest error".to_string()));
                            }
                        }
                    }
                } else {
                    for insn in insns {
                        if *budget == 0 {
                            self.pc = self.mem.addr(insn.next_off as usize);
                            return Err(format!(
                                "guest step limit ({}) exceeded at pc={:#x} (possible infinite loop)",
                                self.max_steps, self.pc
                            ));
                        }
                        *budget -= 1;
                        match self.exec_decoded(insn.op, insn.next_off) {
                            Ok(true) => {
                                flowed = true;
                                break;
                            }
                            Ok(false) => {}
                            Err(()) => {
                                return Err(self
                                    .pending_error
                                    .take()
                                    .unwrap_or_else(|| "guest error".to_string()));
                            }
                        }
                    }
                }
                if !flowed {
                    self.pc = self.mem.addr(end_off);
                    if end_off >= crate::memory::BRIDGE_OFFSET {
                        return Ok(());
                    }
                    let next = fallthrough_next.get();
                    if !next.is_null() && self.block_valid(unsafe { &*next }) {
                        block_ptr = next;
                    } else {
                        let next = self.get_cached_block(end_off);
                        fallthrough_next.set(next);
                        block_ptr = next;
                    }
                    continue 'outer;
                }
                off = match self.mem.off(self.pc) {
                    Some(o) if o < crate::memory::BRIDGE_OFFSET => o,
                    _ => return Ok(()),
                };
                if off == start_off {
                    // Self-loop: stay on this block.
                    continue;
                }
                let target_off = off as u32;
                let p0 = branch_target_ptr[0].get();
                let p1 = branch_target_ptr[1].get();
                let next = if branch_target_off[0].get() == target_off
                    && !p0.is_null()
                    && self.block_valid(unsafe { &*p0 })
                {
                    p0
                } else if branch_target_off[1].get() == target_off
                    && !p1.is_null()
                    && self.block_valid(unsafe { &*p1 })
                {
                    p1
                } else {
                    let next = self.get_cached_block(off);
                    branch_target_off[1].set(target_off);
                    branch_target_ptr[1].set(next);
                    next
                };
                block_ptr = next;
                continue 'outer;
            }
        }
    }

    /// Small-return wrapper: keeps the per-instruction ABI to a single
    /// register-sized value even though the inner implementation builds
    /// descriptive error strings on failure.
    #[inline(always)]
    fn exec_decoded(&mut self, op: DecodedOp, next_off: u32) -> Result<bool, ()> {
        match self.exec_decoded_inner(op, next_off) {
            Ok(v) => Ok(v),
            Err(e) => {
                self.pending_error = Some(e);
                Err(())
            }
        }
    }

    #[inline(always)]
    fn exec_decoded_inner(&mut self, op: DecodedOp, next_off: u32) -> Result<bool, String> {
        match op {
            DecodedOp::Nop => Ok(false),
            DecodedOp::Adr { rd, off } => {
                self.set_dst(rd as usize, true, self.mem.addr(off as usize));
                Ok(false)
            }
            DecodedOp::Adrp { rd, off } => {
                self.set_dst(rd as usize, true, self.mem.addr(off as usize));
                Ok(false)
            }
            DecodedOp::AdrpAdd { rd, off, imm } => {
                self.set_dst(
                    rd as usize,
                    true,
                    self.mem.addr(off as usize).wrapping_add(imm as u64),
                );
                Ok(false)
            }
            DecodedOp::AdrpLdr {
                base_rd,
                dest_rd,
                off,
                offset,
                size,
            } => {
                let page = self.mem.addr(off as usize);
                self.set_dst(base_rd as usize, true, page);
                let addr = page.wrapping_add(offset as u64);
                let v = if size == 3 {
                    if let Some(o) = self.mem.off_len(addr, 8) {
                        unsafe {
                            u64::from_le(std::ptr::read_unaligned(
                                self.mem.raw_ptr().add(o) as *const u64
                            ))
                        }
                    } else {
                        self.ld(addr, 8)?
                    }
                } else {
                    self.ld(addr, 1usize << size)?
                };
                self.set_dst(
                    dest_rd as usize,
                    size == 3,
                    if size == 3 { v } else { v & 0xFFFF_FFFF },
                );
                Ok(false)
            }
            DecodedOp::AdrpAddLdr {
                rd,
                dest_rd,
                size,
                off,
                add_imm,
            } => {
                let base = self.mem.addr(off as usize).wrapping_add(add_imm as u64);
                self.set_dst(rd as usize, true, base);
                let v = if size == 3 {
                    if let Some(o) = self.mem.off_len(base, 8) {
                        unsafe {
                            u64::from_le(std::ptr::read_unaligned(
                                self.mem.raw_ptr().add(o) as *const u64
                            ))
                        }
                    } else {
                        self.ld(base, 8)?
                    }
                } else {
                    self.ld(base, 1usize << size)?
                };
                self.set_dst(
                    dest_rd as usize,
                    size == 3,
                    if size == 3 { v } else { v & 0xFFFF_FFFF },
                );
                Ok(false)
            }
            DecodedOp::StubBranch { rt, off } => {
                let target = self.ld(self.mem.addr(off as usize), 8)?;
                if rt != 31 {
                    self.set_reg(rt as usize, true, target);
                }
                self.pc = target;
                Ok(true)
            }
            DecodedOp::CallStub { rt, off } => {
                let target = self.ld(self.mem.addr(off as usize), 8)?;
                if rt != 31 {
                    self.set_reg(rt as usize, true, target);
                }
                self.regs[30] = self.mem.addr(next_off as usize);
                self.pc = target;
                Ok(true)
            }
            DecodedOp::CallGuest { target } => {
                let lr = self.mem.addr(next_off as usize);
                self.regs[30] = lr;
                let target_off = target as usize;
                if target_off >= crate::memory::BRIDGE_OFFSET {
                    if target_off == RETURN_SENTINEL_OFFSET {
                        self.pc = lr;
                        return Ok(false);
                    }
                    self.pc = self.mem.addr(target_off);
                    self.dispatch_bridge_offset(target_off)?;
                    // A normal host call returns to the instruction after the
                    // call: let the block loop take its cached fallthrough.
                    if self.pc == lr {
                        return Ok(false);
                    }
                } else {
                    self.pc = self.mem.addr(target_off);
                }
                Ok(true)
            }
            DecodedOp::CallSentinel { idx } => {
                let lr = self.mem.addr(next_off as usize);
                self.regs[30] = lr;
                let sentinel_addr = self
                    .mem
                    .addr(crate::bridge::FIRST_SENTINEL + (idx as usize) * 16);
                self.pc = sentinel_addr;
                self.dispatch_sentinel_index(idx as usize, sentinel_addr)?;
                if self.pc == lr {
                    return Ok(false);
                }
                Ok(true)
            }
            DecodedOp::CallHost { idx, full, argc } => {
                let addr = self
                    .host_call_targets
                    .get(idx as usize)
                    .copied()
                    .ok_or_else(|| format!("stale host call target index {idx}"))?;
                let lr = self.mem.addr(next_off as usize);
                self.regs[30] = lr;
                self.pc = lr;
                if full != 0 {
                    self.call_host_full(addr);
                } else {
                    self.call_host_gp(addr, argc);
                }
                self.pc = lr;
                Ok(false)
            }
            DecodedOp::TailCallHost { idx, full, argc } => {
                let addr = self
                    .host_call_targets
                    .get(idx as usize)
                    .copied()
                    .ok_or_else(|| format!("stale host tail call target index {idx}"))?;
                if full != 0 {
                    self.call_host_full(addr);
                } else {
                    self.call_host_gp(addr, argc);
                }
                self.pc = self.regs[30];
                Ok(true)
            }
            DecodedOp::AddImmBranch {
                target,
                imm,
                rd,
                rn,
                cond_flags,
            } => {
                let sf = cond_flags & 0x10 != 0;
                let sub = cond_flags & 0x20 != 0;
                let cond = (cond_flags & 0xF) as u32;
                let a = self.get_sp_or_reg(rn as usize, sf);
                let result = if sub {
                    self.sub_with_carry(a, imm as u64, true, sf, true)
                } else {
                    self.add_with_carry(a, imm as u64, false, sf, true)
                };
                if rd != 31 {
                    self.set_dst(rd as usize, sf, result);
                }
                if self.cond_true(cond) {
                    self.pc = self.mem.addr(target as usize);
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            DecodedOp::LdrCmpBranch {
                target,
                rt,
                rn,
                flags,
                ldr_imm12,
                cmp_imm12,
            } => {
                let size = (flags & 3) as u32;
                let sf = flags & 4 != 0;
                let sh = (flags >> 3) & 1;
                let cond = (flags >> 4) & 0xF;
                let addr = self
                    .get_sp_or_reg(rn as usize, true)
                    .wrapping_add((ldr_imm12 as u64) << size);
                let elem = 1usize << size;
                let v = if let Some(o) = self.mem.off_len(addr, elem) {
                    unsafe {
                        let p = self.mem.raw_ptr().add(o);
                        match elem {
                            1 => *p as u64,
                            2 => u16::from_le(std::ptr::read_unaligned(p as *const u16)) as u64,
                            4 => u32::from_le(std::ptr::read_unaligned(p as *const u32)) as u64,
                            _ => u64::from_le(std::ptr::read_unaligned(p as *const u64)),
                        }
                    }
                } else {
                    self.ld(addr, elem)?
                };
                if size == 3 {
                    self.set_dst(rt as usize, true, v);
                } else {
                    self.set_dst(rt as usize, false, v & 0xFFFF_FFFF);
                }
                let a = self.get_reg(rt as usize, sf);
                let imm = (cmp_imm12 as u64) << (sh * 12);
                let _ = self.sub_with_carry(a, imm, true, sf, true);
                if self.cond_true(cond as u32) {
                    self.pc = self.mem.addr(target as usize);
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            DecodedOp::CmpBranch {
                target,
                rn,
                rm,
                cond,
                flags,
            } => {
                let sf = flags & 1 != 0;
                let a = self.get_reg(rn as usize, sf);
                let b = self.get_reg(rm as usize, sf);
                let _ = self.sub_with_carry(a, b, true, sf, true);
                if self.cond_true(cond as u32) {
                    self.pc = self.mem.addr(target as usize);
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            DecodedOp::MovReg { rd, rm, flags } => {
                let sf = flags & 1 != 0;
                let v = self.get_reg(rm as usize, sf);
                self.set_dst(rd as usize, sf, v);
                Ok(false)
            }
            DecodedOp::AddImmPlain { rd, rn, flags, imm } => {
                let sf = flags & 1 != 0;
                let sub = flags & 2 != 0;
                let a = self.get_sp_or_reg(rn as usize, sf);
                let result = if sub {
                    if sf {
                        a.wrapping_sub(imm as u64)
                    } else {
                        (a as u32).wrapping_sub(imm) as u64
                    }
                } else if sf {
                    a.wrapping_add(imm as u64)
                } else {
                    (a as u32).wrapping_add(imm) as u64
                };
                self.set_reg(rd as usize, sf, result);
                Ok(false)
            }
            DecodedOp::AddReg { rd, rn, rm, flags } => {
                let sf = flags & 1 != 0;
                let sub = flags & 2 != 0;
                // Shifted-register ADD/SUB: Rn/Rd=31 are ZR (SP requires the
                // extended-register encoding, bit21=1, handled separately).
                let a = self.get_reg(rn as usize, sf);
                let b = self.get_reg(rm as usize, sf);
                let result = if sub {
                    if sf {
                        a.wrapping_sub(b)
                    } else {
                        (a as u32).wrapping_sub(b as u32) as u64
                    }
                } else if sf {
                    a.wrapping_add(b)
                } else {
                    (a as u32).wrapping_add(b as u32) as u64
                };
                self.set_dst(rd as usize, sf, result);
                Ok(false)
            }
            DecodedOp::AddImm { rd, rn, flags, imm } => {
                let sf = flags & 1 != 0;
                let sub = flags & 2 != 0;
                let setflags = flags & 4 != 0;
                let rd = rd as usize;
                let rn = rn as usize;
                let a = self.get_sp_or_reg(rn, sf);
                let imm = imm as u64;
                let result = if sub {
                    self.sub_with_carry(a, imm, true, sf, setflags)
                } else {
                    self.add_with_carry(a, imm, false, sf, setflags)
                };
                if setflags {
                    self.set_dst(rd, sf, result);
                } else if rd == 31 {
                    self.sp = if sf { result } else { result & 0xFFFF_FFFF };
                } else {
                    self.set_dst(rd, sf, result);
                }
                Ok(false)
            }
            DecodedOp::LogicalImm {
                mask_lo,
                mask_hi,
                regs,
            } => {
                let rd = (regs & 0x1F) as usize;
                let rn = ((regs >> 5) & 0x1F) as usize;
                let opc = ((regs >> 10) & 0x3) as u8;
                let sf = regs & (1 << 12) != 0;
                let mask = mask_lo as u64 | ((mask_hi as u64) << 32);
                let a = self.get_reg(rn, sf);
                let result = match opc {
                    0b00 => a & mask,
                    0b01 => a | mask,
                    0b10 => a ^ mask,
                    _ => a & mask,
                };
                if opc == 0b11 {
                    self.logical_flags(result, sf);
                }
                self.set_dst(rd, sf, result);
                Ok(false)
            }
            DecodedOp::MovWide {
                rd,
                opc,
                hw,
                flags,
                imm16,
            } => {
                let sf = flags & 1 != 0;
                let rd = rd as usize;
                let hw = hw as u32;
                let shifted = (imm16 as u64) << (hw * 16);
                let result = match opc {
                    0b00 => !shifted,
                    0b10 => shifted,
                    0b11 => {
                        let cur = self.get_reg(rd, sf);
                        let keep = !(0xFFFFu64 << (hw * 16));
                        (cur & keep) | shifted
                    }
                    _ => return Err("unallocated MOV-wide".to_string()),
                };
                self.set_dst(rd, sf, result);
                Ok(false)
            }
            DecodedOp::LogicalShifted {
                rd,
                rn,
                rm,
                opc,
                shift_type,
                imm6,
                flags,
            } => {
                let sf = flags & 1 != 0;
                let neg = flags & 2 != 0;
                if !sf && imm6 >= 32 {
                    return Err(format!("invalid 32-bit shift amount {imm6}"));
                }
                let sf_shift = sf as u32;
                let mut b = shift_value(
                    self.get_reg(rm as usize, sf),
                    shift_type as u32,
                    imm6 as u32,
                    sf_shift != 0,
                );
                if neg {
                    b = !b;
                }
                let a = self.get_reg(rn as usize, sf);
                let result = match opc {
                    0b00 => a & b,
                    0b01 => a | b,
                    0b10 => a ^ b,
                    _ => a & b,
                };
                if opc == 0b11 {
                    self.logical_flags(result, sf);
                }
                self.set_dst(rd as usize, sf, result);
                Ok(false)
            }
            DecodedOp::AddSubShifted {
                rd,
                rn,
                rm,
                option,
                imm3,
                shift_type,
                imm6,
                flags,
            } => {
                let sf = flags & 1 != 0;
                let sub = flags & 2 != 0;
                let setflags = flags & 4 != 0;
                let extended = flags & 8 != 0;
                let rd = rd as usize;
                // Only the extended-register form treats Rn/Rd=31 as SP;
                // the shifted-register form treats them as ZR.
                let a = if extended {
                    self.get_sp_or_reg(rn as usize, sf)
                } else {
                    self.get_reg(rn as usize, sf)
                };
                let b = if extended {
                    let raw = self.get_reg(rm as usize, true);
                    extend_value(raw, option as u32, imm3 as u32, sf)
                } else {
                    if !sf && imm6 >= 32 {
                        return Err(format!("invalid 32-bit shift amount {imm6}"));
                    }
                    shift_value(
                        self.get_reg(rm as usize, sf),
                        shift_type as u32,
                        imm6 as u32,
                        sf,
                    )
                };
                let result = if sub {
                    self.sub_with_carry(a, b, true, sf, setflags)
                } else {
                    self.add_with_carry(a, b, false, sf, setflags)
                };
                if setflags {
                    self.set_dst(rd, sf, result);
                } else if extended && rd == 31 {
                    self.sp = if sf { result } else { result & 0xFFFF_FFFF };
                } else {
                    self.set_dst(rd, sf, result);
                }
                Ok(false)
            }
            DecodedOp::LoadStoreImm {
                rt,
                rn,
                flags,
                size_sel,
                offset,
            } => {
                let sf = flags & 1 != 0;
                let opc = ((flags >> 1) & 0x3) as u32;
                let addr = self
                    .get_sp_or_reg(rn as usize, true)
                    .wrapping_add(offset as u64);
                if !self.try_fast_ldst64(rt as usize, addr, size_sel as u32, opc, sf) {
                    self.exec_ldst(rt as usize, addr, size_sel as u32, opc, sf)?;
                }
                Ok(false)
            }
            DecodedOp::LoadStoreImm9 {
                rt,
                rn,
                flags,
                size_sel,
                imm9,
            } => {
                let sf = flags & 1 != 0;
                let opc = ((flags >> 1) & 0x3) as u32;
                let addr = self
                    .get_sp_or_reg(rn as usize, true)
                    .wrapping_add(imm9 as i64 as u64);
                if !self.try_fast_ldst64(rt as usize, addr, size_sel as u32, opc, sf) {
                    self.exec_ldst(rt as usize, addr, size_sel as u32, opc, sf)?;
                }
                Ok(false)
            }
            DecodedOp::LoadStoreUnscaled {
                rt,
                rn,
                rm,
                flags,
                option,
                s_shift,
                size_sel,
                imm9,
                idx_mode,
            } => {
                let sf = flags & 1 != 0;
                let is_reg = flags & 2 != 0;
                let opc = ((flags >> 2) & 0x3) as u32;
                let rn = rn as usize;
                let rt = rt as usize;
                let base = self.get_sp_or_reg(rn, true);
                if is_reg {
                    let rm_val = self.get_reg(rm as usize, true);
                    let offset_val = extend_value(
                        rm_val,
                        option as u32,
                        s_shift as u32 * size_sel as u32,
                        true,
                    );
                    let addr = base.wrapping_add(offset_val);
                    if !self.try_fast_ldst64(rt, addr, size_sel as u32, opc, sf) {
                        self.exec_ldst(rt, addr, size_sel as u32, opc, sf)?;
                    }
                    return Ok(false);
                }
                let imm9 = imm9 as i64;
                let idx_mode = idx_mode as u32;
                let addr = match idx_mode {
                    0b00 => base.wrapping_add(imm9 as u64),
                    0b01 => base,
                    0b11 => base.wrapping_add(imm9 as u64),
                    _ => return Err("unsupported load/store index mode".to_string()),
                };
                if !self.try_fast_ldst64(rt, addr, size_sel as u32, opc, sf) {
                    self.exec_ldst(rt, addr, size_sel as u32, opc, sf)?;
                }
                if idx_mode == 0b01 {
                    self.set_reg(rn, true, base.wrapping_add(imm9 as u64));
                } else if idx_mode == 0b11 {
                    self.set_reg(rn, true, addr);
                }
                Ok(false)
            }
            DecodedOp::LdpStp {
                rt,
                rt2,
                rn,
                flags,
                imm7,
            } => {
                let opc = (flags & 0x3) as u32;
                let mode = ((flags >> 2) & 0x3) as u32;
                let load = flags & 0x10 != 0;
                let size: u64 = if opc == 0b10 { 8 } else { 4 };
                let offset = (imm7 as i64) * (size as i64);
                let rn = rn as usize;
                let rt = rt as usize;
                let rt2 = rt2 as usize;
                let base = self.get_sp_or_reg(rn, true);
                let addr = match mode {
                    0b01 => base,
                    _ => base.wrapping_add(offset as u64),
                };
                if opc == 0b01 {
                    // LDPSW: two signed 32-bit words widened to 64-bit registers.
                    if !load {
                        return Err("unsupported STGP/LDP opc=01 store".to_string());
                    }
                    let (v1, v2) = if let Some(o) = self.mem.off(addr) {
                        if o + 8 <= self.mem.len() {
                            unsafe {
                                let p = self.mem.raw_ptr().add(o);
                                (
                                    sign_extend(
                                        u32::from_le(std::ptr::read_unaligned(p as *const u32))
                                            as u64,
                                        4,
                                    ),
                                    sign_extend(
                                        u32::from_le(std::ptr::read_unaligned(
                                            p.add(4) as *const u32
                                        )) as u64,
                                        4,
                                    ),
                                )
                            }
                        } else {
                            (
                                sign_extend(self.ld(addr, 4)?, 4),
                                sign_extend(self.ld(addr.wrapping_add(4), 4)?, 4),
                            )
                        }
                    } else {
                        (
                            sign_extend(self.ld(addr, 4)?, 4),
                            sign_extend(self.ld(addr.wrapping_add(4), 4)?, 4),
                        )
                    };
                    self.set_dst(rt, true, v1);
                    self.set_dst(rt2, true, v2);
                    if mode == 0b01 {
                        self.set_reg(rn, true, base.wrapping_add(offset as u64));
                    } else if mode == 0b11 {
                        self.set_reg(rn, true, addr);
                    }
                    return Ok(false);
                }
                if let Some(off) = self.mem.off_len(addr, (size as usize) * 2) {
                    // Both halves fit in guest memory: single bounds check.
                    unsafe {
                        let p = self.mem.raw_mut_ptr().add(off);
                        if load {
                            let (v1, v2) = if size == 8 {
                                (
                                    u64::from_le(std::ptr::read_unaligned(p as *const u64)),
                                    u64::from_le(std::ptr::read_unaligned(p.add(8) as *const u64)),
                                )
                            } else {
                                (
                                    u32::from_le(std::ptr::read_unaligned(p as *const u32)) as u64,
                                    u32::from_le(std::ptr::read_unaligned(p.add(4) as *const u32))
                                        as u64,
                                )
                            };
                            // Defer register writes until reads complete.
                            if size == 8 {
                                self.set_dst(rt, true, v1);
                                self.set_dst(rt2, true, v2);
                            } else {
                                self.set_dst(rt, false, v1);
                                self.set_dst(rt2, false, v2);
                            }
                        } else if size == 8 {
                            let v1 = self.get_reg(rt, true);
                            let v2 = self.get_reg(rt2, true);
                            std::ptr::write_unaligned(p as *mut u64, v1.to_le());
                            std::ptr::write_unaligned(p.add(8) as *mut u64, v2.to_le());
                            self.mem.note_write_range(off, 16);
                        } else {
                            let v1 = self.get_reg(rt, false);
                            let v2 = self.get_reg(rt2, false);
                            std::ptr::write_unaligned(p as *mut u32, (v1 as u32).to_le());
                            std::ptr::write_unaligned(p.add(4) as *mut u32, (v2 as u32).to_le());
                            self.mem.note_write_range(off, 8);
                        }
                    }
                } else if load {
                    let v1 = self.ld(addr, size as usize)?;
                    let v2 = self.ld(addr.wrapping_add(size), size as usize)?;
                    self.set_dst(rt, size == 8, v1);
                    self.set_dst(rt2, size == 8, v2);
                } else {
                    let v1 = self.get_reg(rt, size == 8);
                    let v2 = self.get_reg(rt2, size == 8);
                    self.st(addr, size as usize, v1)?;
                    self.st(addr.wrapping_add(size), size as usize, v2)?;
                }
                if mode == 0b01 {
                    self.set_reg(rn, true, base.wrapping_add(offset as u64));
                } else if mode == 0b11 {
                    self.set_reg(rn, true, addr);
                }
                Ok(false)
            }
            DecodedOp::Branch { target } => {
                self.pc = self.mem.addr(target as usize);
                Ok(true)
            }
            DecodedOp::BranchLink { target } => {
                self.regs[30] = self.mem.addr(next_off as usize);
                self.pc = self.mem.addr(target as usize);
                Ok(true)
            }
            DecodedOp::Ret => {
                self.pc = self.regs[30];
                Ok(true)
            }
            DecodedOp::BranchCond { cond, target } => {
                if self.cond_true(cond as u32) {
                    self.pc = self.mem.addr(target as usize);
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            DecodedOp::Cbz { rt, flags, target } => {
                let sf = flags & 1 != 0;
                let op = flags & 2 != 0;
                let v = self.get_reg(rt as usize, sf);
                let is_zero = if sf { v == 0 } else { v & 0xFFFF_FFFF == 0 };
                if is_zero != op {
                    self.pc = self.mem.addr(target as usize);
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            DecodedOp::Tbz {
                rt,
                bit,
                flags,
                target,
            } => {
                let op = flags & 1 != 0;
                let is_set = (self.get_reg(rt as usize, true) >> (bit as u32)) & 1 != 0;
                if is_set == op {
                    self.pc = self.mem.addr(target as usize);
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            DecodedOp::Br { rn, link } => {
                let target = self.get_reg(rn as usize, true);
                if link {
                    self.regs[30] = self.mem.addr(next_off as usize);
                }
                self.pc = target;
                Ok(true)
            }
            DecodedOp::Bitfield {
                rd,
                rn,
                opc,
                flags,
                immr,
                imms,
            } => {
                let sf = flags & 1 != 0;
                let rd = rd as usize;
                let bits = if sf { 64 } else { 32 };
                let immr = immr as u32;
                let imms = imms as u32;
                let src = self.get_reg(rn as usize, sf);
                let width_bits = |w: u32| -> u64 {
                    if w >= 64 {
                        u64::MAX
                    } else {
                        (1u64 << w) - 1
                    }
                };
                let mask: u64 = if imms >= immr {
                    width_bits(imms - immr + 1)
                } else {
                    width_bits(imms + 1) << (bits - immr)
                };
                let rot = if sf {
                    src.rotate_right(immr)
                } else {
                    (src as u32).rotate_right(immr) as u64
                };
                let result = match opc {
                    0b00 => {
                        if imms >= immr {
                            let width = imms - immr + 1;
                            sign_extend_bits((src >> immr) & width_bits(width), width)
                        } else {
                            let width = imms + 1;
                            let field = sign_extend_bits(src & width_bits(width), width);
                            (field << (bits - immr)) as u64
                        }
                    }
                    0b01 => {
                        let dst = self.get_reg(rd, sf);
                        (dst & !mask) | (rot & mask)
                    }
                    _ => rot & mask,
                };
                self.set_dst(rd, sf, result);
                Ok(false)
            }
            DecodedOp::Extr {
                rd,
                rn,
                rm,
                flags,
                imms,
            } => {
                let sf = flags & 1 != 0;
                let rd = rd as usize;
                let imms = imms as u32;
                if !sf && imms >= 32 {
                    return Err(format!("invalid 32-bit EXTR amount {imms}"));
                }
                let a = self.get_reg(rn as usize, sf);
                let b = self.get_reg(rm as usize, sf);
                // EXTR shifts Rm right and Rm's high half in from Rn.
                let result = if sf {
                    if imms == 0 {
                        b
                    } else {
                        (b >> imms) | (a << (64 - imms))
                    }
                } else {
                    let amt = imms % 32;
                    if amt == 0 {
                        b & 0xFFFF_FFFF
                    } else {
                        (((b as u32) >> amt) | ((a as u32) << (32 - amt))) as u64
                    }
                };
                self.set_dst(rd, sf, result);
                Ok(false)
            }
            DecodedOp::CondSelect {
                rd,
                rn,
                rm,
                op,
                op2,
                cond,
                flags,
            } => {
                let sf = flags & 1 != 0;
                let a = self.get_reg(rn as usize, sf);
                let b = self.get_reg(rm as usize, sf);
                let result = if self.cond_true(cond as u32) {
                    a
                } else {
                    match (op, op2) {
                        (0, 0) => b,
                        (0, 1) => b.wrapping_add(1),
                        (1, 0) => !b,
                        (1, 1) => (!b).wrapping_add(1),
                        _ => return Err("bad conditional select".to_string()),
                    }
                };
                self.set_dst(rd as usize, sf, result);
                Ok(false)
            }
            DecodedOp::Data2Src {
                rd,
                rn,
                rm,
                opcode,
                flags,
            } => {
                let sf = flags & 1 != 0;
                let a = self.get_reg(rn as usize, sf);
                let b = self.get_reg(rm as usize, sf);
                let result: u64 = match opcode {
                    0b000010 => {
                        if b == 0 {
                            0
                        } else if sf {
                            a / b
                        } else {
                            ((a as u32) / (b as u32)) as u64
                        }
                    }
                    0b000011 => {
                        if sf {
                            if b == 0 {
                                0
                            } else if a == i64::MIN as u64 && b == u64::MAX {
                                a
                            } else {
                                ((a as i64) / (b as i64)) as u64
                            }
                        } else {
                            let aa = a as u32 as i32;
                            let bb = b as u32 as i32;
                            if bb == 0 {
                                0
                            } else if aa == i32::MIN && bb == -1 {
                                aa as u32 as u64
                            } else {
                                (aa / bb) as u32 as u64
                            }
                        }
                    }
                    0b001000 => shift_value(a, 0, (b & 0x3F) as u32, sf),
                    0b001001 => shift_value(a, 1, (b & 0x3F) as u32, sf),
                    0b001010 => shift_value(a, 2, (b & 0x3F) as u32, sf),
                    0b001011 => shift_value(a, 3, (b & 0x3F) as u32, sf),
                    0x10..=0x17 => crc32_exec(opcode, a, b).unwrap(),
                    _ => return Err(format!("unsupported 2-source opcode {opcode:#b}")),
                };
                self.set_dst(rd as usize, sf, result);
                Ok(false)
            }
            DecodedOp::Data3Src {
                rd,
                rn,
                rm,
                ra,
                op31,
                flags,
            } => {
                let sf = flags & 1 != 0;
                let o0 = flags & 2 != 0;
                let result = self.data3_src_exec(sf, o0, op31, rn as usize, rm as usize, ra as usize)?;
                // Widening multiply-add/sub (op31 001/101) always write Xd;
                // plain MADD/MSUB and MULH follow sf.
                let wide = sf || matches!(op31, 0b001 | 0b101);
                self.set_dst(rd as usize, wide, result);
                Ok(false)
            }
            DecodedOp::LoadLiteral { rt, opc, off } => {
                let rt = rt as usize;
                let o = off as usize;
                let v = if opc != 0b11 && o + 8 <= self.mem.len() {
                    unsafe {
                        let p = self.mem.raw_ptr().add(o);
                        match opc {
                            0b00 => u32::from_le(std::ptr::read_unaligned(p as *const u32)) as u64,
                            0b01 => u64::from_le(std::ptr::read_unaligned(p as *const u64)),
                            _ => sign_extend(
                                u32::from_le(std::ptr::read_unaligned(p as *const u32)) as u64,
                                4,
                            ),
                        }
                    }
                } else {
                    let addr = self.mem.addr(o);
                    match opc {
                        0b00 => self.ld(addr, 4)?,
                        0b01 => self.ld(addr, 8)?,
                        0b10 => sign_extend(self.ld(addr, 4)?, 4),
                        _ => 0,
                    }
                };
                if opc != 0b11 {
                    self.set_dst(rt, true, v);
                }
                Ok(false)
            }
            DecodedOp::VecIntArith {
                rd,
                rn,
                rm,
                sub,
                size,
                q,
            } => {
                let a = self.v[rn as usize];
                let b = self.v[rm as usize];
                let lane_bits: u32 = 8u32 << size; // 8 / 16 / 32 / 64
                let lanes: usize = match (size, q) {
                    (0, false) => 8,
                    (0, true) => 16,
                    (1, false) => 4,
                    (1, true) => 8,
                    (2, false) => 2,
                    (2, true) => 4,
                    _ => 2, // (3, true) = 2D
                };
                let mask: u128 = (1u128 << lane_bits) - 1;
                let mut result: u128 = 0;
                for l in 0..lanes {
                    let sh = l * lane_bits as usize;
                    let av = (a >> sh) & mask;
                    let bv = (b >> sh) & mask;
                    let r = if sub {
                        av.wrapping_sub(bv) & mask
                    } else {
                        av.wrapping_add(bv) & mask
                    };
                    result |= r << sh;
                }
                self.v[rd as usize] = result;
                Ok(false)
            }
            op @ (DecodedOp::AdcSbc { .. }
            | DecodedOp::CondCompare { .. }
            | DecodedOp::Data1Src { .. }) => self.exec_decoded_cold(op, next_off),
            op @ (DecodedOp::FpLdrStr { .. }
            | DecodedOp::FpPair { .. }
            | DecodedOp::VecMovi { .. }
            | DecodedOp::FpFmovImm { .. }
            | DecodedOp::FpData1 { .. }
            | DecodedOp::FpData2 { .. }
            | DecodedOp::FpFma { .. }
            | DecodedOp::FpCsel { .. }
            | DecodedOp::FpCmp { .. }
            | DecodedOp::FpGp { .. }
            | DecodedOp::VecMul { .. }
            | DecodedOp::VecExt { .. }
            | DecodedOp::VecDupGen { .. }
            | DecodedOp::VecPerm { .. }
            | DecodedOp::VecCmp { .. }
            | DecodedOp::VecLogical { .. }
            | DecodedOp::VecShiftLong { .. }
            | DecodedOp::VecScalarCvt { .. }
            | DecodedOp::Fp(_)
            | DecodedOp::Raw(_)) => self.exec_decoded_fp(op, next_off),
        }
    }

    #[inline(never)]
    fn exec_decoded_cold(&mut self, op: DecodedOp, _next_off: u32) -> Result<bool, String> {
        match op {
            DecodedOp::LoadLiteral { rt, opc, off } => {
                let rt = rt as usize;
                let o = off as usize;
                let v = if opc != 0b11 && o + 8 <= self.mem.len() {
                    unsafe {
                        let p = self.mem.raw_ptr().add(o);
                        match opc {
                            0b00 => u32::from_le(std::ptr::read_unaligned(p as *const u32)) as u64,
                            0b01 => u64::from_le(std::ptr::read_unaligned(p as *const u64)),
                            _ => sign_extend(
                                u32::from_le(std::ptr::read_unaligned(p as *const u32)) as u64,
                                4,
                            ),
                        }
                    }
                } else {
                    let addr = self.mem.addr(o);
                    match opc {
                        0b00 => self.ld(addr, 4)?,
                        0b01 => self.ld(addr, 8)?,
                        0b10 => sign_extend(self.ld(addr, 4)?, 4),
                        _ => 0,
                    }
                };
                if opc != 0b11 {
                    self.set_dst(rt, true, v);
                }
                Ok(false)
            }
            DecodedOp::AdcSbc { rd, rn, rm, flags } => {
                let sf = flags & 1 != 0;
                let sub = flags & 2 != 0;
                let setflags = flags & 4 != 0;
                let a = self.get_reg(rn as usize, sf);
                let b = self.get_reg(rm as usize, sf);
                let carry = self.nzcv & NZCV_C != 0;
                let result = if sub {
                    self.sub_with_carry(a, b, carry, sf, setflags)
                } else {
                    self.add_with_carry(a, b, carry, sf, setflags)
                };
                self.set_dst(rd as usize, sf, result);
                Ok(false)
            }
            DecodedOp::CondCompare {
                rn,
                rm,
                cond,
                nzcv_imm,
                flags,
            } => {
                let sf = flags & 1 != 0;
                let sub = flags & 2 != 0;
                let is_imm = flags & 4 != 0;
                let a = self.get_reg(rn as usize, sf);
                let b = if is_imm {
                    rm as u64
                } else {
                    self.get_reg(rm as usize, sf)
                };
                if self.cond_true(cond as u32) {
                    if sub {
                        let _ = self.sub_with_carry(a, b, true, sf, true);
                    } else {
                        let _ = self.add_with_carry(a, b, false, sf, true);
                    }
                } else {
                    self.nzcv_unpack((nzcv_imm as u32) << 28);
                }
                Ok(false)
            }
            DecodedOp::Data1Src {
                rd,
                rn,
                opcode,
                flags,
            } => {
                let sf = flags & 1 != 0;
                let a = self.get_reg(rn as usize, sf);
                let result: u64 = match opcode {
                    0b000000 => {
                        if sf {
                            a.reverse_bits()
                        } else {
                            (a as u32).reverse_bits() as u64
                        }
                    }
                    0b000001 => {
                        // REV16: byte-swap within each 16-bit lane.
                        let mut r: u64 = 0;
                        for lane in 0..4 {
                            let chunk = ((a >> (lane * 16)) & 0xFFFF) as u16;
                            r |= (chunk.swap_bytes() as u64) << (lane * 16);
                        }
                        if sf {
                            r
                        } else {
                            r & 0xFFFF_FFFF
                        }
                    }
                    0b000010 => {
                        // REV (W) / REV32 (X): byte-swap within each 32-bit word.
                        if sf {
                            let lo = (a as u32).swap_bytes() as u64;
                            let hi = ((a >> 32) as u32).swap_bytes() as u64;
                            lo | (hi << 32)
                        } else {
                            (a as u32).swap_bytes() as u64
                        }
                    }
                    0b000011 => {
                        if sf {
                            a.swap_bytes()
                        } else {
                            return Err("REV64 with W register".to_string());
                        }
                    }
                    0b000100 => {
                        if sf {
                            a.leading_zeros() as u64
                        } else {
                            (a as u32).leading_zeros() as u64
                        }
                    }
                    0b000101 => {
                        // CLS: count leading bits equal to the sign bit, minus one.
                        if sf {
                            if a & (1u64 << 63) != 0 {
                                (!a).leading_zeros() as u64 - 1
                            } else {
                                a.leading_zeros() as u64 - 1
                            }
                        } else {
                            let w = a as u32;
                            if w & (1u32 << 31) != 0 {
                                (!w).leading_zeros() as u64 - 1
                            } else {
                                w.leading_zeros() as u64 - 1
                            }
                        }
                    }
                    _ => return Err(format!("unsupported 1-source opcode {opcode:#b}")),
                };
                self.set_dst(rd as usize, sf, result);
                Ok(false)
            }
            _ => unreachable!("hot op passed to exec_decoded_cold"),
        }
    }

    #[inline(never)]
    fn exec_decoded_fp(&mut self, op: DecodedOp, next_off: u32) -> Result<bool, String> {
        match op {
            DecodedOp::FpLdrStr {
                rt,
                rn,
                opc,
                size,
                imm12,
            } => {
                let rt = rt as usize;
                if size == 0 && opc >= 2 {
                    let addr = self
                        .get_sp_or_reg(rn as usize, true)
                        .wrapping_add((imm12 as u64) << 4);
                    if opc == 2 {
                        let bytes = self.v[rt].to_le_bytes();
                        self.st_small(addr, &bytes)?;
                    } else {
                        let bytes = self.ld_small(addr, 16)?;
                        self.v[rt] = u128::from_le_bytes(bytes);
                    }
                    return Ok(false);
                }
                let elem = 1usize << size;
                let addr = self
                    .get_sp_or_reg(rn as usize, true)
                    .wrapping_add((imm12 as u64) << size);
                if opc == 0 {
                    let le = self.v[rt].to_le_bytes();
                    self.st_small(addr, &le[..elem])?;
                } else {
                    let data = self.ld_small(addr, elem)?;
                    self.v[rt] = u128::from_le_bytes(data);
                }
                Ok(false)
            }
            DecodedOp::FpPair {
                rt,
                rt2,
                rn,
                opc,
                info,
                imm7,
            } => {
                let elem: usize = match opc {
                    0 => 4,
                    1 => 8,
                    2 => 16,
                    _ => return Err(format!("unallocated SIMD load/store pair opc={opc}")),
                };
                let mode = info & 3;
                let load = info & 4 != 0;
                let offset = (imm7 as i64) * elem as i64;
                let base = self.get_sp_or_reg(rn as usize, true);
                let addr = match mode {
                    0b01 => base,
                    _ => (base as i64 + offset) as u64,
                };
                let rt = rt as usize;
                let rt2 = rt2 as usize;
                let direct_off = self
                    .mem
                    .off(addr)
                    .filter(|&o| o + elem * 2 <= self.mem.len());
                if let Some(o) = direct_off {
                    unsafe {
                        let p = self.mem.raw_ptr().add(o);
                        if load {
                            let read_one = |q: *const u8| -> u128 {
                                match elem {
                                    16 => u128::from_le(std::ptr::read_unaligned(q as *const u128)),
                                    8 => u64::from_le(std::ptr::read_unaligned(q as *const u64))
                                        as u128,
                                    _ => u32::from_le(std::ptr::read_unaligned(q as *const u32))
                                        as u128,
                                }
                            };
                            self.v[rt] = read_one(p);
                            self.v[rt2] = read_one(p.add(elem));
                        } else {
                            let b1 = self.v[rt].to_le_bytes();
                            let b2 = self.v[rt2].to_le_bytes();
                            match elem {
                                16 => {
                                    std::ptr::write_unaligned(
                                        p as *mut u128,
                                        u128::from_le_bytes(b1),
                                    );
                                    std::ptr::write_unaligned(
                                        p.add(16) as *mut u128,
                                        u128::from_le_bytes(b2),
                                    );
                                }
                                8 => {
                                    std::ptr::write_unaligned(
                                        p as *mut u64,
                                        u64::from_le_bytes(b1[..8].try_into().unwrap()),
                                    );
                                    std::ptr::write_unaligned(
                                        p.add(8) as *mut u64,
                                        u64::from_le_bytes(b2[..8].try_into().unwrap()),
                                    );
                                }
                                _ => {
                                    std::ptr::write_unaligned(
                                        p as *mut u32,
                                        u32::from_le_bytes(b1[..4].try_into().unwrap()),
                                    );
                                    std::ptr::write_unaligned(
                                        p.add(4) as *mut u32,
                                        u32::from_le_bytes(b2[..4].try_into().unwrap()),
                                    );
                                }
                            }
                            self.mem.note_write_range(o, elem * 2);
                        }
                    }
                } else if load {
                    let f1 = self.ld_small(addr, elem)?;
                    let f2 = self.ld_small(addr + elem as u64, elem)?;
                    self.v[rt] = u128::from_le_bytes(f1);
                    self.v[rt2] = u128::from_le_bytes(f2);
                } else {
                    let b1 = self.v[rt].to_le_bytes();
                    self.st_small(addr, &b1[..elem])?;
                    let b2 = self.v[rt2].to_le_bytes();
                    self.st_small(addr + elem as u64, &b2[..elem])?;
                }
                let rn = rn as usize;
                if mode == 0b01 {
                    self.set_reg(rn, true, (base as i64 + offset) as u64);
                } else if mode == 0b11 {
                    self.set_reg(rn, true, addr);
                }
                Ok(false)
            }
            DecodedOp::VecMovi {
                rd,
                imm8,
                cmode,
                flags,
            } => {
                vec_movi_exec(&mut self.v, rd as usize, imm8, cmode, flags);
                Ok(false)
            }
            DecodedOp::FpFmovImm {
                rd,
                imm8,
                is_double,
            } => {
                let sign = ((imm8 >> 7) & 1) as u64;
                let b = ((imm8 >> 6) & 1) as u64;
                let c = ((imm8 >> 5) & 1) as u64;
                let d = ((imm8 >> 4) & 1) as u64;
                let frac4 = (imm8 & 0xF) as u64;
                if is_double != 0 {
                    let exp =
                        ((1 - b) << 10) | (if b != 0 { 0xFFu64 << 2 } else { 0 }) | (c << 1) | d;
                    self.v[rd as usize] = ((sign << 63) | (exp << 52) | (frac4 << 48)) as u128;
                } else {
                    let exp =
                        ((1 - b) << 7) | (if b != 0 { 0x1Fu64 << 2 } else { 0 }) | (c << 1) | d;
                    self.v[rd as usize] =
                        ((sign << 31) | (exp << 23) | (frac4 << 19)) as u32 as u128;
                }
                Ok(false)
            }
            DecodedOp::FpData1 {
                rd,
                rn,
                opcode,
                is_double,
            } => {
                let rd = rd as usize;
                let rn = rn as usize;
                let is_double = is_double != 0;
                match opcode {
                    0 => {
                        if is_double {
                            let x = self.fp_d(rn);
                            self.set_fp_d(rd, x);
                        } else {
                            let x = self.fp_s(rn);
                            self.set_fp_s(rd, x);
                        }
                    }
                    1 => {
                        if is_double {
                            let x = self.fp_d(rn).abs();
                            self.set_fp_d(rd, x);
                        } else {
                            let x = self.fp_s(rn).abs();
                            self.set_fp_s(rd, x);
                        }
                    }
                    2 => {
                        if is_double {
                            let x = -self.fp_d(rn);
                            self.set_fp_d(rd, x);
                        } else {
                            let x = -self.fp_s(rn);
                            self.set_fp_s(rd, x);
                        }
                    }
                    3 => {
                        if is_double {
                            let x = self.fp_d(rn).sqrt();
                            self.set_fp_d(rd, x);
                        } else {
                            let x = self.fp_s(rn).sqrt();
                            self.set_fp_s(rd, x);
                        }
                    }
                    4 => {
                        let src = if is_double {
                            self.fp_d(rn) as f32
                        } else {
                            self.fp_s(rn)
                        };
                        self.set_fp_s(rd, src);
                    }
                    5 => {
                        let src = if is_double {
                            self.fp_d(rn)
                        } else {
                            self.fp_s(rn) as f64
                        };
                        self.set_fp_d(rd, src);
                    }
                    8 | 9 | 10 | 11 | 12 | 14 | 15 => {
                        let fpcr_mode = (self.fpcr >> 22) & 3;
                        if is_double {
                            let v = self.fp_d(rn);
                            let x = match opcode {
                                8 => v.round_ties_even(),
                                9 => v.ceil(),
                                10 => v.floor(),
                                11 => v.trunc(),
                                12 => v.round(),
                                _ => fp_round_with_mode64(v, fpcr_mode),
                            };
                            self.set_fp_d(rd, x);
                        } else {
                            let v = self.fp_s(rn);
                            let x = match opcode {
                                8 => v.round_ties_even(),
                                9 => v.ceil(),
                                10 => v.floor(),
                                11 => v.trunc(),
                                12 => v.round(),
                                _ => fp_round_with_mode32(v, fpcr_mode),
                            };
                            self.set_fp_s(rd, x);
                        }
                    }
                    _ => return Err(format!("unsupported FP 1-source opcode {opcode}")),
                }
                Ok(false)
            }
            DecodedOp::FpData2 {
                rd,
                rn,
                rm,
                opcode,
                is_double,
            } => {
                let rn = rn as usize;
                let rm = rm as usize;
                let rd = rd as usize;
                if is_double != 0 {
                    let a = self.fp_d(rn);
                    let b = self.fp_d(rm);
                    let r = match opcode {
                        0 => a * b,
                        1 => a / b,
                        2 => a + b,
                        3 => a - b,
                        4 => fp_max64(a, b),
                        5 => fp_min64(a, b),
                        6 => fp_maxnm64(a, b),
                        7 => fp_minnm64(a, b),
                        8 => -(a * b),
                        _ => return Err(format!("unsupported FP 2-source opcode {opcode}")),
                    };
                    self.set_fp_d(rd, r);
                } else {
                    let a = self.fp_s(rn);
                    let b = self.fp_s(rm);
                    let r = match opcode {
                        0 => a * b,
                        1 => a / b,
                        2 => a + b,
                        3 => a - b,
                        4 => fp_max32(a, b),
                        5 => fp_min32(a, b),
                        6 => fp_maxnm32(a, b),
                        7 => fp_minnm32(a, b),
                        8 => -(a * b),
                        _ => return Err(format!("unsupported FP 2-source opcode {opcode}")),
                    };
                    self.set_fp_s(rd, r);
                }
                Ok(false)
            }
            DecodedOp::FpFma {
                rd,
                rn,
                rm,
                ra,
                flags,
            } => {
                let is_double = flags & 1 != 0;
                let neg = flags & 2 != 0;
                let sub = flags & 4 != 0;
                let rn = rn as usize;
                let rm = rm as usize;
                let ra = ra as usize;
                let rd = rd as usize;
                if is_double {
                    let a = self.fp_d(rn);
                    let b = self.fp_d(rm);
                    let acc = self.fp_d(ra);
                    let val = if sub { (-a).mul_add(b, acc) } else { a.mul_add(b, acc) };
                    self.set_fp_d(rd, if neg { -val } else { val });
                } else {
                    let a = self.fp_s(rn);
                    let b = self.fp_s(rm);
                    let acc = self.fp_s(ra);
                    let val = if sub { (-a).mul_add(b, acc) } else { a.mul_add(b, acc) };
                    self.set_fp_s(rd, if neg { -val } else { val });
                }
                Ok(false)
            }
            DecodedOp::FpCsel {
                rd,
                rn,
                rm,
                cond,
                is_double,
            } => {
                let src = if self.cond_true(cond as u32) {
                    rn as usize
                } else {
                    rm as usize
                };
                if is_double != 0 {
                    let val = self.fp_d(src);
                    self.set_fp_d(rd as usize, val);
                } else {
                    let val = self.fp_s(src);
                    self.set_fp_s(rd as usize, val);
                }
                Ok(false)
            }
            DecodedOp::FpCmp {
                rn,
                rm,
                is_double,
                zero,
            } => {
                let rn = rn as usize;
                let rm = rm as usize;
                let (ord, eq, less) = if is_double != 0 {
                    let a = self.fp_d(rn);
                    let b = if zero != 0 { 0.0 } else { self.fp_d(rm) };
                    (a.partial_cmp(&b), a == b, a < b)
                } else {
                    let a = self.fp_s(rn);
                    let b = if zero != 0 { 0.0 } else { self.fp_s(rm) };
                    (a.partial_cmp(&b), a == b, a < b)
                };
                if ord.is_none() {
                    self.nzcv = NZCV_C | NZCV_V;
                } else if eq {
                    self.nzcv = NZCV_Z | NZCV_C;
                } else if less {
                    self.nzcv = NZCV_N;
                } else {
                    self.nzcv = NZCV_C;
                }
                Ok(false)
            }
            DecodedOp::FpGp {
                rd,
                rn,
                opcode,
                flags,
            } => {
                let gp64 = flags & 1 != 0;
                let is_double = flags & 2 != 0;
                let rd = rd as usize;
                let rn = rn as usize;
                let gp_in = if gp64 {
                    self.get_reg(rn, true)
                } else {
                    self.get_reg(rn, false)
                };
                match opcode {
                    0x02 | 0x03 => {
                        let signed = opcode == 0x02;
                        if signed {
                            let v = if gp64 {
                                gp_in as i64
                            } else {
                                gp_in as u32 as i32 as i64
                            };
                            if is_double {
                                self.set_fp_d(rd, v as f64);
                            } else {
                                self.set_fp_s(rd, v as f32);
                            }
                        } else {
                            let v = if gp64 { gp_in } else { gp_in & 0xFFFF_FFFF };
                            if is_double {
                                self.set_fp_d(rd, v as f64);
                            } else {
                                self.set_fp_s(rd, v as f32);
                            }
                        }
                    }
                    0x00 | 0x01 | 0x04 | 0x05 | 0x08 | 0x09 | 0x10 | 0x11 | 0x18 | 0x19 => {
                        let x = if is_double {
                            self.fp_d(rn)
                        } else {
                            self.fp_s(rn) as f64
                        };
                        let rounded = match opcode {
                            0x00 | 0x01 => x.round_ties_even(),
                            0x04 | 0x05 => x.round(),
                            0x08 | 0x09 => x.ceil(),
                            0x10 | 0x11 => x.floor(),
                            _ => x.trunc(),
                        };
                        let signed = matches!(opcode, 0x00 | 0x04 | 0x08 | 0x10 | 0x18);
                        if signed {
                            self.set_dst(rd, gp64, rounded as i64 as u64);
                        } else {
                            self.set_dst(rd, gp64, rounded as u64);
                        }
                    }
                    0x06 => {
                        let bits = if is_double {
                            self.v[rn] as u64
                        } else {
                            self.v[rn] as u32 as u64
                        };
                        self.set_dst(rd, gp64, bits);
                    }
                    0x07 => {
                        if is_double {
                            self.v[rd] = if gp64 {
                                gp_in as u128
                            } else {
                                (gp_in & 0xFFFF_FFFF) as u128
                            };
                        } else {
                            self.v[rd] = (gp_in & 0xFFFF_FFFF) as u128;
                        }
                    }
                    _ => return Err(format!("unsupported FP/GP conversion opcode {opcode:#x}")),
                }
                Ok(false)
            }
            DecodedOp::VecMul {
                rd,
                rn,
                rm,
                size,
                q,
            } => {
                let a = self.v[rn as usize];
                let b = self.v[rm as usize];
                let bits = 8u32 << size;
                let lanes: usize = match (size, q) {
                    (0, false) => 8,
                    (0, true) => 16,
                    (1, false) => 4,
                    (1, true) => 8,
                    (2, false) => 2,
                    _ => 4,
                };
                let mask: u128 = (1u128 << bits) - 1;
                let mut res: u128 = 0;
                for l in 0..lanes {
                    let sh = l * bits as usize;
                    let av = (a >> sh) & mask;
                    let bv = (b >> sh) & mask;
                    res |= (av.wrapping_mul(bv) & mask) << sh;
                }
                self.v[rd as usize] = res;
                Ok(false)
            }
            DecodedOp::VecExt { rd, rn, rm, imm, q } => {
                let n = if q { 16 } else { 8 };
                let a = self.v[rn as usize].to_le_bytes();
                let b = self.v[rm as usize].to_le_bytes();
                let mut buf = [0u8; 32];
                buf[..n].copy_from_slice(&a[..n]);
                buf[n..2 * n].copy_from_slice(&b[..n]);
                let start = imm as usize;
                let mut out = [0u8; 16];
                out[..n].copy_from_slice(&buf[start..start + n]);
                self.v[rd as usize] = u128::from_le_bytes(out);
                Ok(false)
            }
            DecodedOp::VecDupGen {
                rd,
                rn,
                lane_bytes,
                q,
            } => {
                let raw = self.regs[rn as usize];
                let src = if lane_bytes == 8 {
                    raw
                } else {
                    raw & 0xFFFF_FFFF
                };
                let bits = (lane_bytes * 8) as u32;
                let mask: u128 = (1u128 << bits) - 1;
                let v = (src as u128) & mask;
                let total: usize = if q { 16 } else { 8 };
                let mut res: u128 = 0;
                let mut off = 0usize;
                while off < total {
                    res |= v << (off * 8);
                    off += lane_bytes as usize;
                }
                self.v[rd as usize] = res;
                Ok(false)
            }
            DecodedOp::VecPerm {
                rd,
                rn,
                rm,
                kind,
                size,
                q,
            } => {
                let a = self.v[rn as usize];
                let b = self.v[rm as usize];
                let bits = 8u32 << size;
                let lanes: usize = match (size, q) {
                    (0, false) => 8,
                    (0, true) => 16,
                    (1, false) => 4,
                    (1, true) => 8,
                    (2, false) => 2,
                    _ => 4,
                };
                let half = lanes / 2;
                let mask: u128 = (1u128 << bits) - 1;
                let get = |v: u128, idx: usize| -> u128 { (v >> (idx * bits as usize)) & mask };
                let mut res: u128 = 0;
                match kind {
                    // ZIP1/ZIP2: interleave halves; ZIP2 starts half-way into
                    // each source.
                    0 | 1 => {
                        let base = if kind == 1 { half } else { 0 };
                        for j in 0..half {
                            res |= get(a, base + j) << ((2 * j) * bits as usize);
                            res |= get(b, base + j) << ((2 * j + 1) * bits as usize);
                        }
                    }
                    // UZP1/UZP2: de-interleave even/odd elements of each
                    // source into the lower/upper contiguous halves.
                    _ => {
                        let odd = if kind == 3 { 1 } else { 0 };
                        for j in 0..half {
                            res |= get(a, 2 * j + odd) << (j * bits as usize);
                            res |= get(b, 2 * j + odd) << ((half + j) * bits as usize);
                        }
                    }
                }
                self.v[rd as usize] = res;
                Ok(false)
            }
            DecodedOp::VecCmp {
                rd,
                rn,
                rm,
                kind,
                size,
                q,
            } => {
                let a = self.v[rn as usize];
                let b = self.v[rm as usize];
                let bits = 8u32 << size;
                let lanes: usize = match (size, q) {
                    (0, false) => 8,
                    (0, true) => 16,
                    (1, false) => 4,
                    (1, true) => 8,
                    (2, false) => 2,
                    _ => 4,
                };
                let mask: u128 = (1u128 << bits) - 1;
                let mut res: u128 = 0;
                for l in 0..lanes {
                    let sh = l * bits as usize;
                    let av = ((a >> sh) & mask) as u64;
                    let bv = ((b >> sh) & mask) as u64;
                    let (sa, sb) = match size {
                        0 => ((av as i8) as i64, (bv as i8) as i64),
                        1 => ((av as i16) as i64, (bv as i16) as i64),
                        2 => ((av as i32) as i64, (bv as i32) as i64),
                        _ => (av as i64, bv as i64),
                    };
                    let yes = match kind {
                        0 => sa > sb,
                        1 => sa >= sb,
                        2 => av == bv,
                        3 => av > bv,
                        4 => av >= bv,
                        _ => (av & bv) != 0, // CMTST
                    };
                    if yes {
                        res |= mask << sh;
                    }
                }
                self.v[rd as usize] = res;
                Ok(false)
            }
            DecodedOp::VecLogical {
                rd,
                rn,
                rm,
                op,
                flags,
            } => {
                vec_logical_exec(
                    &mut self.v,
                    rd as usize,
                    rn as usize,
                    rm as usize,
                    op,
                    flags,
                )?;
                Ok(false)
            }
            DecodedOp::VecShiftLong {
                rd,
                rn,
                src_bits,
                shift,
                flags,
            } => {
                vec_shift_long_exec(
                    &mut self.v,
                    rd as usize,
                    rn as usize,
                    src_bits,
                    shift,
                    flags & 1 != 0,
                )?;
                Ok(false)
            }
            DecodedOp::VecScalarCvt { rd, rn, op, flags } => {
                vec_scalar_cvt_exec(&mut self.v, rd as usize, rn as usize, op, flags);
                Ok(false)
            }
            DecodedOp::Fp(word) => {
                let fall = self.mem.addr(next_off as usize);
                self.pc = fall;
                if !self.exec_fp_simd(word)? {
                    return Err(format!(
                        "unsupported instruction {word:#010x} at pc={:#x}",
                        self.pc - 4
                    ));
                }
                Ok(self.pc != fall)
            }
            DecodedOp::Raw(word) => {
                // The raw executor may be a branch (e.g. a direct branch
                // whose target was out of range at decode time) or touch pc
                // via a system instruction; report whether control flowed.
                let fall = self.mem.addr(next_off as usize);
                self.pc = fall;
                self.exec(word)?;
                Ok(self.pc != fall)
            }
            _ => unreachable!("non-FP op passed to exec_decoded_fp"),
        }
    }

    /// GP-only host call (no q register marshalling/return capture).
    fn call_host_gp(&mut self, addr: u64, argc: u8) {
        let n = (argc as usize).min(9);
        if n <= 3 {
            let mut vars = [0u64; 3];
            for i in 0..n {
                let mut v = self.regs[i];
                if self.mem.off(v).is_some() {
                    v = crate::objc::translate_for_host(self, v);
                }
                vars[i] = v;
            }
            let [a0, a1, a2] = vars;
            #[cfg(all(target_arch = "aarch64", target_os = "ios"))]
            let x0 = unsafe {
                match n {
                    0 => shelled_host_call_gp0(addr),
                    1 => shelled_host_call_gp1(addr, a0),
                    2 => shelled_host_call_gp2(addr, a0, a1),
                    _ => shelled_host_call_gp3(addr, a0, a1, a2),
                }
            };
            #[cfg(not(all(target_arch = "aarch64", target_os = "ios")))]
            let x0 = {
                let f: unsafe extern "C" fn(u64, u64, u64) -> u64 =
                    unsafe { std::mem::transmute(addr as usize) };
                unsafe { f(a0, a1, a2) }
            };
            self.regs[0] = x0;
            return;
        }
        let mut needs_translate = false;
        for i in 0..n {
            if self.mem.off(self.regs[i]).is_some() {
                needs_translate = true;
                break;
            }
        }
        if !needs_translate {
            #[cfg(all(target_arch = "aarch64", target_os = "ios"))]
            {
                let x0 = unsafe { shelled_host_call_gp(addr, self.regs.as_ptr()) };
                self.regs[0] = x0;
                return;
            }
            #[cfg(not(all(target_arch = "aarch64", target_os = "ios")))]
            {
                type NativeFn = unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, u64, u64) -> u64;
                let f: NativeFn = unsafe { std::mem::transmute(addr as usize) };
                let x0 = unsafe {
                    f(
                        self.regs[0],
                        self.regs[1],
                        self.regs[2],
                        self.regs[3],
                        self.regs[4],
                        self.regs[5],
                        self.regs[6],
                        self.regs[7],
                    )
                };
                self.regs[0] = x0;
                return;
            }
        }
        let mut xargs = [0u64; 9];
        for i in 0..n {
            let mut v = self.regs[i];
            if self.mem.off(v).is_some() {
                v = crate::objc::translate_for_host(self, v);
            }
            xargs[i] = v;
        }
        #[cfg(all(target_arch = "aarch64", target_os = "ios"))]
        let x0 = unsafe { shelled_host_call_gp(addr, xargs.as_ptr()) };
        #[cfg(not(all(target_arch = "aarch64", target_os = "ios")))]
        let x0 = {
            type NativeFn = unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, u64, u64) -> u64;
            let f: NativeFn = unsafe { std::mem::transmute(addr as usize) };
            unsafe {
                f(
                    xargs[0], xargs[1], xargs[2], xargs[3], xargs[4], xargs[5], xargs[6], xargs[7],
                )
            }
        };
        self.regs[0] = x0;
    }

    #[inline(never)]
    fn handle_rust_libc(&mut self, name: &str) -> StepResult {
        // BridgeTable::register normalizes leading underscores once.
        let key = name;
        match key {
            "tlv_bootstrap" => {
                // Guest `__thread_vars` descriptors call their thunk with
                // x0 = descriptor address. Return this thread's initialized
                // guest TLS variable address (descriptor + 16 is the offset
                // into the image's TLS block).
                let desc = self.regs[0];
                let desc_off = self.mem.off(desc).ok_or_else(|| {
                    format!("tlv_bootstrap: descriptor {desc:#x} is not guest memory")
                })?;
                if desc_off
                    .checked_add(24)
                    .map_or(true, |e| e > self.mem.len())
                {
                    return Err("tlv_bootstrap: descriptor out of range".to_string());
                }
                let offset = self.mem.read_u64(desc_off + 16)?;
                let region_idx = self
                    .guest_tls_regions
                    .iter()
                    .position(|r| desc >= r.desc_lo && desc < r.desc_hi)
                    .ok_or_else(|| format!("tlv_bootstrap: unregistered descriptor {desc:#x}"))?;
                let tid = host_thread_id();
                let cache_key = (tid, region_idx as u32);
                let block = if let Some(&b) = self.tls_blocks.get(&cache_key) {
                    b
                } else {
                    let (size, template_addr, template_len) = {
                        let r = &self.guest_tls_regions[region_idx];
                        (r.size.max(16), r.template_addr, r.template_len)
                    };
                    let b = self.guest_alloc(size, 16)?;
                    let boff = self
                        .mem
                        .off(b)
                        .ok_or_else(|| "tlv_bootstrap: bad alloc".to_string())?;
                    self.mem.bytes_mut()[boff..boff + size].fill(0);
                    let n = template_len.min(size);
                    if n > 0 {
                        if let Some(toff) = self.mem.off(template_addr) {
                            if toff + n <= self.mem.len() {
                                let bytes = self.mem.read(toff, n)?.to_vec();
                                self.mem.bytes_mut()[boff..boff + n].copy_from_slice(&bytes);
                            }
                        }
                    }
                    self.tls_blocks.insert(cache_key, b);
                    b
                };
                self.regs[0] = block.wrapping_add(offset);
            }
            "shelled_log" => {
                let s = self.mem.read_cstr(self.regs[0])?;
                self.log_line(&s);
            }
            "malloc" => {
                let size = self.regs[0] as usize;
                self.regs[0] = self.guest_alloc(size, 16)?;
            }
            "calloc" => {
                let total = (self.regs[0] as usize)
                    .checked_mul(self.regs[1] as usize)
                    .ok_or("calloc overflow")?;
                self.regs[0] = self.guest_alloc_zeroed(total.max(1), 16)?;
            }
            "realloc" => {
                let old = self.regs[0];
                let new_size = self.regs[1] as usize;
                if old != 0 && self.mem.off(old).is_none() {
                    let np = unsafe {
                        host_libc_realloc(old as *mut core::ffi::c_void, new_size.max(1))
                    };
                    self.regs[0] = np as u64;
                } else {
                    self.regs[0] = self.guest_realloc(old, new_size)?;
                }
            }
            "free" => {
                let ptr = self.regs[0];
                if ptr != 0 {
                    if self.mem.off(ptr).is_some() {
                        self.guest_free(ptr);
                    } else {
                        unsafe { host_libc_free(ptr as *mut core::ffi::c_void) };
                    }
                }
                self.regs[0] = 0;
            }
            "memcpy" | "memmove" | "memcpy_chk" | "memmove_chk" => {
                let dst = self.regs[0];
                let src = self.regs[1];
                let n = self.regs[2] as usize;
                self.copy_mem(dst, src, n)?;
                self.regs[0] = dst;
            }
            "memset" | "memset_chk" => {
                let dst = self.regs[0];
                let val = self.regs[1] as u8;
                let n = self.regs[2] as usize;
                if n > 0 {
                    if let Some(off) = self.mem.off(dst) {
                        self.mem.check_range(off, n)?;
                        self.mem.bytes_mut()[off..off + n].fill(val);
                        self.mem.note_write_range(off, n);
                    } else {
                        Self::check_host_addr(dst)?;
                        verify_host_range(dst, n)?;
                        unsafe {
                            std::ptr::write_bytes(dst as *mut u8, val, n);
                        }
                    }
                }
                self.regs[0] = dst;
            }
            "memcmp" => {
                let a_addr = self.regs[0];
                let b_addr = self.regs[1];
                let n = self.regs[2] as usize;
                let mut r = 0i64;
                if n > 0 {
                    match (self.mem.off(a_addr), self.mem.off(b_addr)) {
                        (Some(ao), Some(bo)) => {
                            self.mem.check_range(ao, n)?;
                            self.mem.check_range(bo, n)?;
                            let bytes = self.mem.bytes();
                            let a = &bytes[ao..ao + n];
                            let b = &bytes[bo..bo + n];
                            for i in 0..n {
                                if a[i] != b[i] {
                                    r = a[i] as i64 - b[i] as i64;
                                    break;
                                }
                            }
                        }
                        (None, None) => {
                            Self::check_host_addr(a_addr)?;
                            Self::check_host_addr(b_addr)?;
                            verify_host_range(a_addr, n)?;
                            verify_host_range(b_addr, n)?;
                            unsafe {
                                let a = std::slice::from_raw_parts(a_addr as *const u8, n);
                                let b = std::slice::from_raw_parts(b_addr as *const u8, n);
                                for i in 0..n {
                                    if a[i] != b[i] {
                                        r = a[i] as i64 - b[i] as i64;
                                        break;
                                    }
                                }
                            }
                        }
                        _ => {
                            for i in 0..n {
                                let x = self.ld(a_addr + i as u64, 1)? as u8;
                                let y = self.ld(b_addr + i as u64, 1)? as u8;
                                if x != y {
                                    r = x as i64 - y as i64;
                                    break;
                                }
                            }
                        }
                    }
                }
                self.regs[0] = r as u64;
            }
            "memchr" => {
                let base = self.regs[0];
                let n = self.regs[2] as usize;
                let needle = self.regs[1] as u8;
                let pos = if let Some(off) = self.mem.off(base) {
                    self.mem.check_range(off, n)?;
                    self.mem.bytes()[off..off + n]
                        .iter()
                        .position(|&b| b == needle)
                } else {
                    Self::check_host_addr(base)?;
                    verify_host_range(base, n)?;
                    unsafe {
                        std::slice::from_raw_parts(base as *const u8, n)
                            .iter()
                            .position(|&b| b == needle)
                    }
                };
                self.regs[0] = match pos {
                    Some(p) => base + p as u64,
                    None => 0,
                };
            }
            "strlen" => {
                self.regs[0] = self.cstr_len_any(self.regs[0])? as u64;
            }
            "strcmp" | "strncmp" => {
                let a_addr = self.regs[0];
                let b_addr = self.regs[1];
                let limit = if key == "strncmp" {
                    self.regs[2] as usize
                } else {
                    usize::MAX
                };
                let cmp = match (self.mem.off(a_addr), self.mem.off(b_addr)) {
                    (Some(ao), Some(bo)) => {
                        let bytes = self.mem.bytes();
                        let a = &bytes[ao..];
                        let b = &bytes[bo..];
                        let mut i = 0usize;
                        loop {
                            if i >= limit {
                                break 0i32;
                            }
                            let av = a.get(i).copied().unwrap_or(0);
                            let bv = b.get(i).copied().unwrap_or(0);
                            if av != bv {
                                break av as i32 - bv as i32;
                            }
                            if av == 0 {
                                break 0;
                            }
                            i += 1;
                        }
                    }
                    _ => {
                        let a = self.read_cstr_any(a_addr)?;
                        let b = self.read_cstr_any(b_addr)?;
                        if key == "strncmp" {
                            let n = limit;
                            let ab = a.as_bytes();
                            let bb = b.as_bytes();
                            let mut i = 0usize;
                            let mut out = 0i32;
                            while i < n {
                                let av = ab.get(i).copied().unwrap_or(0);
                                let bv = bb.get(i).copied().unwrap_or(0);
                                if av != bv {
                                    out = av as i32 - bv as i32;
                                    break;
                                }
                                if av == 0 {
                                    break;
                                }
                                i += 1;
                            }
                            out
                        } else {
                            match a.cmp(&b) {
                                std::cmp::Ordering::Less => -1,
                                std::cmp::Ordering::Equal => 0,
                                std::cmp::Ordering::Greater => 1,
                            }
                        }
                    }
                };
                self.regs[0] = if cmp < 0 {
                    (-1i64) as u64
                } else if cmp > 0 {
                    1
                } else {
                    0
                };
            }
            "strcpy" | "strncpy" => {
                let dst = self.regs[0];
                let src = self.read_cstr_any(self.regs[1])?;
                let max = if key == "strncpy" {
                    self.regs[2] as usize
                } else {
                    usize::MAX
                };
                let mut bytes = src.into_bytes();
                bytes.push(0);
                bytes.truncate(max);
                self.st_bytes(dst, &bytes)?;
                self.regs[0] = dst;
            }
            "strcat" | "strncat" => {
                let dst = self.regs[0];
                let cur = self.read_cstr_any(dst)?;
                let dlen = cur.len();
                let mut add = self.read_cstr_any(self.regs[1])?.into_bytes();
                if key == "strncat" {
                    add.truncate(self.regs[2] as usize);
                }
                add.push(0);
                self.st_bytes(dst + dlen as u64, &add)?;
                self.regs[0] = dst;
            }
            "strdup" => {
                let s = self.read_cstr_any(self.regs[0])?.into_bytes();
                let p = self.guest_alloc(s.len() + 1, 16)?;
                let mut bytes = s;
                bytes.push(0);
                self.mem.write_bytes_at(p, &bytes)?;
                self.regs[0] = p;
            }
            "qsort" => {
                let base = self.regs[0];
                let nmemb = self.regs[1] as usize;
                let size = self.regs[2] as usize;
                let cmp = self.regs[3];
                if nmemb > 1 && size > 0 {
                    if self.mem.off(cmp).is_none() {
                        return Err("qsort comparator must be a guest function".to_string());
                    }
                    let total = nmemb.checked_mul(size).ok_or("qsort size overflow")?;
                    let guest_off = self.mem.off(base);
                    let mut data = vec![0u8; total];
                    if let Some(off) = guest_off {
                        self.mem.check_range(off, total)?;
                        data.copy_from_slice(&self.mem.bytes()[off..off + total]);
                    } else {
                        Self::check_host_addr(base)?;
                        verify_host_range(base, total)?;
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                base as *const u8,
                                data.as_mut_ptr(),
                                total,
                            );
                        }
                    }
                    let mut order: Vec<usize> = (0..nmemb).collect();
                    // Heapsort using the guest comparator so qsort works
                    // without passing a guest function pointer to host libc.
                    let mut start = nmemb / 2;
                    let mut end = nmemb;
                    let elem_addr = |idx: usize| -> u64 { base.wrapping_add((idx * size) as u64) };
                    while end > 1 {
                        if start > 0 {
                            start -= 1;
                        } else {
                            end -= 1;
                            order.swap(0, end);
                        }
                        let mut root = start;
                        loop {
                            let child = root * 2 + 1;
                            if child >= end {
                                break;
                            }
                            let mut swap = root;
                            let mut c = self.invoke_guest_full(
                                cmp,
                                &[elem_addr(order[swap]), elem_addr(order[child])],
                                &[],
                            )?;
                            if (c.x0 as u32 as i32) < 0 {
                                swap = child;
                            }
                            if child + 1 < end {
                                c = self.invoke_guest_full(
                                    cmp,
                                    &[elem_addr(order[swap]), elem_addr(order[child + 1])],
                                    &[],
                                )?;
                                if (c.x0 as u32 as i32) < 0 {
                                    swap = child + 1;
                                }
                            }
                            if swap == root {
                                break;
                            }
                            order.swap(root, swap);
                            root = swap;
                        }
                    }
                    let mut sorted = vec![0u8; total];
                    for (new_i, &old_i) in order.iter().enumerate() {
                        sorted[new_i * size..(new_i + 1) * size]
                            .copy_from_slice(&data[old_i * size..(old_i + 1) * size]);
                    }
                    if let Some(off) = guest_off {
                        self.mem.bytes_mut()[off..off + total].copy_from_slice(&sorted);
                    } else {
                        unsafe {
                            std::ptr::copy_nonoverlapping(sorted.as_ptr(), base as *mut u8, total);
                        }
                    }
                }
                self.regs[0] = base;
            }
            "bsearch" => {
                let key = self.regs[0];
                let base = self.regs[1];
                let nmemb = self.regs[2] as usize;
                let size = self.regs[3] as usize;
                let cmp = self.regs[4];
                let mut result = 0u64;
                if nmemb > 0 && size > 0 {
                    if self.mem.off(cmp).is_none() {
                        return Err("bsearch comparator must be a guest function".to_string());
                    }
                    let mut lo = 0usize;
                    let mut hi = nmemb;
                    while lo < hi {
                        let mid = lo + (hi - lo) / 2;
                        let elem = base.wrapping_add((mid * size) as u64);
                        let c = self.invoke_guest_full(cmp, &[key, elem], &[])?;
                        let v = c.x0 as u32 as i32;
                        if v == 0 {
                            result = elem;
                            break;
                        }
                        if v < 0 {
                            hi = mid;
                        } else {
                            lo = mid + 1;
                        }
                    }
                }
                self.regs[0] = result;
            }
            "printf" | "fprintf" | "puts" | "snprintf" | "vsnprintf" => {
                self.handle_printf(key)?;
            }
            other => {
                return Err(format!("internal: unhandled rust-libc symbol '{other}'"));
            }
        }
        Ok(())
    }

    fn handle_printf(&mut self, kind: &str) -> StepResult {
        let (fmt_addr, first_arg_reg) = match kind {
            "fprintf" => (self.regs[1], 2usize),
            _ => (self.regs[0], 1usize),
        };
        let fmt = self.read_cstr_any(fmt_addr)?;
        if kind == "puts" {
            let mut out = fmt;
            out.push('\n');
            self.log_line(&out);
            self.regs[0] = out.len() as u64;
            return Ok(());
        }
        let mut out = String::new();
        let mut arg_idx = first_arg_reg;
        let mut fp_idx = 0usize;
        let mut stack_idx = 0usize;
        let mut chars = fmt.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch != '%' {
                out.push(ch);
                continue;
            }
            while matches!(chars.peek(), Some(c) if "-+ #0123456789.*".contains(*c)) {
                chars.next();
            }
            while matches!(
                chars.peek(),
                Some('l') | Some('h') | Some('z') | Some('j') | Some('t')
            ) {
                match chars.next() {
                    Some('l') => {
                        if matches!(chars.peek(), Some('l')) {
                            chars.next();
                        }
                    }
                    _ => {}
                }
            }
            let spec = chars.next().unwrap_or('%');
            let is_fp_spec = matches!(spec, 'f' | 'F' | 'g' | 'G' | 'e' | 'E');
            let val = if is_fp_spec {
                0
            } else if arg_idx <= 7 {
                let v = self.regs[arg_idx];
                arg_idx += 1;
                v
            } else {
                let addr = self.sp + (stack_idx as u64) * 8;
                stack_idx += 1;
                self.ld(addr, 8).unwrap_or(0)
            };
            match spec {
                's' => {
                    if val == 0 {
                        out.push_str("(null)");
                    } else {
                        match self.read_cstr_any(val) {
                            Ok(s) => out.push_str(&s),
                            Err(_) => out.push_str("(bad-string)"),
                        }
                    }
                }
                'd' | 'i' => out.push_str(&(val as i64).to_string()),
                'u' => out.push_str(&val.to_string()),
                'x' => out.push_str(&format!("{val:x}")),
                'X' => out.push_str(&format!("{val:X}")),
                'p' => out.push_str(&format!("{val:#x}")),
                'c' => {
                    if let Some(c) = char::from_u32(val as u32) {
                        out.push(c);
                    }
                }
                'f' | 'F' | 'g' | 'G' | 'e' | 'E' => {
                    let d = if fp_idx < 8 {
                        let bits = self.v[fp_idx] as u64;
                        fp_idx += 1;
                        f64::from_bits(bits)
                    } else {
                        f64::from_bits(val)
                    };
                    out.push_str(&format!("{d}"));
                }
                '%' => out.push('%'),
                other => {
                    out.push('%');
                    out.push(other);
                }
            }
        }
        self.log_line(&out);
        self.regs[0] = out.len() as u64;
        Ok(())
    }

    pub fn step(&mut self) -> StepResult {
        let pc_off = self.mem.off(self.pc).ok_or_else(|| {
            format!(
                "fetch from non-guest address {:#x} (jumped to a host pointer \
                 not registered as a bridge/native symbol)",
                self.pc
            )
        })?;
        let insn = self.mem.read_u32(pc_off)?;
        self.pc += 4;
        self.exec(insn)
    }

    /// Execute load/store-exclusive, acquire/release and LSE atomic
    /// instructions. Returns Ok(false) when `i` is not one of these.
    fn try_atomic_exec(&mut self, i: u32) -> Result<bool, String> {
        // CAS / CASA / CASAL / CASL (compare and swap).
        if i & 0x3FA0_7C00 == 0x08A0_7C00 {
            let size_sel = (i >> 30) & 3;
            let size = 1usize << size_sel;
            let rs = ((i >> 16) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rt = (i & 0x1F) as usize;
            let addr = self.get_sp_or_reg(rn, true);
            let old = self.ld(addr, size)?;
            let expected = self.get_reg(rs, size == 8);
            let newv = self.get_reg(rt, size == 8);
            self.set_dst(rs, size == 8, old);
            if old == expected {
                self.st(addr, size, newv)?;
            }
            return Ok(true);
        }
        // Load/store exclusive (single) and load-acquire/store-release.
        if i & 0x3F00_0000 == 0x0800_0000 {
            // Pair forms (bit21=1) or non-standard Rt2 field are skipped.
            if (i >> 21) & 1 != 0 || (i >> 10) & 0x1F != 0x1F {
                return Ok(false);
            }
            let size_sel = (i >> 30) & 3;
            let size = 1usize << size_sel;
            let load = (i >> 22) & 1 != 0;
            let acq_rel = (i >> 23) & 1 != 0;
            let rs = ((i >> 16) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rt = (i & 0x1F) as usize;
            let addr = self.get_sp_or_reg(rn, true);
            if acq_rel {
                if load {
                    let v = self.ld(addr, size)?;
                    self.set_dst(rt, size == 8, v);
                } else {
                    let v = self.get_reg(rt, size == 8);
                    self.st(addr, size, v)?;
                }
                return Ok(true);
            }
            if load {
                let v = self.ld(addr, size)?;
                self.set_dst(rt, size == 8, v);
                self.exclusive = Some((addr, size));
            } else {
                let success = self.exclusive.take() == Some((addr, size));
                if success {
                    let v = self.get_reg(rt, size == 8);
                    self.st(addr, size, v)?;
                    self.set_dst(rs, false, 0);
                } else {
                    self.set_dst(rs, false, 1);
                }
            }
            return Ok(true);
        }
        // LSE atomic memory operations.
        if i & 0x3F20_0000 == 0x3820_0000 {
            let size_sel = (i >> 30) & 3;
            let size = 1usize << size_sel;
            let bits = size * 8;
            let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
            let rs = ((i >> 16) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rt = (i & 0x1F) as usize;
            let opc = (i >> 12) & 0xF;
            let addr = self.get_sp_or_reg(rn, true);
            let old = self.ld(addr, size)? & mask;
            let operand = self.get_reg(rs, size == 8) & mask;
            let signed = |x: u64| sign_extend_bits(x, bits as u32) as i64;
            let new = match opc {
                0b0000 => old.wrapping_add(operand),
                0b0001 => old & !operand,
                0b0010 => old ^ operand,
                0b0011 => old | operand,
                0b0100 => {
                    if signed(old) >= signed(operand) { old } else { operand }
                }
                0b0101 => {
                    if signed(old) <= signed(operand) { old } else { operand }
                }
                0b0110 => old.max(operand),
                0b0111 => old.min(operand),
                0b1000 => operand, // SWP
                _ => return Err(format!("unsupported atomic op {opc:#x} at {i:#010x}")),
            } & mask;
            self.st(addr, size, new)?;
            self.set_dst(rt, size == 8, old);
            return Ok(true);
        }
        Ok(false)
    }

    fn exec(&mut self, i: u32) -> StepResult {
        let sf = i & (1 << 31) != 0;

        // Hints / barriers / pointer-auth hint encodings (NOP, WFE/WFI/SEV,
        // DMB/DSB/ISB, BTI, PACIASP/AUTIASP, ...). Single-threaded execution
        // makes barriers no-ops; PAC signing is skipped for arm64e binaries.
        if i & 0xFFFF_F000 == 0xD503_2000 || i & 0xFFFF_F000 == 0xD503_3000 {
            return Ok(());
        }
        // Pointer authentication data-processing (PACIA/PACIB/AUTIA/.../
        // XPACI/XPACD): treat as no-op so arm64e code runs unauthenticated.
        if i & 0xFFFF_0000 == 0xDAC1_0000 {
            return Ok(());
        }
        // RETAA/RETAB: authenticated return, same control flow as RET.
        if i == 0xD65F_0BFF || i == 0xD65F_0FFF {
            self.pc = self.regs[30];
            return Ok(());
        }
        // BRAA/BRAB/BLRAA/BLRAB: authenticated indirect branch/call; the
        // signature check is skipped and the branch uses Rn.
        if i & 0xFF00_001F == 0xD700_0001 {
            let rn = ((i >> 5) & 0x1F) as usize;
            let target = self.get_reg(rn, true);
            if i & (1 << 21) != 0 {
                self.regs[30] = self.pc;
            }
            self.pc = target;
            return Ok(());
        }
        // MRS / MSR for FPCR and FPSR.
        if i & 0xFFFF_FFE0 == 0xD53B_4400 {
            let rt = (i & 0x1F) as usize;
            self.set_dst(rt, true, self.fpcr as u64);
            return Ok(());
        }
        if i & 0xFFFF_FFE0 == 0xD53B_4420 {
            let rt = (i & 0x1F) as usize;
            self.set_dst(rt, true, self.fpsr as u64);
            return Ok(());
        }
        if i & 0xFFFF_FFE0 == 0xD51B_4400 {
            let rt = (i & 0x1F) as usize;
            self.fpcr = self.get_reg(rt, true) as u32;
            return Ok(());
        }
        if i & 0xFFFF_FFE0 == 0xD51B_4420 {
            let rt = (i & 0x1F) as usize;
            self.fpsr = self.get_reg(rt, true) as u32;
            return Ok(());
        }
        if i & 0xFFF0_0000 == 0xD500_0000 {
            let is_read = i & (1 << 21) != 0;
            let rt = (i & 0x1F) as usize;
            if is_read {
                self.set_dst(rt, sf, 0);
            }
            return Ok(());
        }
        if i & 0xFFE0_001F == 0xD400_0001
            || i & 0xFFE0_001F == 0xD400_0002
            || i & 0xFFE0_001F == 0xD400_0003
        {
            return Err(format!(
                "guest SVC (insn {i:#010x}) cannot be emulated; route the operation \
                 through a bridge/host function instead"
            ));
        }
        if i & 0xFFE0_001F == 0xD420_0000 {
            return Err(format!("guest BRK trap (insn {i:#010x})"));
        }
        if i == 0 {
            return Err(format!(
                "executed zero/uninitialized memory at pc={:#x}",
                self.pc - 4
            ));
        }

        if self.try_atomic_exec(i)? {
            return Ok(());
        }

        // ADR / ADRP
        if i & 0x1F00_0000 == 0x1000_0000 {
            let op = i & (1 << 31) != 0;
            let immlo = ((i >> 29) & 0x3) as i64;
            let immhi = (((i >> 5) & 0x7FFFF) as i64) << 2;
            let imm = (immhi | immlo) << if op { 12 } else { 0 };
            let imm = sign_extend_imm(imm, if op { 33 } else { 21 });
            let base = self.pc - 4;
            let value = if op {
                (base & !0xFFF) + (imm as u64)
            } else {
                (base as i64 + imm) as u64
            };
            let rd = (i & 0x1F) as usize;
            self.set_dst(rd, true, value);
            return Ok(());
        }

        // ADD/SUB immediate
        if i & 0x1F80_0000 == 0x1100_0000 {
            let op_sub = i & (1 << 30) != 0;
            let setflags = i & (1 << 29) != 0;
            let sh = (i >> 22) & 1;
            let imm = (((i >> 10) & 0xFFF) as u64) << (sh * 12);
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let a = self.get_sp_or_reg(rn, sf);
            let result = if op_sub {
                self.sub_with_carry(a, imm, true, sf, setflags)
            } else {
                self.add_with_carry(a, imm, false, sf, setflags)
            };
            if setflags {
                self.set_dst(rd, sf, result);
            } else if rd == 31 {
                self.sp = if sf { result } else { result & 0xFFFF_FFFF };
            } else {
                self.set_dst(rd, sf, result);
            }
            return Ok(());
        }

        // Logical immediate: fixed bits 28-23 = 100100, N is bit 22.
        if (i >> 23) & 0x3F == 0b100100 {
            let opc = (i >> 29) & 0x3;
            let n_bit = i & (1 << 22) != 0;
            let immr = ((i >> 16) & 0x3F) as u32;
            let imms = ((i >> 10) & 0x3F) as u32;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let (mask, _) = decode_bitmask(sf, n_bit, immr, imms)?;
            let a = self.get_reg(rn, sf);
            let result = match opc {
                0b00 => a & mask,
                0b01 => a | mask,
                0b10 => a ^ mask,
                _ => a & mask,
            };
            if opc == 0b11 {
                self.logical_flags(result, sf);
            }
            self.set_dst(rd, sf, result);
            return Ok(());
        }

        // MOV wide
        if (i >> 23) & 0x3F == 0b100101 {
            let opc = (i >> 29) & 0x3;
            let hw = ((i >> 21) & 0x3) as u32;
            let imm16 = ((i >> 5) & 0xFFFF) as u64;
            let rd = (i & 0x1F) as usize;
            let shifted = imm16 << (hw * 16);
            let result = match opc {
                0b00 => !shifted,
                0b10 => shifted,
                0b11 => {
                    let cur = self.get_reg(rd, sf);
                    let keep = !(0xFFFFu64 << (hw * 16));
                    (cur & keep) | shifted
                }
                _ => return Err(format!("unallocated MOV-wide opc at {i:#x}")),
            };
            self.set_dst(rd, sf, result);
            return Ok(());
        }

        // Bitfield SBFM/BFM/UBFM
        if (i >> 23) & 0x3F == 0b100110 {
            let opc = (i >> 29) & 0x3;
            let n_bit = i & (1 << 22) != 0;
            let immr = ((i >> 16) & 0x3F) as u32;
            let imms = ((i >> 10) & 0x3F) as u32;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let bits = if sf { 64 } else { 32 };
            if !sf && n_bit {
                return Err("invalid bitfield N for 32-bit".to_string());
            }
            if !sf && (immr >= 32 || imms >= 32) {
                return Err(format!("invalid 32-bit bitfield immr={immr} imms={imms}"));
            }
            let src = self.get_reg(rn, sf);
            let width_bits = |w: u32| -> u64 {
                if w >= 64 {
                    u64::MAX
                } else {
                    (1u64 << w) - 1
                }
            };
            let mask: u64 = if imms >= immr {
                width_bits(imms - immr + 1)
            } else {
                width_bits(imms + 1) << (bits - immr)
            };
            let rot = if sf {
                src.rotate_right(immr)
            } else {
                (src as u32).rotate_right(immr) as u64
            };
            let result = match opc {
                0b00 => {
                    // SBFM
                    if imms >= immr {
                        let width = imms - immr + 1;
                        sign_extend_bits((src >> immr) & width_bits(width), width)
                    } else {
                        let width = imms + 1;
                        let field = sign_extend_bits(src & width_bits(width), width);
                        (field << (bits - immr)) as u64
                    }
                }
                0b01 => {
                    // BFM
                    let dst = self.get_reg(rd, sf);
                    (dst & !mask) | (rot & mask)
                }
                _ => rot & mask,
            };
            self.set_dst(rd, sf, result);
            return Ok(());
        }

        // EXTR
        if (i >> 23) & 0x3F == 0b100111 && (i >> 21) & 1 == 0 {
            let rm = ((i >> 16) & 0x1F) as usize;
            let imms = ((i >> 10) & 0x3F) as u32;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            if !sf && imms >= 32 {
                return Err(format!("invalid 32-bit EXTR amount {imms} at {i:#010x}"));
            }
            let a = self.get_reg(rn, sf);
            let b = self.get_reg(rm, sf);
            // EXTR shifts Rm right and brings in the high bits of Rn.
            let result = if sf {
                if imms == 0 {
                    b
                } else {
                    (b >> imms) | (a << (64 - imms))
                }
            } else {
                let amt = imms % 32;
                if amt == 0 {
                    b & 0xFFFF_FFFF
                } else {
                    (((b as u32) >> amt) | ((a as u32) << (32 - amt))) as u64
                }
            };
            self.set_dst(rd, sf, result);
            return Ok(());
        }

        // B / BL
        if (i >> 26) == 0b000101 || (i >> 26) == 0b100101 {
            let is_bl = (i >> 26) == 0b100101;
            let imm26 = sign_extend_imm((i & 0x3FF_FFFF) as i64, 26) << 2;
            let target = (self.pc as i64 - 4 + imm26) as u64;
            if self.mem.off(target).is_none() {
                return Err(format!(
                    "branch target {target:#x} outside guest memory at pc={:#x}",
                    self.pc - 4
                ));
            }
            if is_bl {
                self.regs[30] = self.pc;
            }
            self.pc = target;
            return Ok(());
        }
        // B.cond
        if i & 0xFF00_0010 == 0x5400_0000 {
            let imm19 = sign_extend_imm(((i >> 5) & 0x7FFFF) as i64, 19) << 2;
            let cond = (i & 0xF) as u32;
            if self.cond_true(cond) {
                let target = (self.pc as i64 - 4 + imm19) as u64;
                if self.mem.off(target).is_none() {
                    return Err(format!(
                        "branch target {target:#x} outside guest memory at pc={:#x}",
                        self.pc - 4
                    ));
                }
                self.pc = target;
            }
            return Ok(());
        }
        // CBZ / CBNZ
        if i & 0x7F00_0000 == 0x3400_0000 || i & 0x7F00_0000 == 0x3500_0000 {
            let op = i & 0x7F00_0000 == 0x3500_0000;
            let rt = (i & 0x1F) as usize;
            let v = self.get_reg(rt, sf);
            let is_zero = if sf { v == 0 } else { v & 0xFFFF_FFFF == 0 };
            if is_zero != op {
                let imm19 = sign_extend_imm(((i >> 5) & 0x7FFFF) as i64, 19) << 2;
                let target = (self.pc as i64 - 4 + imm19) as u64;
                if self.mem.off(target).is_none() {
                    return Err(format!(
                        "branch target {target:#x} outside guest memory at pc={:#x}",
                        self.pc - 4
                    ));
                }
                self.pc = target;
            }
            return Ok(());
        }
        // TBZ / TBNZ
        if i & 0x7F00_0000 == 0x3600_0000 || i & 0x7F00_0000 == 0x3700_0000 {
            let op = i & 0x7F00_0000 == 0x3700_0000;
            let bit_pos = (((i >> 31) & 1) << 5) | ((i >> 19) & 0x1F);
            // TBZ/TBNZ encode imm14 in bits 18..5, not bits 23..10.
            let imm14 = sign_extend_imm(((i >> 5) & 0x3FFF) as i64, 14) << 2;
            let rt = (i & 0x1F) as usize;
            let is_set = (self.get_reg(rt, true) >> bit_pos) & 1 != 0;
            if is_set == op {
                let target = (self.pc as i64 - 4 + imm14) as u64;
                if self.mem.off(target).is_none() {
                    return Err(format!(
                        "branch target {target:#x} outside guest memory at pc={:#x}",
                        self.pc - 4
                    ));
                }
                self.pc = target;
            }
            return Ok(());
        }
        // BR / BLR / RET
        if i & 0xFFFF_FC1F == 0xD61F_0000
            || i & 0xFFFF_FC1F == 0xD63F_0000
            || i & 0xFFFF_FC1F == 0xD65F_0000
        {
            let rn = ((i >> 5) & 0x1F) as usize;
            let target = self.get_reg(rn, true);
            if i & 0xFFFF_FC1F == 0xD63F_0000 {
                self.regs[30] = self.pc;
            }
            self.pc = target;
            return Ok(());
        }
        if i & 0xFE00_0000 == 0xD600_0000 {
            return Err(format!("unsupported system/branch instruction {i:#010x}"));
        }

        // Load literal
        if i & 0x3F00_0000 == 0x1800_0000 {
            let opc = (i >> 30) & 0x3;
            let imm19 = sign_extend_imm(((i >> 5) & 0x7FFFF) as i64, 19) << 2;
            let rt = (i & 0x1F) as usize;
            let addr = (self.pc as i64 - 4 + imm19) as u64;
            let v = match opc {
                0b00 => self.ld(addr, 4)?,
                0b01 => self.ld(addr, 8)?,
                0b10 => sign_extend(self.ld(addr, 4)?, 4),
                _ => 0,
            };
            if opc != 0b11 {
                self.set_dst(rt, true, v);
            }
            return Ok(());
        }

        // LDP/STP (bit25 distinguishes from DP-reg class), including LDPSW
        if ((i >> 27) & 0x7) == 0b101 && ((i >> 26) & 1) == 0 && ((i >> 25) & 1) == 0 {
            let opc = (i >> 30) & 0x3;
            if opc == 0b11 {
                return Err("unallocated load/store pair opc=11".to_string());
            }
            let mode = (i >> 23) & 0x3;
            let load = i & (1 << 22) != 0;
            let imm7 = sign_extend_imm(((i >> 15) & 0x7F) as i64, 7);
            let rt2 = ((i >> 10) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rt = (i & 0x1F) as usize;
            let size: i64 = if opc == 0b10 { 8 } else { 4 };
            let offset = imm7 * size;
            let base = self.get_sp_or_reg(rn, true);
            let addr = match mode {
                0b01 => base,
                _ => (base as i64 + offset) as u64,
            };
            if opc == 0b01 {
                if !load {
                    return Err("unsupported STGP/LDP opc=01 store".to_string());
                }
                let v1 = sign_extend(self.ld(addr, 4)?, 4);
                let v2 = sign_extend(self.ld(addr.wrapping_add(4), 4)?, 4);
                self.set_reg(rt, true, v1);
                self.set_reg(rt2, true, v2);
            } else if load {
                let v1 = self.ld(addr, size as usize)?;
                let v2 = self.ld(addr + size as u64, size as usize)?;
                self.set_reg(rt, size == 8, v1);
                self.set_reg(rt2, size == 8, v2);
            } else {
                let v1 = self.get_reg(rt, size == 8);
                let v2 = self.get_reg(rt2, size == 8);
                self.st(addr, size as usize, v1)?;
                self.st(addr + size as u64, size as usize, v2)?;
            }
            if mode == 0b01 {
                self.set_reg(rn, true, (base as i64 + offset) as u64);
            } else if mode == 0b11 {
                self.set_reg(rn, true, addr);
            }
            return Ok(());
        }

        // Load/store unsigned immediate
        if i & 0x3F00_0000 == 0x3900_0000 {
            let size_sel = (i >> 30) & 0x3;
            let opc = (i >> 22) & 0x3;
            let imm12 = ((i >> 10) & 0xFFF) as u64;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rt = (i & 0x1F) as usize;
            let addr = self.get_sp_or_reg(rn, true) + (imm12 << size_sel);
            self.exec_ldst(rt, addr, size_sel, opc, sf)?;
            return Ok(());
        }
        // Load/store unscaled / pre/post / register-offset
        if i & 0x3F00_0000 == 0x3800_0000 {
            let size_sel = (i >> 30) & 0x3;
            let opc = (i >> 22) & 0x3;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rt = (i & 0x1F) as usize;
            let base = self.get_sp_or_reg(rn, true);
            if i & (1 << 21) != 0 {
                let rm = ((i >> 16) & 0x1F) as usize;
                let option = (i >> 13) & 0x7;
                let s_shift = (i >> 12) & 1;
                let rm_val = self.get_reg(rm, true);
                let offset_val = extend_value(rm_val, option, (s_shift * size_sel) as u32, true);
                let addr = base + offset_val;
                self.exec_ldst(rt, addr, size_sel, opc, sf)?;
                return Ok(());
            }
            let imm9 = sign_extend_imm(((i >> 12) & 0x1FF) as i64, 9);
            let idx_mode = (i >> 10) & 0x3;
            let addr = match idx_mode {
                0b00 => (base as i64 + imm9) as u64,
                0b01 => base,
                0b11 => (base as i64 + imm9) as u64,
                _ => return Err(format!("unsupported load/store index mode at {i:#010x}")),
            };
            self.exec_ldst(rt, addr, size_sel, opc, sf)?;
            if idx_mode == 0b01 {
                self.set_reg(rn, true, (base as i64 + imm9) as u64);
            } else if idx_mode == 0b11 {
                self.set_reg(rn, true, addr);
            }
            return Ok(());
        }

        // Logical shifted register
        if (i >> 24) & 0x1F == 0b01010 {
            let opc = (i >> 29) & 0x3;
            let shift_type = (i >> 22) & 0x3;
            let neg = i & (1 << 21) != 0;
            let rm = ((i >> 16) & 0x1F) as usize;
            let imm6 = ((i >> 10) & 0x3F) as u32;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            if !sf && imm6 >= 32 {
                return Err(format!("invalid 32-bit shift amount {imm6} at {i:#010x}"));
            }
            let mut b = shift_value(self.get_reg(rm, sf), shift_type, imm6, sf);
            if neg {
                b = !b;
            }
            let a = self.get_reg(rn, sf);
            let result = match opc {
                0b00 => a & b,
                0b01 => a | b,
                0b10 => a ^ b,
                _ => a & b,
            };
            if opc == 0b11 {
                self.logical_flags(result, sf);
            }
            self.set_dst(rd, sf, result);
            return Ok(());
        }

        // Add/subtract shifted or extended register
        if (i >> 24) & 0x1F == 0b01011 {
            let op_sub = i & (1 << 30) != 0;
            let setflags = i & (1 << 29) != 0;
            let rm = ((i >> 16) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let extended = i & (1 << 21) != 0;
            // Only extended-register ADD/SUB treats Rn/Rd=31 as SP.
            let a = if extended {
                self.get_sp_or_reg(rn, sf)
            } else {
                self.get_reg(rn, sf)
            };
            let b = if extended {
                let option = (i >> 13) & 0x7;
                let imm3 = ((i >> 10) & 0x7) as u32;
                let raw = self.get_reg(rm, true);
                extend_value(raw, option, imm3, sf)
            } else {
                let shift_type = (i >> 22) & 0x3;
                if shift_type == 3 {
                    return Err("ROR-shifted ADD/SUB is unallocated".to_string());
                }
                let imm6 = ((i >> 10) & 0x3F) as u32;
                if !sf && imm6 >= 32 {
                    return Err(format!("invalid 32-bit shift amount {imm6} at {i:#010x}"));
                }
                shift_value(self.get_reg(rm, sf), shift_type, imm6, sf)
            };
            let result = if op_sub {
                self.sub_with_carry(a, b, true, sf, setflags)
            } else {
                self.add_with_carry(a, b, false, sf, setflags)
            };
            if setflags {
                self.set_dst(rd, sf, result);
            } else if extended && rd == 31 {
                self.sp = if sf { result } else { result & 0xFFFF_FFFF };
            } else {
                self.set_dst(rd, sf, result);
            }
            return Ok(());
        }

        // ADC/SBC
        if i & 0x1FE0_0000 == 0x1A00_0000 {
            let op_sub = i & (1 << 30) != 0;
            let setflags = i & (1 << 29) != 0;
            let rm = ((i >> 16) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let a = self.get_reg(rn, sf);
            let b = self.get_reg(rm, sf);
            let carry = self.nzcv & NZCV_C != 0;
            let result = if op_sub {
                self.sub_with_carry(a, b, carry, sf, setflags)
            } else {
                self.add_with_carry(a, b, carry, sf, setflags)
            };
            self.set_dst(rd, sf, result);
            return Ok(());
        }

        // Conditional compare
        if i & 0x1FE0_0010 == 0x1A40_0000 || i & 0x1FE0_0010 == 0x1A40_0800 {
            let op_sub = i & (1 << 30) != 0;
            let cond = ((i >> 12) & 0xF) as u32;
            let nzcv_imm = (i & 0xF) as u32;
            let rn = ((i >> 5) & 0x1F) as usize;
            let a = self.get_reg(rn, sf);
            let b = if i & (1 << 11) != 0 {
                ((i >> 16) & 0x1F) as u64
            } else {
                let rm = ((i >> 16) & 0x1F) as usize;
                self.get_reg(rm, sf)
            };
            if self.cond_true(cond) {
                if op_sub {
                    let _ = self.sub_with_carry(a, b, true, sf, true);
                } else {
                    let _ = self.add_with_carry(a, b, false, sf, true);
                }
            } else {
                self.nzcv_unpack(nzcv_imm << 28);
            }
            return Ok(());
        }

        // Conditional select family
        if i & 0x1FE0_0000 == 0x1A80_0000 {
            let op = (i >> 30) & 1;
            let op2 = (i >> 10) & 0x3;
            let cond = ((i >> 12) & 0xF) as u32;
            let rm = ((i >> 16) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let a = self.get_reg(rn, sf);
            let b = self.get_reg(rm, sf);
            let result = if self.cond_true(cond) {
                a
            } else {
                match (op, op2) {
                    (0, 0) => b,
                    (0, 1) => b.wrapping_add(1),
                    (1, 0) => !b,
                    (1, 1) => (!b).wrapping_add(1),
                    _ => return Err(format!("bad conditional select at {i:#010x}")),
                }
            };
            self.set_dst(rd, sf, result);
            return Ok(());
        }

        // Data-processing (2 source)
        if i & 0x7FE0_0000 == 0x1AC0_0000 {
            let rm = ((i >> 16) & 0x1F) as usize;
            let opcode = (i >> 10) & 0x3F;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let a = self.get_reg(rn, sf);
            let b = self.get_reg(rm, sf);
            let result: u64 = match opcode {
                0b000010 => {
                    if b == 0 {
                        0
                    } else if sf {
                        a / b
                    } else {
                        ((a as u32) / (b as u32)) as u64
                    }
                }
                0b000011 => {
                    if sf {
                        if b == 0 {
                            0
                        } else if a == i64::MIN as u64 && b == u64::MAX {
                            a
                        } else {
                            ((a as i64) / (b as i64)) as u64
                        }
                    } else {
                        let aa = a as u32 as i32;
                        let bb = b as u32 as i32;
                        if bb == 0 {
                            0
                        } else if aa == i32::MIN && bb == -1 {
                            aa as u32 as u64
                        } else {
                            (aa / bb) as u32 as u64
                        }
                    }
                }
                0b001000 => shift_value(a, 0, (b & 0x3F) as u32, sf),
                0b001001 => shift_value(a, 1, (b & 0x3F) as u32, sf),
                0b001010 => shift_value(a, 2, (b & 0x3F) as u32, sf),
                0b001011 => shift_value(a, 3, (b & 0x3F) as u32, sf),
                0x10..=0x17 => crc32_exec(opcode as u8, a, b).unwrap(),
                _ => {
                    return Err(format!(
                        "unsupported 2-source opcode {opcode:#b} at pc={:#x}",
                        self.pc - 4
                    ))
                }
            };
            self.set_dst(rd, sf, result);
            return Ok(());
        }

        // Data-processing (1 source)
        if i & 0x7FFF_0000 == 0x5AC0_0000 {
            let opcode = (i >> 10) & 0x3F;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let a = self.get_reg(rn, sf);
            let result: u64 = match opcode {
                0b000000 => {
                    if sf {
                        a.reverse_bits()
                    } else {
                        (a as u32).reverse_bits() as u64
                    }
                }
                0b000001 => {
                    let mut r: u64 = 0;
                    for lane in 0..4 {
                        let chunk = ((a >> (lane * 16)) & 0xFFFF) as u16;
                        r |= (chunk.swap_bytes() as u64) << (lane * 16);
                    }
                    if sf {
                        r
                    } else {
                        r & 0xFFFF_FFFF
                    }
                }
                0b000010 => {
                    if sf {
                        let lo = (a as u32).swap_bytes() as u64;
                        let hi = ((a >> 32) as u32).swap_bytes() as u64;
                        lo | (hi << 32)
                    } else {
                        (a as u32).swap_bytes() as u64
                    }
                }
                0b000011 => {
                    if sf {
                        a.swap_bytes()
                    } else {
                        return Err("REV64 with W register".to_string());
                    }
                }
                0b000100 => {
                    if sf {
                        a.leading_zeros() as u64
                    } else {
                        (a as u32).leading_zeros() as u64
                    }
                }
                0b000101 => {
                    if sf {
                        if a & (1u64 << 63) != 0 {
                            (!a).leading_zeros() as u64 - 1
                        } else {
                            a.leading_zeros() as u64 - 1
                        }
                    } else {
                        let w = a as u32;
                        if w & (1u32 << 31) != 0 {
                            (!w).leading_zeros() as u64 - 1
                        } else {
                            w.leading_zeros() as u64 - 1
                        }
                    }
                }
                _ => {
                    return Err(format!(
                        "unsupported 1-source opcode {opcode:#b} at pc={:#x}",
                        self.pc - 4
                    ))
                }
            };
            self.set_dst(rd, sf, result);
            return Ok(());
        }

        // Data-processing (3 source): op31 in bits 23-21.
        if (i >> 24) & 0x1F == 0b11011 {
            let op31 = ((i >> 21) & 0x7) as u8;
            let o0 = i & (1 << 15) != 0;
            let rm = ((i >> 16) & 0x1F) as usize;
            let ra = ((i >> 10) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let result = self.data3_src_exec(sf, o0, op31, rn, rm, ra)?;
            let wide = sf || matches!(op31, 0b001 | 0b101);
            self.set_dst(rd, wide, result);
            return Ok(());
        }

        // ---- Vector / floating-point subset ----
        if self.exec_fp_simd(i)? {
            return Ok(());
        }

        Err(format!(
            "unsupported instruction {i:#010x} at pc={:#x} \
             (unsupported FP/SIMD/atomics; rebuild the plugin with \
             -mno+sve -mno+neon if applicable, or move the work behind a bridge call)",
            self.pc - 4
        ))
    }

    #[inline(always)]
    fn fp_s(&self, r: usize) -> f32 {
        f32::from_bits(unsafe { *self.v.get_unchecked(r & 31) } as u32)
    }
    #[inline(always)]
    fn fp_d(&self, r: usize) -> f64 {
        f64::from_bits(unsafe { *self.v.get_unchecked(r & 31) } as u64)
    }
    #[inline(always)]
    fn set_fp_s(&mut self, r: usize, val: f32) {
        unsafe {
            *self.v.get_unchecked_mut(r & 31) = val.to_bits() as u128;
        }
    }
    #[inline(always)]
    fn set_fp_d(&mut self, r: usize, val: f64) {
        unsafe {
            *self.v.get_unchecked_mut(r & 31) = val.to_bits() as u128;
        }
    }

    /// Execute the FP/SIMD instructions the interpreter supports. Returns
    /// Ok(true) when the instruction was handled, Ok(false) otherwise.
    fn exec_fp_simd(&mut self, i: u32) -> Result<bool, String> {
        // FP/SIMD load literal (LDR St/Dt/Qt, label).
        if i & 0x3F00_0000 == 0x1C00_0000 {
            let opc = (i >> 30) & 3;
            let imm19 = sign_extend_imm(((i >> 5) & 0x7FFFF) as i64, 19) << 2;
            let rt = (i & 0x1F) as usize;
            let addr = (self.pc as i64 - 4 + imm19) as u64;
            let bytes = match opc {
                0 => 4usize,
                1 => 8,
                2 => 16,
                _ => return Err(format!("unallocated FP load literal at {i:#010x}")),
            };
            let data = self.ld_small(addr, bytes)?;
            self.v[rt] = u128::from_le_bytes(data);
            return Ok(true);
        }

        // Advanced SIMD vector floating-point three-same operations.
        let vec_fp_masked = i & 0xBF20_FC00;
        if matches!(
            vec_fp_masked,
            0x0E20_D400 | 0x2E20_DC00 | 0x2E20_FC00 | 0x0E20_F400 | 0x0E20_C400 | 0x0E20_CC00
        ) {
            let q = (i >> 30) & 1 != 0;
            let es = if (i >> 22) & 1 != 0 { 8usize } else { 4usize };
            let rm = ((i >> 16) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let op_hi = i & (1 << 23) != 0;
            match vec_fp_masked {
                0x0E20_D400 => {
                    if es == 4 {
                        vec_fp_binary(&mut self.v, rd, rn, rm, es, q, |a, b| {
                            let (x, y) = (f32::from_bits(a as u32), f32::from_bits(b as u32));
                            (if op_hi { x - y } else { x + y }).to_bits() as u64
                        });
                    } else {
                        vec_fp_binary(&mut self.v, rd, rn, rm, es, q, |a, b| {
                            let (x, y) = (f64::from_bits(a), f64::from_bits(b));
                            (if op_hi { x - y } else { x + y }).to_bits()
                        });
                    }
                }
                0x2E20_DC00 => {
                    if es == 4 {
                        vec_fp_binary(&mut self.v, rd, rn, rm, es, q, |a, b| {
                            (f32::from_bits(a as u32) * f32::from_bits(b as u32)).to_bits() as u64
                        });
                    } else {
                        vec_fp_binary(&mut self.v, rd, rn, rm, es, q, |a, b| {
                            (f64::from_bits(a) * f64::from_bits(b)).to_bits()
                        });
                    }
                }
                0x2E20_FC00 => {
                    if es == 4 {
                        vec_fp_binary(&mut self.v, rd, rn, rm, es, q, |a, b| {
                            (f32::from_bits(a as u32) / f32::from_bits(b as u32)).to_bits() as u64
                        });
                    } else {
                        vec_fp_binary(&mut self.v, rd, rn, rm, es, q, |a, b| {
                            (f64::from_bits(a) / f64::from_bits(b)).to_bits()
                        });
                    }
                }
                0x0E20_F400 => {
                    if es == 4 {
                        vec_fp_binary(&mut self.v, rd, rn, rm, es, q, |a, b| {
                            let (x, y) = (f32::from_bits(a as u32), f32::from_bits(b as u32));
                            (if op_hi { fp_min32(x, y) } else { fp_max32(x, y) }).to_bits() as u64
                        });
                    } else {
                        vec_fp_binary(&mut self.v, rd, rn, rm, es, q, |a, b| {
                            let (x, y) = (f64::from_bits(a), f64::from_bits(b));
                            (if op_hi { fp_min64(x, y) } else { fp_max64(x, y) }).to_bits()
                        });
                    }
                }
                0x0E20_C400 => {
                    if es == 4 {
                        vec_fp_binary(&mut self.v, rd, rn, rm, es, q, |a, b| {
                            let (x, y) = (f32::from_bits(a as u32), f32::from_bits(b as u32));
                            (if op_hi { fp_minnm32(x, y) } else { fp_maxnm32(x, y) }).to_bits() as u64
                        });
                    } else {
                        vec_fp_binary(&mut self.v, rd, rn, rm, es, q, |a, b| {
                            let (x, y) = (f64::from_bits(a), f64::from_bits(b));
                            (if op_hi { fp_minnm64(x, y) } else { fp_maxnm64(x, y) }).to_bits()
                        });
                    }
                }
                _ => {
                    // FMLA (bit23=0) / FMLS (bit23=1): Vd +=/-= Vn * Vm, fused.
                    if es == 4 {
                        vec_fp_ternary(&mut self.v, rd, rn, rm, es, q, |acc, a, b| {
                            let (x, y, z) = (
                                f32::from_bits(acc as u32),
                                f32::from_bits(a as u32),
                                f32::from_bits(b as u32),
                            );
                            (if op_hi { (-y).mul_add(z, x) } else { y.mul_add(z, x) }).to_bits() as u64
                        });
                    } else {
                        vec_fp_ternary(&mut self.v, rd, rn, rm, es, q, |acc, a, b| {
                            let (x, y, z) = (
                                f64::from_bits(acc),
                                f64::from_bits(a),
                                f64::from_bits(b),
                            );
                            (if op_hi { (-y).mul_add(z, x) } else { y.mul_add(z, x) }).to_bits()
                        });
                    }
                }
            }
            return Ok(true);
        }

        // Advanced SIMD vector FABS / FNEG (two-same, single source).
        if i & 0xBFBF_FC00 == 0x0EA0_F800 || i & 0xBFBF_FC00 == 0x2EA0_F800 {
            let neg = i & 0xBFBF_FC00 == 0x2EA0_F800;
            let q = (i >> 30) & 1 != 0;
            let es = if (i >> 22) & 1 != 0 { 8usize } else { 4usize };
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let total = if q { 16 } else { 8 };
            let lanes = total / es;
            let a = self.v[rn].to_le_bytes();
            let mut out = [0u8; 16];
            for l in 0..lanes {
                let raw = vec_get_lane(&a, l, es);
                let sign = if es == 8 { 1u64 << 63 } else { 1u64 << 31 };
                let val = if neg { raw | sign } else { raw & !sign };
                vec_put_lane(&mut out, l, es, val);
            }
            self.v[rd] = u128::from_le_bytes(out);
            return Ok(true);
        }

        // Advanced SIMD integer MLA / MLS (three-same): Vd +/-= Vn * Vm.
        if vec_fp_masked == 0x0E20_9400 || vec_fp_masked == 0x2E20_9400 {
            let sub = vec_fp_masked == 0x2E20_9400;
            let q = (i >> 30) & 1 != 0;
            let es = 1usize << ((i >> 22) & 3);
            let bits = es * 8;
            let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
            let rm = ((i >> 16) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let total = if q { 16 } else { 8 };
            let lanes = total / es;
            let a = self.v[rn].to_le_bytes();
            let b = self.v[rm].to_le_bytes();
            let acc = self.v[rd].to_le_bytes();
            let mut out = [0u8; 16];
            for l in 0..lanes {
                let va = vec_get_lane(&a, l, es);
                let vb = vec_get_lane(&b, l, es);
                let vc = vec_get_lane(&acc, l, es);
                let prod = va.wrapping_mul(vb) & mask;
                let val = if sub {
                    vc.wrapping_sub(prod) & mask
                } else {
                    vc.wrapping_add(prod) & mask
                };
                vec_put_lane(&mut out, l, es, val);
            }
            self.v[rd] = u128::from_le_bytes(out);
            return Ok(true);
        }

        // Advanced SIMD structure load/store (LD1/ST1 one to four registers,
        // no offset or immediate/register post-index).
        if i & 0xBF00_0000 == 0x0C00_0000 {
            let q = (i >> 30) & 1 != 0;
            let load = (i >> 22) & 1 != 0;
            let post = (i >> 23) & 1 != 0;
            let rm_raw = (i >> 16) & 0x1F;
            let opcode = (i >> 12) & 0xF;
            let (nregs, interleaved) = match opcode {
                0x7 => (1usize, false),
                0xA => (2, false),
                0x6 => (3, false),
                0x2 => (4, false),
                0x8 => (2, true), // LD2/ST2
                0x4 => (3, true), // LD3/ST3
                0x0 => (4, true), // LD4/ST4
                _ => return Ok(false),
            };
            let size = (i >> 10) & 3;
            let elem = 1usize << size;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rt = (i & 0x1F) as usize;
            let reg_bytes = if q { 16usize } else { 8usize };
            let total = nregs * reg_bytes;
            let base = self.get_sp_or_reg(rn, true);
            let addr = base;
            if !interleaved {
                if load {
                    for r in 0..nregs {
                        let data = self.ld_small(addr.wrapping_add((r * reg_bytes) as u64), reg_bytes)?;
                        self.v[(rt + r) & 31] = u128::from_le_bytes(data);
                    }
                } else {
                    for r in 0..nregs {
                        let bytes = self.v[(rt + r) & 31].to_le_bytes();
                        self.st_small(addr.wrapping_add((r * reg_bytes) as u64), &bytes[..reg_bytes])?;
                    }
                }
            } else {
                let elems_per_reg = reg_bytes / elem;
                let mut regs_bytes = [[0u8; 16]; 4];
                if load {
                    for j in 0..elems_per_reg {
                        for r in 0..nregs {
                            let off = ((j * nregs + r) * elem) as u64;
                            let data = self.ld_small(addr.wrapping_add(off), elem)?;
                            regs_bytes[r][j * elem..j * elem + elem].copy_from_slice(&data[..elem]);
                        }
                    }
                    for r in 0..nregs {
                        self.v[(rt + r) & 31] = u128::from_le_bytes(regs_bytes[r]);
                    }
                } else {
                    for r in 0..nregs {
                        regs_bytes[r] = self.v[(rt + r) & 31].to_le_bytes();
                    }
                    for j in 0..elems_per_reg {
                        for r in 0..nregs {
                            let off = ((j * nregs + r) * elem) as u64;
                            self.st_small(
                                addr.wrapping_add(off),
                                &regs_bytes[r][j * elem..j * elem + elem],
                            )?;
                        }
                    }
                }
            }
            if post {
                let inc = if rm_raw == 31 {
                    total as u64
                } else {
                    self.get_reg(rm_raw as usize, true)
                };
                self.set_reg(rn, true, base.wrapping_add(inc));
            }
            return Ok(true);
        }

        // Advanced SIMD vector logical (register), including MOV Vd.16b alias.
        if i & 0x9F00_FC00 == 0x0E00_1C00 {
            let raw_op = ((i >> 21) & 7) as u8;
            let u = (i >> 29) & 1;
            let op = match (u, raw_op) {
                (0, 1) => 0u8,
                (0, 3) => 1,
                (0, 5) => 2,
                (0, 7) => 3,
                (1, 1) => 4,
                _ => return Ok(false),
            };
            vec_logical_exec(
                &mut self.v,
                (i & 0x1F) as usize,
                ((i >> 5) & 0x1F) as usize,
                ((i >> 16) & 0x1F) as usize,
                op,
                ((i >> 30) & 1) as u8,
            )?;
            return Ok(true);
        }
        // Advanced SIMD shift-left-long: SSHLL/USHLL.
        if i & 0xDF80_FC00 == 0x0F00_A400 {
            let imm7 = ((i >> 16) & 0x7F) as u8;
            let (src_bits, base) = if imm7 >= 32 {
                (32u8, 32u8)
            } else if imm7 >= 16 {
                (16u8, 16u8)
            } else if imm7 >= 8 {
                (8u8, 8u8)
            } else {
                return Ok(false);
            };
            vec_shift_long_exec(
                &mut self.v,
                (i & 0x1F) as usize,
                ((i >> 5) & 0x1F) as usize,
                src_bits,
                imm7 - base,
                ((i >> 29) & 1) != 0,
            )?;
            return Ok(true);
        }
        // Advanced SIMD scalar FP conversions (SCVTF/UCVTF/FCVT*).
        if i & 0xDFBF_FC00 == 0x5E21_D800
            || i & 0xDFBF_FC00 == 0x5EA1_B800
            || i & 0xDFBF_FC00 == 0x5E21_C800
            || i & 0xDFBF_FC00 == 0x5E21_A800
            || i & 0xDFBF_FC00 == 0x5EA1_A800
            || i & 0xDFBF_FC00 == 0x5E21_B800
        {
            let fixed = i & 0xDFBF_FC00;
            let op = match fixed {
                0x5E21_D800 => 0u8,
                0x5EA1_B800 => 1,
                0x5E21_C800 => 2,
                0x5E21_A800 => 3,
                0x5EA1_A800 => 4,
                _ => 5,
            };
            let flags = (((i >> 29) & 1) as u8) | ((((i >> 22) & 1) as u8) << 1);
            vec_scalar_cvt_exec(
                &mut self.v,
                (i & 0x1F) as usize,
                ((i >> 5) & 0x1F) as usize,
                op,
                flags,
            );
            return Ok(true);
        }

        // DUP (general): replicate low GP element across the vector.
        if i & 0xBFE0_FC00 == 0x0E00_0C00 {
            let q = (i >> 30) & 1;
            let imm5 = (i >> 16) & 0x1F;
            // Mirror decode_fast_op: only the canonical lane widths are
            // supported; reserved forms fall through to the unsupported
            // error below.
            if matches!(imm5, 1 | 2 | 4 | 8) && !(imm5 == 8 && q == 0) {
                let rn = ((i >> 5) & 0x1F) as usize;
                let rd = (i & 0x1F) as usize;
                // es = 1 << trailing_zeros(imm5); imm5==8 selects the 64-bit
                // (Xn) source form.
                let es = 1usize << imm5.trailing_zeros();
                let src = self.get_reg(rn, es == 8);
                let bits = es * 8;
                let mask = if bits >= 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
                let elem = src & mask;
                let total = if q != 0 { 16 } else { 8 };
                let mut out = [0u8; 16];
                let lanes = total / es;
                for lane in 0..lanes {
                    vec_put_lane(&mut out, lane, es, elem);
                }
                self.v[rd] = u128::from_le_bytes(out);
                return Ok(true);
            }
        }
        // DUP (element): replicate one lane across the vector.
        if i & 0xBFE0_FC00 == 0x0E00_0400 {
            let q = (i >> 30) & 1;
            let imm5 = (i >> 16) & 0x1F;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            if imm5 != 0 {
                let tz = imm5.trailing_zeros();
                let es = 1usize << tz;
                let index = (imm5 >> (tz + 1)) as usize;
                let total = if q != 0 { 16 } else { 8 };
                let lanes = total / es;
                if index < lanes {
                    let a = self.v[rn].to_le_bytes();
                    let val = vec_get_lane(&a, index, es);
                    let mut out = [0u8; 16];
                    for j in 0..lanes {
                        vec_put_lane(&mut out, j, es, val);
                    }
                    self.v[rd] = u128::from_le_bytes(out);
                    return Ok(true);
                }
            }
        }
        // INS/MOV (general): insert a GP register into one vector lane.
        if i & 0xFFE0_FC00 == 0x4E00_1C00 {
            let imm5 = (i >> 16) & 0x1F;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            if imm5 != 0 {
                let tz = imm5.trailing_zeros();
                let es = 1usize << tz;
                let index = (imm5 >> (tz + 1)) as usize;
                let src = self.get_reg(rn, es == 8);
                let bits = es * 8;
                let mask = if bits >= 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
                let mut out = self.v[rd].to_le_bytes();
                if index * es < 16 {
                    vec_put_lane(&mut out, index, es, src & mask);
                    self.v[rd] = u128::from_le_bytes(out);
                    return Ok(true);
                }
            }
        }
        // UMOV/SMOV (general): move a vector lane into a GP register.
        if i & 0xBFE0_FC00 == 0x0E00_3C00 || i & 0xBFE0_FC00 == 0x0E00_2C00 {
            let is_smov = i & 0xBFE0_FC00 == 0x0E00_2C00;
            let q = (i >> 30) & 1;
            let imm5 = (i >> 16) & 0x1F;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            if imm5 != 0 {
                let tz = imm5.trailing_zeros();
                let es = 1usize << tz;
                let index = (imm5 >> (tz + 1)) as usize;
                let a = self.v[rn].to_le_bytes();
                let raw = vec_get_lane(&a, index, es);
                let bits = es * 8;
                let val = if is_smov {
                    let signed = sign_extend_bits(raw, bits as u32);
                    if es == 8 || q != 0 {
                        signed
                    } else {
                        (signed as u32) as u64
                    }
                } else if bits >= 64 {
                    raw
                } else {
                    raw & ((1u64 << bits) - 1)
                };
                self.set_reg(rd, true, val);
                return Ok(true);
            }
        }
        // EXT: extract bytes from concatenation of two vectors.
        if i & 0xBFE0_8400 == 0x2E00_0000 {
            let q = (i >> 30) & 1;
            let imm4 = ((i >> 11) & 0xF) as usize;
            let bytes = if q != 0 { 16 } else { 8 };
            if imm4 < bytes {
                // Reserved encodings (imm4 >= bytes for .8b) fall through to
                // the unsupported-instruction error, matching decode_fast_op.
                let rm = ((i >> 16) & 0x1F) as usize;
                let rn = ((i >> 5) & 0x1F) as usize;
                let rd = (i & 0x1F) as usize;
                // concat = Vn (low) : Vm (high).
                let a = self.v[rn].to_le_bytes();
                let b = self.v[rm].to_le_bytes();
                let mut out = [0u8; 16];
                for j in 0..bytes {
                    let idx = j + imm4;
                    out[j] = if idx < bytes { a[idx] } else { b[idx - bytes] };
                }
                self.v[rd] = u128::from_le_bytes(out);
                return Ok(true);
            }
        }
        // UZP1/UZP2/ZIP1/ZIP2/TRN1/TRN2.
        if i & 0xBF20_0400 == 0x0E00_0000 {
            let q = (i >> 30) & 1;
            let size = (i >> 22) & 3;
            let opcode = (i >> 11) & 0x1F;
            let rm = ((i >> 16) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            if matches!(opcode, 3 | 5 | 7 | 11 | 13 | 15) {
                let es = 1usize << size;
                let total = if q != 0 { 16 } else { 8 };
                let lanes = total / es;
                let a = self.v[rn].to_le_bytes();
                let b = self.v[rm].to_le_bytes();
                let mut out = [0u8; 16];
                let half = lanes / 2;
                match opcode {
                    3 | 11 => {
                        // UZP1 (even) / UZP2 (odd)
                        let odd = if opcode == 11 { 1 } else { 0 };
                        for j in 0..lanes {
                            let val = if j < half {
                                vec_get_lane(&a, 2 * j + odd, es)
                            } else {
                                vec_get_lane(&b, 2 * (j - half) + odd, es)
                            };
                            vec_put_lane(&mut out, j, es, val);
                        }
                    }
                    7 | 15 => {
                        // ZIP1 (lower halves) / ZIP2 (upper halves)
                        let base = if opcode == 15 { half } else { 0 };
                        for k in 0..half {
                            vec_put_lane(&mut out, 2 * k, es, vec_get_lane(&a, base + k, es));
                            vec_put_lane(&mut out, 2 * k + 1, es, vec_get_lane(&b, base + k, es));
                        }
                    }
                    _ => {
                        // TRN1 (even) / TRN2 (odd)
                        let odd = if opcode == 13 { 1 } else { 0 };
                        for k in 0..half {
                            vec_put_lane(&mut out, 2 * k, es, vec_get_lane(&a, 2 * k + odd, es));
                            vec_put_lane(
                                &mut out,
                                2 * k + 1,
                                es,
                                vec_get_lane(&b, 2 * k + odd, es),
                            );
                        }
                    }
                }
                self.v[rd] = u128::from_le_bytes(out);
                return Ok(true);
            }
        }
        // Vector shift immediate: SHL / USHR / SSHR.
        if i & 0x9F80_0400 == 0x0F00_0400 {
            let q = (i >> 30) & 1;
            let u = (i >> 29) & 1;
            let immh = ((i >> 19) & 0xF) as u32;
            let immb = ((i >> 16) & 7) as u32;
            let opcode = (i >> 11) & 0x1F;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let es_bits = match immh {
                0 => 0,
                x if x < 2 => 8,
                x if x < 4 => 16,
                x if x < 8 => 32,
                _ => 64,
            };
            if es_bits != 0 && (opcode == 0x0A || opcode == 0) {
                let combined = (immh << 3) | immb;
                let shift = if opcode == 0x0A {
                    combined.saturating_sub(es_bits)
                } else {
                    (2 * es_bits).saturating_sub(combined)
                };
                let es = (es_bits / 8) as usize;
                let total = if q != 0 { 16 } else { 8 };
                let lanes = total / es;
                let a = self.v[rn].to_le_bytes();
                let mut out = [0u8; 16];
                let mask = if es_bits >= 64 {
                    u64::MAX
                } else {
                    (1u64 << es_bits) - 1
                };
                for j in 0..lanes {
                    let raw = vec_get_lane(&a, j, es);
                    let val = if opcode == 0x0A {
                        raw.wrapping_shl(shift) & mask
                    } else if u != 0 {
                        raw >> shift
                    } else {
                        // SSHR: sign-extend the lane then arithmetic shift.
                        let signed = sign_extend_bits(raw, es_bits) as i64;
                        (signed >> shift) as u64 & mask
                    };
                    vec_put_lane(&mut out, j, es, val);
                }
                self.v[rd] = u128::from_le_bytes(out);
                return Ok(true);
            }
        }
        // Vector integer compares (three-same): CMGT/CMGE/CMHI/CMHS/CMEQ/CMTST.
        let cmp_kind = match i & 0xBF20_FC00 {
            0x0E20_3400 => Some(0u8),
            0x0E20_3C00 => Some(1),
            0x2E20_8C00 => Some(2),
            0x2E20_3400 => Some(3),
            0x2E20_3C00 => Some(4),
            0x0E20_8C00 => Some(5),
            _ => None,
        };
        if let Some(kind) = cmp_kind {
            let q = (i >> 30) & 1 != 0;
            let size = (i >> 22) & 3;
            let es = 1usize << size;
            let bits = es * 8;
            let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
            let rm = ((i >> 16) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let total = if q { 16 } else { 8 };
            let lanes = total / es;
            let a = self.v[rn].to_le_bytes();
            let b = self.v[rm].to_le_bytes();
            let mut out = [0u8; 16];
            for l in 0..lanes {
                let av = vec_get_lane(&a, l, es);
                let bv = vec_get_lane(&b, l, es);
                let (sa, sb) = match size {
                    0 => ((av as u8 as i8) as i64, (bv as u8 as i8) as i64),
                    1 => ((av as u16 as i16) as i64, (bv as u16 as i16) as i64),
                    2 => ((av as u32 as i32) as i64, (bv as u32 as i32) as i64),
                    _ => (av as i64, bv as i64),
                };
                let yes = match kind {
                    0 => sa > sb,
                    1 => sa >= sb,
                    2 => av == bv,
                    3 => av > bv,
                    4 => av >= bv,
                    _ => (av & bv) != 0,
                };
                vec_put_lane(&mut out, l, es, if yes { mask } else { 0 });
            }
            self.v[rd] = u128::from_le_bytes(out);
            return Ok(true);
        }
        // Compare against zero: CMEQ/CMLE/CMGT/CMGE/CMLT (vector, zero).
        let zero_cmp = i & 0xBF20_FC00;
        if matches!(
            zero_cmp,
            0x0E20_9800 | 0x2E20_9800 | 0x0E20_8800 | 0x2E20_8800 | 0x0E20_A800
        ) {
            let q = (i >> 30) & 1 != 0;
            let es = 1usize << ((i >> 22) & 3);
            let bits = es * 8;
            let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let total = if q { 16 } else { 8 };
            let lanes = total / es;
            let a = self.v[rn].to_le_bytes();
            let mut out = [0u8; 16];
            for l in 0..lanes {
                let raw = vec_get_lane(&a, l, es);
                let s = sign_extend_bits(raw, bits as u32) as i64;
                let yes = match zero_cmp {
                    0x0E20_9800 => raw == 0,
                    0x2E20_9800 => s <= 0,
                    0x0E20_8800 => s > 0,
                    0x2E20_8800 => s >= 0,
                    _ => s < 0,
                };
                vec_put_lane(&mut out, l, es, if yes { mask } else { 0 });
            }
            self.v[rd] = u128::from_le_bytes(out);
            return Ok(true);
        }

        // Vector ADD/SUB/MUL (integer lanes).
        if i & 0x9F20_0400 == 0x0E20_0400 {
            let opcode = (i >> 11) & 0x1F;
            if opcode == 0x10 || opcode == 0x13 {
                let q = (i >> 30) & 1;
                let u = (i >> 29) & 1;
                let size = (i >> 22) & 3;
                let rm = ((i >> 16) & 0x1F) as usize;
                let rn = ((i >> 5) & 0x1F) as usize;
                let rd = (i & 0x1F) as usize;
                let es = 1usize << size;
                let total = if q != 0 { 16 } else { 8 };
                let lanes = total / es;
                let a = self.v[rn].to_le_bytes();
                let b = self.v[rm].to_le_bytes();
                let mut out = [0u8; 16];
                let bits = es * 8;
                let mask = if bits >= 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
                for j in 0..lanes {
                    let va = vec_get_lane(&a, j, es);
                    let vb = vec_get_lane(&b, j, es);
                    let val = if opcode == 0x13 {
                        va.wrapping_mul(vb) & mask
                    } else if u != 0 {
                        va.wrapping_sub(vb) & mask
                    } else {
                        va.wrapping_add(vb) & mask
                    };
                    vec_put_lane(&mut out, j, es, val);
                }
                self.v[rd] = u128::from_le_bytes(out);
                return Ok(true);
            }
        }
        // LD1/ST1 single-register structure, no offset.
        if i & 0xBFBF_F000 == 0x0C00_7000 {
            let q = (i >> 30) & 1;
            let load = (i >> 22) & 1 != 0;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rt = (i & 0x1F) as usize;
            let bytes = if q != 0 { 16usize } else { 8usize };
            let addr = self.get_sp_or_reg(rn, true);
            if load {
                let data = self.ld_small(addr, bytes)?;
                let mut out = [0u8; 16];
                out[..bytes].copy_from_slice(&data[..bytes]);
                self.v[rt] = u128::from_le_bytes(out);
            } else {
                let le = self.v[rt].to_le_bytes();
                self.st_small(addr, &le[..bytes])?;
            }
            return Ok(true);
        }

        // SIMD LDR/STR (unsigned immediate).
        if i & 0x3F00_0000 == 0x3D00_0000 {
            let size = (i >> 30) & 3;
            let opc = (i >> 22) & 3;
            let imm12 = ((i >> 10) & 0xFFF) as u64;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rt = (i & 0x1F) as usize;
            if size == 0 && opc >= 2 {
                let addr = self.get_sp_or_reg(rn, true).wrapping_add(imm12 << 4);
                if opc == 2 {
                    let bytes = self.v[rt].to_le_bytes();
                    self.st_small(addr, &bytes)?;
                } else {
                    let bytes = self.ld_small(addr, 16)?;
                    self.v[rt] = u128::from_le_bytes(bytes);
                }
                return Ok(true);
            }
            if opc > 1 {
                return Err(format!(
                    "unsupported SIMD load/store (size={size} opc={opc}) at {i:#010x}"
                ));
            }
            let elem = 1usize << size;
            let addr = self.get_sp_or_reg(rn, true).wrapping_add(imm12 << size);
            if opc == 0 {
                let le = self.v[rt].to_le_bytes();
                self.st_small(addr, &le[..elem])?;
            } else {
                let data = self.ld_small(addr, elem)?;
                self.v[rt] = u128::from_le_bytes(data);
            }
            return Ok(true);
        }

        // SIMD/FP LDR/STR: unscaled immediate, post-index, pre-index,
        // unprivileged, and register-offset forms (LDUR/STUR and friends).
        if i & 0x3F00_0000 == 0x3C00_0000 {
            let size = (i >> 30) & 3;
            let opc = (i >> 22) & 3;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rt = (i & 0x1F) as usize;
            let base = self.get_sp_or_reg(rn, true);
            let (addr, writeback) = if i & (1 << 21) != 0 {
                let rm = ((i >> 16) & 0x1F) as usize;
                let option = (i >> 13) & 0x7;
                let s_shift = (i >> 12) & 1;
                let rm_val = self.get_reg(rm, true);
                let elem_log2 = if size == 0 && opc >= 2 { 4 } else { size };
                let offset = extend_value(rm_val, option, (s_shift * elem_log2) as u32, true);
                (base.wrapping_add(offset), None)
            } else {
                let imm9 = sign_extend_imm(((i >> 12) & 0x1FF) as i64, 9);
                let idx_mode = (i >> 10) & 0x3;
                match idx_mode {
                    0b00 | 0b10 => (base.wrapping_add(imm9 as u64), None),
                    0b01 => (base, Some(base.wrapping_add(imm9 as u64))),
                    _ => {
                        let a = base.wrapping_add(imm9 as u64);
                        (a, Some(a))
                    }
                }
            };
            if size == 0 && opc >= 2 {
                if opc == 2 {
                    let bytes = self.v[rt].to_le_bytes();
                    self.st_small(addr, &bytes)?;
                } else {
                    let bytes = self.ld_small(addr, 16)?;
                    self.v[rt] = u128::from_le_bytes(bytes);
                }
            } else if opc <= 1 {
                let elem = 1usize << size;
                if opc == 0 {
                    let le = self.v[rt].to_le_bytes();
                    self.st_small(addr, &le[..elem])?;
                } else {
                    let data = self.ld_small(addr, elem)?;
                    self.v[rt] = u128::from_le_bytes(data);
                }
            } else {
                return Err(format!(
                    "unsupported SIMD/FP load/store (size={size} opc={opc}) at {i:#010x}"
                ));
            }
            if let Some(nb) = writeback {
                self.set_reg(rn, true, nb);
            }
            return Ok(true);
        }

        // SIMD LDP/STP.
        if ((i >> 27) & 0x7) == 0b101 && ((i >> 26) & 1) == 1 && ((i >> 25) & 1) == 0 {
            let opc = (i >> 30) & 3;
            let elem: usize = match opc {
                0 => 4,
                1 => 8,
                2 => 16,
                _ => return Err(format!("unallocated SIMD load/store pair at {i:#010x}")),
            };
            let mode = (i >> 23) & 3;
            let load = (i >> 22) & 1 != 0;
            let imm7 = sign_extend_imm(((i >> 15) & 0x7F) as i64, 7);
            let rt2 = ((i >> 10) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rt = (i & 0x1F) as usize;
            let offset = imm7 * elem as i64;
            let base = self.get_sp_or_reg(rn, true);
            let addr = match mode {
                0b01 => base,
                _ => (base as i64 + offset) as u64,
            };
            if load {
                let f1 = self.ld_small(addr, elem)?;
                let f2 = self.ld_small(addr + elem as u64, elem)?;
                self.v[rt] = u128::from_le_bytes(f1);
                self.v[rt2] = u128::from_le_bytes(f2);
            } else {
                let b1 = self.v[rt].to_le_bytes();
                self.st_small(addr, &b1[..elem])?;
                let b2 = self.v[rt2].to_le_bytes();
                self.st_small(addr + elem as u64, &b2[..elem])?;
            }
            if mode == 0b01 {
                self.set_reg(rn, true, (base as i64 + offset) as u64);
            } else if mode == 0b11 {
                self.set_reg(rn, true, addr);
            }
            return Ok(true);
        }

        // MOVI vector immediate.
        if i & 0x9FF8_0400 == 0x0F00_0400 {
            let cmode = ((i >> 12) & 0xF) as u8;
            let op = ((i >> 29) & 1) as u8;
            let imm8 = ((((i >> 16) & 7) << 5) | ((i >> 5) & 0x1F)) as u8;
            if matches!(cmode, 0 | 2 | 4 | 6 | 8 | 10 | 14)
                && !(cmode == 14 && op == 1 && imm8 != 0)
            {
                let flags = (((i >> 30) & 1) | (((i >> 29) & 1) << 1)) as u8;
                vec_movi_exec(&mut self.v, (i & 0x1F) as usize, imm8, cmode, flags);
                return Ok(true);
            }
        }

        // FMOV (immediate): expand imm8 to IEEE 754 single/double.
        if i & 0xFFA0_1FE0 == 0x1E20_1000 {
            let is_double = (i >> 22) & 1 != 0;
            let rd = (i & 0x1F) as usize;
            let imm8 = ((i >> 13) & 0xFF) as u8;
            let sign = ((imm8 >> 7) & 1) as u64;
            let b = ((imm8 >> 6) & 1) as u64;
            let c = ((imm8 >> 5) & 1) as u64;
            let d = ((imm8 >> 4) & 1) as u64;
            let frac4 = (imm8 & 0xF) as u64;
            if is_double {
                let exp = ((1 - b) << 10) | (if b != 0 { 0xFFu64 << 2 } else { 0 }) | (c << 1) | d;
                self.v[rd] = ((sign << 63) | (exp << 52) | (frac4 << 48)) as u128;
            } else {
                let exp = ((1 - b) << 7) | (if b != 0 { 0x1Fu64 << 2 } else { 0 }) | (c << 1) | d;
                self.v[rd] = ((sign << 31) | (exp << 23) | (frac4 << 19)) as u32 as u128;
            }
            return Ok(true);
        }

        // Floating-point 1-source (fabs/fneg/fsqrt/fcvt/frint*).
        if i & 0xFFA0_7C00 == 0x1E20_4000 {
            let is_double = (i >> 22) & 1 != 0;
            let opcode = (i >> 15) & 0x3F;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            match opcode {
                0 => {
                    // FMOV register (same type).
                    if is_double {
                        let x = self.fp_d(rn);
                        self.set_fp_d(rd, x);
                    } else {
                        let x = self.fp_s(rn);
                        self.set_fp_s(rd, x);
                    }
                }
                1 => {
                    if is_double {
                        let x = self.fp_d(rn).abs();
                        self.set_fp_d(rd, x);
                    } else {
                        let x = self.fp_s(rn).abs();
                        self.set_fp_s(rd, x);
                    }
                }
                2 => {
                    if is_double {
                        let x = -self.fp_d(rn);
                        self.set_fp_d(rd, x);
                    } else {
                        let x = -self.fp_s(rn);
                        self.set_fp_s(rd, x);
                    }
                }
                3 => {
                    if is_double {
                        let x = self.fp_d(rn).sqrt();
                        self.set_fp_d(rd, x);
                    } else {
                        let x = self.fp_s(rn).sqrt();
                        self.set_fp_s(rd, x);
                    }
                }
                4 => {
                    // FCVT to single: source is double when type bit set.
                    let src = if is_double {
                        self.fp_d(rn) as f32
                    } else {
                        self.fp_s(rn)
                    };
                    self.set_fp_s(rd, src);
                }
                5 => {
                    // FCVT to double: source is single when type bit clear.
                    let src = if is_double {
                        self.fp_d(rn)
                    } else {
                        self.fp_s(rn) as f64
                    };
                    self.set_fp_d(rd, src);
                }
                8 => {
                    if is_double {
                        let x = self.fp_d(rn).round_ties_even();
                        self.set_fp_d(rd, x);
                    } else {
                        let x = self.fp_s(rn).round_ties_even();
                        self.set_fp_s(rd, x);
                    }
                }
                14 | 15 => {
                    let mode = (self.fpcr >> 22) & 3;
                    if is_double {
                        let x = fp_round_with_mode64(self.fp_d(rn), mode);
                        self.set_fp_d(rd, x);
                    } else {
                        let x = fp_round_with_mode32(self.fp_s(rn), mode);
                        self.set_fp_s(rd, x);
                    }
                }
                9 => {
                    if is_double {
                        let x = self.fp_d(rn).ceil();
                        self.set_fp_d(rd, x);
                    } else {
                        let x = self.fp_s(rn).ceil();
                        self.set_fp_s(rd, x);
                    }
                }
                10 => {
                    if is_double {
                        let x = self.fp_d(rn).floor();
                        self.set_fp_d(rd, x);
                    } else {
                        let x = self.fp_s(rn).floor();
                        self.set_fp_s(rd, x);
                    }
                }
                11 => {
                    if is_double {
                        let x = self.fp_d(rn).trunc();
                        self.set_fp_d(rd, x);
                    } else {
                        let x = self.fp_s(rn).trunc();
                        self.set_fp_s(rd, x);
                    }
                }
                12 => {
                    if is_double {
                        let x = self.fp_d(rn).round();
                        self.set_fp_d(rd, x);
                    } else {
                        let x = self.fp_s(rn).round();
                        self.set_fp_s(rd, x);
                    }
                }
                _ => {
                    return Err(format!(
                        "unsupported FP 1-source opcode {opcode} at {i:#010x}"
                    ))
                }
            }
            return Ok(true);
        }

        // Floating-point 2-source (fmul/fdiv/fadd/fsub/fmax/fmin/...).
        if i & 0xFFA0_0C00 == 0x1E20_0800 {
            let is_double = (i >> 22) & 1 != 0;
            let opcode = (i >> 12) & 0xF;
            let rm = ((i >> 16) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            if is_double {
                let a = self.fp_d(rn);
                let b = self.fp_d(rm);
                let r = match opcode {
                    0 => a * b,
                    1 => a / b,
                    2 => a + b,
                    3 => a - b,
                    4 => fp_max64(a, b),
                    5 => fp_min64(a, b),
                    6 => fp_maxnm64(a, b),
                    7 => fp_minnm64(a, b),
                    8 => -(a * b),
                    _ => {
                        return Err(format!(
                            "unsupported FP 2-source opcode {opcode} at {i:#010x}"
                        ))
                    }
                };
                self.set_fp_d(rd, r);
            } else {
                let a = self.fp_s(rn);
                let b = self.fp_s(rm);
                let r = match opcode {
                    0 => a * b,
                    1 => a / b,
                    2 => a + b,
                    3 => a - b,
                    4 => fp_max32(a, b),
                    5 => fp_min32(a, b),
                    6 => fp_maxnm32(a, b),
                    7 => fp_minnm32(a, b),
                    8 => -(a * b),
                    _ => {
                        return Err(format!(
                            "unsupported FP 2-source opcode {opcode} at {i:#010x}"
                        ))
                    }
                };
                self.set_fp_s(rd, r);
            }
            return Ok(true);
        }

        // Floating-point 3-source FMA.
        if (i >> 24) == 0x1F && i & 0x0080_0000 == 0 {
            let is_double = (i >> 22) & 1 != 0;
            let neg = (i >> 21) & 1 != 0;
            let sub = (i >> 15) & 1 != 0;
            let rm = ((i >> 16) & 0x1F) as usize;
            let ra = ((i >> 10) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            if is_double {
                let a = self.fp_d(rn);
                let b = self.fp_d(rm);
                let acc = self.fp_d(ra);
                let val = if sub { (-a).mul_add(b, acc) } else { a.mul_add(b, acc) };
                self.set_fp_d(rd, if neg { -val } else { val });
            } else {
                let a = self.fp_s(rn);
                let b = self.fp_s(rm);
                let acc = self.fp_s(ra);
                let val = if sub { (-a).mul_add(b, acc) } else { a.mul_add(b, acc) };
                self.set_fp_s(rd, if neg { -val } else { val });
            }
            return Ok(true);
        }

        // FCSEL.
        if i & 0xFFA0_0C00 == 0x1E20_0C00 {
            let is_double = (i >> 22) & 1 != 0;
            let cond = (i >> 12) & 0xF;
            let rm = ((i >> 16) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let src = if self.cond_true(cond) { rn } else { rm };
            if is_double {
                let val = self.fp_d(src);
                self.set_fp_d(rd, val);
            } else {
                let val = self.fp_s(src);
                self.set_fp_s(rd, val);
            }
            return Ok(true);
        }

        // FCMP / FCMPE.
        if i & 0xFFA0_FC00 == 0x1E20_2000 {
            let is_double = (i >> 22) & 1 != 0;
            let rm = ((i >> 16) & 0x1F) as usize;
            let rn = ((i >> 5) & 0x1F) as usize;
            let zero = i & 8 != 0;
            let (ord, eq, less) = if is_double {
                let a = self.fp_d(rn);
                let b = if zero { 0.0 } else { self.fp_d(rm) };
                (a.partial_cmp(&b), a == b, a < b)
            } else {
                let a = self.fp_s(rn);
                let b = if zero { 0.0 } else { self.fp_s(rm) };
                (a.partial_cmp(&b), a == b, a < b)
            };
            if ord.is_none() {
                self.nzcv = NZCV_C | NZCV_V;
            } else if eq {
                self.nzcv = NZCV_Z | NZCV_C;
            } else if less {
                self.nzcv = NZCV_N;
            } else {
                self.nzcv = NZCV_C;
            }
            return Ok(true);
        }

        // FP <-> GP conversions and FMOV between GP/FP registers.
        if i & 0x7FA0_FC00 == 0x1E20_0000 {
            let gp64 = (i >> 31) & 1 != 0;
            let is_double = (i >> 22) & 1 != 0;
            let opcode = (i >> 16) & 0x1F;
            let rn = ((i >> 5) & 0x1F) as usize;
            let rd = (i & 0x1F) as usize;
            let gp_in = if gp64 {
                self.get_reg(rn, true)
            } else {
                self.get_reg(rn, false)
            };
            match opcode {
                0x02 | 0x03 => {
                    // SCVTF / UCVTF
                    let v = if opcode == 0x02 {
                        if gp64 {
                            gp_in as i64 as f64
                        } else {
                            gp_in as u32 as i32 as f64
                        }
                    } else if gp64 {
                        gp_in as f64
                    } else {
                        (gp_in & 0xFFFF_FFFF) as f64
                    };
                    if is_double {
                        self.set_fp_d(rd, v);
                    } else {
                        self.set_fp_s(rd, v as f32);
                    }
                }
                0x00 | 0x01 | 0x04 | 0x05 | 0x08 | 0x09 | 0x10 | 0x11 | 0x18 | 0x19 => {
                    // FCVTNS/NU, FCVTAS/AU, FCVTPS/PU, FCVTMS/MU, FCVTZS/ZU
                    let x = if is_double {
                        self.fp_d(rn)
                    } else {
                        self.fp_s(rn) as f64
                    };
                    let rounded = match opcode {
                        0x00 | 0x01 => x.round_ties_even(),
                        0x04 | 0x05 => x.round(),
                        0x08 | 0x09 => x.ceil(),
                        0x10 | 0x11 => x.floor(),
                        _ => x.trunc(),
                    };
                    let signed = matches!(opcode, 0x00 | 0x04 | 0x08 | 0x10 | 0x18);
                    if signed {
                        self.set_dst(rd, gp64, rounded as i64 as u64);
                    } else {
                        self.set_dst(rd, gp64, rounded as u64);
                    }
                }
                0x06 => {
                    // FMOV GP <- FP
                    let bits = if is_double {
                        self.v[rn] as u64
                    } else {
                        self.v[rn] as u32 as u64
                    };
                    self.set_dst(rd, gp64, bits);
                }
                0x07 => {
                    // FMOV FP <- GP
                    if is_double {
                        self.v[rd] = if gp64 {
                            gp_in as u128
                        } else {
                            (gp_in & 0xFFFF_FFFF) as u128
                        };
                    } else {
                        self.v[rd] = (gp_in & 0xFFFF_FFFF) as u128;
                    }
                }
                _ => {
                    return Err(format!(
                        "unsupported FP/GP conversion opcode {opcode:#x} at {i:#010x}"
                    ))
                }
            }
            return Ok(true);
        }

        Ok(false)
    }

    /// Extremely hot guest LDR/STR fast path for all sizes and opcodes,
    /// inlined into the decoder so ordinary loads/stores do not pay a
    /// separate function call.
    #[inline(always)]
    fn try_fast_ldst64(&mut self, rt: usize, addr: u64, size_sel: u32, opc: u32, sf: bool) -> bool {
        if size_sel > 3 || opc > 3 || (size_sel == 3 && opc >= 2) {
            return false;
        }
        let access_size = 1usize << size_sel;
        let Some(off) = self.mem.off_len(addr, access_size) else {
            return false;
        };
        unsafe {
            let p = self.mem.raw_mut_ptr().add(off);
            match opc {
                0 => {
                    let v = self.get_reg(rt, true);
                    match size_sel {
                        0 => *p = v as u8,
                        1 => std::ptr::write_unaligned(p as *mut u16, (v as u16).to_le()),
                        2 => std::ptr::write_unaligned(p as *mut u32, (v as u32).to_le()),
                        _ => std::ptr::write_unaligned(p as *mut u64, v.to_le()),
                    }
                    self.mem.note_write_range(off, access_size);
                }
                1 => {
                    let v = match size_sel {
                        0 => *p as u64,
                        1 => u16::from_le(std::ptr::read_unaligned(p as *const u16)) as u64,
                        2 => u32::from_le(std::ptr::read_unaligned(p as *const u32)) as u64,
                        _ => u64::from_le(std::ptr::read_unaligned(p as *const u64)),
                    };
                    self.set_dst(
                        rt,
                        true,
                        if sf || size_sel == 3 {
                            v
                        } else {
                            v & 0xFFFF_FFFF
                        },
                    );
                }
                2 => {
                    let raw = match size_sel {
                        0 => *p as u64,
                        1 => u16::from_le(std::ptr::read_unaligned(p as *const u16)) as u64,
                        2 => u32::from_le(std::ptr::read_unaligned(p as *const u32)) as u64,
                        _ => 0,
                    };
                    self.set_dst(rt, true, sign_extend(raw, 1usize << size_sel));
                }
                _ => {
                    let raw = match size_sel {
                        0 => *p as u64,
                        1 => u16::from_le(std::ptr::read_unaligned(p as *const u16)) as u64,
                        2 => u32::from_le(std::ptr::read_unaligned(p as *const u32)) as u64,
                        _ => 0,
                    };
                    self.set_dst(rt, true, sign_extend(raw, 1usize << size_sel) & 0xFFFF_FFFF);
                }
            }
        }
        true
    }

    #[inline(never)]
    fn exec_ldst(&mut self, rt: usize, addr: u64, size_sel: u32, opc: u32, sf: bool) -> StepResult {
        if self.mem.off(addr).is_none() {
            return self.exec_ldst_host(rt, addr, size_sel, opc, sf);
        }
        // Dominant case in compiled ARM64: plain 64-bit LDR/STR.
        if size_sel == 3 && (opc == 0 || opc == 1) {
            let off = self.mem.off_len(addr, 8).ok_or_else(|| {
                format!("guest memory fault: access of 8 bytes at {addr:#x} crosses end of guest memory")
            })?;
            unsafe {
                let p = self.mem.raw_mut_ptr().add(off);
                if opc == 1 {
                    let v = u64::from_le(std::ptr::read_unaligned(p as *const u64));
                    self.set_dst(rt, true, v);
                } else {
                    let v = self.get_reg(rt, true);
                    std::ptr::write_unaligned(p as *mut u64, v.to_le());
                    self.mem.note_write_range(off, 8);
                }
            }
            return Ok(());
        }
        let size = 1usize << size_sel;
        let off = self.mem.off_len(addr, size).ok_or_else(|| {
            format!("guest memory fault: access of {size} bytes at {addr:#x} crosses end of guest memory")
        })?;
        // Fast path: guest memory, single range check + unaligned access.
        unsafe {
            let p = self.mem.raw_mut_ptr().add(off);
            match opc {
                0b00 => {
                    let v = self.get_reg(rt, true);
                    match size {
                        1 => *p = v as u8,
                        2 => std::ptr::write_unaligned(p as *mut u16, (v as u16).to_le()),
                        4 => std::ptr::write_unaligned(p as *mut u32, (v as u32).to_le()),
                        8 => std::ptr::write_unaligned(p as *mut u64, v.to_le()),
                        _ => return Err("bad store size".to_string()),
                    }
                    self.mem.note_write_range(off, size);
                    Ok(())
                }
                0b01 => {
                    let v = match size {
                        1 => *p as u64,
                        2 => u16::from_le(std::ptr::read_unaligned(p as *const u16)) as u64,
                        4 => u32::from_le(std::ptr::read_unaligned(p as *const u32)) as u64,
                        8 => u64::from_le(std::ptr::read_unaligned(p as *const u64)),
                        _ => return Err("bad load size".to_string()),
                    };
                    self.set_dst(rt, true, if sf || size == 8 { v } else { v & 0xFFFF_FFFF });
                    Ok(())
                }
                0b10 => {
                    if size == 8 {
                        return Err("ldst opc/size combination unallocated".to_string());
                    }
                    let raw = match size {
                        1 => *p as u64,
                        2 => u16::from_le(std::ptr::read_unaligned(p as *const u16)) as u64,
                        4 => u32::from_le(std::ptr::read_unaligned(p as *const u32)) as u64,
                        _ => return Err("bad load size".to_string()),
                    };
                    self.set_dst(rt, true, sign_extend(raw, size));
                    Ok(())
                }
                _ => {
                    if size == 8 {
                        return Err("ldst opc/size combination unallocated".to_string());
                    }
                    let raw = match size {
                        1 => *p as u64,
                        2 => u16::from_le(std::ptr::read_unaligned(p as *const u16)) as u64,
                        4 => u32::from_le(std::ptr::read_unaligned(p as *const u32)) as u64,
                        _ => return Err("bad load size".to_string()),
                    };
                    self.set_dst(rt, true, sign_extend(raw, size) & 0xFFFF_FFFF);
                    Ok(())
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn exec_ldst_host(
        &mut self,
        rt: usize,
        addr: u64,
        size_sel: u32,
        opc: u32,
        sf: bool,
    ) -> StepResult {
        let size = 1usize << size_sel;
        match opc {
            0b00 => {
                let v = self.get_reg(rt, true);
                self.st(addr, size, v)
            }
            0b01 => {
                let v = self.ld(addr, size)?;
                self.set_dst(rt, true, if sf || size == 8 { v } else { v & 0xFFFF_FFFF });
                Ok(())
            }
            0b10 => {
                if size == 8 {
                    return Err("ldst opc/size combination unallocated".to_string());
                }
                let v = sign_extend(self.ld(addr, size)?, size);
                self.set_dst(rt, true, v);
                Ok(())
            }
            _ => {
                if size == 8 {
                    return Err("ldst opc/size combination unallocated".to_string());
                }
                let v = sign_extend(self.ld(addr, size)?, size) & 0xFFFF_FFFF;
                self.set_dst(rt, true, v);
                Ok(())
            }
        }
    }
}

#[inline(always)]
fn vec_fp_binary<F: Fn(u64, u64) -> u64>(
    v: &mut [u128; 32],
    rd: usize,
    rn: usize,
    rm: usize,
    es: usize,
    q: bool,
    f: F,
) {
    let total = if q { 16 } else { 8 };
    let lanes = total / es;
    let a = v[rn & 31].to_le_bytes();
    let b = v[rm & 31].to_le_bytes();
    let mut out = [0u8; 16];
    for l in 0..lanes {
        let va = vec_get_lane(&a, l, es);
        let vb = vec_get_lane(&b, l, es);
        vec_put_lane(&mut out, l, es, f(va, vb));
    }
    v[rd & 31] = u128::from_le_bytes(out);
}

#[inline(always)]
fn vec_fp_ternary<F: Fn(u64, u64, u64) -> u64>(
    v: &mut [u128; 32],
    rd: usize,
    rn: usize,
    rm: usize,
    es: usize,
    q: bool,
    f: F,
) {
    let total = if q { 16 } else { 8 };
    let lanes = total / es;
    let a = v[rn & 31].to_le_bytes();
    let b = v[rm & 31].to_le_bytes();
    let acc = v[rd & 31].to_le_bytes();
    let mut out = [0u8; 16];
    for l in 0..lanes {
        let va = vec_get_lane(&a, l, es);
        let vb = vec_get_lane(&b, l, es);
        let vc = vec_get_lane(&acc, l, es);
        vec_put_lane(&mut out, l, es, f(vc, va, vb));
    }
    v[rd & 31] = u128::from_le_bytes(out);
}

#[inline(always)]
fn vec_logical_exec(
    v: &mut [u128; 32],
    rd: usize,
    rn: usize,
    rm: usize,
    op: u8,
    q: u8,
) -> StepResult {
    let a = v[rn & 31];
    let b = v[rm & 31];
    let raw = match op {
        0 => a & b,
        1 => a & !b,
        2 => a | b,
        3 => a | !b,
        4 => a ^ b,
        _ => return Err(format!("unsupported vector logical op {op}")),
    };
    v[rd & 31] = if q != 0 {
        raw
    } else {
        raw & 0xFFFF_FFFF_FFFF_FFFF
    };
    Ok(())
}

#[inline(always)]
fn vec_shift_long_exec(
    v: &mut [u128; 32],
    rd: usize,
    rn: usize,
    src_bits: u8,
    shift: u8,
    unsigned: bool,
) -> StepResult {
    let src = v[rn & 31] as u64;
    let shift = shift as u32;
    let mut out: u128 = 0;
    match src_bits {
        8 => {
            for i in 0..8u32 {
                let x = ((src >> (i * 8)) & 0xFF) as u8;
                let ext = if unsigned {
                    x as u16
                } else {
                    x as i8 as i16 as u16
                };
                out |= ((ext << shift) as u128) << (i * 16);
            }
        }
        16 => {
            for i in 0..4u32 {
                let x = ((src >> (i * 16)) & 0xFFFF) as u16;
                let ext = if unsigned {
                    x as u32
                } else {
                    x as i16 as i32 as u32
                };
                out |= ((ext << shift) as u128) << (i * 32);
            }
        }
        32 => {
            for i in 0..2u32 {
                let x = ((src >> (i * 32)) & 0xFFFF_FFFF) as u32;
                let ext = if unsigned {
                    x as u64
                } else {
                    x as i32 as i64 as u64
                };
                out |= ((ext << shift) as u128) << (i * 64);
            }
        }
        _ => return Err(format!("unsupported SSHLL source width {src_bits}")),
    }
    v[rd & 31] = out;
    Ok(())
}

#[inline(always)]
fn vec_movi_exec(v: &mut [u128; 32], rd: usize, imm8: u8, cmode: u8, flags: u8) {
    let q = flags & 1 != 0;
    let op = flags & 2 != 0;
    if cmode == 14 && op {
        // MOVI Vd.2D, #0 (the only 64-bit immediate form we need).
        v[rd & 31] = 0;
        return;
    }
    let mut out = 0u128;
    match cmode {
        14 => {
            // 8-bit broadcast.
            let b = imm8 as u128;
            for i in 0..16u32 {
                out |= b << (i * 8);
            }
            if !q {
                out &= 0xFFFF_FFFF_FFFF_FFFF;
            }
        }
        8 | 10 => {
            // 16-bit broadcast, optionally shifted left by 8.
            let lane = if cmode == 8 {
                imm8 as u16
            } else {
                (imm8 as u16) << 8
            };
            for i in 0..8u32 {
                out |= (lane as u128) << (i * 16);
            }
            if !q {
                out &= 0xFFFF_FFFF_FFFF_FFFF;
            }
        }
        0 | 2 | 4 | 6 => {
            // 32-bit broadcast, shifted left by 0/8/16/24.
            let lane = (imm8 as u32) << ((cmode as u32 / 2) * 8);
            for i in 0..4u32 {
                out |= (lane as u128) << (i * 32);
            }
            if !q {
                out &= 0xFFFF_FFFF_FFFF_FFFF;
            }
        }
        _ => return,
    }
    v[rd & 31] = out;
}

#[inline(always)]
fn vec_scalar_cvt_exec(v: &mut [u128; 32], rd: usize, rn: usize, op: u8, flags: u8) {
    let unsigned = flags & 1 != 0;
    let is_double = flags & 2 != 0;
    let raw = v[rn & 31];
    if op == 0 {
        if is_double {
            let val = if unsigned {
                raw as u64 as f64
            } else {
                (raw as u64 as i64) as f64
            };
            v[rd & 31] = val.to_bits() as u128;
        } else {
            let bits = raw as u32;
            let val = if unsigned {
                bits as f32
            } else {
                (bits as i32) as f32
            };
            v[rd & 31] = val.to_bits() as u128;
        }
        return;
    }
    let rounded = if is_double {
        let x = f64::from_bits(raw as u64);
        match op {
            1 => x.trunc(),
            2 => x.round(),
            3 => x.round_ties_even(),
            4 => x.ceil(),
            _ => x.floor(),
        }
    } else {
        let x = f32::from_bits(raw as u32) as f64;
        match op {
            1 => x.trunc(),
            2 => x.round(),
            3 => x.round_ties_even(),
            4 => x.ceil(),
            _ => x.floor(),
        }
    };
    if is_double {
        let bits = if unsigned {
            rounded as u64
        } else {
            rounded as i64 as u64
        };
        v[rd & 31] = bits as u128;
    } else {
        let bits = if unsigned {
            rounded as u32
        } else {
            rounded as i32 as u32
        };
        v[rd & 31] = bits as u128;
    }
}

#[inline(always)]
fn sign_extend(value: u64, size: usize) -> u64 {
    match size {
        1 => value as u8 as i8 as i64 as u64,
        2 => value as u16 as i16 as i64 as u64,
        4 => value as u32 as i32 as i64 as u64,
        _ => value,
    }
}

#[inline(always)]
fn sign_extend_bits(value: u64, width: u32) -> u64 {
    if width >= 64 {
        value
    } else if width == 0 {
        0
    } else {
        let shift = 64 - width;
        (((value << shift) as i64) >> shift) as u64
    }
}

#[inline(always)]
fn sign_extend_imm(value: i64, bits: u32) -> i64 {
    let shift = 64 - bits;
    (value << shift) >> shift
}

/// Execute one ARM CRC32 instruction (opcode 0x10..0x17 of the
/// data-processing 2-source group). Returns None for other opcodes.
fn crc32_exec(opcode: u8, crc: u64, data: u64) -> Option<u64> {
    if !(0x10..=0x17).contains(&opcode) {
        return None;
    }
    let castagnoli = opcode >= 0x14;
    let bytes = [1usize, 2, 4, 8][(opcode & 3) as usize];
    let poly = if castagnoli { 0x82F6_3B78u32 } else { 0xEDB8_8320u32 };
    let mut c = crc as u32;
    for i in 0..bytes {
        let byte = ((data >> (i * 8)) & 0xFF) as u8;
        c ^= byte as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ poly
            } else {
                c >> 1
            };
        }
    }
    Some(c as u64)
}

/// Best-effort validation that a host pointer range is mapped before the
/// interpreter dereferences it on behalf of the guest. Uses mincore on
/// Linux/Android; other platforms fall back to the range check alone.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn verify_host_range(addr: u64, len: usize) -> Result<(), String> {
    if len == 0 {
        return Ok(());
    }
    extern "C" {
        fn mincore(addr: *mut core::ffi::c_void, len: usize, vec: *mut u8) -> i32;
    }
    let start = (addr as usize) & !0xfff;
    let end = (addr as usize)
        .checked_add(len)
        .ok_or_else(|| format!("host memory fault: range overflow at {addr:#x}+{len}"))?;
    let end_page = end.checked_add(0xfff).ok_or("host range overflow")? & !0xfff;
    let mut cur = start;
    let mut vec = [0u8; 256];
    while cur < end_page {
        let pages = ((end_page - cur) >> 12).min(vec.len());
        let chunk = pages << 12;
        let rc = unsafe { mincore(cur as *mut core::ffi::c_void, chunk, vec.as_mut_ptr()) };
        if rc != 0 {
            return Err(format!(
                "host memory fault: address {addr:#x}..{end:#x} is not mapped"
            ));
        }
        cur += chunk;
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn verify_host_range(_addr: u64, _len: usize) -> Result<(), String> {
    Ok(())
}

#[inline(always)]
fn quiet_nan64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000)
}

#[inline(always)]
fn quiet_nan32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() | 0x0040_0000)
}

/// ARM FMAX/FMIN propagate NaNs (unlike IEEE maxNum, which Rust's
/// f64::max/f32::max implement) and give +0/-0 deterministic handling.
fn fp_max64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return quiet_nan64(a);
    }
    if b.is_nan() {
        return quiet_nan64(b);
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() && b.is_sign_negative() { -0.0 } else { 0.0 };
    }
    if a > b { a } else { b }
}

fn fp_min64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return quiet_nan64(a);
    }
    if b.is_nan() {
        return quiet_nan64(b);
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() { -0.0 } else { 0.0 };
    }
    if a < b { a } else { b }
}

fn fp_maxnm64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return if b.is_nan() { quiet_nan64(b) } else { b };
    }
    if b.is_nan() {
        return a;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() && b.is_sign_negative() { -0.0 } else { 0.0 };
    }
    if a > b { a } else { b }
}

fn fp_minnm64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return if b.is_nan() { quiet_nan64(b) } else { b };
    }
    if b.is_nan() {
        return a;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() { -0.0 } else { 0.0 };
    }
    if a < b { a } else { b }
}

fn fp_max32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return quiet_nan32(a);
    }
    if b.is_nan() {
        return quiet_nan32(b);
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() && b.is_sign_negative() { -0.0 } else { 0.0 };
    }
    if a > b { a } else { b }
}

fn fp_min32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return quiet_nan32(a);
    }
    if b.is_nan() {
        return quiet_nan32(b);
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() { -0.0 } else { 0.0 };
    }
    if a < b { a } else { b }
}

fn fp_maxnm32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return if b.is_nan() { quiet_nan32(b) } else { b };
    }
    if b.is_nan() {
        return a;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() && b.is_sign_negative() { -0.0 } else { 0.0 };
    }
    if a > b { a } else { b }
}

fn fp_minnm32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return if b.is_nan() { quiet_nan32(b) } else { b };
    }
    if b.is_nan() {
        return a;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() { -0.0 } else { 0.0 };
    }
    if a < b { a } else { b }
}

/// Round a double using the FPCR rounding mode (RN/RP/RM/RZ).
fn fp_round_with_mode64(x: f64, mode: u32) -> f64 {
    match mode & 3 {
        0 => x.round_ties_even(),
        1 => x.ceil(),
        2 => x.floor(),
        _ => x.trunc(),
    }
}

fn fp_round_with_mode32(x: f32, mode: u32) -> f32 {
    match mode & 3 {
        0 => x.round_ties_even(),
        1 => x.ceil(),
        2 => x.floor(),
        _ => x.trunc(),
    }
}

#[inline(always)]
fn shift_value(value: u64, shift_type: u32, amount: u32, sf: bool) -> u64 {
    let bits = if sf { 64 } else { 32 };
    let v = if sf { value } else { value & 0xFFFF_FFFF };
    let amt = amount & (bits - 1);
    match shift_type {
        0 => {
            if sf {
                v << amt
            } else {
                (v << amt) & 0xFFFF_FFFF
            }
        }
        1 => v >> amt,
        2 => {
            if sf {
                (v as i64 >> amt) as u64
            } else {
                ((v as u32 as i32) >> amt) as u32 as u64
            }
        }
        3 => {
            if sf {
                v.rotate_right(amt)
            } else {
                (v as u32).rotate_right(amt) as u64
            }
        }
        _ => v,
    }
}

#[inline(always)]
fn extend_value(value: u64, extend_type: u32, shift: u32, sf: bool) -> u64 {
    let raw = match extend_type {
        0 => value & 0xFF,
        1 => value & 0xFFFF,
        2 => value & 0xFFFF_FFFF,
        3 => value,
        4 => sign_extend(value & 0xFF, 1),
        5 => sign_extend(value & 0xFFFF, 2),
        6 => sign_extend(value & 0xFFFF_FFFF, 4),
        _ => value,
    };
    let shifted = raw << shift;
    if sf {
        shifted
    } else {
        shifted & 0xFFFF_FFFF
    }
}

fn decode_bitmask(sf: bool, n_bit: bool, immr: u32, imms: u32) -> Result<(u64, u32), String> {
    let x = ((n_bit as u32) << 6) | (!imms & 0x3F);
    let len_i = 31i32 - x.leading_zeros() as i32;
    if len_i < 1 {
        return Err("invalid logical immediate".to_string());
    }
    let len = len_i as u32;
    let levels = (1u32 << len) - 1;
    let s = imms & levels;
    let r = immr & levels;
    let esize = 1u32 << len;
    if esize > if sf { 64 } else { 32 } {
        return Err("logical immediate element too large".to_string());
    }
    let mut welem: u64 = if s + 1 >= 64 {
        u64::MAX
    } else {
        (1u64 << (s + 1)) - 1
    };
    if r != 0 && esize < 64 {
        welem = ((welem >> r) | (welem << (esize - r))) & ((1u64 << esize) - 1);
    } else if r != 0 {
        welem = welem.rotate_right(r);
    }
    let width = if sf { 64 } else { 32 };
    let mut mask: u64 = 0;
    let mut i = 0;
    while i < width {
        mask |= welem << i;
        i += esize;
    }
    if !sf {
        mask &= 0xFFFF_FFFF;
    }
    Ok((mask, esize))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guest_tlv_bootstrap_allocates_and_initializes_tls() {
        let mut it = Interpreter::new();
        let desc = to_guest(0x40000);
        let template = to_guest(0x41000);
        it.mem.write(0x41000, &[0xAB, 0xCD, 0, 0]).unwrap();
        // Descriptor offset field at +16.
        it.mem.write_u64(0x40000 + 16, 0).unwrap();
        it.mem.write_u64(0x40000 + 24 + 16, 8).unwrap();
        it.register_tls_region(GuestTlsRegion {
            desc_lo: desc,
            desc_hi: desc + 48,
            template_addr: template,
            template_len: 4,
            size: 16,
        });
        it.regs[0] = desc;
        it.handle_rust_libc("tlv_bootstrap").unwrap();
        let p1 = it.regs[0];
        let off1 = to_offset(p1).unwrap();
        assert_eq!(&it.mem.bytes()[off1..off1 + 4], &[0xAB, 0xCD, 0, 0]);
        // Same thread reuses the same block.
        it.regs[0] = desc;
        it.handle_rust_libc("tlv_bootstrap").unwrap();
        assert_eq!(it.regs[0], p1);
        // A second descriptor in the same region returns block + its offset.
        let desc2 = desc + 24;
        it.regs[0] = desc2;
        it.handle_rust_libc("tlv_bootstrap").unwrap();
        assert_eq!(it.regs[0], p1.wrapping_add(8));
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "ios"))]
extern "C" {
    /// Assembly helper in bridge.m: calls a host function with x0..x8 from
    /// `xargs` and q0..q7 from `qargs`; returns x0 and stores x1/q0/q1 in
    /// `out` (5 u64s).
    fn shelled_host_call_full(
        fnptr: u64,
        xargs: *const u64,
        qargs: *const u64,
        out: *mut u64,
    ) -> u64;
    fn shelled_host_call_full_guest(
        fnptr: u64,
        xargs: *const u64,
        qargs: *const u64,
        out: *mut u64,
        x20: u64,
    ) -> u64;
    fn shelled_host_call_gp(fnptr: u64, xargs: *const u64) -> u64;
    fn shelled_host_call_gp0(fnptr: u64) -> u64;
    fn shelled_host_call_gp1(fnptr: u64, a0: u64) -> u64;
    fn shelled_host_call_gp2(fnptr: u64, a0: u64, a1: u64) -> u64;
    fn shelled_host_call_gp3(fnptr: u64, a0: u64, a1: u64, a2: u64) -> u64;
}
