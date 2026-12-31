//! Targeted accuracy regressions (compared against native AArch64/QEMU
//! expectations) for instruction corner cases fixed after differential
//! testing.

use shelled_interpreter::interpreter::Interpreter;
use shelled_interpreter::memory::{to_guest, MEM_SIZE};

const RET: u32 = 0xD65F_03C0;

fn place(it: &mut Interpreter, off: usize, words: &[u32]) {
    for (i, w) in words.iter().enumerate() {
        it.mem.write_u32(off + i * 4, *w).unwrap();
    }
}

fn step_at(it: &mut Interpreter, off: usize, word: u32) {
    it.mem.write_u32(off, word).unwrap();
    it.mem.write_u32(off + 4, RET).unwrap();
    it.pc = to_guest(off);
    it.step().unwrap();
}

#[test]
fn logical_ops_clear_carry() {
    let mut it = Interpreter::new();
    // cmp x0, #0 ; ands x1, x0, x0 ; adcs x2, xzr, xzr ; ret
    place(
        &mut it,
        0x1000,
        &[0xF100_001F, 0xEA00_0001, 0xBA1F_03E2, RET],
    );
    it.call_function(to_guest(0x1000), &[1]).unwrap();
    // CMP set C=1; ANDS must clear C, so ADC adds 0.
    assert_eq!(it.regs[2], 0, "ADCS must see carry cleared by ANDS");
    assert_eq!(it.nzcv & 0xF000_0000, 0x4000_0000, "N=0,Z=1,C=0,V=0");
}

#[test]
fn add_shifted_uses_sp_as_source() {
    let mut it = Interpreter::new();
    let sp = to_guest(0x200000);
    it.sp = sp;
    it.regs[1] = 0x20;
    // add x0, sp, x1, lsl #0
    step_at(&mut it, 0x1000, 0x8B21_63E0);
    assert_eq!(it.regs[0], sp + 0x20);

    // sub x0, sp, x1
    it.sp = sp;
    it.regs[1] = 0x20;
    step_at(&mut it, 0x1010, 0xCB21_63E0);
    assert_eq!(it.regs[0], sp - 0x20);

    // add sp, sp, x1
    it.sp = sp;
    it.regs[1] = 0x40;
    step_at(&mut it, 0x1020, 0x8B21_63FF);
    assert_eq!(it.sp, sp + 0x40);

    // Shifted-register form: Rn=31 is XZR, not SP.
    it.sp = sp;
    it.regs[8] = 0xFEDC_BA98_7654_3210;
    // add x7, xzr, x8, asr #14
    step_at(&mut it, 0x1030, 0x8B88_3BE7);
    assert_eq!(it.regs[7], ((0xFEDC_BA98_7654_3210u64 as i64) >> 14) as u64);
}

#[test]
fn three_source_widths() {
    let mut it = Interpreter::new();
    // smulh x0, x1, x2 ; -2^63 * 2 = -2^64, high 64 = -1.
    it.regs[1] = 1u64 << 63;
    it.regs[2] = 2;
    step_at(&mut it, 0x1000, 0x9B42_7C20);
    assert_eq!(it.regs[0], u64::MAX);

    // smaddl x0, w1, w2, x3 ; w1=-3, w2=4, x3=10 -> -2
    it.regs[1] = 0xFFFF_FFFD;
    it.regs[2] = 4;
    it.regs[3] = 10;
    step_at(&mut it, 0x1010, 0x9B22_0C20);
    assert_eq!(it.regs[0] as i64, -2);

    // umaddl x0, w1, w2, x3 ; 0xFFFFFFFF * 2 + 5 = 0x2_0000_0003
    it.regs[1] = 0xFFFF_FFFF;
    it.regs[2] = 2;
    it.regs[3] = 5;
    step_at(&mut it, 0x1020, 0x9BA2_0C20);
    assert_eq!(it.regs[0], 0x2_0000_0003);
}

#[test]
fn fma_is_fused() {
    let mut it = Interpreter::new();
    let a = f64::from_bits(0x3FF0_0000_0000_0001); // 1 + 2^-52
    let b = f64::from_bits(0x3FEF_FFFF_FFFF_FFFE); // 1 - 2^-52
    let c = -1.0f64;
    it.v[1] = a.to_bits() as u128;
    it.v[2] = b.to_bits() as u128;
    it.v[3] = c.to_bits() as u128;
    step_at(&mut it, 0x1000, 0x1F42_0C20); // fmadd d0, d1, d2, d3
    let got = f64::from_bits(it.v[0] as u64);
    let fused = a.mul_add(b, c);
    let unfused = (a * b) + c;
    assert_ne!(fused.to_bits(), unfused.to_bits(), "test values must distinguish");
    assert_eq!(got.to_bits(), fused.to_bits(), "FMADD must round once");

    // fmsub d0, d1, d2, d3 = d3 - d1*d2, still fused.
    step_at(&mut it, 0x1010, 0x1F42_8C20);
    let got = f64::from_bits(it.v[0] as u64);
    assert_eq!(got.to_bits(), (-a).mul_add(b, c).to_bits());
}

#[test]
fn fmax_propagates_nan() {
    let mut it = Interpreter::new();
    it.v[1] = (f64::NAN).to_bits() as u128;
    it.v[2] = 1.0f64.to_bits() as u128;
    step_at(&mut it, 0x1000, 0x1E62_4820); // fmax d0, d1, d2
    assert!(f64::from_bits(it.v[0] as u64).is_nan());

    step_at(&mut it, 0x1010, 0x1E62_6820); // fmaxnm d0, d1, d2
    assert_eq!(f64::from_bits(it.v[0] as u64), 1.0);

    // -0.0 vs +0.0: max is +0, min is -0.
    it.v[1] = (-0.0f64).to_bits() as u128;
    it.v[2] = 0.0f64.to_bits() as u128;
    step_at(&mut it, 0x1020, 0x1E62_4820);
    assert_eq!(it.v[0] as u64, 0.0f64.to_bits());
    step_at(&mut it, 0x1030, 0x1E62_5820); // fmin
    assert_eq!(it.v[0] as u64, (-0.0f64).to_bits());
}

#[test]
fn frint_respects_fpcr_and_ties_away() {
    let mut it = Interpreter::new();
    it.v[1] = 2.1f64.to_bits() as u128;
    it.fpcr = 1 << 22; // round toward +infinity
    step_at(&mut it, 0x1000, 0x1E67_C020); // frinti d0, d1
    assert_eq!(f64::from_bits(it.v[0] as u64), 3.0);
    step_at(&mut it, 0x1010, 0x1E67_4020); // frintx d0, d1
    assert_eq!(f64::from_bits(it.v[0] as u64), 3.0);

    it.fpcr = 0;
    it.v[1] = 2.5f64.to_bits() as u128;
    step_at(&mut it, 0x1020, 0x1E66_4020); // frinta d0, d1
    assert_eq!(f64::from_bits(it.v[0] as u64), 3.0);
    it.v[1] = (-2.5f64).to_bits() as u128;
    step_at(&mut it, 0x1030, 0x1E66_4020);
    assert_eq!(f64::from_bits(it.v[0] as u64), -3.0);
    it.v[1] = 2.5f64.to_bits() as u128;
    step_at(&mut it, 0x1040, 0x1E64_4020); // frintn ties-to-even
    assert_eq!(f64::from_bits(it.v[0] as u64), 2.0);
}

#[test]
fn load_store_bounds_fault_instead_of_overrunning() {
    let mut it = Interpreter::new();
    // ldr x0, [x1] where x1 is 4 bytes before the end of guest memory.
    it.regs[1] = it.mem.addr(MEM_SIZE - 4);
    it.mem.write_u32(0x1000, 0xF940_0020).unwrap();
    it.pc = to_guest(0x1000);
    let err = it.step().unwrap_err();
    assert!(err.contains("guest memory fault"), "{err}");

    // str x0, [x1] crossing the end must fault too.
    let mut it = Interpreter::new();
    it.regs[1] = it.mem.addr(MEM_SIZE - 4);
    it.regs[0] = 0x1234;
    it.mem.write_u32(0x1000, 0xF900_0020).unwrap();
    it.pc = to_guest(0x1000);
    let err = it.step().unwrap_err();
    assert!(err.contains("guest memory fault"), "{err}");
}

#[test]
fn exclusive_and_atomic_ops() {
    let mut it = Interpreter::new();
    let addr = to_guest(0x8000);
    it.mem.write_u64(0x8000, 5).unwrap();
    it.regs[1] = addr;

    // ldxr x0, [x1] ; add x0, x0, #1 ; stxr w2, x0, [x1]
    step_at(&mut it, 0x1000, 0xC85F_7C20);
    assert_eq!(it.regs[0], 5);
    step_at(&mut it, 0x1010, 0x9100_0400); // add x0, x0, #1
    assert_eq!(it.regs[0], 6);
    step_at(&mut it, 0x1020, 0xC802_7C20); // stxr w2, x0, [x1]
    assert_eq!(it.regs[2] & 0xFFFF_FFFF, 0);
    assert_eq!(it.mem.read_u64(0x8000).unwrap(), 6);
    // A second stxr without a reservation fails and writes 1 to w2.
    step_at(&mut it, 0x1030, 0xC802_7C20);
    assert_eq!(it.regs[2] & 0xFFFF_FFFF, 1);
    assert_eq!(it.mem.read_u64(0x8000).unwrap(), 6);

    // ldar x0, [x1] / stlr x1, [x1]
    it.mem.write_u64(0x8000, 0x42).unwrap();
    step_at(&mut it, 0x1040, 0xC8DF_FC20);
    assert_eq!(it.regs[0], 0x42);
    it.regs[1] = addr;
    it.regs[0] = 0x77;
    // stlr x0, [x1]
    step_at(&mut it, 0x1050, 0xC89F_FC20);
    assert_eq!(it.mem.read_u64(0x8000).unwrap(), 0x77);

    // ldadd w0, w1, [x2]: Ws=w0 (addend 5), Wt=w1 receives old (10),
    // memory becomes 15.
    it.mem.write_u32(0x8010, 10).unwrap();
    it.regs[2] = to_guest(0x8010);
    it.regs[0] = 5;
    step_at(&mut it, 0x1060, 0xB820_0041);
    assert_eq!(it.regs[1] & 0xFFFF_FFFF, 10);
    assert_eq!(it.mem.read_u32(0x8010).unwrap(), 15);

    // swp w0, w1, [x2]: Ws=w0 (9) stored, Wt=w1 receives old (7).
    it.mem.write_u32(0x8014, 7).unwrap();
    it.regs[2] = to_guest(0x8014);
    it.regs[0] = 9;
    step_at(&mut it, 0x1070, 0xB820_8041);
    assert_eq!(it.mem.read_u32(0x8014).unwrap(), 9);
    assert_eq!(it.regs[1] & 0xFFFF_FFFF, 7);

    // cas w0, w1, [x2]: mem 5, expected 5, new 9 -> mem 9, w0 = 5
    it.mem.write_u32(0x8018, 5).unwrap();
    it.regs[2] = to_guest(0x8018);
    it.regs[0] = 5;
    it.regs[1] = 9;
    step_at(&mut it, 0x1080, 0x88A0_7C41);
    assert_eq!(it.regs[0] & 0xFFFF_FFFF, 5);
    assert_eq!(it.mem.read_u32(0x8018).unwrap(), 9);
    // Mismatched CAS: expected 4 vs mem 9 -> mem unchanged, w0 = 9
    it.regs[0] = 4;
    it.regs[1] = 1;
    step_at(&mut it, 0x1090, 0x88A0_7C41);
    assert_eq!(it.regs[0] & 0xFFFF_FFFF, 9);
    assert_eq!(it.mem.read_u32(0x8018).unwrap(), 9);
}

#[test]
fn ld1_st1_multiple_registers_post_index() {
    let mut it = Interpreter::new();
    let src = to_guest(0x9000);
    it.regs[0] = src;
    it.v[0] = u128::from_le_bytes([1u8; 16]);
    it.v[1] = u128::from_le_bytes([2u8; 16]);
    // st1 {v0.16b, v1.16b}, [x0], #32
    step_at(&mut it, 0x1000, 0x4C9F_A000);
    assert_eq!(it.regs[0], src + 32);
    assert_eq!(&it.mem.read(0x9000, 16).unwrap()[..], &[1u8; 16]);
    assert_eq!(&it.mem.read(0x9010, 16).unwrap()[..], &[2u8; 16]);

    // ld1 {v0.16b, v1.16b}, [x0], #32
    it.v[0] = 0;
    it.v[1] = 0;
    it.regs[0] = src;
    step_at(&mut it, 0x1010, 0x4CDF_A000);
    assert_eq!(it.regs[0], src + 32);
    assert_eq!(it.v[0], u128::from_le_bytes([1u8; 16]));
    assert_eq!(it.v[1], u128::from_le_bytes([2u8; 16]));
}

#[test]
fn vector_fp_and_integer_ops() {
    let mut it = Interpreter::new();
    // fadd v0.4s, v1.4s, v2.4s
    let a = [1.0f32, 2.0, 3.0, 4.0];
    let b = [10.0f32, 20.0, 30.0, 40.0];
    let mut v1 = [0u8; 16];
    let mut v2 = [0u8; 16];
    for i in 0..4 {
        v1[i * 4..i * 4 + 4].copy_from_slice(&a[i].to_bits().to_le_bytes());
        v2[i * 4..i * 4 + 4].copy_from_slice(&b[i].to_bits().to_le_bytes());
    }
    it.v[1] = u128::from_le_bytes(v1);
    it.v[2] = u128::from_le_bytes(v2);
    step_at(&mut it, 0x1000, 0x4E22_D420);
    let out = it.v[0].to_le_bytes();
    for i in 0..4 {
        let val = f32::from_bits(u32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap()));
        assert_eq!(val, a[i] + b[i]);
    }

    // fmla v0.4s, v1.4s, v2.4s: v0 += v1*v2
    it.v[0] = u128::from_le_bytes(v1);
    step_at(&mut it, 0x1010, 0x4E22_CC20);
    let out = it.v[0].to_le_bytes();
    for i in 0..4 {
        let val = f32::from_bits(u32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap()));
        assert_eq!(val, a[i] + a[i] * b[i]);
    }

    // fmls v0.4s, v1.4s, v2.4s: v0 -= v1*v2 (floating point)
    it.v[0] = u128::from_le_bytes(v1);
    step_at(&mut it, 0x1020, 0x4EA2_CC20);
    let out = it.v[0].to_le_bytes();
    for i in 0..4 {
        let val = f32::from_bits(u32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap()));
        assert_eq!(val, a[i] - a[i] * b[i]);
    }

    // Integer mla/mls on 4s lanes: v0 = 1, v1 = 2, v2 = 3.
    let ints = |x: u32| -> u128 {
        let mut b = [0u8; 16];
        for i in 0..4 {
            b[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        u128::from_le_bytes(b)
    };
    it.v[0] = ints(1);
    it.v[1] = ints(2);
    it.v[2] = ints(3);
    step_at(&mut it, 0x1024, 0x4EA2_9420); // mla
    assert_eq!(it.v[0], ints(7));
    it.v[0] = ints(1);
    step_at(&mut it, 0x1028, 0x6EA2_9420); // mls
    assert_eq!(it.v[0], ints(1u32.wrapping_sub(6)));

    // fabs / fneg v0.4s, v1.4s
    let mut lanes = [0u8; 16];
    lanes[..4].copy_from_slice(&0x8000_0000u32.to_le_bytes());
    it.v[1] = u128::from_le_bytes(lanes);
    step_at(&mut it, 0x1030, 0x4EA0_F820);
    assert_eq!(it.v[0] as u32, 0);
    step_at(&mut it, 0x1040, 0x6EA0_F820);
    assert_eq!(it.v[0] as u32, 0x8000_0000);

    // fneg preserves sign.
    let mut lanes = [0u8; 16];
    lanes[..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    it.v[1] = u128::from_le_bytes(lanes);
    step_at(&mut it, 0x1050, 0x6EA0_F820);
    assert_eq!(it.v[0] as u32, 0x9234_5678);
}

#[test]
fn vector_compare_variants() {
    let mut it = Interpreter::new();
    // cmhi v0.16b, v1.16b, v2.16b: unsigned compare lanes
    it.v[1] = u128::from_le_bytes([0xFF, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
    it.v[2] = u128::from_le_bytes([0x00, 2, 1, 2, 4, 6, 5, 8, 9, 8, 11, 10, 13, 12, 15, 14]);
    step_at(&mut it, 0x1000, 0x6E22_3420);
    let out = it.v[0].to_le_bytes();
    let expect = |a: u8, b: u8| if a > b { 0xFF } else { 0 };
    assert_eq!(out[0], expect(0xFF, 0x00));
    assert_eq!(out[1], expect(1, 2));
    assert_eq!(out[2], expect(2, 1));

    // cmtst v0.16b, v1.16b, v2.16b: (a & b) != 0
    step_at(&mut it, 0x1010, 0x4E22_8C20);
    let out = it.v[0].to_le_bytes();
    assert_eq!(out[0], 0);
    assert_eq!(out[1], 0);

    // cmeq v0.16b, v1.16b, #0
    it.v[1] = 0;
    step_at(&mut it, 0x1020, 0x4E20_9820);
    assert_eq!(it.v[0], u128::MAX);

    // cmlt v0.16b, v1.16b, #0: all zero -> false
    step_at(&mut it, 0x1030, 0x4E20_A820);
    assert_eq!(it.v[0], 0);
    // 0x80 is -128 signed -> true
    it.v[1] = 0x80;
    step_at(&mut it, 0x1040, 0x4E20_A820);
    assert_eq!(it.v[0] as u8, 0xFF);
}

#[test]
fn fp_load_literal() {
    let mut it = Interpreter::new();
    // ldr d0, .+8 at 0x1000 reads 8 bytes at 0x1008.
    it.mem.write_u64(0x1008, 3.5f64.to_bits()).unwrap();
    it.mem.write_u32(0x1000, 0x5C00_0040).unwrap();
    it.mem.write_u32(0x1004, RET).unwrap();
    it.pc = to_guest(0x1000);
    it.step().unwrap();
    assert_eq!(it.v[0] as u64, 3.5f64.to_bits());

    // ldr q0, .+16 at 0x1020 reads 16 bytes at 0x1030.
    let val = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10u128;
    it.mem.write(0x1030, &val.to_le_bytes()).unwrap();
    it.mem.write_u32(0x1020, 0x9C00_0080).unwrap();
    it.pc = to_guest(0x1020);
    it.step().unwrap();
    assert_eq!(it.v[0], val);
}

#[test]
fn extr_operand_order() {
    let mut it = Interpreter::new();
    it.regs[1] = 0x1111;
    it.regs[2] = 0x2222;
    // extr x0, x1, x2, #4 -> (x2 >> 4) | (x1 << 60)
    step_at(&mut it, 0x1000, 0x93C2_1020);
    assert_eq!(it.regs[0], 0x1000_0000_0000_0222);
    // extr x0, x1, x2, #0 -> x2
    step_at(&mut it, 0x1010, 0x93C2_0020);
    assert_eq!(it.regs[0], 0x2222);
    // extr w0, w1, w2, #4
    it.regs[1] = 0x1122_3344;
    it.regs[2] = 0x5566_7788;
    step_at(&mut it, 0x1020, 0x1382_1020);
    let expect = ((0x5566_7788u32 >> 4) | (0x1122_3344u32 << 28)) as u64;
    assert_eq!(it.regs[0], expect);
    // extr w0, w1, w2, #0
    step_at(&mut it, 0x1030, 0x1382_0020);
    assert_eq!(it.regs[0], 0x5566_7788);
}

#[test]
fn invalid_and_fp16_encodings_error_instead_of_misbehaving() {
    let mut it = Interpreter::new();
    // Invalid 32-bit bitfield (immr=40) used to panic in debug builds.
    let bad_bf = (0b100110u32 << 23) | (40 << 16) | (5 << 10);
    it.mem.write_u32(0x1000, bad_bf).unwrap();
    it.pc = to_guest(0x1000);
    assert!(it.step().is_err());
    // Invalid logical immediate (imms=0x3f with sf=0).
    let bad_li = 0x1200_FC00u32;
    it.mem.write_u32(0x1010, bad_li).unwrap();
    it.pc = to_guest(0x1010);
    assert!(it.step().is_err());
    // FP16 scalar ops must trap rather than execute as single/double.
    for w in [0x1EF0_8A82u32 /* fnmul h2,h20,h16 */, 0x1FC2_8D2E /* fmsub h14,... */] {
        it.mem.write_u32(0x1020, w).unwrap();
        it.pc = to_guest(0x1020);
        assert!(it.step().is_err(), "FP16 word {w:#010x} should be unsupported");
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn host_unmapped_pointer_faults_instead_of_segfaulting() {
    let mut it = Interpreter::new();
    it.regs[1] = 0xdead_0000;
    it.mem.write_u32(0x1000, 0xF940_0020).unwrap(); // ldr x0, [x1]
    it.pc = to_guest(0x1000);
    let err = it.step().unwrap_err();
    assert!(err.contains("host memory fault"), "{err}");
}

#[test]
fn crc32_instructions() {
    let mut it = Interpreter::new();
    it.regs[1] = 0x1234_5678;
    it.regs[2] = 0x9abc_def0;
    // crc32w w0, w1, w2
    step_at(&mut it, 0x1000, 0x1AC2_4820);
    assert_eq!(it.regs[0], 0xd7f2_cdbd);
    // crc32cw w0, w1, w2
    step_at(&mut it, 0x1010, 0x1AC2_5820);
    assert_eq!(it.regs[0], 0x796a_b9a9);
    // crc32b w0, w1, w2
    step_at(&mut it, 0x1020, 0x1AC2_4020);
    assert_eq!(it.regs[0], 0xe371_3f44);
    // crc32cx w0, w1, x2
    it.regs[2] = 0x1122_3344_5566_7788;
    step_at(&mut it, 0x1030, 0x9AC2_5C20);
    assert_eq!(it.regs[0], 0x693b_8e8b);
}

#[test]
fn ld2_st2_interleaved() {
    let mut it = Interpreter::new();
    let src = to_guest(0x9000);
    let data: Vec<u8> = (0..32u8).collect();
    it.mem.write(0x9000, &data).unwrap();
    it.regs[0] = src;
    // ld2 {v0.16b, v1.16b}, [x0]
    step_at(&mut it, 0x1000, 0x4C40_8000);
    let v0 = it.v[0].to_le_bytes();
    let v1 = it.v[1].to_le_bytes();
    for i in 0..16 {
        assert_eq!(v0[i], (2 * i) as u8);
        assert_eq!(v1[i], (2 * i + 1) as u8);
    }
    // st2 {v0.16b, v1.16b}, [x0], #32
    it.mem.write(0x9100, &[0u8; 32]).unwrap();
    it.regs[0] = to_guest(0x9100);
    step_at(&mut it, 0x1010, 0x4C9F_8000);
    assert_eq!(it.regs[0], to_guest(0x9100 + 32));
    assert_eq!(&it.mem.read(0x9100, 32).unwrap()[..], &data[..]);
}

#[test]
fn pac_and_system_instructions_do_not_trap() {
    let mut it = Interpreter::new();
    // paciasp, autiasp, paciza x0, xpaci x0 should be no-ops.
    for (i, w) in [0xD503_233F, 0xD503_23BF, 0xDAC1_23E0, 0xDAC1_43E0]
        .iter()
        .enumerate()
    {
        let off = 0x1000 + i * 16;
        it.pc = to_guest(off);
        it.mem.write_u32(off, *w).unwrap();
        it.step().unwrap();
        assert_eq!(it.pc, to_guest(off + 4));
    }
}
