use shelled_interpreter::interpreter::Interpreter;
use shelled_interpreter::memory::to_guest;

fn place(it: &mut Interpreter, offset: usize, words: &[u32]) {
    for (i, w) in words.iter().enumerate() {
        it.mem.write_u32(offset + i * 4, *w).expect("write guest code");
    }
}

const RET: u32 = 0xD65F_03C0;

#[test]
fn add_and_mul() {
    let mut it = Interpreter::new();
    // mov x2, x0 ; add x0, x0, x1 ; mul x0, x0, x2 ; ret  -- (a+b)*a
    place(&mut it, 0x1000, &[0xAA00_03E2, 0x8B01_0000, 0x9B02_7C00, RET]);
    assert_eq!(it.call_function(to_guest(0x1000), &[2, 3]).unwrap(), 10);
    assert_eq!(it.call_function(to_guest(0x1000), &[20, 22]).unwrap(), 840);
}

#[test]
fn loop_sum() {
    let mut it = Interpreter::new();
    place(
        &mut it,
        0x1000,
        &[
            0xD280_0001, // movz x1, #0
            0xB400_0080, // cbz x0, +16 (to end)
            0x8B00_0021, // add x1, x1, x0
            0xD100_0400, // sub x0, x0, #1
            0x17FF_FFFD, // b -12 (to loop)
            0xAA01_03E0, // mov x0, x1
            RET,
        ],
    );
    assert_eq!(it.call_function(to_guest(0x1000), &[10]).unwrap(), 55);
    assert_eq!(it.call_function(to_guest(0x1000), &[0]).unwrap(), 0);
}

#[test]
fn stack_frame_ldst() {
    let mut it = Interpreter::new();
    place(
        &mut it,
        0x1000,
        &[
            0xD100_43FF, // sub sp, sp, #16
            0xF900_03E0, // str x0, [sp]
            0xF940_03E1, // ldr x1, [sp]
            0x9100_0420, // add x0, x1, #1
            0x9100_43FF, // add sp, sp, #16
            RET,
        ],
    );
    assert_eq!(it.call_function(to_guest(0x1000), &[41]).unwrap(), 42);
}

#[test]
fn store_load_pair() {
    let mut it = Interpreter::new();
    place(
        &mut it,
        0x1000,
        &[
            0x9000_0042, // adrp x2, +8 pages from pc page
            0x9100_0000 + (2 << 5) + 2,
            RET,
        ],
    );
    let _ = it.call_function(to_guest(0x1000), &[7]).unwrap();
    assert!(
        it.regs[2] >= to_guest(0x9000) && it.regs[2] < to_guest(0xA000),
        "adrp result {:#x}",
        it.regs[2]
    );
}

#[test]
fn shifts_and_logic() {
    let mut it = Interpreter::new();
    let add_shifted = 0x8B00_0000u32 | (0 << 16) | (2 << 10) | (0 << 5) | 0;
    place(&mut it, 0x1000, &[add_shifted, RET]);
    assert_eq!(it.call_function(to_guest(0x1000), &[9]).unwrap(), 45);
}

fn tbz_word(tbnz: bool, rt: u8, bit: u8, imm14: i32) -> u32 {
    let base = if tbnz { 0x3700_0000u32 } else { 0x3600_0000u32 };
    let b5 = ((bit >> 5) & 1) as u32;
    let b40 = (bit & 0x1f) as u32;
    let imm = (imm14 as u32) & 0x3fff;
    base | (b5 << 31) | (b40 << 19) | (imm << 5) | rt as u32
}

#[test]
fn tbz_tbnz_offsets_and_bits() {
    let movz_x0_1 = 0xD280_0020u32;
    let movz_x0_2 = 0xD280_0040u32;

    // Real clang output uses long forward TBNZ offsets (e.g. +0x110) to
    // guard branches; imm14 lives in bits 18..5 of the instruction.
    for (tbnz, bit, taken_input, not_taken_input) in [
        (true, 0u8, 1u64, 2u64),
        (false, 0u8, 2u64, 1u64),
        (true, 8u8, 1u64 << 8, 1u64),
        (false, 8u8, 1u64, 1u64 << 8),
        (true, 40u8, 1u64 << 40, 1u64 << 39),
        (false, 40u8, 1u64 << 39, 1u64 << 40),
    ] {
        let mut it = Interpreter::new();
        let target_off = 0x110usize;
        let imm14 = (target_off / 4) as i32;
        place(
            &mut it,
            0x1000,
            &[tbz_word(tbnz, 0, bit, imm14), movz_x0_2, RET],
        );
        place(&mut it, 0x1000 + target_off, &[movz_x0_1, RET]);
        assert_eq!(
            it.call_function(to_guest(0x1000), &[taken_input]).unwrap(),
            1,
            "tbnz={tbnz} bit={bit} should branch to target"
        );
        assert_eq!(
            it.call_function(to_guest(0x1000), &[not_taken_input]).unwrap(),
            2,
            "tbnz={tbnz} bit={bit} should fall through"
        );
    }
}

#[test]
fn tbnz_backward_branch() {
    let mut it = Interpreter::new();
    place(
        &mut it,
        0x1000,
        &[
            0xD280_0001,                 // movz x1, #0
            0x9100_0421,                 // add x1, x1, #1
            tbz_word(true, 1, 0, -1),    // tbnz x1, #0, -4 (back to add)
            0xAA01_03E0,                 // mov x0, x1
            RET,
        ],
    );
    // add -> 1 (bit set, branch back) -> add -> 2 (bit clear, exit)
    assert_eq!(it.call_function(to_guest(0x1000), &[0]).unwrap(), 2);
}

#[test]
fn simd_logic_and_scalar_fp_cvt() {
    // ldr q1,[x0]; mov v2.16b,v1; str q2,[x1]; ret
    let mut it = Interpreter::new();
    place(
        &mut it,
        0x1000,
        &[0x3DC0_0001, 0x4EA1_1C22, 0x3D80_0022, RET],
    );
    let input: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    it.mem.write_bytes_at(to_guest(0x8000), &input).unwrap();
    it.call_function(to_guest(0x1000), &[to_guest(0x8000), to_guest(0x8040)]).unwrap();
    let out = it.mem.read(0x8040, 16).unwrap();
    assert_eq!(&out[..], &input[..], "mov.16b vD,vN must copy all 16 bytes");

    // ldr d1,[x0]; sshll v2.2d,v1.2s,#0; scvtf d1,d2; str d1,[x1]; ret
    let mut it = Interpreter::new();
    place(
        &mut it,
        0x1000,
        &[0xFD40_0001, 0x0F20_A422, 0x5E61_D841, 0xFD00_0021, RET],
    );
    let value: i32 = -3;
    it.mem.write_bytes_at(to_guest(0x8000), &value.to_le_bytes()).unwrap();
    it.mem.write_bytes_at(to_guest(0x8004), &0i32.to_le_bytes()).unwrap();
    it.call_function(to_guest(0x1000), &[to_guest(0x8000), to_guest(0x8040)]).unwrap();
    let out = it.mem.read_u64(0x8040).unwrap();
    assert_eq!(out, (-3.0f64).to_bits(), "sshll + scvtf d1,d2");

    // ldr d1,[x0]; ushll v2.2d,v1.2s,#4; ucvtf d1,d2; str d1,[x1]; ret
    let mut it = Interpreter::new();
    place(
        &mut it,
        0x1000,
        &[0xFD40_0001, 0x2F24_A422, 0x7E61_D841, 0xFD00_0021, RET],
    );
    it.mem.write_bytes_at(to_guest(0x8000), &0xFFFF_FFF0u32.to_le_bytes()).unwrap();
    it.mem.write_bytes_at(to_guest(0x8004), &1i32.to_le_bytes()).unwrap();
    it.call_function(to_guest(0x1000), &[to_guest(0x8000), to_guest(0x8040)]).unwrap();
    let out = it.mem.read_u64(0x8040).unwrap();
    let expected = (((0xFFFF_FFF0u32 as u64) << 4) as f64).to_bits();
    assert_eq!(out, expected);
}

#[test]
fn simd_movi_and_fptoint() {
    // movi v1.16b, #0x12; str q1, [x0]; ret
    let mut it = Interpreter::new();
    place(&mut it, 0x1000, &[0x4F00_E641, 0x3D80_0021, RET]);
    it.call_function(to_guest(0x1000), &[to_guest(0x8000), to_guest(0x8100)]).unwrap();
    let out = it.mem.read(0x8100, 16).unwrap();
    assert_eq!(out, [0x12u8; 16].to_vec());

    // movi v1.4h, #0x1234? not encodable; test 4h #0x12, lsl #0; and
    // ldr d2,[x0]; fcvtzs d1,d2; str d1,[x1]; ret
    let mut it = Interpreter::new();
    place(&mut it, 0x1000, &[0xFD40_0002, 0x5EE1_B841, 0xFD00_0021, RET]);
    it.mem.write_bytes_at(to_guest(0x8000), &(-2.9f64).to_bits().to_le_bytes()).unwrap();
    it.call_function(to_guest(0x1000), &[to_guest(0x8000), to_guest(0x8040)]).unwrap();
    assert_eq!(it.mem.read_u64(0x8040).unwrap() as i64, -2);
}

#[test]
fn simd_unscaled_ldst_forms() {
    // fmov d0,x0; stur d0,[x1,#-8]; ldur d1,[x1,#-8]; fmov x0,d1; ret
    let mut it = Interpreter::new();
    place(
        &mut it,
        0x1000,
        &[0x9E67_0000, 0xFC1F_8020, 0xFC5F_8021, 0x9E66_0020, RET],
    );
    let bits = 3.25f64.to_bits();
    let got = it
        .call_function(to_guest(0x1000), &[bits, to_guest(0x8008)])
        .unwrap();
    assert_eq!(got, bits, "stur d0 / ldur d1");

    // movi v1.16b,#0x12; stur q1,[x1,#-16]; ldur q2,[x1,#-16]; ret
    let mut it = Interpreter::new();
    place(
        &mut it,
        0x1000,
        &[0x4F00_E641, 0x3C9F_0021, 0x3CDF_0022, RET],
    );
    it.call_function(to_guest(0x1000), &[0, to_guest(0x8010)]).unwrap();
    assert_eq!(&it.mem.read(0x8000, 16).unwrap()[..], &[0x12u8; 16]);
    assert_eq!(it.v[2], it.v[1]);
}

#[test]
fn fp_gp_rounding_modes() {
    // fmov d0,x0; <convert>; ret
    let cases: &[(u32, f64, i64)] = &[
        (0x9E64_0000, 2.5, 3),    // fcvtas (nearest, ties away)
        (0x9E64_0000, -2.5, -3),
        (0x9E60_0000, 2.5, 2),    // fcvtns (nearest, ties even)
        (0x9E60_0000, 3.5, 4),
        (0x9E78_0000, -2.9, -2),  // fcvtzs (truncate)
        (0x9E68_0000, 2.1, 3),    // fcvtps (ceil, signed)
        (0x9E70_0000, -2.1, -3),  // fcvtms (floor, signed)
    ];
    for &(cvt, input, expect) in cases {
        let mut it = Interpreter::new();
        place(&mut it, 0x1000, &[0x9E67_0000, cvt, RET]);
        let got = it.call_function(to_guest(0x1000), &[input.to_bits()]).unwrap() as i64;
        assert_eq!(got, expect, "cvt {cvt:#010x} input {input}");
    }
}

#[test]
fn cmp_branch_eq() {
    let mut it = Interpreter::new();
    place(
        &mut it,
        0x1000,
        &[0xF100_001F, 0x5400_0060, 0xD280_0020, RET, 0xD280_0040, RET],
    );
    assert_eq!(it.call_function(to_guest(0x1000), &[0]).unwrap(), 2);
    assert_eq!(it.call_function(to_guest(0x1000), &[5]).unwrap(), 1);
}

#[test]
fn csel_always_condition() {
    // cmp w3,#0 (Z=1); csel w0,w1,w2,al; ret -- AL must always pick w1
    let mut it = Interpreter::new();
    place(&mut it, 0x1000, &[0x7100_007F, 0x1A82_E020, RET]);
    assert_eq!(
        it.call_function(to_guest(0x1000), &[0, 11, 22, 0]).unwrap(),
        11
    );
}

#[test]
fn ldpsw_sign_extends() {
    let mut it = Interpreter::new();
    place(
        &mut it,
        0x1000,
        &[0x6940_0C02, 0xAA02_03E0, RET], // ldpsw x2,x3,[x0]; mov x0,x2; ret
    );
    it.mem.write_bytes_at(to_guest(0x8000), &0xFFFF_FFFFu32.to_le_bytes()).unwrap();
    it.mem.write_bytes_at(to_guest(0x8004), &5u32.to_le_bytes()).unwrap();
    let got = it.call_function(to_guest(0x1000), &[to_guest(0x8000)]).unwrap();
    assert_eq!(got as i64, -1);
    // x3 must also be sign-extended to 5 (upper bits zero)
    assert_eq!(it.regs[3], 5);
}

#[test]
fn rev16_and_cls() {
    // rev16 w0, w0; ret  (0x5AC0_0400)
    let mut it = Interpreter::new();
    place(&mut it, 0x1000, &[0x5AC0_0400, RET]);
    assert_eq!(
        it.call_function(to_guest(0x1000), &[0x1122_3344]).unwrap(),
        0x2211_4433
    );
    // cls w0, w0; ret (0x5AC0_1400)
    let mut it = Interpreter::new();
    place(&mut it, 0x1000, &[0x5AC0_1400, RET]);
    assert_eq!(it.call_function(to_guest(0x1000), &[0]).unwrap(), 31);
    assert_eq!(it.call_function(to_guest(0x1000), &[0xFFFF_FFFF]).unwrap(), 31);
    assert_eq!(it.call_function(to_guest(0x1000), &[1]).unwrap(), 30);
}

#[test]
fn cset_after_cmp() {
    // cmp w0, #0; cset w0, eq; ret
    let mut it = Interpreter::new();
    place(&mut it, 0x1000, &[0x7100_001F, 0x1A9F_17E0, RET]);
    assert_eq!(it.call_function(to_guest(0x1000), &[0]).unwrap(), 1);
    assert_eq!(it.call_function(to_guest(0x1000), &[7]).unwrap(), 0);
}

#[test]
fn guest_allocator_reuses_freed_blocks() {
    let mut it = Interpreter::new();
    let a = it.guest_alloc(64, 16).unwrap();
    assert_eq!(a & 15, 0);
    it.mem.write_bytes_at(a, b"freed-marker").unwrap();
    it.guest_free(a);
    let b = it.guest_alloc(32, 16).unwrap();
    assert_eq!(b, a, "allocator should reuse the freed block");
    it.mem.write_bytes_at(b, b"reused").unwrap();
    // The header must not corrupt adjacent allocations.
    let c = it.guest_alloc(16, 16).unwrap();
    assert_ne!(c, a);
    it.mem.write_bytes_at(c, b"next").unwrap();
    assert_eq!(&it.mem.bytes()[(c - shelled_interpreter::memory::guest_base()) as usize..][..4], b"next");
}

#[test]
fn guest_allocator_coalesces_and_ignores_double_free() {
    let mut it = Interpreter::new();
    let a = it.guest_alloc(64, 16).unwrap();
    let b = it.guest_alloc(64, 16).unwrap();
    let _c = it.guest_alloc(64, 16).unwrap();
    assert_eq!(a & 15, 0);
    assert_eq!(b & 15, 0);
    it.guest_free(b);
    it.guest_free(b); // double free must be a no-op
    it.guest_free(a); // coalesces a + b
    let d = it.guest_alloc(128, 16).unwrap();
    assert_eq!(d, a, "coalesced free blocks should satisfy a larger request");
}

#[test]
fn guest_log_lines_are_bounded() {
    let mut it = Interpreter::new();
    for i in 0..6000 {
        it.log_line(&format!("line {i}"));
    }
    assert!(it.log_lines.len() <= 4096);
    assert_eq!(it.log_lines.last().unwrap(), "line 5999");
}

#[test]
fn dispatch_once_hot_slots_are_bounded() {
    let mut it = Interpreter::new();
    for pred in [1u64, 2, 0xFFFF_FFFF, 0x1_0000_0000, 0x1234_5678_9abc_def0, !0u64] {
        it.mark_dispatch_once(pred);
    }
}

extern "C" fn fake_make_block(
    _ctx: *mut std::ffi::c_void,
    _interp: *mut std::ffi::c_void,
    _name: *const u8,
    _regs: *mut shelled_interpreter::bridge::GuestRegs,
) -> u64 {
    0x5000_0000
}

#[test]
fn translates_noescape_stack_block() {
    use shelled_interpreter::bridge::BridgeKind;
    use shelled_interpreter::objc::translate_for_host;
    let mut it = Interpreter::new();
    it.note_block_isa(0, 0x7000_0000);
    it.bridge.register(
        "shelled_internal_objc_make_block",
        BridgeKind::HostCallback { cb: fake_make_block, ctx: std::ptr::null_mut() },
    );
    // Synthetic capturing block with clang NOESCAPE + GLOBAL + COPY_DISPOSE
    // + SIGNATURE flags.
    it.mem.write_u64(0x8000, 0x7000_0000).unwrap();
    it.mem.write_u32(0x8008, 0xD080_0000).unwrap();
    it.mem.write_u32(0x800C, 0).unwrap();
    it.mem.write_u64(0x8010, to_guest(0x9000)).unwrap();
    it.mem.write_u64(0x8018, to_guest(0x8200)).unwrap();
    it.mem.write_u64(0x8200, 0).unwrap();
    it.mem.write_u64(0x8208, 0x30).unwrap();
    it.mem.write_u64(0x8210, 0).unwrap();
    it.mem.write_u64(0x8020, 0x1111).unwrap();
    assert_eq!(translate_for_host(&mut it, to_guest(0x8000)), 0x5000_0000);
}

#[test]
fn negative_translation_cache_reprobes_changed_header() {
    use shelled_interpreter::bridge::BridgeKind;
    use shelled_interpreter::objc::translate_for_host;
    let mut it = Interpreter::new();
    it.note_block_isa(0, 0x7000_0000);
    it.bridge.register(
        "shelled_internal_objc_make_block",
        BridgeKind::HostCallback { cb: fake_make_block, ctx: std::ptr::null_mut() },
    );
    // Plain guest buffer: translated unchanged and negatively cached.
    it.mem.write(0x8000, &[0u8; 32]).unwrap();
    assert_eq!(translate_for_host(&mut it, to_guest(0x8000)), to_guest(0x8000));
    // Rewrite the same address as a valid stack block; the header
    // fingerprint changed, so the negative cache must miss and re-probe.
    it.mem.write_u64(0x8000, 0x7000_0000).unwrap();
    it.mem.write_u32(0x8008, 0x5200_0000).unwrap();
    it.mem.write_u64(0x8010, to_guest(0x9000)).unwrap();
    it.mem.write_u64(0x8018, to_guest(0x8200)).unwrap();
    it.mem.write_u64(0x8200, 0).unwrap();
    it.mem.write_u64(0x8208, 0x30).unwrap();
    assert_eq!(translate_for_host(&mut it, to_guest(0x8000)), 0x5000_0000);
}

#[test]
fn translates_guest_class_pointer_argument() {
    use shelled_interpreter::objc::translate_for_host;
    let mut it = Interpreter::new();
    let guest_cls = to_guest(0x4000);
    let host_cls = 0x6000_0000u64;
    it.objc_class_by_ptr.insert(guest_cls, host_cls);
    it.mark_class_page(guest_cls);
    assert_eq!(translate_for_host(&mut it, guest_cls), host_cls);
}
