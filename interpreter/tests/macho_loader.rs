use shelled_interpreter::interpreter::Interpreter;
use shelled_interpreter::macho::load_dylib;
use shelled_interpreter::memory::to_guest;

fn put32(b: &mut [u8], off: usize, v: u32) { b[off..off + 4].copy_from_slice(&v.to_le_bytes()); }
fn put64(b: &mut [u8], off: usize, v: u64) { b[off..off + 8].copy_from_slice(&v.to_le_bytes()); }
fn put16(b: &mut [u8], off: usize, v: u16) { b[off..off + 2].copy_from_slice(&v.to_le_bytes()); }
fn putstr(b: &mut [u8], off: usize, s: &str) { b[off..off + s.len()].copy_from_slice(s.as_bytes()); }

const RET: u32 = 0xD65F_03C0;

fn build_dylib() -> Vec<u8> {
    let mut b = vec![0u8; 0x6000];
    let code = 0x1000usize;
    put32(&mut b, code, 0xAA00_03E2); // mov x2, x0
    put32(&mut b, code + 4, 0x8B01_0000); // add x0, x0, x1
    put32(&mut b, code + 8, 0x9B02_7C00); // mul x0, x0, x2
    put32(&mut b, code + 12, RET);
    let c = code + 0x100;
    put32(&mut b, c, 0xA9BF_7BFD); // stp x29, x30, [sp, #-16]!
    put32(&mut b, c + 4, 0x9100_03FD); // mov x29, sp
    put32(&mut b, c + 8, 0xF000_0010); // adrp x16, +3 pages
    put32(&mut b, c + 12, 0xF940_0A10); // ldr x16, [x16, #0x10]
    put32(&mut b, c + 16, 0x9000_0000); // adrp x0, +0 pages
    put32(&mut b, c + 20, 0x9108_0000); // add x0, x0, #0x200
    put32(&mut b, c + 24, 0xD63F_0200); // blr x16
    put32(&mut b, c + 28, 0xA8C1_7BFD); // ldp x29, x30, [sp], #16
    put32(&mut b, c + 32, RET);
    putstr(&mut b, code + 0x200, "hello from ctor\0");
    put64(&mut b, 0x4000, to_guest(code + 0x100));

    put32(&mut b, 0, 0xfeed_facf);
    put32(&mut b, 4, 0x0100_000c);
    put32(&mut b, 8, 0);
    put32(&mut b, 12, 6);
    put32(&mut b, 16, 4);
    let sizeofcmds: u32 = (72 + 80) + (72 + 2 * 80) + 24 + 80;
    put32(&mut b, 20, sizeofcmds);
    put32(&mut b, 24, 0);
    put32(&mut b, 28, 0);

    let mut off = 32usize;
    put32(&mut b, off, 0x19);
    put32(&mut b, off + 4, 152);
    putstr(&mut b, off + 8, "__TEXT");
    put64(&mut b, off + 24, 0);
    put64(&mut b, off + 32, 0x3000);
    put64(&mut b, off + 40, 0);
    put64(&mut b, off + 48, 0x3000);
    put32(&mut b, off + 56, 5);
    put32(&mut b, off + 60, 5);
    put32(&mut b, off + 64, 1);
    put32(&mut b, off + 68, 0);
    let s = off + 72;
    putstr(&mut b, s, "__text");
    putstr(&mut b, s + 16, "__TEXT");
    put64(&mut b, s + 32, code as u64);
    put64(&mut b, s + 40, 0x300);
    put32(&mut b, s + 48, code as u32);
    put32(&mut b, s + 52, 2);
    put32(&mut b, s + 64, 0x8000_0400);
    off += 152;

    put32(&mut b, off, 0x19);
    put32(&mut b, off + 4, 232);
    putstr(&mut b, off + 8, "__DATA");
    put64(&mut b, off + 24, 0x4000);
    put64(&mut b, off + 32, 0x1000);
    put64(&mut b, off + 40, 0x4000);
    put64(&mut b, off + 48, 0x1000);
    put32(&mut b, off + 56, 3);
    put32(&mut b, off + 60, 3);
    put32(&mut b, off + 64, 2);
    put32(&mut b, off + 68, 0);
    let s = off + 72;
    putstr(&mut b, s, "__mod_init_func");
    putstr(&mut b, s + 16, "__DATA");
    put64(&mut b, s + 32, 0x4000);
    put64(&mut b, s + 40, 8);
    put32(&mut b, s + 48, 0x4000);
    put32(&mut b, s + 64, 9);
    let s2 = s + 80;
    putstr(&mut b, s2, "__la_symbol_ptr");
    putstr(&mut b, s2 + 16, "__DATA");
    put64(&mut b, s2 + 32, 0x4010);
    put64(&mut b, s2 + 40, 8);
    put32(&mut b, s2 + 48, 0x4010);
    put32(&mut b, s2 + 64, 7);
    put32(&mut b, s2 + 68, 0);
    off += 232;

    put32(&mut b, off, 0x2);
    put32(&mut b, off + 4, 24);
    put32(&mut b, off + 8, 0x5000);
    put32(&mut b, off + 12, 3);
    put32(&mut b, off + 16, 0x5200);
    put32(&mut b, off + 20, 64);
    off += 24;

    put32(&mut b, off, 0xb);
    put32(&mut b, off + 4, 80);
    put32(&mut b, off + 24, 2);
    put32(&mut b, off + 28, 1);
    put32(&mut b, off + 56, 0x5100);
    put32(&mut b, off + 60, 1);
    off += 80;
    assert_eq!(off, 32 + sizeofcmds as usize);

    putstr(&mut b, 0x5200 + 1, "_compute");
    putstr(&mut b, 0x5200 + 10, "_ctor");
    putstr(&mut b, 0x5200 + 16, "_shelled_log");

    let sym = |b: &mut Vec<u8>, i: usize, strx: u32, ty: u8, sect: u8, val: u64| {
        let base = 0x5000 + i * 16;
        put32(b, base, strx);
        b[base + 4] = ty;
        b[base + 5] = sect;
        put16(b, base + 6, 0);
        put64(b, base + 8, val);
    };
    sym(&mut b, 0, 1, 0x0f, 1, code as u64);
    sym(&mut b, 1, 10, 0x0f, 1, (code + 0x100) as u64);
    sym(&mut b, 2, 16, 0x01, 0, 0);

    put32(&mut b, 0x5100, 2);
    b
}

#[test]
fn loads_and_runs_handmade_dylib() {
    let mut it = Interpreter::new();
    let data = build_dylib();
    let image = load_dylib(&mut it, "handmade.dylib", &data).expect("load");
    assert_eq!(image.constructors.len(), 1);
    let compute = image.exports["compute"];
    assert_eq!(compute, to_guest(0x1000));

    let ctor = image.constructors[0];
    it.call_function(ctor, &[0, 0]).expect("ctor runs");
    assert!(
        it.log_lines.iter().any(|l| l == "hello from ctor"),
        "log_lines: {:?}",
        it.log_lines
    );

    assert_eq!(it.call_function(compute, &[2, 3]).unwrap(), 10);
    assert_eq!(it.call_function(compute, &[20, 22]).unwrap(), 840);
}

#[test]
fn loads_multiple_images_at_distinct_slides() {
    let mut it = Interpreter::new();
    let data = build_dylib();
    let image1 = load_dylib(&mut it, "first.dylib", &data).expect("load first");
    let image2 = load_dylib(&mut it, "second.dylib", &data).expect("load second");
    assert_ne!(image1.exports["compute"], image2.exports["compute"]);
    assert_eq!(it.call_function(image1.exports["compute"], &[2, 3]).unwrap(), 10);
    assert_eq!(it.call_function(image2.exports["compute"], &[4, 5]).unwrap(), 36);
    for image in [image1, image2] {
        for ctor in image.constructors {
            it.call_function(ctor, &[0, 0]).expect("ctor");
        }
    }
    assert_eq!(it.log_lines.iter().filter(|l| l.as_str() == "hello from ctor").count(), 2);
}

#[test]
fn rejects_non_macho() {
    let mut it = Interpreter::new();
    let err = match load_dylib(&mut it, "junk", b"not a macho at all......") {
        Ok(_) => panic!("junk must not load"),
        Err(e) => e,
    };
    assert!(err.contains("Mach-O") || err.contains("CPU"), "err: {err}");
}
