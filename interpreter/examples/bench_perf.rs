use shelled_interpreter::interpreter::Interpreter;
use shelled_interpreter::memory::to_guest;
use std::time::Instant;

fn place(it: &mut Interpreter, offset: usize, words: &[u32]) {
    for (i, w) in words.iter().enumerate() {
        it.mem.write_u32(offset + i * 4, *w).unwrap();
    }
}

fn main() {
    #[cfg(debug_assertions)]
    eprintln!(
        "WARNING: bench compiled without optimizations (dev profile); \
         numbers are meaningless. Run with: cargo run --release --example bench_perf"
    );
    let iters: u64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(5_000_000);
    let rounds: u64 = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(20);
    let mut it = Interpreter::new();

    // sum loop with prologue/epilogue-like memory traffic:
    // sub sp,sp,#16 ; str x0,[sp] ; stp x29,x30,[sp,#-16]!
    // movz x1,#0
    // loop: ldr x2,[sp] ; add x1,x1,x2 ; subs x0,x0,#1 ; b.ne loop
    // mov x0,x1 ; ldp x29,x30,[sp],#16 ; add sp,sp,#16 ; ret
    place(
        &mut it,
        0x10000,
        &[
            0xD100_43FF, // sub sp, sp, #16
            0xF900_03E0, // str x0, [sp]
            0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
            0xD280_0001, // movz x1, #0
            0xF940_0BE2, // ldr x2, [sp, #16] (old sp slot)
            0x8B02_0021, // add x1, x1, x2
            0xF100_0400, // subs x0, x0, #1
            0x54FF_FFA1, // b.ne -12 (back to ldr)
            0xAA01_03E0, // mov x0, x1
            0xA8C1_7BFD, // ldp x29, x30, [sp], #16
            0x9100_43FF, // add sp, sp, #16
            0xD65F_03C0, // ret
        ],
    );
    let addr = to_guest(0x10000);
    // warmup
    let _ = it.call_function(addr, &[1000]).unwrap();
    let start = Instant::now();
    let mut total = 0u64;
    for _ in 0..rounds {
        total = total.wrapping_add(it.call_function(addr, &[iters]).unwrap());
    }
    let elapsed = start.elapsed();
    let guest_insns = iters * rounds * 4; // ldr, add, subs, b.ne per iteration
    println!(
        "loop: {:?} total={} guest_insns~{:.2}M  {:.2} Minsn/s",
        elapsed,
        total,
        guest_insns as f64 / 1e6,
        guest_insns as f64 / elapsed.as_secs_f64() / 1e6
    );

    // Straight-line code with heavy load/store/mov/add mix (no control flow)
    let mut words = Vec::new();
    for _ in 0..1024 {
        words.push(0x9100_0400); // add x0, x0, #1
        words.push(0xF900_03E0); // str x0, [sp]
        words.push(0xF940_03E1); // ldr x1, [sp]
        words.push(0xAA01_03E0); // mov x0, x1
    }
    words.push(0xD65F_03C0);
    place(&mut it, 0x20000, &words);
    let addr2 = to_guest(0x20000);
    let call_iters: u64 = 200_000;
    // warmup
    let _ = it.call_function(addr2, &[0]).unwrap();
    let start = Instant::now();
    let mut total3 = 0u64;
    for _ in 0..call_iters {
        total3 = total3.wrapping_add(it.call_function(addr2, &[0]).unwrap());
    }
    let elapsed3 = start.elapsed();
    let insns3 = call_iters * (1024 * 4 + 1);
    println!(
        "straight: {:?} total={} guest_insns~{:.2}M  {:.2} Minsn/s",
        elapsed3,
        total3,
        insns3 as f64 / 1e6,
        insns3 as f64 / elapsed3.as_secs_f64() / 1e6
    );

    // Call/ret pattern: one BL to a tiny leaf per iteration. Exercises the
    // block-to-block transition path (LR write, decode-cache lookup for two
    // blocks, fallthrough chaining) that the loop/straight patterns skip.
    place(&mut it, 0x30000, &[0x9100_0400, 0xD65F_03C0]); // add x0,x0,#1 ; ret
    let leaf_addr = 0x30000u64;
    let main_addr = 0x30100u64;
    let bl_from = main_addr + 8; // after prologue + movz
    // bl leaf: imm26 = (leaf - bl_from) / 4
    let bl_imm = ((leaf_addr as i64 - bl_from as i64) / 4) & 0x3FF_FFFF;
    let bl_word = (0x9400_0000u64 | (bl_imm as u64 & 0x03FF_FFFF)) as u32;
    let iters2 = 20_000u64;
    let movz = 0xD280_0000u32 | (((iters2 & 0xFFFF) as u32) << 5) | 1;
    place(
        &mut it,
        main_addr as usize,
        &[
            0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
            movz,        // movz x1, #iters2
            bl_word,     // bl leaf
            0xF100_0421, // subs x1, x1, #1
            0x54FF_FFC1, // b.ne back to bl (2 insns up)
            0xAA01_03E0, // mov x0, x1
            0xA8C1_7BFD, // ldp x29, x30, [sp], #16
            0xD65F_03C0, // ret
        ],
    );
    let _ = it.call_function(to_guest(main_addr as usize), &[0]).unwrap();
    let start4 = Instant::now();
    let mut total4 = 0u64;
    for _ in 0..2_000 {
        total4 = total4
            .wrapping_add(it.call_function(to_guest(main_addr as usize), &[0]).unwrap());
    }
    let elapsed4 = start4.elapsed();
    let insns4 = 2_000 * iters2 * 3; // bl, subs, b.ne per iteration
    println!(
        "calls: {:?} total={} guest_insns~{:.2}M  {:.2} Minsn/s",
        elapsed4,
        total4,
        insns4 as f64 / 1e6,
        insns4 as f64 / elapsed4.as_secs_f64() / 1e6
    );
}
