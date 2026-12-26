use shelled_interpreter::interpreter::Interpreter;
use shelled_interpreter::memory::to_guest;
use std::time::Instant;

fn place(it: &mut Interpreter, offset: usize, words: &[u32]) {
    for (i, w) in words.iter().enumerate() {
        it.mem.write_u32(offset + i * 4, *w).unwrap();
    }
}

fn main() {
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
}
