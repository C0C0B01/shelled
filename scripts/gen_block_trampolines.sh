#!/usr/bin/env bash
# Generates ios/Sources/CShelledBridge/block_trampolines.inc: a pool of
# arm64 method-IMP trampolines that invoke an interpreted block with the
# Objective-C block ABI (block, self, args...) and preserve GP/FP registers.
set -euo pipefail
N="${1:-1024}"
echo '// Generated file: arm64 block-IMP trampolines.'
echo '// Regenerate with: bash scripts/gen_block_trampolines.sh > ios/Sources/CShelledBridge/block_trampolines.inc'
echo '__asm__('
echo '".text\n"'
echo '".p2align 4\n"'
echo '".globl _shelled_block_imp_common\n"'
echo '"_shelled_block_imp_common:\n"'
echo '"adrp x17, _gShelledBlockImpSlots@PAGE\n"'
echo '"add x17, x17, _gShelledBlockImpSlots@PAGEOFF\n"'
echo '"add x16, x17, x16, lsl #5\n"'
echo '"sub sp, sp, #0x130\n"'
echo '"stp x29, x30, [sp, #0x50]\n"'
# xargs: [block, self, arg1..arg6, sret] -- method _cmd in x1 is dropped.
echo '"ldr x17, [x16, #8]\n"'
echo '"str x17, [sp, #0x00]\n"'
echo '"str x0, [sp, #0x08]\n"'
echo '"str x2, [sp, #0x10]\n"'
echo '"str x3, [sp, #0x18]\n"'
echo '"str x4, [sp, #0x20]\n"'
echo '"str x5, [sp, #0x28]\n"'
echo '"str x6, [sp, #0x30]\n"'
echo '"str x7, [sp, #0x38]\n"'
echo '"str x8, [sp, #0x40]\n"'
echo '"stp q0, q1, [sp, #0xb0]\n"'
echo '"stp q2, q3, [sp, #0xd0]\n"'
echo '"stp q4, q5, [sp, #0xf0]\n"'
echo '"stp q6, q7, [sp, #0x110]\n"'
echo '"ldr x0, [x16, #0]\n"'
echo '"ldr x1, [x16, #0x10]\n"'
echo '"mov x2, sp\n"'
echo '"mov x3, #9\n"'
echo '"add x4, sp, #0xb0\n"'
echo '"mov x5, #8\n"'
echo '"add x6, sp, #0x60\n"'
echo '"bl _shelled_invoke_guest_args_fp\n"'
echo '"ldr x1, [sp, #0x68]\n"'
echo '"ldr q0, [sp, #0x70]\n"'
echo '"ldr q1, [sp, #0x80]\n"'
echo '"ldr q2, [sp, #0x90]\n"'
echo '"ldr q3, [sp, #0xa0]\n"'
echo '"ldp x29, x30, [sp, #0x50]\n"'
echo '"add sp, sp, #0x130\n"'
echo '"ret\n"'
for ((i=0; i<N; i++)); do
  echo '".p2align 4\n"'
  echo "\".globl _shelled_block_imp_$i\\n\""
  echo "\"_shelled_block_imp_$i:\\n\""
  echo "\"mov x16, #$i\\n\""
  echo '"b _shelled_block_imp_common\n"'
done
echo '".section __DATA,__const\n"'
echo '".p2align 3\n"'
echo '".globl _gShelledBlockImpStubs\n"'
echo '"_gShelledBlockImpStubs:\n"'
for ((i=0; i<N; i++)); do
  echo "\".quad _shelled_block_imp_$i\\n\""
done
echo ');'
