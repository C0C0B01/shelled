// Host-side bridge: interpreted plugin code calls ordinary ElleKit /
// ObjC-runtime symbols; the interpreter traps each call here with the
// guest register file (GP + FP), and this shim performs the real native
// operation.
//
// Guest method IMPs / MSHookMessageEx replacements: native code cannot
// call a guest address directly, so `shelled_make_hook_imp` hands out an
// arm64 trampoline from a fixed pool. The trampoline preserves x0..x8
// (self, _cmd, args, sret) and q0..q7 (FP/HFA args), re-enters the
// interpreter via `shelled_invoke_guest_args_fp`, and restores x0/x1/q0/q1
// as the method result.
//
// Full host calls (guest -> host): `shelled_host_call_full` loads x0..x8
// and q0..q7 from arrays, calls the host function, and captures x0/x1/q0/q1
// so integer, floating-point, and small-struct results all round-trip.
//
// ObjC class registration: clang's ObjC metadata in a guest dylib is
// parsed by the Rust loader (`interpreter/src/objc.rs`); this shim
// performs the real `objc_allocateClassPair` / `class_addMethod` /
// protocol registration. Guest class-t structs are translated to the
// real host Class pointers by `shelled_objc_resolve_class()`.
//
// Guest constant strings and blocks are materialized as host NSStrings /
// host blocks (`shelled_internal_objc_make_string` /
// `shelled_internal_objc_make_block`) and substituted at host boundaries
// by `shelled_objc_translate_addr()`.
//
// dlopen/dlsym/dlclose/dlerror: the ONLY way guest images enter the
// interpreter is guest code calling dlopen(path). Nothing is scanned
// for or auto-loaded by the host.
//
// Hooking uses ElleKit exclusively: ShelledRuntime weak-links the vendored
// ElleKit, and MSHookMessageEx / LBHookMessage / MSHookFunction /
// MSHookMemory / LHHookFunctions all delegate to it (installing Shelled
// trampolines where a guest address must be called from native code).

#import "shelled_bridge.h"
#import <Foundation/Foundation.h>

// ShelledRuntime.m (same dylib): surfaces guest failures as a non-blocking
// alert with a disable toggle instead of failing silently.
extern void ShelledRuntimeReportError(const char *msg);
#import <Block.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <stdlib.h>
#import <string.h>
#include <pthread.h>

// ElleKit's Substrate/libhooker-compatible hook API. ShelledRuntime links
// against the vendored ElleKit and patched apps embed it, so hooking goes
// through ElleKit as the single backend. Weak-import keeps the bridge usable
// in hosts that provide ElleKit lazily; fallbacks below handle that case.
extern int LBHookMessage(Class cls, SEL sel, void *replacement, void *old_ptr)
    __attribute__((weak_import));
extern void MSHookMessageEx(Class cls, SEL sel, IMP replacement, IMP *old_imp)
    __attribute__((weak_import));
extern void MSHookFunction(void *target, void *replacement, void **old)
    __attribute__((weak_import));
extern void MSHookMemory(void *target, const void *data, size_t size)
    __attribute__((weak_import));
extern int LHHookFunctions(const void *hooks, int count)
    __attribute__((weak_import));

#define PTR(v)    ((void *)(uintptr_t)(v))
#define IDPTR(v)  ((__bridge id)(void *)(uintptr_t)(v))
#define CLSPTR(v) ((__bridge Class)(void *)(uintptr_t)(v))
#define SELPTR(v) ((SEL)(void *)(uintptr_t)(v))
#define UVAL(p)   ((uint64_t)(uintptr_t)(p))
#define UVALOBJ(p) ((uint64_t)(uintptr_t)(__bridge void *)(p))
#define UIMP(p)   ((uint64_t)(uintptr_t)(p))
#define PROTOPTR(v) ((__bridge Protocol *)(void *)(uintptr_t)(v))

extern uint64_t shelled_host_call_full(uint64_t fnptr, const uint64_t *xargs,
                                       const uint64_t *qargs, uint64_t *out);
extern uint64_t shelled_host_call_full_stack(uint64_t fnptr, const uint64_t *xargs,
                                             const uint64_t *qargs, uint64_t *out,
                                             const void *stack_src, uint64_t stack_bytes);
extern uint64_t shelled_host_call_gp(uint64_t fnptr, const uint64_t *xargs);
extern uint64_t shelled_host_call_gp_stack(uint64_t fnptr, const uint64_t *xargs,
                                           const void *stack_src, uint64_t stack_bytes);
extern uint64_t shelled_host_call_gp0(uint64_t fnptr);
extern uint64_t shelled_host_call_gp1(uint64_t fnptr, uint64_t a0);
extern uint64_t shelled_host_call_gp2(uint64_t fnptr, uint64_t a0, uint64_t a1);
extern uint64_t shelled_host_call_gp3(uint64_t fnptr, uint64_t a0, uint64_t a1, uint64_t a2);
extern uint64_t shelled_objc_snapshot_block(void *interp, uint64_t guest_block, uint64_t *out_invoke);
extern int shelled_guest_is_mapped(void *handle);

static uint64_t g_shelled_guest_base = 0;
// Host block isa addresses resolved at bridge registration; used to identify
// guest block literals regardless of compiler flags/refcount bits.
static uint64_t g_block_isas[5] = {0, 0, 0, 0, 0};
static inline int is_guest_addr(uint64_t v) {
    uint64_t base = g_shelled_guest_base;
    if (base == 0) {
        base = shelled_guest_base();
        g_shelled_guest_base = base;
    }
    return v >= base && (v - base) < (128ull << 20);
}

static void *g_guest_mem_interp = NULL;
static uint8_t *g_guest_mem_ptr = NULL;
static int g_guest_mem_mapped = 0;
static inline uint8_t *guest_mem_base(void *interp) {
    if (g_guest_mem_interp != interp || !g_guest_mem_ptr) {
        g_guest_mem_ptr = shelled_guest_mem_ptr(interp);
        g_guest_mem_interp = interp;
        g_guest_mem_mapped = shelled_guest_is_mapped(interp);
    }
    return g_guest_mem_ptr;
}
static inline int guest_is_host_mapped(void *interp) {
    (void)guest_mem_base(interp);
    return g_guest_mem_mapped;
}

// Direct access to guest memory while the host bridge already holds the
// interpreter lock. Returns NULL for host addresses/out-of-range requests.
static inline uint8_t *guest_mem_at(void *interp, uint64_t addr, size_t len) {
    if (!is_guest_addr(addr)) return NULL;
    uint64_t off = addr - g_shelled_guest_base;
    const uint64_t size = 128ull << 20;
    if (len > size || off > size - len) return NULL;
    uint8_t *base = guest_mem_base(interp);
    return base ? base + off : NULL;
}

static inline uint64_t guest_read_u64(void *interp, uint64_t addr) {
    uint8_t *p = guest_mem_at(interp, addr, 8);
    if (!p) return 0;
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void guest_write_u64(void *interp, uint64_t addr, uint64_t v) {
    uint8_t *p = guest_mem_at(interp, addr, 8);
    if (p) memcpy(p, &v, sizeof(v));
}

static inline int guest_mem_read(void *interp, uint64_t addr, void *buf, size_t len) {
    uint8_t *p = guest_mem_at(interp, addr, len);
    if (p) {
        memcpy(buf, p, len);
        return 0;
    }
    return shelled_guest_read_bytes(interp, addr, (uint8_t *)buf, len);
}

static inline int guest_mem_write(void *interp, uint64_t addr, const void *buf, size_t len) {
    uint8_t *p = guest_mem_at(interp, addr, len);
    if (p) {
        memcpy(p, buf, len);
        return 0;
    }
    return shelled_guest_write_bytes(interp, addr, (const uint8_t *)buf, len);
}

// Direct-mapped cache for stable guest translations (cfstrings/global blocks
// and heap-resident blocks). Guest stack addresses are intentionally excluded
// because stack block captures change at the same address.
static inline int guest_may_be_cfstring(void *interp, uint64_t addr);
static inline int guest_may_be_class(void *interp, uint64_t addr);
static inline int guest_arg_needs_xlate(void *interp, uint64_t addr);

typedef struct {
    const void *interp;
    uint64_t guest;
    uint64_t host;
} ShelledXlateEntry;
#define XLATE_CACHE_SIZE 4096
static ShelledXlateEntry g_xlate_cache[XLATE_CACHE_SIZE];

static inline uint32_t shelled_mix64(uint64_t x) {
    x *= 0x9E3779B97F4A7C15ull;
    x ^= x >> 32;
    return (uint32_t)x;
}

static inline uint32_t xlate_slot(uint64_t addr) {
    return shelled_mix64(addr) & (XLATE_CACHE_SIZE - 1);
}

static inline int xlate_cacheable(void *interp, uint64_t addr) {
    // Only immutable guest translations (cfstrings, classes) may be cached
    // here. Global blocks are already cached by exact address in the Rust
    // translation cache; page-level block bitsets must never make transient
    // stack/heap blocks on the same page cacheable.
    return guest_may_be_cfstring(interp, addr) ||
           guest_may_be_class(interp, addr);
}

static inline uint64_t xlate_cache_lookup_raw(void *interp, uint64_t addr) {
    ShelledXlateEntry *e = &g_xlate_cache[xlate_slot(addr)];
    if (e->guest == addr && e->interp == interp && e->host != 0) {
        return e->host;
    }
    return 0;
}

static inline uint64_t xlate_cache_lookup(void *interp, uint64_t addr) {
    if (!xlate_cacheable(interp, addr)) return 0;
    return xlate_cache_lookup_raw(interp, addr);
}

static inline void xlate_cache_store_raw(void *interp, uint64_t guest, uint64_t host) {
    if (host == 0 || host == guest) return;
    ShelledXlateEntry *e = &g_xlate_cache[xlate_slot(guest)];
    e->interp = interp;
    e->guest = guest;
    e->host = host;
}

static inline void xlate_cache_store(void *interp, uint64_t guest, uint64_t host) {
    if (!xlate_cacheable(interp, guest)) return;
    xlate_cache_store_raw(interp, guest, host);
}

static const char *guest_cstr_ptr(void *interp, uint64_t addr) {
    if (!is_guest_addr(addr)) return NULL;
    uint64_t off = addr - g_shelled_guest_base;
    const uint64_t size = 128ull << 20;
    size_t max = (off < size) ? (size_t)(size - off) : 0;
    if (max > (1u << 20)) max = 1u << 20;
    if (max == 0) return NULL;
    uint8_t *p = guest_mem_at(interp, addr, max);
    if (!p) return NULL;
    size_t len = strnlen((const char *)p, max);
    if (len >= max) return NULL;
    return (const char *)p;
}

static NSString *guest_cstr(void *interp, uint64_t addr) {
    const char *direct = guest_cstr_ptr(interp, addr);
    if (direct) {
        NSString *s = [[NSString alloc] initWithBytes:direct
                                               length:strlen(direct)
                                             encoding:NSUTF8StringEncoding];
        return s ?: @"";
    }
    const char *s = shelled_guest_read_cstr(interp, addr);
    if (!s) return @"";
    return [NSString stringWithUTF8String:s] ?: @"";
}

static inline uint64_t xlate(void *interp, uint64_t val) {
    if (!is_guest_addr(val)) return val;
    uint64_t cached = xlate_cache_lookup(interp, val);
    if (cached) return cached;
    // Prefilter with the same structural probe the arg path uses so plain
    // guest data pointers (stack byrefs, ARC slots, buffers) never cross
    // the FFI boundary. Anything Rust would positively translate is
    // covered by one of these three checks (cfstring/class page bitsets
    // or a block-shaped header).
    if (!guest_may_be_cfstring(interp, val) && !guest_may_be_class(interp, val) &&
        !guest_arg_needs_xlate(interp, val)) {
        return val;
    }
    uint64_t t = shelled_objc_translate_addr(interp, val);
    if (t != val && t != 0) xlate_cache_store(interp, val, t);
    return t;
}

// Translate a call argument only when its signature slot can carry a guest
// cfstring/class/block pointer. Page bitsets are checked once per arg.
static inline uint64_t arg_translate(void *interp, uint64_t v, int do_xlate) {
    if (!do_xlate || !is_guest_addr(v)) return v;
    if (guest_may_be_cfstring(interp, v) || guest_may_be_class(interp, v)) {
        uint64_t cached = xlate_cache_lookup_raw(interp, v);
        if (cached) return cached;
        uint64_t t = shelled_objc_translate_addr(interp, v);
        if (t != v && t != 0) {
            xlate_cache_store_raw(interp, v, t);
            return t;
        }
        return v;
    }
    if (guest_arg_needs_xlate(interp, v)) {
        uint64_t t = shelled_objc_translate_addr(interp, v);
        if (t != v && t != 0) return t;
    }
    return v;
}

// Cache guest class/metaclass pointer -> registered host Class. Class
// references are immutable once an image is loaded, so every
// `[GuestClass ...]` send can skip a Rust-side hash lookup after the first.
typedef struct {
    const void *interp;
    uint64_t guest;
    uint64_t host;
} ShelledClassCacheEntry;
#define SHELLED_CLASS_CACHE_SIZE 2048
static ShelledClassCacheEntry g_class_cache[SHELLED_CLASS_CACHE_SIZE];

static inline uint64_t resolve_guest_class(void *interp, uint64_t val) {
    if (!is_guest_addr(val)) return val;
    ShelledClassCacheEntry *e = &g_class_cache[shelled_mix64(val) & (SHELLED_CLASS_CACHE_SIZE - 1)];
    if (e->interp == interp && e->guest == val && e->host) return e->host;
    uint64_t cls = shelled_objc_resolve_class(interp, val);
    if (cls && cls != val) {
        e->interp = interp;
        e->guest = val;
        e->host = cls;
        return cls;
    }
    return val;
}

static inline uint64_t guest_receiver(void *interp, uint64_t val) {
    if (!is_guest_addr(val)) return val;
    if (guest_may_be_cfstring(interp, val)) {
        uint64_t cached = xlate_cache_lookup_raw(interp, val);
        if (cached) return cached;
        uint64_t t = shelled_objc_translate_addr(interp, val);
        if (t != val && t != 0) {
            xlate_cache_store_raw(interp, val, t);
            return t;
        }
        return val;
    }
    if (guest_may_be_class(interp, val)) {
        uint64_t cached = xlate_cache_lookup_raw(interp, val);
        if (cached) return cached;
        return resolve_guest_class(interp, val);
    }
    if (guest_arg_needs_xlate(interp, val)) {
        uint64_t t = shelled_objc_translate_addr(interp, val);
        if (t != val && t != 0) return t;
    }
    return val;
}

static void *g_cfstr_interp = NULL;
static const uint64_t *g_cfstr_pages = NULL;
static size_t g_cfstr_words = 0;

static inline int guest_may_be_cfstring(void *interp, uint64_t addr) {
    if (g_cfstr_interp != interp || !g_cfstr_pages) {
        size_t words = 0;
        g_cfstr_pages = shelled_cfstring_pages_ptr(interp, &words);
        g_cfstr_words = words;
        g_cfstr_interp = interp;
    }
    if (!g_cfstr_pages) return 0;
    uint64_t off = addr - g_shelled_guest_base;
    size_t page = (size_t)(off >> 12);
    size_t word = page >> 6;
    return word < g_cfstr_words &&
           (g_cfstr_pages[word] & (1ull << (page & 63))) != 0;
}

static void *g_class_pages_interp = NULL;
static const uint64_t *g_class_pages = NULL;
static size_t g_class_words = 0;

static inline int guest_may_be_class(void *interp, uint64_t addr) {
    if (g_class_pages_interp != interp || !g_class_pages) {
        size_t words = 0;
        g_class_pages = shelled_class_pages_ptr(interp, &words);
        g_class_words = words;
        g_class_pages_interp = interp;
    }
    if (!g_class_pages) return 0;
    uint64_t off = addr - g_shelled_guest_base;
    size_t page = (size_t)(off >> 12);
    size_t word = page >> 6;
    return word < g_class_words &&
           (g_class_pages[word] & (1ull << (page & 63))) != 0;
}

// Negative fingerprint cache for plain guest data pointers evaluated by the
// C argument prefilter. Page transitions are checked before this cache, and
// the 32-byte header fingerprint invalidates on any block-header rewrite.
typedef struct {
    const void *interp;
    uint64_t addr;
    uint64_t fp;
} ShelledPlainNegEntry;
#define SHELLED_PLAIN_NEG_SIZE 4096
static ShelledPlainNegEntry g_plain_neg[SHELLED_PLAIN_NEG_SIZE];

static inline int plain_neg_hit(void *interp, uint64_t addr, uint64_t fp) {
    ShelledPlainNegEntry *e =
        &g_plain_neg[shelled_mix64(addr) & (SHELLED_PLAIN_NEG_SIZE - 1)];
    return e->interp == interp && e->addr == addr && e->fp == fp;
}

static inline void plain_neg_store(void *interp, uint64_t addr, uint64_t fp) {
    ShelledPlainNegEntry *e =
        &g_plain_neg[shelled_mix64(addr) & (SHELLED_PLAIN_NEG_SIZE - 1)];
    e->interp = interp;
    e->addr = addr;
    e->fp = fp;
}

// Cheap C-side prefilter for guest argument translation. The Rust
// translator changes guest constant strings, blocks, and guest class
// pointers; everything else (the common case: guest stack/heap data
// pointers) passes through unchanged. Avoid crossing the FFI boundary.
static inline int guest_arg_needs_xlate(void *interp, uint64_t addr) {
    if (!is_guest_addr(addr)) return 0;
    if (addr & 7) return 0;
    // Caller (arg_translate) already checked cfstring/class page bitsets.
    uint8_t *p = guest_mem_at(interp, addr, 32);
    if (!p) return 0;
    uint64_t a, b, c, d;
    memcpy(&a, p, sizeof(a));
    memcpy(&b, p + 8, sizeof(b));
    memcpy(&c, p + 16, sizeof(c));
    memcpy(&d, p + 24, sizeof(d));
    uint64_t fp = a ^ ((b << 13) | (b >> 51)) ^ ((c << 29) | (c >> 35))
                    ^ ((d << 47) | (d >> 17));
    fp *= 0x9E3779B97F4A7C15ull;
    fp ^= fp >> 32;
    if (plain_neg_hit(interp, addr, fp)) return 0;
    uint64_t isa = a;
    int known_block = 0;
    if (isa != 0) {
        for (int i = 0; i < 5; i++) {
            if (g_block_isas[i] == isa) { known_block = 1; break; }
        }
    }
    if (!known_block) {
        uint32_t flags;
        memcpy(&flags, p + 8, sizeof(flags));
        // BLOCK_IS_GLOBAL | BLOCK_HAS_COPY_DISPOSE | BLOCK_HAS_SIGNATURE
        if ((flags & 0x52000000u) == 0) goto not_xlate;
        // Real block flags have no low-order refcount/unknown bits set;
        // bit 23 (BLOCK_IS_NOESCAPE) is a valid compiler flag on
        // NS_NOESCAPE blocks.
        if ((flags & ~(1u << 23) & 0x00FFFFFFu) != 0) goto not_xlate;
    }
    if (isa && is_guest_addr(isa)) goto not_xlate;
    uint64_t invoke = c, desc = d;
    if (!is_guest_addr(invoke)) goto not_xlate;
    uint8_t *dp = guest_mem_at(interp, desc, 16);
    if (!dp) goto not_xlate;
    uint64_t size;
    memcpy(&size, dp + 8, sizeof(size));
    if (size < 32 || size > (1ull << 20)) goto not_xlate;
    if (!guest_mem_at(interp, addr, (size_t)size)) goto not_xlate;
    return 1;
not_xlate:
    plain_neg_store(interp, addr, fp);
    return 0;
}

// Fast C-string view for runtime lookups (class/selector/path names):
// guest C strings point directly into the guest backing buffer (valid host
// memory); cfstrings translate to a host NSString held alive in *holder.
static const char *string_any_cstr(void *interp, uint64_t addr, NSString *__strong *holder) {
    *holder = nil;
    if (is_guest_addr(addr)) {
        if (guest_may_be_cfstring(interp, addr)) {
            uint64_t t = xlate(interp, addr);
            if (t != addr && t != 0 && !is_guest_addr(t)) {
                NSString *s = (__bridge NSString *)(void *)(uintptr_t)t;
                *holder = s;
                return s.UTF8String;
            }
        }
        const char *direct = guest_cstr_ptr(interp, addr);
        if (direct) return direct;
        NSString *s = guest_cstr(interp, addr);
        *holder = s;
        return s.UTF8String;
    }
    return addr ? (const char *)(uintptr_t)addr : "";
}

// Accepts a host NSString / C string pointer, a guest C string, or a
// guest `__cfstring` constant (which is materialized as a host NSString).
static NSString *string_any(void *interp, uint64_t addr) {
    if (is_guest_addr(addr)) {
        uint64_t t = xlate(interp, addr);
        if (t != addr && !is_guest_addr(t) && t != 0) {
            return (__bridge NSString *)(void *)(uintptr_t)t;
        }
        return guest_cstr(interp, addr);
    }
    const char *s = (const char *)(uintptr_t)addr;
    return s ? ([NSString stringWithUTF8String:s] ?: @"") : @"";
}

// dlopen/dlerror paths often cross the boundary: guest C code passes a
// guest string literal, but ObjC code passes [NSString UTF8String] — a
// host pointer. Accept both (guest range check first).
static NSString *cstr_any(void *interp, uint64_t addr) {
    return string_any(interp, addr);
}

// ---- Guest IMP / host call trampolines ------------------------------------

#define SHELLED_TRAMPOLINE_COUNT 2048
typedef struct {
    void *interp;
    uint64_t guest_addr;
    uint64_t full_abi;
    uint64_t _pad;
} ShelledTrampolineSlot;

_Static_assert(sizeof(ShelledTrampolineSlot) == 32, "trampoline slot ABI");
ShelledTrampolineSlot gShelledTrampolineSlots[SHELLED_TRAMPOLINE_COUNT];
#define SHELLED_TRAMP_DEDUP_SIZE 1024
typedef struct {
    void *interp;
    uint64_t key1;
    uint64_t key2;
    uint8_t full_abi;
    int idx;
} ShelledTrampDedupEntry;
static ShelledTrampDedupEntry gTrampDedup[SHELLED_TRAMP_DEDUP_SIZE];
static ShelledTrampDedupEntry gBlockDedup[SHELLED_TRAMP_DEDUP_SIZE];
static pthread_mutex_t gTrampDedupLock = PTHREAD_MUTEX_INITIALIZER;
static int gShelledTrampolineNext = 0;
extern void (*const gShelledTrampolineStubs[SHELLED_TRAMPOLINE_COUNT])(void);

#include "trampolines.inc"

#define SHELLED_BLOCK_IMP_COUNT 1024
typedef struct {
    void *interp;
    uint64_t guest_block;
    uint64_t guest_invoke;
    uint64_t _pad;
} ShelledBlockImpSlot;

_Static_assert(sizeof(ShelledBlockImpSlot) == 32, "block IMP slot ABI");
ShelledBlockImpSlot gShelledBlockImpSlots[SHELLED_BLOCK_IMP_COUNT];
static int gShelledBlockImpNext = 0;
extern void (*const gShelledBlockImpStubs[SHELLED_BLOCK_IMP_COUNT])(void);

#include "block_trampolines.inc"

// uint64_t shelled_host_call_full(fn, xargs[9], qargs[16], out[10])
// xargs -> x0..x8, qargs -> q0..q7, after the call out gets
// {x0, x1, q0.lo, q0.hi, q1.lo, q1.hi, q2.lo, q2.hi, q3.lo, q3.hi};
// x0 is also returned.
__asm__(
".text\n"
".p2align 4\n"
".globl _shelled_host_call_full\n"
"_shelled_host_call_full:\n"
"sub sp, sp, #0x30\n"
"str x30, [sp, #0x10]\n"
"str x3, [sp, #0x18]\n"
"mov x9, x0\n"
"mov x10, x1\n"
"mov x11, x2\n"
"ldp x0, x1, [x10, #0]\n"
"ldp x2, x3, [x10, #0x10]\n"
"ldp x4, x5, [x10, #0x20]\n"
"ldp x6, x7, [x10, #0x30]\n"
"ldr x8, [x10, #0x40]\n"
"ldp q0, q1, [x11, #0]\n"
"ldp q2, q3, [x11, #0x20]\n"
"ldp q4, q5, [x11, #0x40]\n"
"ldp q6, q7, [x11, #0x60]\n"
"blr x9\n"
"ldr x10, [sp, #0x18]\n"
"stp q0, q1, [x10, #0x10]\n"
"stp q2, q3, [x10, #0x30]\n"
"stp x0, x1, [x10, #0]\n"
"ldr x30, [sp, #0x10]\n"
"add sp, sp, #0x30\n"
"ret\n"
);

__asm__(
".text\n"
".p2align 4\n"
".globl _shelled_host_call_full_guest\n"
"_shelled_host_call_full_guest:\n"
"sub sp, sp, #0x40\n"
"stp x30, x20, [sp, #0x10]\n"
"str x3, [sp, #0x20]\n"
"str x4, [sp, #0x28]\n"
"mov x9, x0\n"
"mov x10, x1\n"
"mov x11, x2\n"
"ldp x0, x1, [x10, #0]\n"
"ldp x2, x3, [x10, #0x10]\n"
"ldp x4, x5, [x10, #0x20]\n"
"ldp x6, x7, [x10, #0x30]\n"
"ldr x8, [x10, #0x40]\n"
"ldp q0, q1, [x11, #0]\n"
"ldp q2, q3, [x11, #0x20]\n"
"ldp q4, q5, [x11, #0x40]\n"
"ldp q6, q7, [x11, #0x60]\n"
"ldr x20, [sp, #0x28]\n"
"blr x9\n"
"ldr x10, [sp, #0x20]\n"
"stp q0, q1, [x10, #0x10]\n"
"stp q2, q3, [x10, #0x30]\n"
"stp x0, x1, [x10, #0]\n"
"ldp x30, x20, [sp, #0x10]\n"
"add sp, sp, #0x40\n"
"ret\n"
);

// Same as shelled_host_call_full, but copies up to 512 bytes of outgoing
// stack arguments from a host-readable buffer into the host stack at [sp]
// before calling fn. This is required for Apple arm64 variadic arguments
// (NSLog, stringWithFormat:, dictionaryWithObjectsAndKeys:, ...), which
// live on the caller's stack rather than in x registers.
// uint64_t shelled_host_call_full_stack(fn, xargs[9], qargs[16], out[10],
//                                       const void *stack_src, size_t stack_bytes)
__asm__(
".text\n"
".p2align 4\n"
".globl _shelled_host_call_full_stack\n"
"_shelled_host_call_full_stack:\n"
"sub sp, sp, #0x240\n"
"str x30, [sp, #0x230]\n"
"str x3, [sp, #0x238]\n"
"mov x9, x0\n"
"mov x10, x1\n"
"mov x11, x2\n"
"mov x13, #0x200\n"
"cmp x5, x13\n"
"csel x5, x5, x13, ls\n"
"mov x12, sp\n"
"mov x13, x4\n"
"cbz x5, L_shelled_hcfs_copy_done\n"
"L_shelled_hcfs_copy8:\n"
"cmp x5, #8\n"
"b.lo L_shelled_hcfs_copy_tail\n"
"ldr x15, [x13], #8\n"
"str x15, [x12], #8\n"
"sub x5, x5, #8\n"
"b L_shelled_hcfs_copy8\n"
"L_shelled_hcfs_copy_tail:\n"
"cbz x5, L_shelled_hcfs_copy_done\n"
"ldrb w15, [x13], #1\n"
"strb w15, [x12], #1\n"
"subs x5, x5, #1\n"
"b.ne L_shelled_hcfs_copy_tail\n"
"L_shelled_hcfs_copy_done:\n"
"ldp x0, x1, [x10, #0]\n"
"ldp x2, x3, [x10, #0x10]\n"
"ldp x4, x5, [x10, #0x20]\n"
"ldp x6, x7, [x10, #0x30]\n"
"ldr x8, [x10, #0x40]\n"
"ldp q0, q1, [x11, #0]\n"
"ldp q2, q3, [x11, #0x20]\n"
"ldp q4, q5, [x11, #0x40]\n"
"ldp q6, q7, [x11, #0x60]\n"
"blr x9\n"
"ldr x10, [sp, #0x238]\n"
"stp q0, q1, [x10, #0x10]\n"
"stp q2, q3, [x10, #0x30]\n"
"stp x0, x1, [x10, #0]\n"
"ldr x30, [sp, #0x230]\n"
"add sp, sp, #0x240\n"
"ret\n"
);

__asm__(
".text\n"
".p2align 4\n"
".globl _shelled_host_call_gp_stack\n"
"_shelled_host_call_gp_stack:\n"
"sub sp, sp, #0x220\n"
"str x30, [sp, #0x210]\n"
"mov x9, x0\n"
"mov x10, x1\n"
"mov x12, sp\n"
"mov x13, x2\n"
"mov x5, x3\n"
"mov x14, #0x200\n"
"cmp x5, x14\n"
"csel x5, x5, x14, ls\n"
"cbz x5, L_shelled_hcgs_copy_done\n"
"L_shelled_hcgs_copy8:\n"
"cmp x5, #8\n"
"b.lo L_shelled_hcgs_copy_tail\n"
"ldr x15, [x13], #8\n"
"str x15, [x12], #8\n"
"sub x5, x5, #8\n"
"b L_shelled_hcgs_copy8\n"
"L_shelled_hcgs_copy_tail:\n"
"cbz x5, L_shelled_hcgs_copy_done\n"
"ldrb w15, [x13], #1\n"
"strb w15, [x12], #1\n"
"subs x5, x5, #1\n"
"b.ne L_shelled_hcgs_copy_tail\n"
"L_shelled_hcgs_copy_done:\n"
"ldp x0, x1, [x10, #0]\n"
"ldp x2, x3, [x10, #0x10]\n"
"ldp x4, x5, [x10, #0x20]\n"
"ldp x6, x7, [x10, #0x30]\n"
"ldr x8, [x10, #0x40]\n"
"blr x9\n"
"ldr x30, [sp, #0x210]\n"
"add sp, sp, #0x220\n"
"ret\n"
);
__asm__(
".text\n"
".p2align 4\n"
".globl _shelled_host_call_gp\n"
"_shelled_host_call_gp:\n"
"sub sp, sp, #0x20\n"
"str x30, [sp, #0x10]\n"
"mov x9, x0\n"
"mov x10, x1\n"
"ldp x0, x1, [x10, #0]\n"
"ldp x2, x3, [x10, #0x10]\n"
"ldp x4, x5, [x10, #0x20]\n"
"ldp x6, x7, [x10, #0x30]\n"
"ldr x8, [x10, #0x40]\n"
"blr x9\n"
"ldr x30, [sp, #0x10]\n"
"add sp, sp, #0x20\n"
"ret\n"
".p2align 4\n"
".globl _shelled_host_call_gp0\n"
"_shelled_host_call_gp0:\n"
"sub sp, sp, #0x20\n"
"str x30, [sp, #0x10]\n"
"mov x9, x0\n"
"blr x9\n"
"ldr x30, [sp, #0x10]\n"
"add sp, sp, #0x20\n"
"ret\n"
".p2align 4\n"
".globl _shelled_host_call_gp1\n"
"_shelled_host_call_gp1:\n"
"sub sp, sp, #0x20\n"
"str x30, [sp, #0x10]\n"
"mov x9, x0\n"
"mov x0, x1\n"
"blr x9\n"
"ldr x30, [sp, #0x10]\n"
"add sp, sp, #0x20\n"
"ret\n"
".p2align 4\n"
".globl _shelled_host_call_gp2\n"
"_shelled_host_call_gp2:\n"
"sub sp, sp, #0x20\n"
"str x30, [sp, #0x10]\n"
"mov x9, x0\n"
"mov x0, x1\n"
"mov x1, x2\n"
"blr x9\n"
"ldr x30, [sp, #0x10]\n"
"add sp, sp, #0x20\n"
"ret\n"
".p2align 4\n"
".globl _shelled_host_call_gp3\n"
"_shelled_host_call_gp3:\n"
"sub sp, sp, #0x20\n"
"str x30, [sp, #0x10]\n"
"mov x9, x0\n"
"mov x0, x1\n"
"mov x1, x2\n"
"mov x2, x3\n"
"blr x9\n"
"ldr x30, [sp, #0x10]\n"
"add sp, sp, #0x20\n"
"ret\n"
);

IMP shelled_make_block_imp(void *interp, uint64_t guest_block, uint64_t guest_invoke) {
    if (!interp || !guest_block || !guest_invoke) return NULL;
    uint64_t h = ((uint64_t)(uintptr_t)interp >> 4) ^ guest_block ^ (guest_invoke << 1);
    int slot = (int)(h & (SHELLED_TRAMP_DEDUP_SIZE - 1));
    pthread_mutex_lock(&gTrampDedupLock);
    ShelledTrampDedupEntry *de = &gBlockDedup[slot];
    if (de->interp == interp && de->key1 == guest_block && de->key2 == guest_invoke &&
        de->idx >= 0 && de->idx < SHELLED_BLOCK_IMP_COUNT) {
        ShelledBlockImpSlot *s = &gShelledBlockImpSlots[de->idx];
        if (s->interp == interp && s->guest_block == guest_block && s->guest_invoke == guest_invoke) {
            int idx = de->idx;
            pthread_mutex_unlock(&gTrampDedupLock);
            return (IMP)(uintptr_t)gShelledBlockImpStubs[idx];
        }
    }
    int idx = __atomic_fetch_add(&gShelledBlockImpNext, 1, __ATOMIC_RELAXED);
    if (idx >= SHELLED_BLOCK_IMP_COUNT) {
        pthread_mutex_unlock(&gTrampDedupLock);
        NSLog(@"[shelled] block IMP trampoline pool exhausted (%d); increase SHELLED_BLOCK_IMP_COUNT",
              SHELLED_BLOCK_IMP_COUNT);
        return NULL;
    }
    gShelledBlockImpSlots[idx].interp = interp;
    gShelledBlockImpSlots[idx].guest_block = guest_block;
    gShelledBlockImpSlots[idx].guest_invoke = guest_invoke;
    gShelledBlockImpSlots[idx]._pad = 0;
    de->interp = interp;
    de->key1 = guest_block;
    de->key2 = guest_invoke;
    de->full_abi = 0;
    de->idx = idx;
    pthread_mutex_unlock(&gTrampDedupLock);
    return (IMP)(uintptr_t)gShelledBlockImpStubs[idx];
}

IMP shelled_make_hook_imp(void *interp, uint64_t guest_addr, int full_abi) {
    if (!interp || !guest_addr) return NULL;
    uint8_t abi = full_abi != 0 ? 1 : 0;
    uint64_t h = ((uint64_t)(uintptr_t)interp >> 4) ^ guest_addr ^ ((uint64_t)abi << 7);
    int slot = (int)(h & (SHELLED_TRAMP_DEDUP_SIZE - 1));
    pthread_mutex_lock(&gTrampDedupLock);
    ShelledTrampDedupEntry *de = &gTrampDedup[slot];
    if (de->interp == interp && de->key1 == guest_addr && de->full_abi == abi &&
        de->idx >= 0 && de->idx < SHELLED_TRAMPOLINE_COUNT) {
        ShelledTrampolineSlot *s = &gShelledTrampolineSlots[de->idx];
        if (s->interp == interp && s->guest_addr == guest_addr && s->full_abi == abi) {
            int idx = de->idx;
            pthread_mutex_unlock(&gTrampDedupLock);
            return (IMP)(uintptr_t)gShelledTrampolineStubs[idx];
        }
    }
    int idx = __atomic_fetch_add(&gShelledTrampolineNext, 1, __ATOMIC_RELAXED);
    if (idx >= SHELLED_TRAMPOLINE_COUNT) {
        pthread_mutex_unlock(&gTrampDedupLock);
        NSLog(@"[shelled] IMP trampoline pool exhausted (%d); increase SHELLED_TRAMPOLINE_COUNT",
              SHELLED_TRAMPOLINE_COUNT);
        return NULL;
    }
    gShelledTrampolineSlots[idx].interp = interp;
    gShelledTrampolineSlots[idx].guest_addr = guest_addr;
    gShelledTrampolineSlots[idx].full_abi = abi;
    gShelledTrampolineSlots[idx]._pad = 0;
    de->interp = interp;
    de->key1 = guest_addr;
    de->key2 = 0;
    de->full_abi = abi;
    de->idx = idx;
    pthread_mutex_unlock(&gTrampDedupLock);
    return (IMP)(uintptr_t)gShelledTrampolineStubs[idx];
}

// ---- guest block materialization ------------------------------------------

// Return/parameter types are raw pointers so ARC never treats arbitrary
// guest return bits (void/int/struct) as an autoreleased object.
typedef void *(^ShelledHostBlock)(void *, void *, void *, void *, void *, void *, void *);

typedef struct {
    void *interp;
    uint64_t guest_block;
    uint64_t guest_invoke;
} ShelledBlockCtx;

extern void shelled_host_block_invoke(void);

// Universal invoke function for every materialized host block. It receives
// the real host call ABI (x0=block, x1..x8/q0..q7 arguments), reads the
// guest block/invoke/interp from the block's ctx capture at +32, and forwards
// all GP/FP registers to the interpreted block. Returns x0/x1/q0..q3.
__asm__(
".text\n"
".p2align 4\n"
".globl _shelled_host_block_invoke\n"
"_shelled_host_block_invoke:\n"
"mov x9, x0\n"
"sub sp, sp, #0x130\n"
"stp x29, x30, [sp, #0x50]\n"
"ldr x10, [x9, #32]\n"
"str x1, [sp, #0x08]\n"
"str x2, [sp, #0x10]\n"
"str x3, [sp, #0x18]\n"
"str x4, [sp, #0x20]\n"
"str x5, [sp, #0x28]\n"
"str x6, [sp, #0x30]\n"
"str x7, [sp, #0x38]\n"
"str x8, [sp, #0x40]\n"
"ldr x9, [x10, #8]\n"
"str x9, [sp, #0x00]\n"
"stp q0, q1, [sp, #0xb0]\n"
"stp q2, q3, [sp, #0xd0]\n"
"stp q4, q5, [sp, #0xf0]\n"
"stp q6, q7, [sp, #0x110]\n"
"ldr x0, [x10, #0]\n"
"ldr x1, [x10, #0x10]\n"
"mov x2, sp\n"
"mov x3, #9\n"
"add x4, sp, #0xb0\n"
"mov x5, #8\n"
"add x6, sp, #0x60\n"
"bl _shelled_invoke_guest_args_fp\n"
"ldr x1, [sp, #0x68]\n"
"ldr q0, [sp, #0x70]\n"
"ldr q1, [sp, #0x80]\n"
"ldr q2, [sp, #0x90]\n"
"ldr q3, [sp, #0xa0]\n"
"ldp x29, x30, [sp, #0x50]\n"
"add sp, sp, #0x130\n"
"ret\n"
);

#define SHELLED_BLOCK_CTX_CHUNK 256
static ShelledBlockCtx *g_block_ctx_cur = NULL;
static size_t g_block_ctx_left = 0;
static ShelledBlockCtx *alloc_block_ctx(void) {
    if (g_block_ctx_left == 0) {
        g_block_ctx_cur = (ShelledBlockCtx *)calloc(SHELLED_BLOCK_CTX_CHUNK, sizeof(ShelledBlockCtx));
        if (!g_block_ctx_cur) return NULL;
        g_block_ctx_left = SHELLED_BLOCK_CTX_CHUNK;
    }
    ShelledBlockCtx *c = &g_block_ctx_cur[SHELLED_BLOCK_CTX_CHUNK - g_block_ctx_left];
    g_block_ctx_left--;
    c->interp = NULL;
    c->guest_block = 0;
    c->guest_invoke = 0;
    return c;
}

static void *make_host_block(void *interp, uint64_t guest_block, uint64_t guest_invoke) {
    ShelledBlockCtx *ctx = alloc_block_ctx();
    if (!ctx) return NULL;
    ctx->interp = interp;
    ctx->guest_block = guest_block;
    ctx->guest_invoke = guest_invoke;
    ShelledHostBlock stack_block = ^void *(void *a1, void *a2, void *a3, void *a4,
                                            void *a5, void *a6, void *a7) {
        (void)a1; (void)a2; (void)a3; (void)a4; (void)a5; (void)a6; (void)a7;
        return (void *)ctx;
    };
    void *heap = (void *)_Block_copy((__bridge const void *)stack_block);
    if (!heap) {
        return NULL;
    }
    // Patch the heap block's invoke pointer to the universal full-ABI stub.
    // The block still has a valid isa/flags/descriptor and ctx capture, so
    // Block_copy/Block_release and imp_implementationWithBlock keep working.
    void **words = (void **)heap;
    words[2] = (void *)(uintptr_t)shelled_host_block_invoke;
    return heap;
}

// ---- ObjC runtime helpers -------------------------------------------------

static void *rt_retain(void *obj) {
    if (!obj) return NULL;
    static void *(*fn)(void *);
    if (!fn) fn = (void *(*)(void *))dlsym(RTLD_DEFAULT, "objc_retain");
    return fn ? fn(obj) : obj;
}

static void rt_release(void *obj) {
    if (!obj) return;
    static void (*fn)(void *);
    if (!fn) fn = (void (*)(void *))dlsym(RTLD_DEFAULT, "objc_release");
    if (fn) fn(obj);
}

// Reads a pointer-sized slot that may live in guest memory (stack/global
// vars, weak locals) or host memory (ivars on host objects).
static inline uint64_t slot_read(void *interp, uint64_t addr) {
    if (is_guest_addr(addr)) return guest_read_u64(interp, addr);
    return addr ? (uint64_t)(uintptr_t)(*(void **)PTR(addr)) : 0;
}

static inline void slot_write(void *interp, uint64_t addr, uint64_t val) {
    if (is_guest_addr(addr)) {
        guest_write_u64(interp, addr, val);
    } else if (addr) {
        *(void **)PTR(addr) = PTR(val);
    }
}

// ---- block copy/dispose helpers -------------------------------------------

// Block capture flags from Block_private.h.
#define SHELLED_BLOCK_FIELD_IS_OBJECT 3
#define SHELLED_BLOCK_FIELD_IS_BLOCK  7
#define SHELLED_BLOCK_FIELD_IS_BYREF  8
#define SHELLED_BLOCK_FIELD_IS_WEAK   16
#define SHELLED_BLOCK_BYREF_NEEDS_FREE (1u << 24)
#define SHELLED_BLOCK_BYREF_HAS_COPY_DISPOSE (1u << 25)
#define SHELLED_BLOCK_BYREF_LAYOUT_MASK (0xfu << 28)
#define SHELLED_BLOCK_BYREF_LAYOUT_EXTENDED (1u << 28)
#define SHELLED_BLOCK_REFCOUNT_MASK 0xfffeu

// Copy a guest __block-byref struct to durable guest heap storage. Guest
// code stores these structs on its own stack and expects block copies to
// promote them; the host cannot memcpy guest addresses directly, so the
// copy goes through guest memory helpers.
//
// Mirrors libclosure's _Block_byref_copy: a byref is on the stack iff its
// forwarding target's refcount bits are zero. Promotion installs a heap
// copy with logical refcount 2 (stored as 4: one for the stack original,
// one for the block), points the stack struct's forwarding field at it, and
// returns the heap copy. Already-heap byrefs just gain a reference.
static uint64_t shelled_byref_copy(void *interp, uint64_t src) {
    if (!is_guest_addr(src)) return src;
    uint64_t forwarding = guest_read_u64(interp, src + 8);
    if (!forwarding || !is_guest_addr(forwarding)) return src;

    uint64_t fwd_about = guest_read_u64(interp, forwarding + 16);
    uint32_t fwd_flags = (uint32_t)fwd_about;
    uint32_t refcount = fwd_flags & SHELLED_BLOCK_REFCOUNT_MASK;
    if (refcount != 0) {
        // Already on the heap: take a reference when owned, latching at the
        // mask value like libclosure's latching_incr_int.
        if ((fwd_flags & SHELLED_BLOCK_BYREF_NEEDS_FREE) &&
            refcount != SHELLED_BLOCK_REFCOUNT_MASK) {
            uint64_t updated =
                (fwd_about & ~0xffffffffull) | (uint64_t)(fwd_flags + 2);
            guest_write_u64(interp, forwarding + 16, updated);
        }
        return forwarding;
    }

    // Stack byref: promote to the guest heap.
    uint64_t src_about = guest_read_u64(interp, src + 16);
    uint32_t src_flags = (uint32_t)src_about;
    uint32_t size = (uint32_t)(src_about >> 32);
    uint32_t needed = 24;
    if (src_flags & SHELLED_BLOCK_BYREF_HAS_COPY_DISPOSE) {
        needed += 16;
        if ((src_flags & SHELLED_BLOCK_BYREF_LAYOUT_MASK) ==
            SHELLED_BLOCK_BYREF_LAYOUT_EXTENDED)
            needed += 8;
    }
    if (size < needed || size > (1u << 20)) return src;
    uint8_t *buf = (uint8_t *)malloc(size);
    if (!buf) return src;
    if (guest_mem_read(interp, src, buf, size) != 0) {
        free(buf);
        return src;
    }
    uint64_t copy = shelled_guest_alloc(interp, size, 16);
    if (!copy) {
        free(buf);
        return src;
    }
    // Header: isa stays NULL, forwarding points at itself, flags gain
    // NEEDS_FREE and an initial logical refcount of 2 (stored as 4).
    memset(buf, 0, 8);
    memcpy(buf + 8, &copy, sizeof(copy));
    uint32_t newflags = src_flags | SHELLED_BLOCK_BYREF_NEEDS_FREE | 4;
    memcpy(buf + 16, &newflags, sizeof(newflags));
    memcpy(buf + 20, &size, sizeof(size));
    if (guest_mem_write(interp, copy, buf, size) != 0) {
        free(buf);
        return src;
    }
    free(buf);
    // Point the stack original at the heap copy before running the keep
    // helper, which resolves the capture through the forwarding pointer.
    guest_write_u64(interp, src + 8, copy);
    if (src_flags & SHELLED_BLOCK_BYREF_HAS_COPY_DISPOSE) {
        uint64_t keep = guest_read_u64(interp, src + 24);
        if (keep && is_guest_addr(keep)) {
            uint64_t args[9] __attribute__((aligned(16))) = {copy, src, 0, 0, 0, 0, 0, 0, 0};
            uint64_t out[12] __attribute__((aligned(16))) = {0};
            shelled_invoke_guest_args_fp(interp, keep, args, 2, NULL, 0, out);
        }
    }
    return copy;
}

static uint64_t shelled_block_assign(void *interp, uint64_t dst, uint64_t obj, uint32_t flags) {
    uint32_t kind = flags & 0xf;
    if (kind == SHELLED_BLOCK_FIELD_IS_BYREF) {
        uint64_t copy = shelled_byref_copy(interp, obj);
        slot_write(interp, dst, copy);
        return 0;
    }
    if (kind == SHELLED_BLOCK_FIELD_IS_BLOCK) {
        uint64_t stored = obj;
        if (is_guest_addr(obj)) {
            uint64_t invoke = 0;
            uint64_t snap = shelled_objc_snapshot_block(interp, obj, &invoke);
            if (snap) stored = snap;
        } else if (obj) {
            stored = UVAL(_Block_copy(PTR(obj)));
        }
        slot_write(interp, dst, stored);
        return 0;
    }
    if (kind == SHELLED_BLOCK_FIELD_IS_OBJECT) {
        uint64_t translated = guest_receiver(interp, obj);
        if (flags & SHELLED_BLOCK_FIELD_IS_WEAK) {
            // Guest objects reaching this path are host objects; the guest
            // byref slots cannot hold host weak storage, so retain normally.
        }
        if (!is_guest_addr(translated)) rt_retain(PTR(translated));
        slot_write(interp, dst, translated);
        return 0;
    }
    return 0;
}

static void shelled_block_dispose(void *interp, uint64_t obj, uint32_t flags) {
    uint32_t kind = flags & 0xf;
    if (kind == SHELLED_BLOCK_FIELD_IS_BYREF) {
        if (!is_guest_addr(obj)) return;
        // Mirrors _Block_byref_release: resolve the forwarding target, drop
        // one reference, and only run the destroy helper when the count
        // reaches zero. Stack byrefs (no NEEDS_FREE) are owned by the guest
        // frame.
        uint64_t byref = guest_read_u64(interp, obj + 8);
        if (!byref || !is_guest_addr(byref)) byref = obj;
        uint64_t about = guest_read_u64(interp, byref + 16);
        uint32_t bflags = (uint32_t)about;
        uint32_t refcount = bflags & SHELLED_BLOCK_REFCOUNT_MASK;
        if (!(bflags & SHELLED_BLOCK_BYREF_NEEDS_FREE) || refcount == 0 ||
            refcount == SHELLED_BLOCK_REFCOUNT_MASK)
            return;
        uint32_t decremented = bflags - 2;
        uint64_t updated = (about & ~0xffffffffull) | decremented;
        guest_write_u64(interp, byref + 16, updated);
        if ((decremented & SHELLED_BLOCK_REFCOUNT_MASK) != 0) return;
        if (bflags & SHELLED_BLOCK_BYREF_HAS_COPY_DISPOSE) {
            uint64_t destroy = guest_read_u64(interp, byref + 32);
            if (destroy && is_guest_addr(destroy)) {
                uint64_t args[9] __attribute__((aligned(16))) = {byref, 0, 0, 0, 0, 0, 0, 0, 0};
                uint64_t out[12] __attribute__((aligned(16))) = {0};
                shelled_invoke_guest_args_fp(interp, destroy, args, 1, NULL, 0, out);
            }
        }
        return;
    }
    if (!obj || is_guest_addr(obj)) return;
    if (kind == SHELLED_BLOCK_FIELD_IS_BLOCK) {
        _Block_release(PTR(obj));
    } else if (kind == SHELLED_BLOCK_FIELD_IS_OBJECT) {
        rt_release(PTR(obj));
    }
}

// Homogeneous float aggregate (HFA) classifier: returns field count and
// element size (4 for float, 8 for double), or 0 if not an HFA.
static int hfa_fields(const char *types, int *out_count, int *out_elem) {
    if (!types || (types[0] != '{' && types[0] != '(')) return 0;
    const char *p = strchr(types, '=');
    if (!p) return 0;
    p++;
    char kind = 0;
    int count = 0;
    int depth = 0;
    for (; *p && *p != '}' && *p != ')'; p++) {
        char c = *p;
        if (c == '"') {
            p++;
            while (*p && *p != '"') p++;
            if (!*p) break;
            continue;
        }
        if (c == '{' || c == '(' || c == '[') { depth++; continue; }
        if (c == '}' || c == ')' || c == ']') { depth--; continue; }
        if (depth != 0) continue;
        if (c == 'f' || c == 'd') {
            if (kind == 0) kind = c;
            else if (kind != c) return 0;
            count++;
            if (count > 4) return 0;
        } else if (c != '0' && c != '1' && c != '2' && c != '3' && c != '4' &&
                   c != '5' && c != '6' && c != '7' && c != '8' && c != '9') {
            return 0;
        }
    }
    if (count == 0 || !kind) return 0;
    if (out_count) *out_count = count;
    if (out_elem) *out_elem = (kind == 'd') ? 8 : 4;
    return 1;
}

static BOOL is_hfa_struct(const char *types) {
    int c = 0, e = 0;
    return hfa_fields(types, &c, &e) ? YES : NO;
}

static const char *skip_digits(const char *p) {
    while (*p >= '0' && *p <= '9') p++;
    return p;
}

static const char *skip_qualifiers(const char *p) {
    while (*p && strchr("rnNoORVA", *p)) p++;
    return p;
}

static const char *skip_quoted(const char *p) {
    if (*p != '"') return p;
    p++;
    while (*p && *p != '"') p++;
    if (*p == '"') p++;
    return p;
}

// Advances past one Objective-C type encoding token; returns its size and
// first character.
static const char *skip_type(const char *p, NSUInteger *size, char *first) {
    p = skip_qualifiers(p);
    char c = *p;
    if (first) *first = c;
    if (!c) {
        if (size) *size = 0;
        return p;
    }
    if (c == '@') {
        p++;
        if (*p == '"') p = skip_quoted(p);
        else if (*p == '?') p++;
        if (size) *size = sizeof(void *);
        return p;
    }
    if (c == '^') {
        p++;
        NSUInteger inner = 0;
        p = skip_type(p, &inner, NULL);
        if (size) *size = sizeof(void *);
        return p;
    }
    if (c == '{' || c == '(' || c == '[') {
        NSUInteger sz = 0;
        const char *end = NSGetSizeAndAlignment(p, &sz, NULL);
        if (!end || end <= p) {
            char close = c == '{' ? '}' : (c == '(' ? ')' : ']');
            int depth = 0;
            const char *q = p;
            for (; *q; q++) {
                if (*q == '"') {
                    const char *nq = skip_quoted(q);
                    if (nq > q) { q = nq - 1; continue; }
                }
                if (*q == c) depth++;
                else if (*q == close) {
                    depth--;
                    if (depth == 0) { q++; break; }
                }
            }
            end = q;
            sz = (NSUInteger)(end - p);
        }
        if (size) *size = sz;
        return end;
    }
    if (c == 'b') {
        p++;
        p = skip_digits(p);
        return skip_type(p, size, NULL);
    }
    if (c == 'j') {
        p++;
        NSUInteger inner = 0;
        p = skip_type(p, &inner, NULL);
        if (size) *size = inner * 2;
        return p;
    }
    if (size) {
        switch (c) {
            case 'c': case 'C': case 'B': *size = 1; break;
            case 's': case 'S': *size = 2; break;
            case 'i': case 'I': case 'l': case 'L': case 'f': *size = 4; break;
            case 'q': case 'Q': case 'd': case '*': case '#': case ':': *size = 8; break;
            case 'D': *size = 16; break;
            case 'v': *size = 0; break;
            default: *size = sizeof(void *); break;
        }
    }
    return p + 1;
}

// ---- cached dynamic symbol lookups ---------------------------------------

typedef struct { const char *name; void *addr; } CachedSym;
static CachedSym g_sym_cache[64];
static int g_sym_cache_count = 0;

static void *cached_dlsym_literal(const char *name) {
    for (int i = 0; i < g_sym_cache_count; i++) {
        if (g_sym_cache[i].name == name) return g_sym_cache[i].addr;
    }
    void *p = dlsym(RTLD_DEFAULT, name);
    if (g_sym_cache_count < 64) {
        g_sym_cache[g_sym_cache_count].name = name;
        g_sym_cache[g_sym_cache_count].addr = p;
        g_sym_cache_count++;
    }
    return p;
}

typedef id (*MsgSendFn)(id, SEL, void *, void *, void *, void *, void *, void *);

static MsgSendFn get_msg_send(void) {
    static MsgSendFn fn = NULL;
    if (!fn) fn = (MsgSendFn)dlsym(RTLD_DEFAULT, "objc_msgSend");
    return fn;
}
static MsgSendFn get_msg_send_super(void) {
    static MsgSendFn fn = NULL;
    if (!fn) fn = (MsgSendFn)dlsym(RTLD_DEFAULT, "objc_msgSendSuper");
    return fn;
}
static MsgSendFn get_msg_send_super2(void) {
    static MsgSendFn fn = NULL;
    if (!fn) fn = (MsgSendFn)dlsym(RTLD_DEFAULT, "objc_msgSendSuper2");
    return fn;
}

// ---- method signature cache (sret + by-value struct args) -----------------

typedef struct {
    Class cls;
    SEL sel;
    uint32_t epoch;
    uint8_t valid;
    uint8_t has_sret;
    uint8_t full_abi;
    uint8_t gp_argc;
    uint8_t byval_count;
    uint8_t byval_gp[8];
    uint8_t ptr_count;
    uint8_t parsed;
    uint8_t xlate_mask;
    uint8_t ptr_gp[8];
    uint8_t ptr_kind[8];   // 0 = copy in/out, 1 = C string, 2 = struct/id array
    uint8_t ptr_is_obj[8]; // pointee is an ObjC object pointer (^@)
    uint32_t sret_size;
    uint32_t stack_bytes;
    uint32_t byval_size[8];
    uint32_t ptr_size[8];
    Method method;
    IMP imp;
    const char *types_ptr;
    uint8_t has_imp;
} ShelledSigInfo;

static int imp_is_forwarding(IMP imp) {
    static IMP fwd = NULL, fwd_stret = NULL;
    static int init = 0;
    if (!init) {
        init = 1;
        fwd = (IMP)dlsym(RTLD_DEFAULT, "_objc_msgForward");
        fwd_stret = (IMP)dlsym(RTLD_DEFAULT, "_objc_msgForward_stret");
    }
    return imp == fwd || (fwd_stret != NULL && imp == fwd_stret);
}

#define SIG_CACHE_SETS 2048
#define SIG_CACHE_WAYS 4
#define SIG_CACHE_SIZE (SIG_CACHE_SETS * SIG_CACHE_WAYS)
static ShelledSigInfo g_sig_cache[SIG_CACHE_SIZE];
static uint8_t g_sig_cache_way[SIG_CACHE_SETS];
static uint32_t g_sig_epoch = 1;
#define SIG_MRU_SIZE 8
static ShelledSigInfo *g_sig_mru[SIG_MRU_SIZE];
static uint32_t g_sig_mru_next = 0;

static void sig_cache_invalidate(void) {
    g_sig_epoch++;
    if (g_sig_epoch == 0) {
        g_sig_epoch = 1;
        memset(g_sig_cache, 0, sizeof(g_sig_cache));
    }
    memset(g_sig_mru, 0, sizeof(g_sig_mru));
}

static BOOL sig_parse(const char *types, ShelledSigInfo *out) {
    out->gp_argc = 9;
    out->ptr_count = 0;
    out->byval_count = 0;
    out->has_sret = 0;
    out->sret_size = 0;
    out->stack_bytes = 0;
    out->parsed = 1;
    out->xlate_mask = 0;
    if (!types || !types[0]) return NO;
    const char *p = skip_qualifiers(skip_digits(types));
    const char *ret_start = p;
    NSUInteger ret_sz = 0;
    char ret_fc = 0;
    p = skip_type(ret_start, &ret_sz, &ret_fc);
    p = skip_digits(p);
    if (ret_fc == '{' || ret_fc == '(' || ret_fc == '[' || ret_fc == 'f' ||
        ret_fc == 'd' || ret_fc == 'D' || ret_fc == 'j') {
        out->full_abi = 1;
    }
    if ((ret_fc == '{' || ret_fc == '(' || ret_fc == '[') &&
        !(ret_fc == '{' && is_hfa_struct(ret_start)) &&
        ret_sz > 16 && ret_sz <= (1u << 20)) {
        out->has_sret = 1;
        out->sret_size = (uint32_t)ret_sz;
    }
    // Skip the encoded `self` and `_cmd` types (already in x0/x1).
    for (int skip = 0; skip < 2; skip++) {
        p = skip_digits(p);
        p = skip_qualifiers(p);
        if (!*p) break;
        NSUInteger skip_sz = 0;
        char skip_fc = 0;
        p = skip_type(p, &skip_sz, &skip_fc);
        p = skip_digits(p);
    }
    int gp = 2; // x0=self, x1=_cmd
    int fp = 0; // q0..q7 for FP/HFA args
    uint32_t stack_bytes = 0;
    #define SHELLED_STACK_ADD(bytes_) do { \
        uint32_t _sz = (uint32_t)(bytes_); \
        stack_bytes += (_sz + 7u) & ~7u; \
    } while (0)
    while (*p) {
        p = skip_digits(p);
        p = skip_qualifiers(p);
        if (!*p) break;
        const char *start = p;
        NSUInteger sz = 0;
        char fc = 0;
        p = skip_type(start, &sz, &fc);
        p = skip_digits(p);
        if (sz == 0) continue;
        if (fc == '{' || fc == '(' || fc == '[' || fc == 'f' || fc == 'd' || fc == 'D' || fc == 'j') {
            out->full_abi = 1;
        }
        int hcount = 0, helem = 0;
        if ((fc == '{' || fc == '(') && hfa_fields(start, &hcount, &helem)) {
            if (fp + hcount <= 8) {
                fp += hcount;
            } else {
                SHELLED_STACK_ADD((uint32_t)hcount * (uint32_t)helem);
            }
        } else if (fc == '{' || fc == '(') {
            if (sz > 16) {
                // Large aggregates are passed by reference in one GP slot.
                if (gp < 8) {
                    if (out->byval_count < 8) {
                        out->byval_gp[out->byval_count] = (uint8_t)gp;
                        out->byval_size[out->byval_count] = (uint32_t)sz;
                        out->byval_count++;
                    }
                    gp += 1;
                } else {
                    SHELLED_STACK_ADD(8);
                }
            } else {
                int words = (int)((sz + 7) / 8);
                if (gp + words <= 8) {
                    gp += words;
                } else {
                    SHELLED_STACK_ADD(sz);
                }
            }
        } else if (fc == '[') {
            if (sz > 16) {
                if (gp < 8) gp += 1; else SHELLED_STACK_ADD(8);
            } else {
                int words = (int)((sz + 7) / 8);
                if (gp + words <= 8) gp += words; else SHELLED_STACK_ADD(sz);
            }
        } else if (fc == 'f' || fc == 'd' || fc == 'D' || fc == 'j') {
            // FP/HFA arguments use q registers, which are forwarded as-is.
            int need = (fc == 'j') ? 2 : 1;
            if (fp + need <= 8) fp += need;
            else SHELLED_STACK_ADD(need * 8);
        } else {
            if (gp < 8 &&
                (fc == '@' || fc == '^' || fc == '*' || fc == '#' || fc == ':')) {
                out->xlate_mask |= (uint8_t)(1u << gp);
            }
            if (fc == '^' || fc == '*') {
                if (gp < 8 && out->ptr_count < 8) {
                    const char *arg_start = skip_qualifiers(start);
                    NSUInteger psz = 1;
                    char pfc = 'c';
                    uint8_t kind = 0;
                    if (fc == '*') {
                        psz = 1;
                        pfc = 'c';
                        kind = 1;
                    } else if (arg_start[0] == '^') {
                        const char *pointee = skip_qualifiers(arg_start + 1);
                        skip_type(pointee, &psz, &pfc);
                        if (psz == 0) psz = sizeof(void *); // ^v and other opaque pointees
                        if (pfc == 'c' || pfc == 'C') kind = 1;
                    }
                    // Function pointers (IMP, ^?) and opaque void* values
                    // are scalar handles, not guest buffers to copy.
                    if (fc == '^' && (pfc == '?' || pfc == 'v')) {
                        psz = 0;
                    }
                    if (psz > 0 && psz <= (1u << 20)) {
                        uint8_t idx = out->ptr_count++;
                        out->ptr_gp[idx] = (uint8_t)gp;
                        out->ptr_size[idx] = (uint32_t)psz;
                        out->ptr_kind[idx] = kind;
                        out->ptr_is_obj[idx] = (pfc == '@');
                    }
                }
            }
            if (gp < 8) gp += 1;
            else SHELLED_STACK_ADD(8);
        }
    }
    #undef SHELLED_STACK_ADD
    out->stack_bytes = stack_bytes;
    out->gp_argc = (uint8_t)(gp > 8 ? 8 : gp);
    return YES;
}

static void sig_mru_insert(Class cls, SEL sel, ShelledSigInfo *e) {
    (void)cls;
    (void)sel;
    uint32_t i = g_sig_mru_next & (SIG_MRU_SIZE - 1);
    g_sig_mru_next = i + 1;
    g_sig_mru[i] = e;
}

static const ShelledSigInfo *sig_info_for_miss(Class cls, SEL sel) {
    uint64_t k = ((uint64_t)(uintptr_t)cls >> 4) * 0x9E3779B97F4A7C15ull;
    k ^= ((uint64_t)(uintptr_t)sel >> 3);
    k ^= k >> 32;
    uint32_t set = (uint32_t)k & (SIG_CACHE_SETS - 1);
    ShelledSigInfo *base = &g_sig_cache[set * SIG_CACHE_WAYS];
    for (int w = 0; w < SIG_CACHE_WAYS; w++) {
        ShelledSigInfo *e = &base[w];
        if (e->valid && e->epoch == g_sig_epoch && e->cls == cls && e->sel == sel) {
            sig_mru_insert(cls, sel, e);
            return e;
        }
    }
    int way = g_sig_cache_way[set] & (SIG_CACHE_WAYS - 1);
    g_sig_cache_way[set] = (uint8_t)((way + 1) & (SIG_CACHE_WAYS - 1));
    ShelledSigInfo *e = &base[way];
    memset(e, 0, sizeof(*e));
    e->cls = cls;
    e->sel = sel;
    e->epoch = g_sig_epoch;
    e->valid = 1;
    Method m = class_getInstanceMethod(cls, sel);
    if (m) {
        const char *types = method_getTypeEncoding(m);
        sig_parse(types, e);
        e->method = m;
        e->types_ptr = types;
        e->imp = method_getImplementation(m);
        e->has_imp = 1;
    } else {
        e->gp_argc = 9;
    }
    sig_mru_insert(cls, sel, e);
    return e;
}

static inline uint64_t host_call_gp_sig(void *fn, uint64_t *xa, uint8_t argc, uint8_t full_abi) {
    if (!full_abi) {
        // Call objc_msgSend directly with the method's GP arity so the
        // common 0-3 argument sends avoid an extra assembler trampoline.
        switch (argc) {
            case 0: return ((uint64_t (*)(void))fn)();
            case 1: return ((uint64_t (*)(uint64_t))fn)(xa[0]);
            case 2: return ((uint64_t (*)(uint64_t, uint64_t))fn)(xa[0], xa[1]);
            case 3: return ((uint64_t (*)(uint64_t, uint64_t, uint64_t))fn)(xa[0], xa[1], xa[2]);
            case 4: return ((uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t))fn)(
                        xa[0], xa[1], xa[2], xa[3]);
            case 5: return ((uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t))fn)(
                        xa[0], xa[1], xa[2], xa[3], xa[4]);
            case 6: return ((uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t))fn)(
                        xa[0], xa[1], xa[2], xa[3], xa[4], xa[5]);
            case 7: return ((uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t))fn)(
                        xa[0], xa[1], xa[2], xa[3], xa[4], xa[5], xa[6]);
            case 8: return ((uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t))fn)(
                        xa[0], xa[1], xa[2], xa[3], xa[4], xa[5], xa[6], xa[7]);
            default: return shelled_host_call_gp((uint64_t)(uintptr_t)fn, xa);
        }
    }
    return 0;
}

static inline const ShelledSigInfo *sig_info_for(Class cls, SEL sel) {
    if (!cls || !sel) return NULL;
    uint32_t epoch = g_sig_epoch;
    for (uint32_t k = 0; k < SIG_MRU_SIZE; k++) {
        uint32_t i = (g_sig_mru_next - 1 - k) & (SIG_MRU_SIZE - 1);
        ShelledSigInfo *e = g_sig_mru[i];
        if (e != NULL && e->valid && e->epoch == epoch &&
            e->cls == cls && e->sel == sel) {
            return e;
        }
    }
    return sig_info_for_miss(cls, sel);
}

static int apply_byval(void *interp, const ShelledSigInfo *sig, uint64_t *xa, void **allocs) {
    int nalloc = 0;
    if (!sig || sig->byval_count == 0) return 0;
    for (int i = 0; i < sig->byval_count; i++) {
        int gp = sig->byval_gp[i];
        uint32_t sz = sig->byval_size[i];
        uint64_t ptr = xa[gp];
        if (!is_guest_addr(ptr) || sz == 0) continue;
        void *copy = calloc(1, sz);
        if (!copy) continue;
        if (guest_mem_read(interp, ptr, copy, sz) == 0) {
            xa[gp] = UVAL(copy);
            allocs[nalloc++] = copy;
        } else {
            free(copy);
        }
    }
    return nalloc;
}

// True when a method needs FP/struct ABI (q registers / x1 / FP results).
static BOOL types_need_full_abi(const char *types) {
    if (!types || !types[0]) return NO;
    const char *p = skip_qualifiers(skip_digits(types));
    while (*p) {
        p = skip_digits(p);
        p = skip_qualifiers(p);
        if (!*p) break;
        const char *start = p;
        NSUInteger sz = 0;
        char fc = 0;
        p = skip_type(start, &sz, &fc);
        if (fc == '{' || fc == '(' || fc == '[' || fc == 'f' || fc == 'd' || fc == 'D' || fc == 'j') {
            return YES;
        }
    }
    return NO;
}

static uint64_t host_call_full(void *fn, uint64_t *xargs, uint64_t *qargs, uint64_t *out) {
    return shelled_host_call_full((uint64_t)(uintptr_t)fn, xargs, qargs, out);
}

// Finish an objc_msgSend-like full call: out = {x0, x1, q0.lo, q0.hi,
// q1.lo, q1.hi, q2.lo, q2.hi, q3.lo, q3.hi}; copy captured results into
// the guest register file and return the desired x0.
static uint64_t finish_full_call(ShelledGuestRegs *r, uint64_t ret_x0, uint64_t *out) {
    (void)out[0];
    r->x[1] = out[1];
    uint64_t *v = r->v;
    v[0] = out[2];
    v[1] = out[3];
    v[2] = out[4];
    v[3] = out[5];
    v[4] = out[6];
    v[5] = out[7];
    v[6] = out[8];
    v[7] = out[9];
    return ret_x0;
}

// ---- guest pointer / variadic stack marshalling ---------------------------

#define SHELLED_MAX_STACK_BYTES 0x200
#define SHELLED_MAX_STACK_SLOTS (SHELLED_MAX_STACK_BYTES / 8)

typedef struct {
    int gp;
    void *host_buf;
    uint64_t guest_addr;
    uint32_t size;
    uint8_t kind; // 0 = copy in/out, 1 = C string
} ShelledPtrArg;

typedef struct {
    ShelledPtrArg ptrs[8];
    int nptrs;
    void *extra_allocs[8];
    int nextra;
    uint32_t skip_mask;
    NSFastEnumerationState *enum_state;
    void *enum_objs;
    uint64_t guest_enum_state;
    uint64_t guest_enum_objs;
    uint64_t enum_count;
} ShelledHostMarshal;

// Direct-mapped selector metadata cache. The ObjC runtime guarantees a
// single SEL per method name, so classifying each SEL once removes the
// strcmp chains from every interpreted objc_msgSend.
enum {
    SHELLED_SEL_FORMAT = 1u << 0,
    SHELLED_SEL_OBJ_LIST = 1u << 1,
    SHELLED_SEL_OBJ_COUNT = 1u << 2,
    SHELLED_SEL_OBJ_KEYS_COUNT = 1u << 3,
    SHELLED_SEL_ENUMERATE = 1u << 4,
    SHELLED_SEL_BYTES_LENGTH = 1u << 5,
};

typedef struct {
    SEL sel;
    const char *name;
    uint8_t flags;
    uint8_t fmt_idx;
    uint8_t bytes_gp;
    uint8_t len_gp;
    uint8_t bytes_out;
} ShelledSelInfo;

#define SHELLED_SEL_CACHE_SIZE 4096
static ShelledSelInfo g_sel_cache[SHELLED_SEL_CACHE_SIZE];

static const ShelledSelInfo *sel_info_for(SEL sel) {
    if (!sel) {
        static const ShelledSelInfo empty = {0};
        return &empty;
    }
    uint32_t h = shelled_mix64((uint64_t)(uintptr_t)sel);
    ShelledSelInfo *e = &g_sel_cache[h & (SHELLED_SEL_CACHE_SIZE - 1)];
    if (e->sel == sel && e->name) return e;
    const char *name = sel_getName(sel);
    uint8_t flags = 0;
    uint8_t fmt_idx = 0;
    uint8_t bytes_gp = 0, len_gp = 0, bytes_out = 0;
    if (name) {
        if (strcmp(name, "initWithFormat:locale:") == 0) {
            flags = SHELLED_SEL_FORMAT; fmt_idx = 2;
        } else if (strcmp(name, "stringWithFormat:") == 0 ||
                   strcmp(name, "initWithFormat:") == 0 ||
                   strcmp(name, "localizedStringWithFormat:") == 0 ||
                   strcmp(name, "stringByAppendingFormat:") == 0 ||
                   strcmp(name, "appendFormat:") == 0 ||
                   strcmp(name, "predicateWithFormat:") == 0) {
            flags = SHELLED_SEL_FORMAT; fmt_idx = 2;
        } else if (strcmp(name, "raise:format:") == 0) {
            flags = SHELLED_SEL_FORMAT; fmt_idx = 3;
        } else if (strcmp(name, "dictionaryWithObjectsAndKeys:") == 0 ||
                   strcmp(name, "initWithObjectsAndKeys:") == 0 ||
                   strcmp(name, "arrayWithObjects:") == 0 ||
                   strcmp(name, "initWithObjects:") == 0 ||
                   strcmp(name, "setWithObjects:") == 0 ||
                   strcmp(name, "orderedSetWithObjects:") == 0) {
            flags = SHELLED_SEL_OBJ_LIST;
        } else if (strcmp(name, "arrayWithObjects:count:") == 0 ||
                   strcmp(name, "initWithObjects:count:") == 0 ||
                   strcmp(name, "setWithObjects:count:") == 0 ||
                   strcmp(name, "orderedSetWithObjects:count:") == 0) {
            flags = SHELLED_SEL_OBJ_COUNT;
        } else if (strcmp(name, "dictionaryWithObjects:forKeys:count:") == 0 ||
                   strcmp(name, "initWithObjects:forKeys:count:") == 0) {
            flags = SHELLED_SEL_OBJ_KEYS_COUNT;
        } else if (strcmp(name, "countByEnumeratingWithState:objects:count:") == 0) {
            flags = SHELLED_SEL_ENUMERATE;
        } else if (strcmp(name, "appendBytes:length:") == 0 ||
                   strcmp(name, "dataWithBytes:length:") == 0 ||
                   strcmp(name, "initWithBytes:length:") == 0) {
            flags = SHELLED_SEL_BYTES_LENGTH; bytes_gp = 2; len_gp = 3;
        } else if (strcmp(name, "getBytes:length:") == 0) {
            flags = SHELLED_SEL_BYTES_LENGTH; bytes_gp = 2; len_gp = 3; bytes_out = 1;
        } else if (strcmp(name, "initWithBytes:length:encoding:") == 0 ||
                   strcmp(name, "replaceBytesInRange:withBytes:length:") == 0) {
            flags = SHELLED_SEL_BYTES_LENGTH;
            bytes_gp = (name[0] == 'r') ? 4 : 2;
            len_gp = (name[0] == 'r') ? 5 : 3;
        }
    }
    e->sel = sel;
    e->name = name ? name : "";
    e->flags = flags;
    e->fmt_idx = fmt_idx;
    e->bytes_gp = bytes_gp;
    e->len_gp = len_gp;
    e->bytes_out = bytes_out;
    return e;
}

static const char *shelled_nsstring_utf8(void *interp, uint64_t addr, NSString *__strong *holder) {
    *holder = nil;
    if (!addr) return "";
    if (is_guest_addr(addr)) {
        NSString *s = string_any(interp, addr);
        if (s) {
            *holder = s;
            return s.UTF8String;
        }
        const char *direct = guest_cstr_ptr(interp, addr);
        return direct ?: "";
    }
    id obj = IDPTR(addr);
    if (obj && [obj isKindOfClass:[NSString class]]) {
        *holder = (NSString *)obj;
        return [(NSString *)obj UTF8String];
    }
    return (const char *)PTR(addr);
}

static int shelled_format_slots_from_cstr(const char *p) {
    int slots = 0;
    if (!p) return 0;
    while (*p) {
        if (*p++ != '%') continue;
        if (*p == '%') { p++; continue; }
        const char *q = p;
        while (*q >= '0' && *q <= '9') q++;
        if (*q == '$') p = q + 1;
        while (*p && strchr("-+ #0'", *p)) p++;
        if (*p == '*') { slots++; p++; }
        else { while (*p >= '0' && *p <= '9') p++; }
        if (*p == '.') {
            p++;
            if (*p == '*') { slots++; p++; }
            else { while (*p >= '0' && *p <= '9') p++; }
        }
        while (*p && strchr("hlLqjzt", *p)) p++;
        if (!*p) break;
        p++;
        slots++;
        if (slots >= SHELLED_MAX_STACK_SLOTS) break;
    }
    return slots;
}

typedef struct {
    const void *interp;
    uint64_t addr;
    int slots;
} ShelledFmtCacheEntry;
#define SHELLED_FMT_CACHE_SIZE 2048
static ShelledFmtCacheEntry g_fmt_cache[SHELLED_FMT_CACHE_SIZE];

static inline int shelled_format_slots_cached(void *interp, uint64_t addr) {
    if (is_guest_addr(addr) && guest_may_be_cfstring(interp, addr)) {
        ShelledFmtCacheEntry *e = &g_fmt_cache[shelled_mix64(addr) & (SHELLED_FMT_CACHE_SIZE - 1)];
        if (e->interp == interp && e->addr == addr) return e->slots;
        NSString *holder = nil;
        const char *fmt = shelled_nsstring_utf8(interp, addr, &holder);
        int slots = shelled_format_slots_from_cstr(fmt);
        e->interp = interp;
        e->addr = addr;
        e->slots = slots;
        return slots;
    }
    NSString *holder = nil;
    const char *fmt = shelled_nsstring_utf8(interp, addr, &holder);
    return shelled_format_slots_from_cstr(fmt);
}

static int shelled_selector_stack_slots(void *interp, const ShelledSelInfo *si,
                                        const uint64_t *x, uint64_t gsp) {
    if (si->flags & SHELLED_SEL_FORMAT) {
        return shelled_format_slots_cached(interp, x[si->fmt_idx]);
    }
    if (si->flags & SHELLED_SEL_OBJ_LIST) {
        if (!is_guest_addr(gsp)) return 0;
        for (int i = 0; i < SHELLED_MAX_STACK_SLOTS; i++) {
            uint64_t v = guest_read_u64(interp, gsp + (uint64_t)i * 8);
            if (v == 0) return i + 1;
        }
        return SHELLED_MAX_STACK_SLOTS;
    }
    return 0;
}

static uint64_t *shelled_prepare_stack(void *interp, uint64_t gsp,
                                       int slots, uint64_t *buf,
                                       uint64_t *out_bytes) {
    *out_bytes = 0;
    if (slots <= 0 || !is_guest_addr(gsp)) return NULL;
    if (slots > SHELLED_MAX_STACK_SLOTS) slots = SHELLED_MAX_STACK_SLOTS;
    uint8_t *guest = guest_mem_at(interp, gsp, (size_t)slots * 8);
    if (guest) {
        memcpy(buf, guest, (size_t)slots * 8);
    } else if (shelled_guest_read_bytes(interp, gsp, (uint8_t *)buf,
                                        (size_t)slots * 8) != 0) {
        for (int i = 0; i < slots; i++) buf[i] = guest_read_u64(interp, gsp + (uint64_t)i * 8);
    }
    for (int i = 0; i < slots; i++) {
        uint64_t v = buf[i];
        if (v && is_guest_addr(v)) {
            uint64_t t = arg_translate(interp, v, 1);
            if (t != 0) buf[i] = t;
        }
    }
    *out_bytes = (uint64_t)slots * 8;
    return buf;
}

static uint64_t shelled_translate_obj_array(void *interp, uint64_t addr,
                                            uint64_t count, void **alloc_out) {
    *alloc_out = NULL;
    if (!addr || !is_guest_addr(addr) || count == 0 || count > 4096) return addr;
    uint64_t *buf = calloc((size_t)count, sizeof(uint64_t));
    if (!buf) return addr;
    for (uint64_t i = 0; i < count; i++) {
        uint64_t v = guest_read_u64(interp, addr + i * 8);
        if (v && is_guest_addr(v)) {
            uint64_t t = xlate(interp, v);
            if (t != 0) v = t;
        }
        buf[i] = v;
    }
    *alloc_out = buf;
    return UVAL(buf);
}

static int shelled_prepare_objc_marshal(void *interp, const ShelledSelInfo *si,
                                        const ShelledSigInfo *sig, uint64_t *xa,
                                        ShelledHostMarshal *hm) {
    if (si->flags == 0 && (!sig || sig->ptr_count == 0)) return 0;
    hm->nptrs = 0;
    hm->nextra = 0;
    hm->skip_mask = 0;
    hm->enum_state = NULL;
    hm->enum_objs = NULL;
    hm->guest_enum_state = 0;
    hm->guest_enum_objs = 0;
    hm->enum_count = 0;
    if (si->flags & SHELLED_SEL_OBJ_COUNT) {
        uint64_t count = xa[3];
        void *buf = NULL;
        uint64_t p = shelled_translate_obj_array(interp, xa[2], count, &buf);
        if (buf) {
            xa[2] = p;
            hm->extra_allocs[hm->nextra++] = buf;
            hm->skip_mask |= 1u << 2;
        }
    } else if (si->flags & SHELLED_SEL_OBJ_KEYS_COUNT) {
        uint64_t count = xa[4];
        void *objs = NULL;
        uint64_t po = shelled_translate_obj_array(interp, xa[2], count, &objs);
        if (objs) {
            xa[2] = po;
            hm->extra_allocs[hm->nextra++] = objs;
            hm->skip_mask |= 1u << 2;
        }
        void *keys = NULL;
        uint64_t pk = shelled_translate_obj_array(interp, xa[3], count, &keys);
        if (keys) {
            xa[3] = pk;
            hm->extra_allocs[hm->nextra++] = keys;
            hm->skip_mask |= 1u << 3;
        }
    } else if (si->flags & SHELLED_SEL_ENUMERATE) {
        uint64_t state_ptr = xa[2];
        if (is_guest_addr(state_ptr)) {
            NSFastEnumerationState *st = calloc(1, sizeof(NSFastEnumerationState));
            if (st && guest_mem_read(interp, state_ptr, st, sizeof(*st)) == 0) {
                hm->enum_state = st;
                hm->guest_enum_state = state_ptr;
                xa[2] = UVAL(st);
                hm->skip_mask |= 1u << 2;
            } else {
                free(st);
            }
        }
        uint64_t count = xa[4];
        uint64_t objs_ptr = xa[3];
        if (is_guest_addr(objs_ptr) && count > 0 && count <= 4096) {
            void *objs = calloc((size_t)count, sizeof(id));
            if (objs) {
                hm->enum_objs = objs;
                hm->guest_enum_objs = objs_ptr;
                hm->enum_count = count;
                xa[3] = UVAL(objs);
                hm->skip_mask |= 1u << 3;
            }
        }
    }
    int mapped = guest_is_host_mapped(interp);
    if (!mapped && (si->flags & SHELLED_SEL_BYTES_LENGTH)) {
        int bgp = si->bytes_gp, lgp = si->len_gp;
        uint64_t p = (bgp >= 2 && bgp <= 7) ? xa[bgp] : 0;
        uint64_t len = (lgp >= 2 && lgp <= 7) ? xa[lgp] : 0;
        if (p && is_guest_addr(p) && len > 0 && len <= (16u << 20)) {
            void *buf = malloc((size_t)len);
            if (buf) {
                int ok = si->bytes_out ? (memset(buf, 0, (size_t)len), 1)
                                       : (guest_mem_read(interp, p, buf, (size_t)len) == 0);
                if (ok && hm->nptrs < 8) {
                    xa[bgp] = UVAL(buf);
                    hm->skip_mask |= 1u << bgp;
                    ShelledPtrArg *rec = &hm->ptrs[hm->nptrs++];
                    rec->gp = bgp;
                    rec->host_buf = buf;
                    rec->guest_addr = si->bytes_out ? p : 0;
                    rec->size = (uint32_t)len;
                    rec->kind = 0;
                } else {
                    free(buf);
                }
            }
        }
    }
    if (!sig || sig->ptr_count == 0) return 1;
    for (int i = 0; i < sig->ptr_count; i++) {
        int gp = sig->ptr_gp[i];
        if (gp < 2 || gp > 7) continue;
        if (hm->skip_mask & (1u << gp)) continue;
        uint64_t p = xa[gp];
        if (!p || !is_guest_addr(p)) continue;
        if (mapped) {
            // Guest memory lives at its real guest addresses, so strings,
            // buffers and out-parameters can be handed to the host directly.
            // Only a pointer to an ObjC object slot may need translation of
            // a guest cfstring/block stored inside that slot.
            if (sig->ptr_is_obj[i] && sig->ptr_size[i] == 8) {
                uint64_t v = guest_read_u64(interp, p);
                if (v && is_guest_addr(v)) {
                    uint64_t t = xlate(interp, v);
                    if (t && t != v) guest_write_u64(interp, p, t);
                }
            }
            continue;
        }
        if (sig->ptr_kind[i] == 1) {
            const char *direct = guest_cstr_ptr(interp, p);
            char *copy = NULL;
            if (direct) {
                copy = strdup(direct);
            } else {
                NSString *s = guest_cstr(interp, p);
                copy = strdup(s.UTF8String ?: "");
            }
            if (!copy) continue;
            if (hm->nptrs >= 8) {
                free(copy);
                continue;
            }
            xa[gp] = UVAL(copy);
            ShelledPtrArg *rec = &hm->ptrs[hm->nptrs++];
            rec->gp = gp;
            rec->host_buf = copy;
            rec->guest_addr = 0;
            rec->size = 0;
            rec->kind = 1;
        } else {
            uint32_t sz = sig->ptr_size[i];
            if (sz == 0 || sz > (1u << 20)) continue;
            void *buf = calloc(1, sz);
            if (!buf) continue;
            if (guest_mem_read(interp, p, buf, sz) != 0) {
                free(buf);
                continue;
            }
            if (sig->ptr_is_obj[i] && sz == 8) {
                uint64_t v = *(uint64_t *)buf;
                if (v && is_guest_addr(v)) {
                    uint64_t t = xlate(interp, v);
                    if (t != 0) *(uint64_t *)buf = t;
                }
            }
            if (hm->nptrs >= 8) {
                free(buf);
                continue;
            }
            xa[gp] = UVAL(buf);
            ShelledPtrArg *rec = &hm->ptrs[hm->nptrs++];
            rec->gp = gp;
            rec->host_buf = buf;
            rec->guest_addr = p;
            rec->size = sz;
            rec->kind = 0;
        }
    }
    return 1;
}

static void shelled_cleanup_objc_marshal(void *interp, ShelledHostMarshal *hm) {
    for (int i = 0; i < hm->nptrs; i++) {
        ShelledPtrArg *rec = &hm->ptrs[i];
        if (rec->kind == 0 && rec->host_buf && rec->guest_addr && rec->size) {
            guest_mem_write(interp, rec->guest_addr, rec->host_buf, rec->size);
        }
        free(rec->host_buf);
        rec->host_buf = NULL;
    }
    for (int i = 0; i < hm->nextra; i++) {
        free(hm->extra_allocs[i]);
        hm->extra_allocs[i] = NULL;
    }
    if (hm->enum_state) {
        void *items = (void *)hm->enum_state->itemsPtr;
        if (hm->enum_objs && items == hm->enum_objs &&
            hm->guest_enum_objs && hm->enum_count) {
            guest_mem_write(interp, hm->guest_enum_objs, hm->enum_objs,
                            (size_t)hm->enum_count * sizeof(id));
            void *guest_items = (void *)(uintptr_t)hm->guest_enum_objs;
            memcpy(&hm->enum_state->itemsPtr, &guest_items, sizeof(guest_items));
        } else if (items) {
            uintptr_t base = (uintptr_t)hm->enum_state;
            uintptr_t end = base + sizeof(*hm->enum_state);
            uintptr_t ip = (uintptr_t)items;
            if (ip >= base && ip < end && hm->guest_enum_state) {
                uintptr_t off = ip - base;
                void *guest_items = (void *)(uintptr_t)(hm->guest_enum_state + off);
                memcpy(&hm->enum_state->itemsPtr, &guest_items, sizeof(guest_items));
            }
        }
        if (hm->guest_enum_state) {
            guest_mem_write(interp, hm->guest_enum_state, hm->enum_state,
                            sizeof(*hm->enum_state));
        }
        free(hm->enum_state);
        hm->enum_state = NULL;
    }
    free(hm->enum_objs);
    hm->enum_objs = NULL;
}

// ---- host bridge ----------------------------------------------------------

static int g_has_guest_classes = 0;
static const char *g_hn_msgSend = NULL;
static const char *g_hn_nslog = NULL;
static const char *g_hn_dispatchAsync = NULL;
static const char *g_hn_msgSendSuper = NULL;
static const char *g_hn_msgSendSuper2 = NULL;
static const char *g_hn_storeStrong = NULL;
static const char *g_hn_dispatchOnce = NULL;
static const char *g_hn_getClass = NULL;
static const char *g_hn_lookUpClass = NULL;
static const char *g_hn_selRegister = NULL;
static const char *g_hn_selGetUid = NULL;
static const char *g_hn_weakStore[2] = {NULL, NULL}; // initWeak, storeWeak
static const char *g_hn_weakLoad[2] = {NULL, NULL};  // loadWeakRetained, loadWeak
static const char *g_hn_destroyWeak = NULL;
static const char *g_hn_copyWeak[2] = {NULL, NULL};  // copyWeak, moveWeak
static const char *g_hn_allocInit = NULL;
static const char *g_hn_optNew = NULL;
static const char *g_hn_optClass = NULL;
static const char *g_hn_optKind = NULL;
static const char *g_hn_optResponds = NULL;
static const char *g_hn_classGetInstanceMethod = NULL;
static const char *g_hn_classGetClassMethod = NULL;
static const char *g_hn_classGetSuperclass = NULL;
static const char *g_hn_classGetInstanceSize = NULL;
static const char *g_hn_classIsMetaClass = NULL;
static const char *g_hn_methodGetImplementation = NULL;
static const char *g_hn_methodSetImplementation = NULL;
static const char *g_hn_methodExchange = NULL;
static const char *g_hn_objectGetClass = NULL;
static const char *g_hn_classAddMethod = NULL;
static const char *g_hn_nsClassFromString = NULL;
static const char *g_hn_classGetName = NULL;
static const char *g_hn_lbHookMessage = NULL;
static const char *g_hn_msHookMessageEx = NULL;
static const char *g_hn_msHookFunction = NULL;
static const char *g_hn_msHookMemory = NULL;
static const char *g_hn_lhHookFunctions = NULL;
static const char *g_hn_makeBlock = NULL;

static inline uint64_t wrap_guest_callback(void *interp, uint64_t ptr, int full_abi) {
    if (!ptr || !is_guest_addr(ptr)) return ptr;
    IMP t = shelled_make_hook_imp(interp, ptr, full_abi);
    return t ? UIMP(t) : 0;
}

// ---- CTRunDelegate guest callback bridge ----------------------------------

typedef void (*ShelledRDDealloc)(void *);
typedef double (*ShelledRDGet)(void *);
typedef struct {
    long version;
    ShelledRDDealloc dealloc;
    ShelledRDGet getAscent;
    ShelledRDGet getDescent;
    ShelledRDGet getWidth;
} ShelledCTRunDelegateCallbacks;
typedef void *(*ShelledRDCreateFn)(const ShelledCTRunDelegateCallbacks *, void *);

typedef struct {
    void *interp;
    uint64_t ref;
    uint64_t dealloc_guest;
    uint64_t ascent_guest;
    uint64_t descent_guest;
    uint64_t width_guest;
    ShelledRDDealloc dealloc_host;
    ShelledRDGet ascent_host;
    ShelledRDGet descent_host;
    ShelledRDGet width_host;
} ShelledRDContext;

static void shelled_rd_dealloc(void *ref) {
    ShelledRDContext *ctx = (ShelledRDContext *)ref;
    if (!ctx) return;
    uint64_t fn = ctx->dealloc_guest;
    if (fn) {
        if (is_guest_addr(fn) && ctx->interp) {
            uint64_t args[9] __attribute__((aligned(16))) = {ctx->ref, 0, 0, 0, 0, 0, 0, 0, 0};
            uint64_t out[12] __attribute__((aligned(16))) = {0};
            shelled_invoke_guest_args_fp(ctx->interp, fn, args, 1, NULL, 0, out);
        } else if (ctx->dealloc_host) {
            ctx->dealloc_host(PTR(ctx->ref));
        }
    }
    free(ctx);
}

static double shelled_rd_get(void *ref, uint64_t guest_fn, ShelledRDGet host_fn) {
    ShelledRDContext *ctx = (ShelledRDContext *)ref;
    if (!ctx) return 0;
    if (guest_fn) {
        if (is_guest_addr(guest_fn) && ctx->interp) {
            uint64_t args[9] __attribute__((aligned(16))) = {ctx->ref, 0, 0, 0, 0, 0, 0, 0, 0};
            uint64_t out[12] __attribute__((aligned(16))) = {0};
            shelled_invoke_guest_args_fp(ctx->interp, guest_fn, args, 1, NULL, 0, out);
            double d;
            uint64_t bits = out[2];
            memcpy(&d, &bits, sizeof(d));
            return d;
        }
        if (host_fn) return host_fn(PTR(ctx->ref));
    }
    return 0;
}

static double shelled_rd_ascent(void *ref) {
    ShelledRDContext *c = (ShelledRDContext *)ref;
    return c ? shelled_rd_get(ref, c->ascent_guest, c->ascent_host) : 0;
}
static double shelled_rd_descent(void *ref) {
    ShelledRDContext *c = (ShelledRDContext *)ref;
    return c ? shelled_rd_get(ref, c->descent_guest, c->descent_host) : 0;
}
static double shelled_rd_width(void *ref) {
    ShelledRDContext *c = (ShelledRDContext *)ref;
    return c ? shelled_rd_get(ref, c->width_guest, c->width_host) : 0;
}

typedef struct {
    const char *selector;
    const char *types;
    uint64_t imp;
    uint64_t sel_out; // out: registered SEL pointer (0 if not added)
    uint32_t flags;   // in bit 0: class method; out bit 1: added
    uint32_t _pad;
} ShelledBatchMethod;

typedef struct {
    const char *name;
    const char *types;
    uint64_t size;
    uint64_t alignment;
} ShelledBatchIvar;

typedef struct {
    const char *name;
    uint64_t super_class;
    uint64_t instance_size;
    ShelledBatchMethod *methods;
    uint64_t method_count;
    const ShelledBatchIvar *ivars;
    uint64_t ivar_count;
    const uint64_t *protocols;
    uint64_t protocol_count;
} ShelledBatchClass;

typedef struct {
    const char *selector;
    const char *types;
    uint32_t flags; // bit 0: instance, bit 1: required
    uint32_t _pad;
} ShelledBatchProtocolMethod;

extern void shelled_set_host_object_class_fn(void *handle, uint64_t (*cb)(uint64_t));
static uint64_t shelled_host_object_class(uint64_t obj) {
    return obj ? UVALOBJ(object_getClass(IDPTR(obj))) : 0;
}

static uint64_t make_cfstring_host(void *interp, uint64_t ptr, uint64_t flags, uint64_t length) {
    const uint64_t max_len = 1ull << 22;
    if (flags & 0x10) {
        if (length > max_len) return 0;
        size_t bytes = (size_t)length * sizeof(unichar);
        const void *chars = NULL;
        void *copy = NULL;
        if (is_guest_addr(ptr) && !guest_is_host_mapped(interp)) {
            if (bytes) {
                copy = malloc(bytes);
                if (!copy) return 0;
                if (guest_mem_read(interp, ptr, copy, bytes) != 0) {
                    free(copy);
                    return 0;
                }
            }
            chars = copy;
        } else {
            chars = (const void *)PTR(ptr);
        }
        NSString *str = (!chars || length == 0)
            ? @""
            : [[NSString alloc] initWithCharacters:(const unichar *)chars length:(NSUInteger)length];
        free(copy);
        return str ? UVAL((__bridge_retained void *)str) : 0;
    }
    if (is_guest_addr(ptr) && !guest_is_host_mapped(interp)) {
        const char *s = shelled_guest_read_cstr(interp, ptr);
        if (!s) return 0;
        size_t len = strlen(s);
        if (len > max_len) return 0;
        NSString *str = [[NSString alloc] initWithBytes:s
                                                   length:len
                                                 encoding:NSUTF8StringEncoding];
        return str ? UVAL((__bridge_retained void *)str) : 0;
    }
    const char *cstr = (const char *)PTR(ptr);
    if (!cstr) return 0;
    size_t len = strlen(cstr);
    if (len > max_len) return 0;
    NSString *str = [[NSString alloc] initWithBytes:cstr
                                              length:len
                                            encoding:NSUTF8StringEncoding];
    return str ? UVAL((__bridge_retained void *)str) : 0;
}

static uint64_t host_bridge(void *ctx, void *interp, const char *name, ShelledGuestRegs *r) {
    (void)ctx;
    uint64_t *x = r->x;
    int is_super2 = 0;
    // Pointer-identity fast dispatch for the hot callbacks so a learned
    // symbol skips the head of the strcmp chain entirely.
    if (name == g_hn_msgSend) goto L_objc_msgSend;
    if (name == g_hn_dispatchOnce) goto L_dispatch_once;
    if (name == g_hn_msgSendSuper || name == g_hn_msgSendSuper2) {
        is_super2 = (name == g_hn_msgSendSuper2);
        goto L_objc_msgSendSuper_body;
    }
    if (name == g_hn_nslog || (g_hn_nslog == NULL && strcmp(name, "NSLog") == 0)) {
        g_hn_nslog = name;
        void *fn = cached_dlsym_literal("NSLog");
        if (!fn) return 0;
        uint64_t gsp = r->sp ? *r->sp : 0;
        NSString *holder __attribute__((objc_precise_lifetime)) = nil;
        const char *fmt = shelled_nsstring_utf8(interp, x[0], &holder);
        int slots = shelled_format_slots_from_cstr(fmt);
        uint64_t stack_bytes = 0;
        uint64_t stack_inline[SHELLED_MAX_STACK_SLOTS];
        uint64_t *stack_buf = shelled_prepare_stack(interp, gsp, slots, stack_inline, &stack_bytes);
        uint64_t xa[9] __attribute__((aligned(16))) = {0};
        NSString *fmt_str __attribute__((objc_precise_lifetime)) = holder;
        if (!fmt_str) {
            fmt_str = [NSString stringWithUTF8String:(fmt ? fmt : "")] ?: @"";
        }
        xa[0] = UVAL(fmt_str ?: @"");
        uint64_t qa[16] __attribute__((aligned(16))) = {0};
        uint64_t out[12] __attribute__((aligned(16))) = {0};
        shelled_host_call_full_stack((uint64_t)(uintptr_t)fn, xa, qa, out, stack_buf, stack_bytes);
        return 0;
    }
    if (name == g_hn_dispatchAsync ||
        (g_hn_dispatchAsync == NULL && strcmp(name, "dispatch_async") == 0)) {
        g_hn_dispatchAsync = name;
        typedef void (*Fn)(void *, void *);
        static Fn fn = NULL;
        if (!fn) fn = (Fn)cached_dlsym_literal("dispatch_async");
        uint64_t raw_q = x[0], raw_blk = x[1];
        uint64_t q = is_guest_addr(raw_q) ? xlate(interp, raw_q) : raw_q;
        uint64_t blk = is_guest_addr(raw_blk) ? xlate(interp, raw_blk) : raw_blk;
        if (fn) fn(PTR(q), PTR(blk));
        return 0;
    }
    if (strcmp(name, "dispatch_sync") == 0) {
        typedef void (*SyncFn)(void *, void *);
        static SyncFn fn = NULL;
        if (!fn) fn = (SyncFn)cached_dlsym_literal("dispatch_sync");
        uint64_t q = x[0], blk = x[1];
        if (is_guest_addr(blk)) blk = xlate(interp, blk);
        if (fn && blk) fn(PTR(q), PTR(blk));
        return 0;
    }
    if (strcmp(name, "dispatch_after") == 0) {
        typedef void (*AfterFn)(uint64_t, void *, void *);
        static AfterFn fn = NULL;
        if (!fn) fn = (AfterFn)cached_dlsym_literal("dispatch_after");
        uint64_t when = x[0], q = x[1], blk = x[2];
        if (is_guest_addr(blk)) blk = xlate(interp, blk);
        if (fn && blk) fn(when, PTR(q), PTR(blk));
        return 0;
    }
    if (name == g_hn_storeStrong) goto L_objc_storeStrong;
    if (name == g_hn_getClass || name == g_hn_lookUpClass) goto L_objc_getClass;
    if (name == g_hn_selRegister || name == g_hn_selGetUid) goto L_sel_registerName;
    if (name == g_hn_weakStore[0] || name == g_hn_weakStore[1]) goto L_objc_storeWeak;
    if (name == g_hn_weakLoad[0] || name == g_hn_weakLoad[1]) goto L_objc_loadWeak;
    if (name == g_hn_destroyWeak) goto L_objc_destroyWeak;
    if (name == g_hn_copyWeak[0] || name == g_hn_copyWeak[1]) goto L_objc_copyWeak;
    if (name == g_hn_allocInit) goto L_objc_alloc_init;
    if (name == g_hn_optNew) goto L_objc_opt_new;
    if (name == g_hn_optClass) goto L_objc_opt_class;
    if (name == g_hn_optKind) goto L_objc_opt_isKindOfClass;
    if (name == g_hn_optResponds) goto L_objc_opt_respondsToSelector;
    if (name == g_hn_classGetInstanceMethod) goto L_class_getInstanceMethod;
    if (name == g_hn_classGetClassMethod) goto L_class_getClassMethod;
    if (name == g_hn_classGetSuperclass) goto L_class_getSuperclass;
    if (name == g_hn_classGetInstanceSize) goto L_class_getInstanceSize;
    if (name == g_hn_classIsMetaClass) goto L_class_isMetaClass;
    if (name == g_hn_methodGetImplementation) goto L_method_getImplementation;
    if (name == g_hn_methodSetImplementation) goto L_method_setImplementation;
    if (name == g_hn_methodExchange) goto L_method_exchangeImplementations;
    if (name == g_hn_objectGetClass) goto L_object_getClass;
    if (name == g_hn_classAddMethod) goto L_class_addMethod;
    if (name == g_hn_nsClassFromString) goto L_NSClassFromString;
    if (name == g_hn_classGetName) goto L_class_getName;
    if (name == g_hn_lbHookMessage) goto L_lbHookMessage;
    if (name == g_hn_msHookMessageEx) goto L_msHookMessageEx;
    if (name == g_hn_msHookFunction) goto L_msHookFunction;
    if (name == g_hn_msHookMemory) goto L_msHookMemory;
    if (name == g_hn_lhHookFunctions) goto L_lhHookFunctions;

    // ---- internal loader/registration callbacks (not guest symbols) ----
    // make_block is hit once per guest-block materialization, so learn its
    // name pointer and check it before the internal strcmp chain.
    if (name == g_hn_makeBlock ||
        (g_hn_makeBlock == NULL && strcmp(name, "shelled_internal_objc_make_block") == 0)) {
        g_hn_makeBlock = name;
        return UVAL(make_host_block(interp, x[0], x[1]));
    }
    if (strcmp(name, "shelled_internal_host_dlsym") == 0) {
        NSString *holder = nil;
        const char *sym = string_any_cstr(interp, x[0], &holder);
        if (!sym || !sym[0]) return 0;
        return UVAL(dlsym(RTLD_DEFAULT, sym));
    }
    if (strcmp(name, "shelled_internal_objc_sel_register") == 0) {
        NSString *holder = nil;
        const char *sel = string_any_cstr(interp, x[0], &holder);
        return UVAL(sel_registerName(sel ? sel : ""));
    }
    if (strcmp(name, "shelled_internal_objc_sel_register_batch") == 0) {
        uint64_t *names = (uint64_t *)PTR(x[0]);
        uint64_t *out = (uint64_t *)PTR(x[1]);
        uint64_t count = x[2];
        if (!names || !out) return 0;
        for (uint64_t i = 0; i < count; i++) {
            uint64_t p = names[i];
            if (!p) { out[i] = 0; continue; }
            NSString *holder = nil;
            const char *sel = string_any_cstr(interp, p, &holder);
            out[i] = sel ? UVAL(sel_registerName(sel)) : 0;
        }
        return count;
    }
    if (strcmp(name, "shelled_internal_objc_get_protocol") == 0) {
        NSString *holder = nil;
        const char *proto = string_any_cstr(interp, x[0], &holder);
        return proto ? UVAL(objc_getProtocol(proto)) : 0;
    }
    if (strcmp(name, "shelled_internal_objc_allocate_protocol") == 0) {
        NSString *holder = nil;
        const char *proto = string_any_cstr(interp, x[0], &holder);
        return proto ? UVAL(objc_allocateProtocol(proto)) : 0;
    }
    if (strcmp(name, "shelled_internal_objc_protocol_add_protocol") == 0) {
        protocol_addProtocol(PROTOPTR(x[0]), PROTOPTR(x[1]));
        return 0;
    }
    if (strcmp(name, "shelled_internal_objc_class_add_property") == 0) {
        Class cls = CLSPTR(x[0]);
        const char *pname = (const char *)PTR(x[1]);
        typedef struct { const char *name; const char *value; } ShelledPropAttr;
        const ShelledPropAttr *pa = (const ShelledPropAttr *)PTR(x[2]);
        uint64_t count = x[3];
        if (!cls || !pname) return 0;
        objc_property_attribute_t *attrs = count ? calloc((size_t)count, sizeof(*attrs)) : NULL;
        if (count && !attrs) return 0;
        for (uint64_t i = 0; i < count; i++) {
            attrs[i].name = pa[i].name ? pa[i].name : "";
            attrs[i].value = pa[i].value ? pa[i].value : "";
        }
        BOOL ok = class_addProperty(cls, pname, attrs, (unsigned int)count);
        free(attrs);
        if (ok) sig_cache_invalidate();
        return ok ? 1 : 0;
    }
    if (strcmp(name, "shelled_internal_objc_protocol_add_property") == 0) {
        Protocol *proto = PROTOPTR(x[0]);
        const char *pname = (const char *)PTR(x[1]);
        typedef struct { const char *name; const char *value; } ShelledPropAttr;
        const ShelledPropAttr *pa = (const ShelledPropAttr *)PTR(x[2]);
        uint64_t count = x[3];
        BOOL is_instance = x[4] != 0;
        if (!proto || !pname) return 0;
        objc_property_attribute_t *attrs = count ? calloc((size_t)count, sizeof(*attrs)) : NULL;
        if (count && !attrs) return 0;
        for (uint64_t i = 0; i < count; i++) {
            attrs[i].name = pa[i].name ? pa[i].name : "";
            attrs[i].value = pa[i].value ? pa[i].value : "";
        }
        protocol_addProperty(proto, pname, attrs, (unsigned int)count, YES, is_instance);
        free(attrs);
        return 1;
    }
    if (strcmp(name, "shelled_internal_objc_class_add_properties_batch") == 0) {
        typedef struct { const char *name; const char *value; } ShelledPropAttr;
        typedef struct { const char *name; const ShelledPropAttr *attrs; uint64_t attr_count; } ShelledBatchProperty;
        Class cls = CLSPTR(x[0]);
        const ShelledBatchProperty *props = (const ShelledBatchProperty *)PTR(x[1]);
        uint64_t count = x[2];
        if (!cls || !props) return 0;
        BOOL changed = NO;
        for (uint64_t i = 0; i < count; i++) {
            const char *pname = props[i].name;
            if (!pname) continue;
            uint64_t n = props[i].attr_count;
            const ShelledPropAttr *pa = props[i].attrs;
            objc_property_attribute_t stack_attrs[16];
            objc_property_attribute_t *attrs = NULL;
            if (n > 0) {
                if (n <= 16) attrs = stack_attrs;
                else attrs = calloc((size_t)n, sizeof(*attrs));
                if (!attrs) continue;
                for (uint64_t j = 0; j < n; j++) {
                    attrs[j].name = pa[j].name ? pa[j].name : "";
                    attrs[j].value = pa[j].value ? pa[j].value : "";
                }
            }
            if (class_addProperty(cls, pname, attrs, (unsigned int)n)) changed = YES;
            if (attrs && attrs != stack_attrs) free(attrs);
        }
        if (changed) sig_cache_invalidate();
        return 1;
    }
    if (strcmp(name, "shelled_internal_objc_protocol_add_properties_batch") == 0) {
        typedef struct { const char *name; const char *value; } ShelledPropAttr;
        typedef struct { const char *name; const ShelledPropAttr *attrs; uint64_t attr_count; } ShelledBatchProperty;
        Protocol *proto = PROTOPTR(x[0]);
        const ShelledBatchProperty *props = (const ShelledBatchProperty *)PTR(x[1]);
        uint64_t count = x[2];
        BOOL is_instance = x[3] != 0;
        if (!proto || !props) return 0;
        for (uint64_t i = 0; i < count; i++) {
            const char *pname = props[i].name;
            if (!pname) continue;
            uint64_t n = props[i].attr_count;
            const ShelledPropAttr *pa = props[i].attrs;
            objc_property_attribute_t stack_attrs[16];
            objc_property_attribute_t *attrs = NULL;
            if (n > 0) {
                if (n <= 16) attrs = stack_attrs;
                else attrs = calloc((size_t)n, sizeof(*attrs));
                if (!attrs) continue;
                for (uint64_t j = 0; j < n; j++) {
                    attrs[j].name = pa[j].name ? pa[j].name : "";
                    attrs[j].value = pa[j].value ? pa[j].value : "";
                }
            }
            protocol_addProperty(proto, pname, attrs, (unsigned int)n, YES, is_instance);
            if (attrs && attrs != stack_attrs) free(attrs);
        }
        return 1;
    }
    if (strcmp(name, "shelled_internal_objc_get_protocols_batch") == 0) {
        uint64_t *names = (uint64_t *)PTR(x[0]);
        uint64_t *out = (uint64_t *)PTR(x[1]);
        uint64_t count = x[2];
        if (!names || !out) return 0;
        for (uint64_t i = 0; i < count; i++) {
            if (!names[i]) { out[i] = 0; continue; }
            NSString *holder = nil;
            const char *pn = string_any_cstr(interp, names[i], &holder);
            out[i] = pn ? UVAL(objc_getProtocol(pn)) : 0;
        }
        return count;
    }
    if (strcmp(name, "shelled_internal_objc_protocol_add_method") == 0) {
        NSString *sh = nil, *th = nil;
        const char *sel = string_any_cstr(interp, x[1], &sh);
        const char *types = string_any_cstr(interp, x[2], &th);
        protocol_addMethodDescription(PROTOPTR(x[0]), sel_registerName(sel ? sel : ""),
                                      types ? types : "", x[3] != 0, x[4] != 0);
        return 0;
    }
    if (strcmp(name, "shelled_internal_objc_register_protocol") == 0) {
        objc_registerProtocol(PROTOPTR(x[0]));
        return 0;
    }
    if (strcmp(name, "shelled_internal_objc_register_class_batch") == 0) {
        ShelledBatchClass *d = (ShelledBatchClass *)PTR(x[0]);
        uint64_t *meta_out = (uint64_t *)PTR(x[1]);
        if (!d || !d->name) return 0;
        Class super_cls = CLSPTR(d->super_class);
        if (!super_cls) super_cls = objc_getClass("NSObject");
        size_t super_size = super_cls ? class_getInstanceSize(super_cls) : 0;
        size_t instance_size = (size_t)d->instance_size;
        size_t extra = instance_size > super_size ? instance_size - super_size : 0;
        Class cls = objc_allocateClassPair(super_cls, d->name, extra);
        if (!cls) {
            NSLog(@"[shelled] objc_allocateClassPair(%s) failed", d->name);
            return 0;
        }
        g_has_guest_classes = 1;
        for (uint64_t i = 0; i < d->method_count; i++) {
            ShelledBatchMethod *m = &d->methods[i];
            m->sel_out = 0;
            if (!m->selector || !m->types || !m->imp) continue;
            Class target = (m->flags & 1) ? object_getClass(cls) : cls;
            IMP imp;
            if (is_guest_addr(m->imp)) {
                imp = shelled_make_hook_imp(interp, m->imp, types_need_full_abi(m->types));
            } else {
                imp = (IMP)(uintptr_t)m->imp;
            }
            if (!imp) continue;
            SEL sel = sel_registerName(m->selector);
            if (class_addMethod(target, sel, imp, m->types)) {
                m->sel_out = UVAL(sel);
                m->flags |= 2;
            } else {
                NSLog(@"[shelled] class_addMethod(%s, %s) failed", d->name, m->selector);
            }
        }
        for (uint64_t i = 0; i < d->ivar_count; i++) {
            const ShelledBatchIvar *iv = &d->ivars[i];
            if (!iv->name || !iv->types) continue;
            class_addIvar(cls, iv->name, (size_t)iv->size, (uint8_t)iv->alignment, iv->types);
        }
        objc_registerClassPair(cls);
        if (d->protocols && d->protocol_count) {
            for (uint64_t i = 0; i < d->protocol_count; i++) {
                if (d->protocols[i]) class_addProtocol(cls, PROTOPTR(d->protocols[i]));
            }
        }
        if (meta_out) *meta_out = UVALOBJ(object_getClass(IDPTR(cls)));
        sig_cache_invalidate();
        return UVALOBJ(cls);
    }
    if (strcmp(name, "shelled_internal_objc_class_add_methods_batch") == 0) {
        Class cls = CLSPTR(x[0]);
        ShelledBatchMethod *ms = (ShelledBatchMethod *)PTR(x[1]);
        uint64_t count = x[2];
        if (!cls || !ms) return 0;
        for (uint64_t i = 0; i < count; i++) {
            ShelledBatchMethod *m = &ms[i];
            m->sel_out = 0;
            if (!m->selector || !m->types || !m->imp) continue;
            Class target = (m->flags & 1) ? object_getClass(cls) : cls;
            IMP imp;
            if (is_guest_addr(m->imp)) {
                imp = shelled_make_hook_imp(interp, m->imp, types_need_full_abi(m->types));
            } else {
                imp = (IMP)(uintptr_t)m->imp;
            }
            if (!imp) continue;
            SEL sel = sel_registerName(m->selector);
            if (class_addMethod(target, sel, imp, m->types)) {
                m->sel_out = UVAL(sel);
                m->flags |= 2;
            }
        }
        sig_cache_invalidate();
        return 1;
    }
    if (strcmp(name, "shelled_internal_objc_protocol_add_methods_batch") == 0) {
        Protocol *proto = PROTOPTR(x[0]);
        const ShelledBatchProtocolMethod *ms = (const ShelledBatchProtocolMethod *)PTR(x[1]);
        uint64_t count = x[2];
        if (!proto || !ms) return 0;
        for (uint64_t i = 0; i < count; i++) {
            const ShelledBatchProtocolMethod *e = &ms[i];
            if (!e->selector || !e->types) continue;
            protocol_addMethodDescription(proto, sel_registerName(e->selector), e->types,
                                          (e->flags & 2) != 0, (e->flags & 1) != 0);
        }
        return 1;
    }
    if (strcmp(name, "shelled_internal_objc_register_class") == 0) {
        NSString *holder = nil;
        const char *cls_name = string_any_cstr(interp, x[0], &holder);
        if (!cls_name) cls_name = "";
        Class super_cls = CLSPTR(x[1]);
        if (!super_cls) super_cls = objc_getClass("NSObject");
        size_t super_size = super_cls ? class_getInstanceSize(super_cls) : 0;
        size_t instance_size = (size_t)x[2];
        size_t extra = instance_size > super_size ? instance_size - super_size : 0;
        Class cls = objc_allocateClassPair(super_cls, cls_name, extra);
        if (cls) g_has_guest_classes = 1;
        if (!cls) {
            NSLog(@"[shelled] objc_allocateClassPair(%s) failed", cls_name);
        }
        return UVALOBJ(cls);
    }
    if (strcmp(name, "shelled_internal_objc_class_add_method") == 0) {
        Class cls = CLSPTR(x[0]);
        NSString *sh = nil, *th = nil;
        const char *sel_name = string_any_cstr(interp, x[1], &sh);
        const char *types = string_any_cstr(interp, x[2], &th);
        if (!sel_name) sel_name = "";
        if (!types) types = "";
        BOOL is_class_method = x[4] != 0;
        Class target = is_class_method ? object_getClass(IDPTR(x[0])) : cls;
        IMP imp = NULL;
        if (is_guest_addr(x[3])) {
            imp = shelled_make_hook_imp(interp, x[3], types_need_full_abi(types));
            if (!imp) return 0;
        } else {
            imp = (IMP)(uintptr_t)x[3];
        }
        BOOL ok = class_addMethod(target, sel_registerName(sel_name), imp, types);
        if (ok) sig_cache_invalidate();
        if (!ok) {
            NSLog(@"[shelled] class_addMethod(%s, %s) failed",
                  cls ? class_getName(cls) : "?", sel_name);
        }
        return ok ? 1 : 0;
    }
    if (strcmp(name, "shelled_internal_objc_class_add_ivar") == 0) {
        Class cls = CLSPTR(x[0]);
        NSString *nh = nil, *th = nil;
        const char *ivar_name = string_any_cstr(interp, x[1], &nh);
        const char *types = string_any_cstr(interp, x[4], &th);
        BOOL ok = class_addIvar(cls, ivar_name ? ivar_name : "", (size_t)x[2], (uint8_t)x[3],
                                types ? types : "");
        return ok ? 1 : 0;
    }
    if (strcmp(name, "shelled_internal_objc_register_class_pair") == 0) {
        Class cls = CLSPTR(x[0]);
        if (cls) objc_registerClassPair(cls);
        return 0;
    }
    if (strcmp(name, "shelled_internal_objc_class_add_protocol") == 0) {
        return class_addProtocol(CLSPTR(x[0]), PROTOPTR(x[1])) ? 1 : 0;
    }
    if (strcmp(name, "shelled_internal_objc_metaclass") == 0) {
        Class cls = CLSPTR(x[0]);
        if (!cls) return 0;
        return UVALOBJ(object_getClass(IDPTR(x[0])));
    }
    if (strcmp(name, "shelled_internal_objc_make_string") == 0) {
        return make_cfstring_host(interp, x[0], x[1], x[2]);
    }
    if (strcmp(name, "shelled_internal_objc_make_strings_batch") == 0) {
        uint64_t *cstrs = (uint64_t *)PTR(x[0]);
        uint64_t *flags = (uint64_t *)PTR(x[1]);
        uint64_t *lengths = (uint64_t *)PTR(x[2]);
        uint64_t *out = (uint64_t *)PTR(x[3]);
        uint64_t count = x[4];
        if (!cstrs || !flags || !lengths || !out) return 0;
        for (uint64_t i = 0; i < count; i++) {
            out[i] = make_cfstring_host(interp, cstrs[i], flags[i], lengths[i]);
        }
        return count;
    }
    if (strcmp(name, "shelled_internal_objc_make_block") == 0) {
        // Reached only before the name pointer is learned.
        return UVAL(make_host_block(interp, x[0], x[1]));
    }

    // ---- guest-aware runtime helpers ----
    if (strcmp(name, "dispatch_once") == 0) {
        g_hn_dispatchOnce = name;
    L_dispatch_once:
        uint64_t pred = x[0];
        uint64_t block = x[1];
        if (shelled_dispatch_once_begin(interp, pred)) {
            if (block && is_guest_addr(block)) {
                uint64_t invoke = guest_read_u64(interp, block + 16);
                if (invoke != 0) {
                    uint64_t args[9] __attribute__((aligned(16))) = {block, 0, 0, 0, 0, 0, 0, 0, 0};
                    uint64_t out[12] __attribute__((aligned(16))) = {0};
                    shelled_invoke_guest_args_fp(interp, invoke, args, 1, NULL, 0, out);
                }
            } else if (block) {
                // The block may already have been translated to a host block
                // by a preceding objc_storeStrong (ARC stores block literals
                // through it, even in -O0 unoptimized plugin code).
                uint64_t invoke = *(uint64_t *)((uint8_t *)PTR(block) + 16);
                if (invoke) {
                    ((void (*)(void *))(uintptr_t)invoke)(PTR(block));
                }
            }
        }
        return 0;
    }
    if (strcmp(name, "Block_copy") == 0) {
        uint64_t blk = x[0];
        if (!blk) return 0;
        if (is_guest_addr(blk)) {
            uint64_t invoke = 0;
            uint64_t snap = shelled_objc_snapshot_block(interp, blk, &invoke);
            return snap ? snap : blk;
        }
        typedef void *(*BlockCopyFn)(void *);
        static BlockCopyFn fn = NULL;
        if (!fn) fn = (BlockCopyFn)cached_dlsym_literal("_Block_copy");
        return fn ? UVAL(fn(PTR(blk))) : blk;
    }
    if (strcmp(name, "Block_release") == 0) {
        uint64_t blk = x[0];
        if (!blk || is_guest_addr(blk)) return 0;
        typedef void (*BlockReleaseFn)(void *);
        static BlockReleaseFn fn = NULL;
        if (!fn) fn = (BlockReleaseFn)cached_dlsym_literal("_Block_release");
        if (fn) fn(PTR(blk));
        return 0;
    }
    if (strcmp(name, "chkstk_darwin") == 0 || strcmp(name, "___chkstk_darwin") == 0) {
        // Guest stack pages are preallocated in the flat guest memory.
        return 0;
    }
    if (strcmp(name, "class_replaceMethod") == 0) {
        uint64_t cls = resolve_guest_class(interp, x[0]);
        if (!cls) return 0;
        SEL sel = SELPTR(x[1]);
        uint64_t raw_imp = x[2];
        NSString *types = guest_cstr(interp, x[3]);
        IMP replacement = NULL;
        if (raw_imp) {
            if (is_guest_addr(raw_imp)) {
                replacement = shelled_make_hook_imp(interp, raw_imp,
                                                    types_need_full_abi(types.UTF8String));
                if (!replacement) return 0;
            } else {
                replacement = (IMP)(uintptr_t)raw_imp;
            }
        }
        IMP old = class_replaceMethod(CLSPTR(cls), sel, replacement, types.UTF8String);
        sig_cache_invalidate();
        return old ? shelled_register_orig(interp, UIMP(old)) : 0;
    }
    if (strcmp(name, "pthread_create") == 0) {
        uint64_t start = wrap_guest_callback(interp, x[2], 1);
        if (!start && x[2]) return 22; // EINVAL
        typedef int (*Fn)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
        static Fn fn = NULL;
        if (!fn) fn = (Fn)cached_dlsym_literal("pthread_create");
        if (!fn) return 38;
        return (uint64_t)(int64_t)fn((pthread_t *)PTR(x[0]), (const pthread_attr_t *)PTR(x[1]),
                                     (void *(*)(void *))PTR(start), PTR(x[3]));
    }
    if (strcmp(name, "pthread_once") == 0) {
        uint64_t init = wrap_guest_callback(interp, x[1], 1);
        typedef int (*Fn)(pthread_once_t *, void (*)(void));
        static Fn fn = NULL;
        if (!fn) fn = (Fn)cached_dlsym_literal("pthread_once");
        if (!fn) return 0;
        if (!init && x[1]) return 22;
        return (uint64_t)(int64_t)fn((pthread_once_t *)PTR(x[0]), (void (*)(void))PTR(init));
    }
    if (strcmp(name, "pthread_key_create") == 0) {
        uint64_t dtor = wrap_guest_callback(interp, x[1], 1);
        typedef int (*Fn)(pthread_key_t *, void (*)(void *));
        static Fn fn = NULL;
        if (!fn) fn = (Fn)cached_dlsym_literal("pthread_key_create");
        if (!fn) return 0;
        if (!dtor && x[1]) return 22;
        return (uint64_t)(int64_t)fn((pthread_key_t *)PTR(x[0]), (void (*)(void *))PTR(dtor));
    }
    if (strcmp(name, "atexit") == 0) {
        uint64_t fnptr = wrap_guest_callback(interp, x[0], 1);
        if (!fnptr) return 1;
        typedef int (*Fn)(void (*)(void));
        static Fn fn = NULL;
        if (!fn) fn = (Fn)cached_dlsym_literal("atexit");
        return fn ? (uint64_t)(int64_t)fn((void (*)(void))PTR(fnptr)) : 0;
    }
    if (strcmp(name, "dispatch_async_f") == 0 ||
        strcmp(name, "dispatch_sync_f") == 0) {
        typedef void (*Dfn)(void *, void *, void (*)(void *));
        const char *sym = strcmp(name, "dispatch_async_f") == 0 ? "dispatch_async_f" : "dispatch_sync_f";
        static Dfn async_fn = NULL;
        static Dfn sync_fn = NULL;
        Dfn fn = NULL;
        if (sym[9] == 'a') {
            if (!async_fn) async_fn = (Dfn)cached_dlsym_literal("dispatch_async_f");
            fn = async_fn;
        } else {
            if (!sync_fn) sync_fn = (Dfn)cached_dlsym_literal("dispatch_sync_f");
            fn = sync_fn;
        }
        if (!fn) return 0;
        uint64_t work = wrap_guest_callback(interp, x[2], 1);
        if (!work) return 0;
        fn(PTR(x[0]), PTR(x[1]), (void (*)(void *))PTR(work));
        return 0;
    }
    if (strcmp(name, "dispatch_after_f") == 0) {
        typedef void (*Dfn)(uint64_t, void *, void *, void (*)(void *));
        static Dfn fn = NULL;
        if (!fn) fn = (Dfn)cached_dlsym_literal("dispatch_after_f");
        if (!fn) return 0;
        uint64_t work = wrap_guest_callback(interp, x[3], 1);
        if (!work) return 0;
        fn(x[0], PTR(x[1]), PTR(x[2]), (void (*)(void *))PTR(work));
        return 0;
    }
    if (strcmp(name, "Block_object_assign") == 0) {
        return shelled_block_assign(interp, x[0], x[1], (uint32_t)x[2]);
    }
    if (strcmp(name, "Block_object_dispose") == 0) {
        shelled_block_dispose(interp, x[0], (uint32_t)x[1]);
        return 0;
    }
    if (name == g_hn_storeStrong || strcmp(name, "objc_storeStrong") == 0) {
    L_objc_storeStrong:
        g_hn_storeStrong = name;
        uint64_t loc = x[0];
        uint64_t obj = xlate(interp, x[1]);
        uint64_t prev = slot_read(interp, loc);
        if (prev != obj) {
            // Guest stack/heap addresses can legitimately appear in strong
            // locals (for example inline stack blocks released by ARC
            // cleanup). They are not host objects, so never hand them to
            // objc_retain/objc_release.
            if (!is_guest_addr(obj)) rt_retain(PTR(obj));
            slot_write(interp, loc, obj);
            if (!is_guest_addr(prev)) rt_release(PTR(prev));
        }
        return 0;
    }
    if (strcmp(name, "objc_initWeak") == 0 || strcmp(name, "objc_storeWeak") == 0) {
        if (strcmp(name, "objc_initWeak") == 0) g_hn_weakStore[0] = name;
        else g_hn_weakStore[1] = name;
    L_objc_storeWeak:
        uint64_t loc = x[0];
        uint64_t obj = xlate(interp, x[1]);
        if (is_guest_addr(loc)) {
            slot_write(interp, loc, obj);
            return obj;
        }
        typedef void *(*WeakStoreFn)(void *, void *);
        static WeakStoreFn fn_init = NULL;
        static WeakStoreFn fn_store = NULL;
        WeakStoreFn fn;
        if (strcmp(name, "objc_initWeak") == 0) {
            if (!fn_init) fn_init = (WeakStoreFn)cached_dlsym_literal("objc_initWeak");
            fn = fn_init;
        } else {
            if (!fn_store) fn_store = (WeakStoreFn)cached_dlsym_literal("objc_storeWeak");
            fn = fn_store;
        }
        if (!fn) return obj;
        return UVAL(fn(PTR(loc), PTR(obj)));
    }
    if (strcmp(name, "objc_loadWeakRetained") == 0 || strcmp(name, "objc_loadWeak") == 0) {
        if (strcmp(name, "objc_loadWeakRetained") == 0) g_hn_weakLoad[0] = name;
        else g_hn_weakLoad[1] = name;
    L_objc_loadWeak:
        uint64_t loc = x[0];
        if (is_guest_addr(loc)) {
            uint64_t obj = slot_read(interp, loc);
            if (strcmp(name, "objc_loadWeakRetained") == 0) {
                return UVAL(rt_retain(PTR(obj)));
            }
            return obj;
        }
        typedef void *(*WeakLoadFn)(void *);
        static WeakLoadFn fn_retained = NULL;
        static WeakLoadFn fn_load = NULL;
        WeakLoadFn fn;
        if (strcmp(name, "objc_loadWeakRetained") == 0) {
            if (!fn_retained) fn_retained = (WeakLoadFn)cached_dlsym_literal("objc_loadWeakRetained");
            fn = fn_retained;
        } else {
            if (!fn_load) fn_load = (WeakLoadFn)cached_dlsym_literal("objc_loadWeak");
            fn = fn_load;
        }
        return fn ? UVAL(fn(PTR(loc))) : 0;
    }
    if (strcmp(name, "objc_destroyWeak") == 0) {
        g_hn_destroyWeak = name;
    L_objc_destroyWeak:
        uint64_t loc = x[0];
        if (is_guest_addr(loc)) {
            slot_write(interp, loc, 0);
            return 0;
        }
        typedef void (*WeakDestroyFn)(void *);
        static WeakDestroyFn fn = NULL;
        if (!fn) fn = (WeakDestroyFn)cached_dlsym_literal("objc_destroyWeak");
        if (fn) fn(PTR(loc));
        return 0;
    }
    if (strcmp(name, "objc_copyWeak") == 0 || strcmp(name, "objc_moveWeak") == 0) {
        if (strcmp(name, "objc_copyWeak") == 0) g_hn_copyWeak[0] = name;
        else g_hn_copyWeak[1] = name;
    L_objc_copyWeak:
        uint64_t dst = x[0];
        uint64_t src = x[1];
        if (is_guest_addr(dst) || is_guest_addr(src)) {
            uint64_t val = slot_read(interp, src);
            slot_write(interp, dst, val);
            if (strcmp(name, "objc_moveWeak") == 0) slot_write(interp, src, 0);
            return 0;
        }
        typedef void (*WeakCopyFn)(void *, void *);
        static WeakCopyFn fn_copy = NULL;
        static WeakCopyFn fn_move = NULL;
        WeakCopyFn fn;
        if (strcmp(name, "objc_copyWeak") == 0) {
            if (!fn_copy) fn_copy = (WeakCopyFn)cached_dlsym_literal("objc_copyWeak");
            fn = fn_copy;
        } else {
            if (!fn_move) fn_move = (WeakCopyFn)cached_dlsym_literal("objc_moveWeak");
            fn = fn_move;
        }
        if (fn) fn(PTR(dst), PTR(src));
        return 0;
    }

    // ---- ObjC runtime symbols callable from guest code ----
    if (strcmp(name, "objc_getClass") == 0 || strcmp(name, "objc_lookUpClass") == 0) {
        if (strcmp(name, "objc_getClass") == 0) g_hn_getClass = name;
        else g_hn_lookUpClass = name;
    L_objc_getClass:
        {
            NSString *holder = nil;
            const char *cls_name = string_any_cstr(interp, x[0], &holder);
            if (!cls_name || !cls_name[0]) return 0;
            if (g_has_guest_classes) {
                uint64_t guest_cls = shelled_objc_host_class_named(interp, cls_name);
                if (guest_cls) return guest_cls;
            }
            return UVALOBJ(objc_getClass(cls_name));
        }
    }
    if (strcmp(name, "sel_registerName") == 0 || strcmp(name, "sel_getUid") == 0) {
        if (strcmp(name, "sel_registerName") == 0) g_hn_selRegister = name;
        else g_hn_selGetUid = name;
    L_sel_registerName:
        {
            NSString *holder = nil;
            const char *sel_name = string_any_cstr(interp, x[0], &holder);
            return UVAL(sel_registerName(sel_name ? sel_name : ""));
        }
    }
    if (strcmp(name, "sel_getName") == 0) {
        const char *s = sel_getName(SELPTR(x[0]));
        return shelled_guest_write_cstr(interp, s ?: "");
    }
    if (name == g_hn_msgSend || strcmp(name, "objc_msgSend") == 0) {
    L_objc_msgSend:
        g_hn_msgSend = name;
        MsgSendFn fn = get_msg_send();
        if (!fn) return 0;
        uint64_t xa[9] __attribute__((aligned(16)));
        uint64_t recv = guest_receiver(interp, x[0]);
        if (!recv) {
            r->x[1] = 0;
            for (int i = 0; i < 8; i++) r->v[i] = 0;
            return 0;
        }
        xa[0] = recv;
        xa[1] = x[1];
        xa[8] = 0;
        ShelledSelInfo si_local = *sel_info_for(SELPTR(x[1]));
        const ShelledSelInfo *si = &si_local;
        const ShelledSigInfo *sig = NULL;
        Class recv_cls = object_getClass(IDPTR(recv));
        if (recv_cls) sig = sig_info_for(recv_cls, si->sel);
        int sig_known = si->flags == 0 && sig && sig->parsed;
        int arg_limit = sig_known && sig->gp_argc < 9 ? (int)sig->gp_argc : 8;
        uint8_t sig_mask = sig ? sig->xlate_mask : 0;
        int had_sig = sig != NULL;
        uint8_t sig_full_abi = sig ? sig->full_abi : 0;
        uint8_t sig_gp_argc = sig ? sig->gp_argc : 9;
        uint8_t sig_ptr_count = sig ? sig->ptr_count : 0;
        uint8_t sig_byval_count = sig ? sig->byval_count : 0;
        uint8_t sig_has_sret = sig ? sig->has_sret : 0;
        uint32_t sig_sret_size = sig ? sig->sret_size : 0;
        uint32_t sig_stack_bytes = sig ? sig->stack_bytes : 0;
        uint8_t sig_has_imp = sig ? sig->has_imp : 0;
        Method sig_method = sig ? sig->method : NULL;
        IMP sig_imp = sig ? sig->imp : NULL;
        const char *sig_types = sig ? sig->types_ptr : NULL;
        for (int i = 2; i <= 7; i++) {
            uint64_t v = x[i];
            int do_xlate = !sig_known || (i < arg_limit && (sig_mask & (1u << i)));
            xa[i] = arg_translate(interp, v, do_xlate);
        }
        ShelledHostMarshal hm;
        int did_marshal = 0;
        if (si->flags != 0 || sig_ptr_count != 0) {
            // Re-fetch after potential guest reentry during arg translation.
            if (recv_cls) sig = sig_info_for(recv_cls, si->sel);
            ShelledSigInfo sig_snapshot = sig ? *sig : (ShelledSigInfo){0};
            did_marshal = shelled_prepare_objc_marshal(interp, si, sig ? &sig_snapshot : NULL, xa, &hm);
        }
        uint64_t stack_bytes = 0;
        uint64_t stack_inline[SHELLED_MAX_STACK_SLOTS];
        uint64_t *stack_buf = NULL;
        if (si->flags & (SHELLED_SEL_FORMAT | SHELLED_SEL_OBJ_LIST)) {
            uint64_t gsp = r->sp ? *r->sp : 0;
            int stack_slots = shelled_selector_stack_slots(interp, si, x, gsp);
            if (stack_slots > 0) {
                stack_buf = shelled_prepare_stack(interp, gsp, stack_slots,
                                                  stack_inline, &stack_bytes);
            }
        } else if (sig_stack_bytes > 0) {
            uint64_t gsp = r->sp ? *r->sp : 0;
            int stack_slots = (int)((sig_stack_bytes + 7) / 8);
            if (stack_slots > SHELLED_MAX_STACK_SLOTS) stack_slots = SHELLED_MAX_STACK_SLOTS;
            if (stack_slots > 0) {
                stack_buf = shelled_prepare_stack(interp, gsp, stack_slots,
                                                  stack_inline, &stack_bytes);
            }
        }
        void *call_fn = (void *)fn;
        if (sig_has_imp && sig_imp && sig_method && sig_types &&
            !imp_is_forwarding(sig_imp)) {
            // Trust the sig-cache epoch instead of revalidating through
            // method_getImplementation/method_getTypeEncoding here: every
            // known IMP-mutation path (method_setImplementation,
            // method_exchangeImplementations, class_replaceMethod,
            // class_addMethod, hook installers) bumps g_sig_epoch, which
            // discards stale entries on the next send. The two runtime
            // lookups previously cost more than the cache saved.
            call_fn = (void *)sig_imp;
        }
        if (had_sig && !sig_full_abi) {
            uint64_t ret = stack_bytes > 0
                ? shelled_host_call_gp_stack((uint64_t)(uintptr_t)call_fn, xa, stack_buf, stack_bytes)
                : host_call_gp_sig(call_fn, xa, sig_gp_argc, sig_full_abi);
            if (did_marshal) shelled_cleanup_objc_marshal(interp, &hm);
            return ret;
        }
        uint64_t guest_sret = 0;
        void *host_sret = NULL;
        uint32_t sret_size = 0;
        if (sig_has_sret) {
            sret_size = sig_sret_size;
            uint64_t raw_x8 = x[8];
            if (is_guest_addr(raw_x8)) {
                guest_sret = raw_x8;
                if (guest_is_host_mapped(interp)) {
                    // Guest memory is real host memory: let the callee write
                    // the structure straight there.
                    xa[8] = raw_x8;
                } else {
                    host_sret = calloc(1, sret_size);
                    xa[8] = UVAL(host_sret);
                }
            } else if (raw_x8 != 0) {
                xa[8] = raw_x8;
            } else {
                host_sret = calloc(1, sret_size);
                xa[8] = UVAL(host_sret);
            }
        }
        uint64_t qa[16] __attribute__((aligned(16)));
        memcpy(qa, r->v, sizeof(qa));
        uint64_t out[12] __attribute__((aligned(16)));
        void *byval[8];
        const ShelledSigInfo *sig_byval = NULL;
        if (sig_byval_count != 0 && recv_cls) {
            sig_byval = sig_info_for(recv_cls, si->sel);
        }
        int nbyval = apply_byval(interp, sig_byval, xa, byval);
        uint64_t ret;
        if (stack_bytes > 0) {
            ret = shelled_host_call_full_stack((uint64_t)(uintptr_t)call_fn, xa, qa, out,
                                               stack_buf, stack_bytes);
        } else {
            ret = host_call_full(PTR(call_fn), xa, qa, out);
        }
        for (int i = 0; i < nbyval; i++) free(byval[i]);
        if (did_marshal) shelled_cleanup_objc_marshal(interp, &hm);
        if (guest_sret && host_sret && sret_size) {
            shelled_guest_write_bytes(interp, guest_sret, (const uint8_t *)host_sret, sret_size);
            ret = guest_sret;
        }
        if (host_sret) free(host_sret);
        return finish_full_call(r, ret, out);
    }
    if (strcmp(name, "objc_msgSendSuper") == 0 || strcmp(name, "objc_msgSendSuper2") == 0) {
        is_super2 = strcmp(name, "objc_msgSendSuper2") == 0;
        if (is_super2) g_hn_msgSendSuper2 = name;
        else g_hn_msgSendSuper = name;
    L_objc_msgSendSuper_body:;
        struct objc_super sup = {0};
        if (guest_mem_read(interp, x[0], &sup, sizeof(sup)) != 0) {
            return 0;
        }
        uint64_t recv_val = (uint64_t)(uintptr_t)sup.receiver;
        uint64_t super_val = (uint64_t)(uintptr_t)sup.super_class;
        recv_val = guest_receiver(interp, recv_val);
        if (!recv_val) {
            r->x[1] = 0;
            for (int i = 0; i < 8; i++) r->v[i] = 0;
            return 0;
        }
        if (is_guest_addr(super_val)) super_val = resolve_guest_class(interp, super_val);
        sup.receiver = IDPTR(recv_val);
        sup.super_class = CLSPTR(super_val);
        MsgSendFn fn = is_super2 ? get_msg_send_super2() : get_msg_send_super();
        if (!fn) return 0;
        uint64_t xa[9] __attribute__((aligned(16)));
        xa[0] = UVAL(&sup);
        xa[1] = x[1];
        xa[8] = 0;
        ShelledSelInfo si_local = *sel_info_for(SELPTR(x[1]));
        const ShelledSelInfo *si = &si_local;
        Class meta = object_getClass(IDPTR(recv_val));
        Class lookup = (meta && class_isMetaClass(meta))
                           ? object_getClass(IDPTR(super_val))
                           : CLSPTR(super_val);
        Class sig_cls = lookup;
        const ShelledSigInfo *sig = sig_info_for(lookup, si->sel);
        int sig_known = si->flags == 0 && sig && sig->parsed;
        int arg_limit = sig_known && sig->gp_argc < 9 ? (int)sig->gp_argc : 8;
        uint8_t sig_mask = sig ? sig->xlate_mask : 0;
        for (int i = 2; i <= 7; i++) {
            uint64_t v = x[i];
            int do_xlate = !sig_known || (i < arg_limit && (sig_mask & (1u << i)));
            xa[i] = arg_translate(interp, v, do_xlate);
        }
        sig = sig_info_for(lookup, si->sel);
        ShelledHostMarshal hm;
        int did_marshal = 0;
        if (si->flags != 0 || (sig && sig->ptr_count != 0)) {
            ShelledSigInfo sig_snapshot = sig ? *sig : (ShelledSigInfo){0};
            did_marshal = shelled_prepare_objc_marshal(interp, si, sig ? &sig_snapshot : NULL, xa, &hm);
        }
        sig = sig_info_for(lookup, si->sel);
        uint64_t stack_bytes = 0;
        uint64_t stack_inline[SHELLED_MAX_STACK_SLOTS];
        uint64_t *stack_buf = NULL;
        if (si->flags & (SHELLED_SEL_FORMAT | SHELLED_SEL_OBJ_LIST)) {
            uint64_t gsp = r->sp ? *r->sp : 0;
            int stack_slots = shelled_selector_stack_slots(interp, si, x, gsp);
            if (stack_slots > 0) {
                stack_buf = shelled_prepare_stack(interp, gsp, stack_slots,
                                                  stack_inline, &stack_bytes);
            }
        } else if (sig && sig->stack_bytes > 0) {
            uint64_t gsp = r->sp ? *r->sp : 0;
            int stack_slots = (int)((sig->stack_bytes + 7) / 8);
            if (stack_slots > SHELLED_MAX_STACK_SLOTS) stack_slots = SHELLED_MAX_STACK_SLOTS;
            if (stack_slots > 0) {
                stack_buf = shelled_prepare_stack(interp, gsp, stack_slots,
                                                  stack_inline, &stack_bytes);
            }
        }
        sig = sig_info_for(sig_cls, si->sel);
        if (sig && !sig->full_abi) {
            uint64_t ret = stack_bytes > 0
                ? shelled_host_call_gp_stack((uint64_t)(uintptr_t)fn, xa, stack_buf, stack_bytes)
                : host_call_gp_sig(fn, xa, sig->gp_argc, sig->full_abi);
            if (did_marshal) shelled_cleanup_objc_marshal(interp, &hm);
            return ret;
        }
        uint64_t guest_sret = 0;
        void *host_sret = NULL;
        uint32_t sret_size = 0;
        if (sig && sig->has_sret) {
            sret_size = sig->sret_size;
            uint64_t raw_x8 = x[8];
            if (is_guest_addr(raw_x8)) {
                guest_sret = raw_x8;
                if (guest_is_host_mapped(interp)) {
                    xa[8] = raw_x8;
                } else {
                    host_sret = calloc(1, sret_size);
                    xa[8] = UVAL(host_sret);
                }
            } else if (raw_x8 != 0) {
                xa[8] = raw_x8;
            } else {
                host_sret = calloc(1, sret_size);
                xa[8] = UVAL(host_sret);
            }
        }
        uint64_t qa[16] __attribute__((aligned(16)));
        memcpy(qa, r->v, sizeof(qa));
        uint64_t out[12] __attribute__((aligned(16)));
        void *byval[8];
        int nbyval = apply_byval(interp, sig, xa, byval);
        uint64_t ret;
        if (stack_bytes > 0) {
            ret = shelled_host_call_full_stack((uint64_t)(uintptr_t)fn, xa, qa, out,
                                               stack_buf, stack_bytes);
        } else {
            ret = host_call_full(PTR(fn), xa, qa, out);
        }
        for (int i = 0; i < nbyval; i++) free(byval[i]);
        if (did_marshal) shelled_cleanup_objc_marshal(interp, &hm);
        if (guest_sret && host_sret && sret_size) {
            shelled_guest_write_bytes(interp, guest_sret, (const uint8_t *)host_sret, sret_size);
            ret = guest_sret;
        }
        if (host_sret) free(host_sret);
        return finish_full_call(r, ret, out);
    }
    if (strcmp(name, "objc_msgSend_stret") == 0) {
        typedef void (*StretFn)(void *, id, SEL, void *, void *, void *, void *, void *);
        static StretFn fn = NULL;
        if (!fn) fn = (StretFn)cached_dlsym_literal("objc_msgSend_stret");
        if (!fn) return 0;
        uint64_t receiver = guest_receiver(interp, x[1]);
        const ShelledSigInfo *sig = sig_info_for(object_getClass(IDPTR(receiver)), SELPTR(x[2]));
        uint32_t sz = (sig && sig->sret_size) ? sig->sret_size : 256;
        if (sz > 4096) sz = 4096;
        uint64_t sret_addr = x[0];
        int direct_sret = is_guest_addr(sret_addr) && guest_is_host_mapped(interp);
        unsigned char *host_buf = direct_sret ? (unsigned char *)PTR(sret_addr)
                                              : (unsigned char *)calloc(1, sz);
        if (!host_buf) return 0;
        const ShelledSelInfo *si_stret = sel_info_for(SELPTR(x[2]));
        int sig_known = si_stret->flags == 0 && sig && sig->parsed;
        uint8_t shifted_mask = sig_known ? (uint8_t)(sig->xlate_mask << 1) : 0xFF;
        int arg_limit = sig_known && sig->gp_argc < 9 ? ((int)sig->gp_argc + 1) : 9;
        #define SHELLED_STRET_ARG(idx) \
            arg_translate(interp, x[idx], (!sig_known) || ((idx) < arg_limit && (shifted_mask & (1u << (idx)))))
        if (receiver) {
            fn(host_buf, IDPTR(receiver), SELPTR(x[2]),
               PTR(SHELLED_STRET_ARG(3)), PTR(SHELLED_STRET_ARG(4)),
               PTR(SHELLED_STRET_ARG(5)), PTR(SHELLED_STRET_ARG(6)),
               PTR(SHELLED_STRET_ARG(7)));
        }
        #undef SHELLED_STRET_ARG
        if (!direct_sret) {
            shelled_guest_write_bytes(interp, sret_addr, host_buf, sz);
            free(host_buf);
        }
        return sret_addr;
    }
    if (strcmp(name, "objc_alloc") == 0) {
        typedef id (*Fn)(Class);
        static Fn fn = NULL;
        if (!fn) fn = (Fn)cached_dlsym_literal("objc_alloc");
        if (!fn) return 0;
        uint64_t cls = x[0];
        if (is_guest_addr(cls)) cls = resolve_guest_class(interp, cls);
        return UVALOBJ(fn(CLSPTR(cls)));
    }
    if (strcmp(name, "objc_alloc_init") == 0) {
        g_hn_allocInit = name;
    L_objc_alloc_init:
        typedef id (*Fn)(Class);
        static Fn fn = NULL;
        if (!fn) fn = (Fn)cached_dlsym_literal("objc_alloc_init");
        if (!fn) return 0;
        uint64_t cls = x[0];
        if (is_guest_addr(cls)) cls = resolve_guest_class(interp, cls);
        return UVALOBJ(fn(CLSPTR(cls)));
    }
    if (strcmp(name, "objc_opt_new") == 0) {
        g_hn_optNew = name;
    L_objc_opt_new:
        typedef id (*Fn)(Class);
        static Fn fn = NULL;
        if (!fn) fn = (Fn)cached_dlsym_literal("objc_opt_new");
        if (!fn) return 0;
        uint64_t cls = x[0];
        if (is_guest_addr(cls)) cls = resolve_guest_class(interp, cls);
        return UVALOBJ(fn(CLSPTR(cls)));
    }
    if (strcmp(name, "objc_opt_class") == 0) {
        g_hn_optClass = name;
    L_objc_opt_class:
        typedef Class (*Fn)(id);
        static Fn fn = NULL;
        if (!fn) fn = (Fn)cached_dlsym_literal("objc_opt_class");
        if (!fn) return 0;
        uint64_t receiver = guest_receiver(interp, x[0]);
        return UVALOBJ(fn(IDPTR(receiver)));
    }
    if (strcmp(name, "objc_opt_isKindOfClass") == 0) {
        g_hn_optKind = name;
    L_objc_opt_isKindOfClass:
        typedef BOOL (*Fn)(id, Class);
        static Fn fn = NULL;
        if (!fn) fn = (Fn)cached_dlsym_literal("objc_opt_isKindOfClass");
        if (!fn) return 0;
        uint64_t receiver = guest_receiver(interp, x[0]);
        uint64_t cls = guest_receiver(interp, x[1]);
        return fn(IDPTR(receiver), CLSPTR(cls)) ? 1 : 0;
    }
    if (strcmp(name, "objc_opt_respondsToSelector") == 0) {
        g_hn_optResponds = name;
    L_objc_opt_respondsToSelector:
        typedef BOOL (*Fn)(id, SEL);
        static Fn fn = NULL;
        if (!fn) fn = (Fn)cached_dlsym_literal("objc_opt_respondsToSelector");
        if (!fn) return 0;
        uint64_t receiver = guest_receiver(interp, x[0]);
        return fn(IDPTR(receiver), SELPTR(x[1])) ? 1 : 0;
    }
    if (strcmp(name, "objc_getMetaClass") == 0) {
        NSString *holder = nil;
        const char *cls_name = string_any_cstr(interp, x[0], &holder);
        if (!cls_name || !cls_name[0]) return 0;
        if (g_has_guest_classes) {
            uint64_t guest_cls = shelled_objc_host_class_named(interp, cls_name);
            if (guest_cls) {
                return UVALOBJ(object_getClass(IDPTR(guest_cls)));
            }
        }
        return UVALOBJ(objc_getMetaClass(cls_name));
    }
    if (strcmp(name, "class_respondsToSelector") == 0) {
        typedef BOOL (*Fn)(Class, SEL);
        static Fn fn = NULL;
        if (!fn) fn = (Fn)cached_dlsym_literal("class_respondsToSelector");
        if (!fn) return 0;
        uint64_t kls = resolve_guest_class(interp, x[0]);
        return fn(CLSPTR(kls), SELPTR(x[1])) ? 1 : 0;
    }
    if (strcmp(name, "LBHookMessage") == 0 || strcmp(name, "MSHookMessageEx") == 0) {
        BOOL is_lbhook = strcmp(name, "LBHookMessage") == 0;
        if (is_lbhook) g_hn_lbHookMessage = name;
        else g_hn_msHookMessageEx = name;
        goto L_hook_message;
    L_lbHookMessage:
        is_lbhook = YES;
        goto L_hook_message;
    L_msHookMessageEx:
        is_lbhook = NO;
    L_hook_message: {
        uint64_t cls_arg = x[0];
        Class cls = CLSPTR(resolve_guest_class(interp, cls_arg));
        SEL sel = SELPTR(x[1]);
        uint64_t replacement_guest = x[2];
        uint64_t orig_out_guest = x[3];
        if (!cls || !sel || !replacement_guest) {
            NSLog(@"[shelled] %s with null class/sel/replacement",
                  is_lbhook ? "LBHookMessage" : "MSHookMessageEx");
            return 0;
        }
        Method m = class_getInstanceMethod(cls, sel);
        BOOL is_class_method = NO;
        if (!m) {
            m = class_getInstanceMethod(object_getClass(IDPTR(cls)), sel);
            is_class_method = YES;
        }
        if (!m) {
            NSLog(@"[shelled] %s: %@ does not respond to %@",
                  is_lbhook ? "LBHookMessage" : "MSHookMessageEx",
                  cls, NSStringFromSelector(sel));
            return 0;
        }
        IMP original = method_getImplementation(m);
        const char *mtypes = method_getTypeEncoding(m);
        IMP trampoline = shelled_make_hook_imp(interp, replacement_guest,
                                               types_need_full_abi(mtypes));
        if (!trampoline) return 0;
        Class hook_cls = is_class_method ? object_getClass(IDPTR(cls)) : cls;
        BOOL installed = NO;
        if (is_lbhook && LBHookMessage) {
            void *orig_ptr = NULL;
            if (LBHookMessage(hook_cls, sel, (void *)(uintptr_t)trampoline, &orig_ptr) == 0) {
                if (orig_ptr) original = (IMP)orig_ptr;
                installed = YES;
            }
        } else if (!is_lbhook && MSHookMessageEx) {
            IMP orig_imp = original;
            MSHookMessageEx(hook_cls, sel, trampoline, &orig_imp);
            if (orig_imp) original = orig_imp;
            installed = YES;
        }
        if (!installed) {
            method_setImplementation(m, trampoline);
            sig_cache_invalidate();
        }
        if (orig_out_guest) {
            uint64_t sentinel = shelled_register_orig(interp, UIMP(original));
            guest_write_u64(interp, orig_out_guest, sentinel);
        }
        NSLog(@"[shelled] hooked %@ %@ (via %@, %@)", cls, NSStringFromSelector(sel),
              is_lbhook ? @"LBHookMessage" : @"MSHookMessageEx",
              is_class_method ? @"class method" : @"instance method");
        return 0;
    }
    }
    if (strcmp(name, "MSHookFunction") == 0) {
        g_hn_msHookFunction = name;
    L_msHookFunction:
        void *target = PTR(x[0]);
        uint64_t replacement_guest = x[1];
        uint64_t orig_out_guest = x[2];
        typedef void (*MSHookFunctionFn)(void *, void *, void **);
        MSHookFunctionFn real_hook = MSHookFunction ? (MSHookFunctionFn)MSHookFunction : NULL;
        if (!real_hook) real_hook = (MSHookFunctionFn)cached_dlsym_literal("MSHookFunction");
        if (!real_hook) {
            NSLog(@"[shelled] MSHookFunction: no ElleKit in host process; C function patching unavailable (ObjC method hooks work)");
            return (uint64_t)-1;
        }
        IMP trampoline = shelled_make_hook_imp(interp, replacement_guest, 1);
        if (!trampoline) return (uint64_t)-1;
        void *orig = NULL;
        real_hook(target, ((void *)(uintptr_t)trampoline), &orig);
        if (orig_out_guest) {
            uint64_t sentinel = shelled_register_orig(interp, UVAL(orig));
            guest_write_u64(interp, orig_out_guest, sentinel);
        }
        return 0;
    }
    if (strcmp(name, "MSHookMemory") == 0) {
        g_hn_msHookMemory = name;
    L_msHookMemory:
        uint64_t target = x[0];
        uint64_t data = x[1];
        size_t size = (size_t)x[2];
        void *host_data = PTR(data);
        void *tmp = NULL;
        if (is_guest_addr(data)) {
            uint8_t *gp = guest_mem_at(interp, data, size ? size : 1);
            if (gp) {
                host_data = gp;
            } else {
                tmp = malloc(size ? size : 1);
                if (!tmp) return (uint64_t)-1;
                if (size && shelled_guest_read_bytes(interp, data, (uint8_t *)tmp, size) != 0) {
                    free(tmp);
                    return (uint64_t)-1;
                }
                host_data = tmp;
            }
        }
        if (MSHookMemory) {
            MSHookMemory(PTR(target), host_data, size);
        } else {
            memcpy(PTR(target), host_data, size);
        }
        free(tmp);
        return 0;
    }
    if (strcmp(name, "LHHookFunctions") == 0) {
        g_hn_lhHookFunctions = name;
    L_lhHookFunctions: {
        uint64_t guest_hooks = x[0];
        int count = (int)x[1];
        if (count <= 0 || !guest_hooks) return 0;
        if (count > 256) count = 256;
        typedef struct {
            void *function;
            void *replacement;
            void *oldptr;
            void *options;
        } ShelledLHHook;
        ShelledLHHook *hooks = (ShelledLHHook *)calloc((size_t)count, sizeof(ShelledLHHook));
        void **orig_slots = (void **)calloc((size_t)count, sizeof(void *));
        uint64_t *guest_oldptrs = (uint64_t *)calloc((size_t)count, sizeof(uint64_t));
        void **guest_options = (void **)calloc((size_t)count, sizeof(void *));
        if (!hooks || !orig_slots || !guest_oldptrs || !guest_options) {
            free(hooks); free(orig_slots); free(guest_oldptrs); free(guest_options);
            return (uint64_t)-1;
        }
        BOOL guest_array = is_guest_addr(guest_hooks) != 0;
        for (int i = 0; i < count; i++) {
            uint64_t raw[4] = {0};
            if (guest_array) {
                if (guest_mem_read(interp, guest_hooks + (uint64_t)i * 32,
                                   raw, sizeof(raw)) != 0) {
                    raw[0] = raw[1] = raw[2] = raw[3] = 0;
                }
            } else {
                ShelledLHHook *src = &((ShelledLHHook *)PTR(guest_hooks))[i];
                raw[0] = UVAL(src->function);
                raw[1] = UVAL(src->replacement);
                raw[2] = UVAL(src->oldptr);
                raw[3] = UVAL(src->options);
            }
            hooks[i].function = PTR(raw[0]);
            if (raw[1] && is_guest_addr(raw[1])) {
                IMP trampoline = shelled_make_hook_imp(interp, raw[1], 1);
                hooks[i].replacement = (void *)(uintptr_t)trampoline;
                if (!trampoline) hooks[i].function = NULL;
            } else {
                hooks[i].replacement = PTR(raw[1]);
            }
            guest_oldptrs[i] = raw[2];
            hooks[i].oldptr = raw[2] ? (void *)&orig_slots[i] : NULL;
            if (raw[3] && is_guest_addr(raw[3])) {
                uint64_t opts[2] = {0};
                guest_mem_read(interp, raw[3], opts, sizeof(opts));
                guest_options[i] = calloc(1, sizeof(opts));
                if (guest_options[i]) memcpy(guest_options[i], opts, sizeof(opts));
                hooks[i].options = guest_options[i];
            } else {
                hooks[i].options = PTR(raw[3]);
            }
        }
        int hooked = -1;
        if (LHHookFunctions) {
            hooked = LHHookFunctions((const void *)hooks, count);
        } else if (MSHookFunction) {
            hooked = 0;
            for (int i = 0; i < count; i++) {
                if (!hooks[i].function || !hooks[i].replacement) continue;
                void *orig = NULL;
                MSHookFunction(hooks[i].function, hooks[i].replacement, &orig);
                orig_slots[i] = orig;
                hooked++;
            }
        }
        for (int i = 0; i < count; i++) {
            if (guest_oldptrs[i] && orig_slots[i]) {
                uint64_t sentinel = shelled_register_orig(interp, UVAL(orig_slots[i]));
                guest_write_u64(interp, guest_oldptrs[i], sentinel);
            }
        }
        for (int i = 0; i < count; i++) free(guest_options[i]);
        free(hooks); free(orig_slots); free(guest_oldptrs); free(guest_options);
        return (uint64_t)(int64_t)hooked;
    }
    }
    if (strcmp(name, "class_getInstanceMethod") == 0) {
        g_hn_classGetInstanceMethod = name;
    L_class_getInstanceMethod:
        uint64_t cls = resolve_guest_class(interp, x[0]);
        return UVAL(class_getInstanceMethod(CLSPTR(cls), SELPTR(x[1])));
    }
    if (strcmp(name, "class_getClassMethod") == 0) {
        g_hn_classGetClassMethod = name;
    L_class_getClassMethod:
        uint64_t cls = resolve_guest_class(interp, x[0]);
        return UVAL(class_getClassMethod(CLSPTR(cls), SELPTR(x[1])));
    }
    if (strcmp(name, "class_getSuperclass") == 0) {
        g_hn_classGetSuperclass = name;
    L_class_getSuperclass:
        uint64_t cls = resolve_guest_class(interp, x[0]);
        return UVALOBJ(class_getSuperclass(CLSPTR(cls)));
    }
    if (strcmp(name, "class_getInstanceSize") == 0) {
        g_hn_classGetInstanceSize = name;
    L_class_getInstanceSize:
        uint64_t cls = resolve_guest_class(interp, x[0]);
        return class_getInstanceSize(CLSPTR(cls));
    }
    if (strcmp(name, "class_isMetaClass") == 0) {
        g_hn_classIsMetaClass = name;
    L_class_isMetaClass:
        uint64_t cls = resolve_guest_class(interp, x[0]);
        return class_isMetaClass(CLSPTR(cls)) ? 1 : 0;
    }
    if (strcmp(name, "method_getImplementation") == 0) {
        g_hn_methodGetImplementation = name;
    L_method_getImplementation:
        return shelled_register_orig(interp, UIMP(method_getImplementation((Method)PTR(x[0]))));
    }
    if (strcmp(name, "method_setImplementation") == 0) {
        g_hn_methodSetImplementation = name;
    L_method_setImplementation:
        Method m = (Method)PTR(x[0]);
        uint64_t guest_imp = x[1];
        IMP old = method_getImplementation(m);
        const char *mtypes = method_getTypeEncoding(m);
        IMP replacement = NULL;
        if (!guest_imp) {
            replacement = NULL;
        } else if (!is_guest_addr(guest_imp)) {
            // Already a native IMP (e.g. imp_implementationWithBlock result).
            replacement = (IMP)(uintptr_t)guest_imp;
        } else {
            replacement = shelled_make_hook_imp(interp, guest_imp, types_need_full_abi(mtypes));
            if (!replacement) return 0;
        }
        method_setImplementation(m, replacement);
        sig_cache_invalidate();
        return shelled_register_orig(interp, UIMP(old));
    }
    if (strcmp(name, "method_exchangeImplementations") == 0) {
        g_hn_methodExchange = name;
    L_method_exchangeImplementations:
        method_exchangeImplementations((Method)PTR(x[0]), (Method)PTR(x[1]));
        sig_cache_invalidate();
        return 0;
    }
    if (strcmp(name, "object_getClass") == 0) {
        g_hn_objectGetClass = name;
    L_object_getClass:
        uint64_t receiver = guest_receiver(interp, x[0]);
        return UVALOBJ(object_getClass(IDPTR(receiver)));
    }
    if (strcmp(name, "object_getClassName") == 0) {
        uint64_t receiver = guest_receiver(interp, x[0]);
        const char *s = object_getClassName(IDPTR(receiver));
        return shelled_guest_write_cstr(interp, s ?: "");
    }
    if (strcmp(name, "class_addMethod") == 0) {
        g_hn_classAddMethod = name;
    L_class_addMethod:
        uint64_t cls = x[0];
        if (is_guest_addr(cls)) cls = resolve_guest_class(interp, cls);
        SEL sel = SELPTR(x[1]);
        NSString *types = guest_cstr(interp, x[3]);
        IMP impl = NULL;
        if (x[2]) {
            if (is_guest_addr(x[2])) {
                impl = shelled_make_hook_imp(interp, x[2], types_need_full_abi(types.UTF8String));
                if (!impl) return 0;
            } else {
                impl = (IMP)(uintptr_t)x[2];
            }
        }
        BOOL ok = class_addMethod(CLSPTR(cls), sel, impl, types.UTF8String);
        if (ok) sig_cache_invalidate();
        return ok ? 1 : 0;
    }
    if (strcmp(name, "NSClassFromString") == 0) {
        g_hn_nsClassFromString = name;
    L_NSClassFromString:
        {
            NSString *holder = nil;
            const char *cls_ptr = string_any_cstr(interp, x[0], &holder);
            if (!cls_ptr || !cls_ptr[0]) return 0;
            if (g_has_guest_classes) {
                uint64_t guest_cls = shelled_objc_host_class_named(interp, cls_ptr);
                if (guest_cls) return guest_cls;
            }
            if (!holder) holder = [NSString stringWithUTF8String:cls_ptr];
            return holder ? UVALOBJ(NSClassFromString(holder)) : 0;
        }
    }
    if (strcmp(name, "class_getName") == 0) {
        g_hn_classGetName = name;
    L_class_getName:
        uint64_t cls = resolve_guest_class(interp, x[0]);
        const char *s = class_getName(CLSPTR(cls));
        return shelled_guest_write_cstr(interp, s ?: "");
    }
    if (strcmp(name, "method_getTypeEncoding") == 0) {
        const char *s = method_getTypeEncoding((Method)PTR(x[0]));
        return shelled_guest_write_cstr(interp, s ?: "");
    }
    if (strcmp(name, "CTRunDelegateCreate") == 0) {
        uint64_t cbp = x[0];
        if (!cbp) return 0;
        ShelledCTRunDelegateCallbacks raw;
        if (is_guest_addr(cbp)) {
            if (guest_mem_read(interp, cbp, &raw, sizeof(raw)) != 0) return 0;
        } else {
            memcpy(&raw, PTR(cbp), sizeof(raw));
        }
        ShelledRDContext *ctx = (ShelledRDContext *)calloc(1, sizeof(*ctx));
        if (!ctx) return 0;
        ctx->interp = interp;
        ctx->ref = x[1];
        if (raw.dealloc) {
            if (is_guest_addr((uint64_t)(uintptr_t)raw.dealloc)) ctx->dealloc_guest = UVAL(raw.dealloc);
            else ctx->dealloc_host = raw.dealloc;
        }
        if (raw.getAscent) {
            if (is_guest_addr((uint64_t)(uintptr_t)raw.getAscent)) ctx->ascent_guest = UVAL(raw.getAscent);
            else ctx->ascent_host = raw.getAscent;
        }
        if (raw.getDescent) {
            if (is_guest_addr((uint64_t)(uintptr_t)raw.getDescent)) ctx->descent_guest = UVAL(raw.getDescent);
            else ctx->descent_host = raw.getDescent;
        }
        if (raw.getWidth) {
            if (is_guest_addr((uint64_t)(uintptr_t)raw.getWidth)) ctx->width_guest = UVAL(raw.getWidth);
            else ctx->width_host = raw.getWidth;
        }
        ShelledCTRunDelegateCallbacks hcbs;
        hcbs.version = raw.version;
        hcbs.dealloc = shelled_rd_dealloc;
        hcbs.getAscent = shelled_rd_ascent;
        hcbs.getDescent = shelled_rd_descent;
        hcbs.getWidth = shelled_rd_width;
        static ShelledRDCreateFn create_fn = NULL;
        if (!create_fn) create_fn = (ShelledRDCreateFn)cached_dlsym_literal("CTRunDelegateCreate");
        if (!create_fn) {
            free(ctx);
            return 0;
        }
        void *delegate = create_fn(&hcbs, ctx);
        if (!delegate) {
            free(ctx);
            return 0;
        }
        return UVAL(delegate);
    }
    if (strcmp(name, "class_copyMethodList") == 0) {
        uint64_t cls = resolve_guest_class(interp, x[0]);
        if (!cls) return 0;
        uint32_t count = 0;
        Method *methods = class_copyMethodList(CLSPTR(cls), &count);
        uint64_t out_count = x[1];
        if (out_count) {
            if (is_guest_addr(out_count)) guest_mem_write(interp, out_count, &count, sizeof(count));
            else *(uint32_t *)PTR(out_count) = count;
        }
        if (!methods || count == 0) {
            if (methods) free(methods);
            return 0;
        }
        uint64_t garr = shelled_guest_alloc(interp, (size_t)count * sizeof(uint64_t), 16);
        if (!garr) {
            free(methods);
            if (out_count) {
                uint32_t zero = 0;
                if (is_guest_addr(out_count)) guest_mem_write(interp, out_count, &zero, sizeof(zero));
                else *(uint32_t *)PTR(out_count) = 0;
            }
            return 0;
        }
        guest_mem_write(interp, garr, methods, (size_t)count * sizeof(uint64_t));
        free(methods);
        return garr;
    }
    if (strcmp(name, "method_getReturnType") == 0) {
        Method m = (Method)PTR(x[0]);
        uint64_t dst = x[1];
        size_t len = (size_t)x[2];
        if (!dst || len == 0 || len > (1u << 20)) return 0;
        char *tmp = (char *)calloc(1, len);
        if (!tmp) return 0;
        method_getReturnType(m, tmp, len);
        if (is_guest_addr(dst)) guest_mem_write(interp, dst, tmp, len);
        else memcpy(PTR(dst), tmp, len);
        free(tmp);
        return 0;
    }
    if (strcmp(name, "method_getName") == 0) {
        return UVAL(method_getName((Method)PTR(x[0])));
    }
    if (strcmp(name, "method_getNumberOfArguments") == 0) {
        return (uint64_t)method_getNumberOfArguments((Method)PTR(x[0]));
    }
    if (strcmp(name, "class_getInstanceVariable") == 0) {
        uint64_t cls = resolve_guest_class(interp, x[0]);
        NSString *holder = nil;
        const char *vname = string_any_cstr(interp, x[1], &holder);
        if (!cls || !vname) return 0;
        return UVAL(class_getInstanceVariable(CLSPTR(cls), vname));
    }
    if (strcmp(name, "object_getIvar") == 0) {
        uint64_t receiver = guest_receiver(interp, x[0]);
        return UVALOBJ(object_getIvar(IDPTR(receiver), (Ivar)PTR(x[1])));
    }
    if (strcmp(name, "CTFontManagerRegisterGraphicsFont") == 0 ||
        strcmp(name, "CTFontManagerUnregisterGraphicsFont") == 0) {
        typedef bool (*FontMgrFn)(void *, void **);
        static FontMgrFn reg_fn = NULL;
        static FontMgrFn unreg_fn = NULL;
        FontMgrFn fn;
        if (strcmp(name, "CTFontManagerRegisterGraphicsFont") == 0) {
            if (!reg_fn) reg_fn = (FontMgrFn)cached_dlsym_literal("CTFontManagerRegisterGraphicsFont");
            fn = reg_fn;
        } else {
            if (!unreg_fn) unreg_fn = (FontMgrFn)cached_dlsym_literal("CTFontManagerUnregisterGraphicsFont");
            fn = unreg_fn;
        }
        if (!fn) return 0;
        uint64_t errp = x[1];
        void *err = NULL;
        bool ok = fn(PTR(x[0]), errp ? &err : NULL);
        if (errp) {
            uint64_t ev = UVAL(err);
            if (is_guest_addr(errp)) guest_mem_write(interp, errp, &ev, sizeof(ev));
            else *(void **)PTR(errp) = err;
        }
        return ok ? 1 : 0;
    }
    if (strcmp(name, "imp_implementationWithBlock") == 0) {
        uint64_t guest_block = x[0];
        if (!guest_block) return 0;
        if (!is_guest_addr(guest_block)) {
            typedef IMP (*Fn)(id);
            static Fn fn = NULL;
            if (!fn) fn = (Fn)cached_dlsym_literal("imp_implementationWithBlock");
            return fn ? UIMP(fn(IDPTR(guest_block))) : 0;
        }
        uint64_t invoke = 0;
        uint64_t snap = shelled_objc_snapshot_block(interp, guest_block, &invoke);
        if (!snap || !invoke) {
            NSLog(@"[shelled] imp_implementationWithBlock: snapshot failed for %llx (snap=%llx invoke=%llx)",
                  (unsigned long long)guest_block, (unsigned long long)snap, (unsigned long long)invoke);
            return 0;
        }
        IMP imp = shelled_make_block_imp(interp, snap, invoke);
        if (!imp) return 0;
        return UIMP(imp);
    }
    if (strcmp(name, "dlopen") == 0) {
        // The ONLY way guest images enter the interpreter: guest code
        // explicitly dlopen()s a path. Nothing is scanned or auto-loaded.
        NSString *holder = nil;
        const char *path = string_any_cstr(interp, x[0], &holder);
        return shelled_dlopen(interp, path ? path : "", x[1]);
    }
    if (strcmp(name, "dlsym") == 0) {
        uint64_t handle = x[0];
        NSString *holder = nil;
        const char *symbol = string_any_cstr(interp, x[1], &holder);
        if (!symbol) return 0;
        if (handle == (uint64_t)(uintptr_t)RTLD_DEFAULT ||
            handle == (uint64_t)(uintptr_t)RTLD_SELF ||
            handle == (uint64_t)(uintptr_t)RTLD_NEXT ||
            handle == (uint64_t)(uintptr_t)RTLD_MAIN_ONLY) {
            void *host_symbol = dlsym(RTLD_DEFAULT, symbol);
            if (host_symbol) return UVAL(host_symbol);
            return shelled_dlsym_guest(interp, symbol);
        }
        int image_index = (int)(intptr_t)handle - 1;
        return shelled_dlsym_export(interp, image_index, symbol);
    }
    if (strcmp(name, "dlclose") == 0) {
        return (uint64_t)(int64_t)shelled_dlclose(interp, x[0]);
    }
    if (strcmp(name, "dlerror") == 0) {
        const char *err = shelled_last_error(interp);
        return shelled_guest_write_cstr(interp, err ?: "");
    }

    // Unregistered symbol: surface it once per symbol (not per call) so a
    // guest looping on a missing import cannot spam alerts or freeze.
    {
        static char g_unhandled_learned[64][64];
        static size_t g_unhandled_count = 0;
        size_t len = strnlen(name, 63);
        BOOL known = NO;
        for (size_t i = 0; i < g_unhandled_count && i < 64; i++) {
            if (memcmp(g_unhandled_learned[i], name, len + 1) == 0) {
                known = YES;
                break;
            }
        }
        if (!known && g_unhandled_count < 64) {
            memcpy(g_unhandled_learned[g_unhandled_count++], name, len + 1);
            char msg[192];
            snprintf(msg, sizeof(msg),
                     "symbol '%s' is not registered with the interpreter "
                     "(guest call returned 0)", name);
            ShelledRuntimeReportError(msg);
        }
        NSLog(@"[shelled] unhandled bridge symbol '%s' (x0=%llx)", name, (unsigned long long)x[0]);
    }
    return 0;
}

static uint64_t shelled_class_resolver(void *ctx, const char *name) {
    (void)ctx;
    if (!name) return 0;
    return UVALOBJ(objc_getClass(name));
}

void shelled_register_host_bridge(void *handle) {
    g_shelled_guest_base = shelled_guest_base();
    memset(g_xlate_cache, 0, sizeof(g_xlate_cache));
    memset(g_class_cache, 0, sizeof(g_class_cache));
    memset(g_sel_cache, 0, sizeof(g_sel_cache));
    memset(g_fmt_cache, 0, sizeof(g_fmt_cache));
    memset(g_plain_neg, 0, sizeof(g_plain_neg));
    sig_cache_invalidate();
    g_guest_mem_interp = NULL;
    g_guest_mem_ptr = NULL;
    g_cfstr_interp = NULL;
    g_cfstr_pages = NULL;
    g_class_pages_interp = NULL;
    g_class_pages = NULL;
    static const char *block_isa_syms[5] = {
        "_NSConcreteStackBlock", "_NSConcreteGlobalBlock",
        "_NSConcreteMallocBlock", "_NSConcreteAutoBlock",
        "_NSConcreteFinalizingBlock"
    };
    for (int i = 0; i < 5; i++) {
        g_block_isas[i] = UVAL(dlsym(RTLD_DEFAULT, block_isa_syms[i]));
        shelled_set_block_isa(handle, i, g_block_isas[i]);
    }
    shelled_set_class_resolver(handle, shelled_class_resolver, NULL);
    shelled_set_host_object_class_fn(handle, shelled_host_object_class);

    const char *callback_symbols[] = {
        "objc_getClass", "objc_lookUpClass", "sel_registerName", "sel_getUid",
        "sel_getName", "objc_msgSend", "objc_msgSendSuper", "objc_msgSendSuper2",
        "objc_msgSend_stret", "objc_alloc", "objc_alloc_init", "objc_opt_new",
        "objc_opt_class", "objc_opt_isKindOfClass", "objc_opt_respondsToSelector",
        "objc_getMetaClass", "class_respondsToSelector",
        "_Block_object_assign", "_Block_object_dispose",
        "Block_copy", "Block_release", "___chkstk_darwin",
        "class_replaceMethod", "pthread_create", "pthread_once",
        "pthread_key_create", "atexit",
        "dispatch_async_f", "dispatch_sync_f", "dispatch_after_f",
        "objc_storeStrong", "objc_initWeak", "objc_storeWeak",
        "objc_loadWeakRetained", "objc_loadWeak", "objc_destroyWeak",
        "objc_copyWeak", "objc_moveWeak", "dispatch_once",
        "MSHookMessageEx", "LBHookMessage", "MSHookFunction",
        "MSHookMemory", "LHHookFunctions",
        "class_getInstanceMethod", "class_getClassMethod",
        "class_getSuperclass", "class_getInstanceSize", "class_isMetaClass",
        "method_getImplementation", "method_setImplementation",
        "method_getTypeEncoding", "method_getReturnType", "method_getName",
        "method_getNumberOfArguments", "class_copyMethodList",
        "class_getInstanceVariable", "object_getIvar",
        "CTFontManagerRegisterGraphicsFont", "CTFontManagerUnregisterGraphicsFont",
        "CTRunDelegateCreate",
        "method_exchangeImplementations", "object_getClass", "object_getClassName",
        "class_addMethod", "NSClassFromString", "class_getName",
        "imp_implementationWithBlock",
        "dlopen", "dlsym", "dlclose", "dlerror",
        "shelled_internal_host_dlsym",
        "shelled_internal_objc_sel_register",
        "shelled_internal_objc_sel_register_batch",
        "shelled_internal_objc_get_protocol",
        "shelled_internal_objc_allocate_protocol",
        "shelled_internal_objc_protocol_add_protocol",
        "shelled_internal_objc_protocol_add_method",
        "shelled_internal_objc_protocol_add_property",
        "shelled_internal_objc_class_add_property",
        "shelled_internal_objc_class_add_properties_batch",
        "shelled_internal_objc_protocol_add_properties_batch",
        "shelled_internal_objc_get_protocols_batch",
        "shelled_internal_objc_register_protocol",
        "shelled_internal_objc_register_class",
        "shelled_internal_objc_register_class_batch",
        "shelled_internal_objc_class_add_methods_batch",
        "shelled_internal_objc_protocol_add_methods_batch",
        "shelled_internal_objc_class_add_method",
        "shelled_internal_objc_class_add_ivar",
        "shelled_internal_objc_register_class_pair",
        "shelled_internal_objc_class_add_protocol",
        "shelled_internal_objc_metaclass",
        "shelled_internal_objc_make_string",
        "shelled_internal_objc_make_strings_batch",
        "shelled_internal_objc_make_block",
        "NSLog", "dispatch_async", "dispatch_sync", "dispatch_after",
    };
    shelled_register_callbacks_batch(
        handle, callback_symbols,
        sizeof(callback_symbols) / sizeof(callback_symbols[0]),
        NULL, (void *)(uintptr_t)host_bridge);

    typedef struct { const char *name; uint32_t argc; } ShelledNativeSym;
    const ShelledNativeSym native_symbols[] = {
        {"objc_retain", 1}, {"objc_release", 1}, {"objc_autorelease", 1},
        {"objc_retainBlock", 1}, {"objc_retainAutorelease", 1},
        {"objc_autoreleaseReturnValue", 1}, {"objc_retainAutoreleasedReturnValue", 1},
        {"objc_retainAutoreleaseReturnValue", 1}, {"objc_unsafeClaimAutoreleasedReturnValue", 1},
        {"objc_autoreleasePoolPush", 0}, {"objc_autoreleasePoolPop", 1},
        {"objc_dealloc", 1}, {"object_dispose", 1}, {"sel_isEqual", 2},
        {"objc_getAssociatedObject", 2}, {"objc_setAssociatedObject", 4},
        {"objc_getProperty", 4}, {"objc_enumerationMutation", 1},
        {"NSSelectorFromString", 1}, {"NSStringFromSelector", 1},
        {"CFRelease", 1}, {"CFCharacterSetIsLongCharacterMember", 2},
        {"CGDataProviderCreateWithCFData", 1}, {"CGDataProviderRelease", 1},
        {"CGFontCreateWithDataProvider", 1}, {"CGFontCopyPostScriptName", 1},
        {"CGFontRelease", 1}, {"CTFontCopyCharacterSet", 1},
        {"UIImagePNGRepresentation", 1},
    };
    for (size_t i = 0; i < sizeof(native_symbols) / sizeof(native_symbols[0]); i++) {
        void *addr = dlsym(RTLD_DEFAULT, native_symbols[i].name);
        if (addr) {
            shelled_register_native_symbol_gp_arity(handle, native_symbols[i].name,
                                                    UVAL(addr), native_symbols[i].argc);
        }
    }
}
