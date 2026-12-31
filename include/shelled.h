#ifndef SHELLED_H
#define SHELLED_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Zero-copy view of the interpreter's live register file.
typedef struct ShelledGuestRegs {
    uint64_t *x;       // x0..x30 (31 u64s)
    uint64_t *v;       // q0..q31 as 64 u64 halves (lo, hi per q)
    uint64_t *sp;
    uint64_t *pc;
    uint32_t *nzcv;
    uint32_t _pad;
} ShelledGuestRegs;

typedef uint64_t (*ShelledBridgeFn)(void *ctx, void *interp, const char *name, ShelledGuestRegs *regs);
typedef void (*ShelledLogFn)(void *ctx, const uint8_t *ptr, size_t len);
typedef uint64_t (*ShelledClassResolverFn)(void *ctx, const char *name);

void *shelled_init(void);
void shelled_destroy(void *handle);
// Ready-to-use interpreter handle for patched apps: created lazily on first
// call, with the host bridge (ObjC runtime + ElleKit + dlopen/dlsym)
// already registered. Tweaks call this instead of shelled_init().
void *shelled_default_interpreter(void);
void shelled_set_log_fn(void *handle, ShelledLogFn cb, void *ctx);
void shelled_set_error_fn(void *handle, ShelledLogFn cb, void *ctx);
void shelled_set_class_resolver(void *handle, ShelledClassResolverFn cb, void *ctx);

uint64_t shelled_register_callback(void *handle, const char *name, void *ctx, ShelledBridgeFn cb);
uint64_t shelled_register_native_symbol(void *handle, const char *name, uint64_t addr);
// Integer/pointer-only native symbol (avoids FP register marshalling).
uint64_t shelled_register_native_symbol_gp(void *handle, const char *name, uint64_t addr);
uint64_t shelled_register_rust_libc(void *handle, const char *name);
uint64_t shelled_register_orig(void *handle, uint64_t native_imp);

uint64_t shelled_dlopen(void *handle, const char *path, uint64_t flags);
// Convenience: load a dylib into the process-wide default interpreter
// (`shelled_default_interpreter()`). Returns the image handle (1-based,
// for shelled_dlsym_export / shelled_call_export) or 0 on failure
// (`shelled_last_error` on the default interpreter).
uint64_t shelled_dlopen_default(const char *path, uint64_t flags);
uint64_t shelled_dlsym_export(void *handle, int image, const char *symbol);
uint64_t shelled_dlsym_guest(void *handle, const char *symbol);
int shelled_dlclose(void *handle, uint64_t image_handle);
int shelled_load_dylib(void *handle, const char *path);
int shelled_load_dylib_bytes(void *handle, const char *name, const uint8_t *data, size_t len);
int shelled_run_constructors(void *handle, int image);
int shelled_call_export(void *handle, int image, const char *symbol, const uint64_t *args, size_t argc, uint64_t *out);
uint64_t shelled_invoke_guest_args(void *handle, uint64_t guest_addr, const uint64_t *args, size_t argc);
// Full-ABI guest call: x0..x8 from xargs, q0..q7 from qargs (two u64 per
// q register), results stored in out_regs (10 u64s: out[1]=x1,
// out[2..4]=q0, out[4..6]=q1, out[6..8]=q2, out[8..10]=q3); returns x0.
uint64_t shelled_invoke_guest_args_fp(void *handle, uint64_t guest_addr,
                                      const uint64_t *xargs, size_t xargc,
                                      const uint64_t *qargs, size_t qargc,
                                      uint64_t *out_regs);

void shelled_set_max_steps(void *handle, uint64_t steps);
const char *shelled_last_error(void *handle);

const char *shelled_guest_read_cstr(void *handle, uint64_t addr);
uint64_t shelled_guest_write_cstr(void *handle, const char *s);
int shelled_guest_read_bytes(void *handle, uint64_t addr, uint8_t *buf, size_t len);
int shelled_guest_write_bytes(void *handle, uint64_t addr, const uint8_t *buf, size_t len);
int shelled_guest_read_u64(void *handle, uint64_t addr, uint64_t *out);
int shelled_guest_write_u64(void *handle, uint64_t addr, uint64_t v);
uint64_t shelled_guest_alloc(void *handle, size_t size, size_t align);

int shelled_image_export_count(void *handle, int image);
const char *shelled_image_export_name(void *handle, int image, int index);

// ObjC class registration support (called by the host bridge):
// translate a guest class/metaclass pointer to the real host Class, and
// look up the host Class registered for a guest-defined class name.
uint64_t shelled_objc_resolve_class(void *handle, uint64_t ptr);
uint64_t shelled_objc_host_class_named(void *handle, const char *name);
// Translate a guest constant-string / block pointer to its host object.
uint64_t shelled_objc_translate_addr(void *handle, uint64_t addr);
// Returns 1 the first time a guest dispatch_once predicate address is seen.
int shelled_dispatch_once_begin(void *handle, uint64_t predicate);

void shelled_free_string(char *ptr);
int shelled_is_guest_addr(uint64_t addr);
uint64_t shelled_guest_base(void);
int shelled_guest_is_mapped(void *handle);

#ifdef __cplusplus
}
#endif

#endif /* SHELLED_H */
