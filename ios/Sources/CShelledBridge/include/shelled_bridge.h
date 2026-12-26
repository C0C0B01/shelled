#ifndef SHELLED_BRIDGE_H
#define SHELLED_BRIDGE_H

#import <Foundation/Foundation.h>
#include "shelled.h"

#ifdef __cplusplus
extern "C" {
#endif

IMP shelled_make_hook_imp(void *interp, uint64_t guest_addr, int full_abi);
void shelled_register_host_bridge(void *handle);

// Internal bridge helpers exported by the Rust interpreter.
void shelled_objc_translate_args(void *handle, uint64_t *args, size_t count);
uint8_t *shelled_guest_mem_ptr(void *handle);
uint64_t shelled_register_native_symbol_gp_arity(void *handle, const char *name,
                                                  uint64_t addr, uint32_t argc);
const uint64_t *shelled_cfstring_pages_ptr(void *handle, size_t *out_words);
const uint64_t *shelled_class_pages_ptr(void *handle, size_t *out_words);
void shelled_set_block_isa(void *handle, int kind, uint64_t addr);
int shelled_register_callbacks_batch(void *handle, const char *const *names, size_t count,
                                     void *ctx, void *cb);

#ifdef __cplusplus
}
#endif

#endif /* SHELLED_BRIDGE_H */
