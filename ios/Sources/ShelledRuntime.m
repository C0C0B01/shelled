// ShelledRuntime — injectable dylib that gives a patched app the ability
// to interpret and run unsigned dylibs from phone storage.
//
// Loaded at app launch (LC_LOAD_DYLIB) before tweak constructors run, so
// its global interpreter is ready and its symbols are available to tweaks
// via dynamic lookup. Tweaks call shelled_default_interpreter() to get a
// ready-to-use handle with the host bridge (ObjC runtime + ElleKit +
// dlopen/dlsym + ObjC class registration) already registered, then
// shelled_dlopen(interp, path, flags) or shelled_dlopen_default(path, flags)
// to run a storage dylib interpreted.
//
// Nothing is scanned or auto-loaded: storage dylibs are inert until a tweak
// (or other code) explicitly calls shelled_dlopen().

#import "shelled_bridge.h"
#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>

#ifndef SHELLED_VERSION
#define SHELLED_VERSION "dev"
#endif

static void *gDefaultInterp = NULL;

static void ShelledRuntimeLogThunk(void *ctx, const uint8_t *ptr, size_t len) {
    (void)ctx;
    if (!ptr) return;
    NSString *line = [[NSString alloc] initWithBytes:ptr length:len encoding:NSUTF8StringEncoding];
    if (line) NSLog(@"[shelled] %@", line);
}

// Lazy: avoid allocating the 128 MB guest memory / registering hooks at
// app launch unless something actually asks for the interpreter.
static void shelled_runtime_init(void) {
    if (gDefaultInterp) return;
    gDefaultInterp = shelled_init();
    if (!gDefaultInterp) {
        NSLog(@"[shelled] failed to init interpreter runtime");
        return;
    }
    shelled_set_log_fn(gDefaultInterp, ShelledRuntimeLogThunk, NULL);
    shelled_register_host_bridge(gDefaultInterp);
    NSLog(@"[shelled] runtime ready (version=%s; interpreter + host bridge; guest mapped=%d base=%llx)",
          SHELLED_VERSION,
          shelled_guest_is_mapped(gDefaultInterp),
          (unsigned long long)shelled_guest_base());
}

void *shelled_default_interpreter(void) {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        shelled_runtime_init();
    });
    return gDefaultInterp;
}

uint64_t shelled_dlopen_default(const char *path, uint64_t flags) {
    void *interp = shelled_default_interpreter();
    if (!interp) return 0;
    return shelled_dlopen(interp, path, flags);
}