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
//
// Error policy: guest failures (unsupported instructions, step limits,
// unregistered symbols, constructor faults) are surfaced through
// ShelledRuntimeErrorThunk, which shows a non-blocking alert on the main
// queue and offers a "Disable Shelled" switch persisted in NSUserDefaults.
// Nothing here ever waits on user input from the guest's call stack — the
// alert is dispatched asynchronously so the failing host call still returns
// normally and the app keeps running.

#import "shelled_bridge.h"
#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <dispatch/dispatch.h>

#ifndef SHELLED_VERSION
#define SHELLED_VERSION "dev"
#endif

static void *gDefaultInterp = NULL;

// NSUserDefaults keys (per-app suite: plain standardUserDefaults).
static NSString * const ShelledDisabledKey = @"ShelledDisabled";

static void ShelledRuntimeLogThunk(void *ctx, const uint8_t *ptr, size_t len) {
    (void)ctx;
    if (!ptr) return;
    NSString *line = [[NSString alloc] initWithBytes:ptr length:len encoding:NSUTF8StringEncoding];
    if (line) NSLog(@"[shelled] %@", line);
}

#pragma mark - Error surfacing

static void ShelledAlertDismissed(void);
static UIViewController *ShelledTopViewController(void);
static void ShelledShowErrorAlert(NSString *message);
static void ShelledPresentAlert(UIAlertController *alert);

// Presentation state, only touched on the main queue.
static BOOL gAlertShowing = NO;
static NSString *gPendingAlertMessage = nil;

static UIAlertController *ShelledMakeErrorAlert(NSString *message, BOOL offerDisable) {
    NSString *body =
        [NSString stringWithFormat:@"The Shelled runtime hit an error and the "
                                   @"tweak may misbehave.\n\n%@\n\nShelled %s",
                                   message ?: @"unknown error", SHELLED_VERSION];
    UIAlertController *alert =
        [UIAlertController alertControllerWithTitle:@"Shelled error"
                                            message:body
                                     preferredStyle:UIAlertControllerStyleAlert];
    if (offerDisable) {
        [alert addAction:[UIAlertAction actionWithTitle:@"Disable Shelled"
                                                  style:UIAlertActionStyleDestructive
                                                handler:^(UIAlertAction *_) {
            ShelledAlertDismissed();
            [[NSUserDefaults standardUserDefaults] setBool:YES forKey:ShelledDisabledKey];
            [[NSUserDefaults standardUserDefaults] synchronize];
            NSLog(@"[shelled] disabled by user; takes effect on next launch");
        }]];
    }
    [alert addAction:[UIAlertAction actionWithTitle:@"Continue"
                                              style:UIAlertActionStyleCancel
                                            handler:^(UIAlertAction *_) {
            ShelledAlertDismissed();
        }]];
    return alert;
}

// Called when an alert leaves the screen so queued messages can be shown.
static void ShelledAlertDismissed(void) {
    gAlertShowing = NO;
    NSString *pending = gPendingAlertMessage;
    gPendingAlertMessage = nil;
    if (pending) {
        dispatch_async(dispatch_get_main_queue(), ^{
            ShelledShowErrorAlert(pending);
        });
    }
}

static void ShelledPresentAlert(UIAlertController *alert) {
    UIViewController *top = ShelledTopViewController();
    if (!top) {
        // App may not have UI yet (e.g. early constructor failure): retry
        // shortly instead of dropping the message.
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)1.0 * NSEC_PER_SEC),
                       dispatch_get_main_queue(), ^{
            if (ShelledTopViewController()) ShelledPresentAlert(alert);
        });
        return;
    }
    gAlertShowing = YES;
    [top presentViewController:alert animated:YES completion:nil];
}

static void ShelledShowErrorAlert(NSString *message) {
    if (!message || !message.length) return;
    dispatch_async(dispatch_get_main_queue(), ^{
        if (gAlertShowing) {
            if (![gPendingAlertMessage isEqualToString:message]) {
                gPendingAlertMessage = message;
            }
            return;
        }
        // Coalesce identical repeats (a guest can error in a tight loop);
        // at most one alert per distinct message per dismissal.
        static NSString *lastShown = nil;
        if ([lastShown isEqualToString:message]) return;
        lastShown = message;
        UIAlertController *alert = ShelledMakeErrorAlert(message, YES);
        ShelledPresentAlert(alert);
    });
}

void ShelledRuntimeReportError(const char *msg) {
    if (!msg) return;
    ShelledShowErrorAlert([NSString stringWithUTF8String:msg] ?: @"unknown error");
}

static void ShelledRuntimeErrorThunk(void *ctx, const uint8_t *ptr, size_t len) {
    (void)ctx;
    if (!ptr) return;
    NSString *msg = [[NSString alloc] initWithBytes:ptr length:len encoding:NSUTF8StringEncoding];
    if (msg) ShelledShowErrorAlert(msg);
}

static UIViewController *ShelledTopViewController(void) {
    for (UIWindowScene *scene in [UIApplication sharedApplication].connectedScenes) {
        if (scene.activationState != UISceneActivationStateForegroundActive &&
            scene.activationState != UISceneActivationStateForegroundInactive) {
            continue;
        }
        for (UIWindow *window in scene.windows) {
            if (!window.isKeyWindow) continue;
            UIViewController *top = window.rootViewController;
            while (top.presentedViewController) top = top.presentedViewController;
            return top;
        }
    }
    return nil;
}

#pragma mark - Init / disable

// Lazy: avoid allocating the 128 MB guest memory / registering hooks at
// app launch unless something actually asks for the interpreter.
static void shelled_runtime_init(void) {
    if (gDefaultInterp) return;
    NSUserDefaults *defaults = [NSUserDefaults standardUserDefaults];
    if ([defaults boolForKey:ShelledDisabledKey]) {
        // Show the recovery alert once per launch; keep the interpreter
        // uninitialized so the patched app runs fully natively.
        static BOOL shown = NO;
        if (!shown) {
            shown = YES;
            dispatch_async(dispatch_get_main_queue(), ^{
                UIAlertController *alert =
                    [UIAlertController alertControllerWithTitle:@"Shelled is disabled"
                            message:@"Shelled was disabled after an error and the app is "
                                     @"running without tweaks. Re-enabling takes effect "
                                     @"immediately."
                            preferredStyle:UIAlertControllerStyleAlert];
                [alert addAction:[UIAlertAction actionWithTitle:@"Re-enable"
                                                          style:UIAlertActionStyleDefault
                                                        handler:^(UIAlertAction *_) {
                    [[NSUserDefaults standardUserDefaults] removeObjectForKey:ShelledDisabledKey];
                    [[NSUserDefaults standardUserDefaults] synchronize];
                    // Re-enter the normal init path.
                    dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
                        shelled_default_interpreter();
                        dispatch_async(dispatch_get_main_queue(), ^{
                            UIAlertController *done =
                                [UIAlertController alertControllerWithTitle:@"Shelled re-enabled"
                                       message:@"Tweaks will load the next time the app "
                                                @"requests the runtime. Restart the app for "
                                                @"the best results."
                                       preferredStyle:UIAlertControllerStyleAlert];
                            [done addAction:[UIAlertAction actionWithTitle:@"OK"
                                                                     style:UIAlertActionStyleCancel
                                                                   handler:nil]];
                            UIViewController *top = ShelledTopViewController();
                            if (top) [top presentViewController:done animated:YES completion:nil];
                        }]);
                    });
                }]];
                [alert addAction:[UIAlertAction actionWithTitle:@"Keep disabled"
                                                          style:UIAlertActionStyleCancel
                                                        handler:nil]];
                UIViewController *top = ShelledTopViewController();
                if (top) [top presentViewController:alert animated:YES completion:nil];
            });
        }
        return;
    }
    void *interp = shelled_init();
    if (!interp) {
        NSLog(@"[shelled] failed to init interpreter runtime");
        ShelledShowErrorAlert(@"failed to initialize the interpreter runtime");
        return;
    }
    gDefaultInterp = interp;
    shelled_set_log_fn(gDefaultInterp, ShelledRuntimeLogThunk, NULL);
    shelled_set_error_fn(gDefaultInterp, ShelledRuntimeErrorThunk, NULL);
    shelled_register_host_bridge(gDefaultInterp);
    NSLog(@"[shelled] runtime ready (version=%s; interpreter + host bridge; guest mapped=%d base=%llx)",
          SHELLED_VERSION,
          shelled_guest_is_mapped(gDefaultInterp),
          (unsigned long long)shelled_guest_base());
}

void *shelled_default_interpreter(void) {
    // Init is idempotent and cheap after the first call; guard against two
    // threads racing the first init with a simple synchronized block rather
    // than dispatch_once so the "disabled" state can be revisited.
    static id initLock = nil;
    static dispatch_once_t lockOnce;
    dispatch_once(&lockOnce, ^{ initLock = [NSObject new]; });
    @synchronized(initLock) {
        shelled_runtime_init();
    }
    return gDefaultInterp;
}

uint64_t shelled_dlopen_default(const char *path, uint64_t flags) {
    void *interp = shelled_default_interpreter();
    if (!interp) return 0;
    return shelled_dlopen(interp, path, flags);
}
