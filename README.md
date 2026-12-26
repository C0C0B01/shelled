# Shelled

A simple way to allow tweaks to execute unsigned dylibs on jailed iOS.

## How does it work?

The interpreter is injected into an ipa, and then any tweaks injected alongside it can open executables with shelled_dlopen, which are then treated like any other dylib.

## Patch an IPA

```sh
shelled --ipa App.ipa --deb Tweak1.deb [Tweak2.deb ...] \
  [--out App-shelled.ipa] \
  [--extension Ext.appex ...] \
  [--bundle-id com.example.app] [--display-name "App Name"]
```

## Build & test

Requirements: JDK 17+, Rust (installed through rustup) with the
`aarch64-apple-ios` target (`./gradlew configureRust` adds it if missing and
never changes your default toolchain), `clang` + `ld64.lld`, and an iPhoneOS
SDK (`SDKROOT`, or under `$THEOS/sdks` / `~/theos/sdks`).

```sh
./gradlew linkRuntime
./gradlew cargoBuildTool
./gradlew cargoTest
./gradlew cleanAll
```

## License

Shelled is licensed under the **GNU GPL, version 3 or later**. 

Some parts are covered by other licenses:
- **ElleKit** (`libellekit.dylib`, <https://github.com/tealbathingsuit/ellekit>)
  is BSD-3-Clause, Copyright (c) 2022 Évelyne Bélanger, and is not covered by
  this repository's license. Shelled downloads the official ElleKit package at
  build time and bundles it in the `shelled` binary and in releases.
- **Rust crates** used by the `shelled` CLI (listed in
  `interpreter/Cargo.toml`) have their own licenses.
