#!/usr/bin/env bash
# Cross-compile the Rust interpreter for aarch64-apple-ios and stage the
# static library where the host links it (ios/Vendor/).
# Gradle (cargoBuildIos + stageRustLib) is the primary path.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"

SDK="${SDKROOT:-}"
if [ -z "$SDK" ] || [ ! -d "$SDK" ]; then
  SDK=$(ls -d "${THEOS:-$HOME/theos}"/sdks/iPhoneOS*.sdk 2>/dev/null | sort -V | tail -n 1 || true)
fi
[ -n "$SDK" ] && [ -d "$SDK" ] || { echo "error: no iPhoneOS SDK found (set SDKROOT or install theos SDKs)"; exit 1; }

# Only adds the build target; never changes or replaces the default toolchain.
rustup target add aarch64-apple-ios >/dev/null 2>&1 || true

SDKROOT="$SDK" cargo build --release --lib --target aarch64-apple-ios \
  --manifest-path interpreter/Cargo.toml

mkdir -p ios/Vendor
cp interpreter/target/aarch64-apple-ios/release/libshelled_interpreter.a ios/Vendor/
echo "staged ios/Vendor/libshelled_interpreter.a"
ls -lh ios/Vendor/libshelled_interpreter.a
