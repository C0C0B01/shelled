#!/usr/bin/env bash
# Build the ShelledRuntime dylib and the self-contained shelled CLI.
set -euo pipefail
cd "$(dirname "$0")/.."
exec ./gradlew linkRuntime cargoBuildTool "$@"
