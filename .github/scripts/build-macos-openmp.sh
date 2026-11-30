#!/usr/bin/env bash
set -euo pipefail

version=20.1.8
base_url="https://github.com/llvm/llvm-project/releases/download/llvmorg-${version}"
workdir=$(mktemp -d)
prefix="$RUNNER_TEMP/coordinationz-openmp"
trap 'rm -rf "$workdir"' EXIT
cd "$workdir"

fetch() {
    local component="$1" checksum="$2" archive="$1-$version.src.tar.xz"
    curl --fail --silent --show-error --location --retry 3 "$base_url/$archive" -o "$archive"
    printf '%s  %s\n' "$checksum" "$archive" | shasum -a 256 -c -
    tar -xJf "$archive"
    mv "$component-$version.src" "$component"
}

fetch cmake 3319203cfd1172bbac50f06fa68e318af84dcb5d65353310c0586354069d6634
fetch openmp b21c04ee9cbe56e200c5d83823765a443ee6389bbc3f64154c96e94016e6cee9

cmake -S openmp -B build \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOSX_DEPLOYMENT_TARGET" \
    -DOPENMP_ENABLE_LIBOMPTARGET=OFF -DOPENMP_ENABLE_OMPT_TOOLS=OFF
cmake --build build --parallel "$(sysctl -n hw.ncpu)"
cmake --install build
# Give delocate a resolvable dependency so it can bundle the runtime.
install_name_tool -id "$prefix/lib/libomp.dylib" "$prefix/lib/libomp.dylib"
printf 'CIBW_CONFIG_SETTINGS_MACOS=setup-args=-Dopenmp_prefix=%s\n' "$prefix" >> "$GITHUB_ENV"
