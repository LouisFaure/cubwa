#!/usr/bin/env bash
# Build the CPU bwa that cubwa must match, into .ref/bwa (git-ignored).
set -euo pipefail
VERSION=${BWA_VERSION:-v0.7.19}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEST=$ROOT/.ref/bwa
if [[ ! -d $DEST ]]; then
    git clone -q --depth 1 --branch "$VERSION" https://github.com/lh3/bwa "$DEST"
fi
# The system compiler: it finds the system zlib
make -C "$DEST" -j"$(nproc)" clean >/dev/null
make -C "$DEST" -j"$(nproc)" CC=/usr/bin/gcc AR=/usr/bin/ar >/dev/null
"$DEST/bwa" 2>&1 | grep -m1 Version
