#!/usr/bin/env bash
# Only copy the WBC stairs SDK and the F11 package. Keep the ordinary SDK intact.
set -euo pipefail
src="${1:-/home/tars/AWE/wbc}/lib/mm_core"
dest="$(dirname "$0")/lib/mm_perception"
arch="$(uname -m)-linux-gnu"
package="mmrs-f6c989aec05aa1f7"
mkdir -p "$dest/lib/$arch" "$dest/runtime_packages"
cp -aL "$src/VERSION" "$src/include" "$dest/"
cp -aL "$src/lib/$arch/libmmr_core.a" "$dest/lib/$arch/"
cp -aL "$src/runtime_packages/$package" "$dest/runtime_packages/"
