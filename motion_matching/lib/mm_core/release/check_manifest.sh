#!/usr/bin/env bash
# Manifest check of an mm-core SDK copy: every SDK file is listed in MANIFEST.sha256 with its sha256.
# WBC runtime_packages/ is separate package data; each package uses its own CHECKSUMS.sha256 at package open.
#   bash release/check_manifest.sh [<sdk dir> | <sdk dir>/MANIFEST.sha256] [--ignore <relative path>]...
# Bazel: sh_test :manifest_check (runfiles are symlinks: followed).
set -euo pipefail
D="" IGN=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ignore) IGN+=("${2:?}"); shift 2 ;;
    *) D="$1"; shift ;;
  esac
done
D="${D:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
[[ -f "$D" ]] && D="$(dirname "$D")"
cd "$D"
sha256sum --quiet --strict -c MANIFEST.sha256
listed="$(sed 's/^[0-9a-f]\{64\}  //' MANIFEST.sha256 | LC_ALL=C sort)"
present="$(find -L . -type f ! -name MANIFEST.sha256 ! -path '*.runfiles*' ! -path './runtime_packages/*' | sed 's|^\./||' | LC_ALL=C sort)"
for i in "${IGN[@]}"; do present="$(grep -vxF -- "$i" <<< "$present" || true)"; done
extra="$(comm -23 <(printf '%s\n' "$present") <(printf '%s\n' "$listed") | sed '/^$/d')"
if [[ -n "$extra" ]]; then echo "files not in MANIFEST.sha256:" >&2; echo "$extra" >&2; exit 1; fi
echo "ok: $D ($(wc -l < MANIFEST.sha256) files, version $(cat VERSION))"
