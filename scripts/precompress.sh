#!/usr/bin/env bash
# Run on a completed Hugo build, before publishing the directory.
set -euo pipefail

root=${1:-public}
[[ -d "$root" ]] || { echo "Missing build directory: $root" >&2; exit 1; }
cd -- "$root"
command -v gzip >/dev/null
if command -v brotli >/dev/null; then
  compress_br() { brotli -q 11 -c; }
else
  # Netlify provides Node.js even when the Brotli CLI is unavailable.
  command -v node >/dev/null || { echo 'Install brotli or Node.js' >&2; exit 1; }
  compress_br() {
    node -e 'const z = require("node:zlib");
      process.stdout.write(z.brotliCompressSync(require("node:fs").readFileSync(0),
        {params: {[z.constants.BROTLI_PARAM_QUALITY]: 11}}))'
  }
fi

tmp=$(mktemp -d ./.precompress.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
find . -type f -regextype posix-extended \
  -iregex '.*\.(html|css|m?js|json|svg|xml|txt|webmanifest|wasm)' -print0 > "$tmp/files"

count=0
while IFS= read -r -d '' file; do
  compress_br < "$file" > "$tmp/br"
  gzip -n -6 -c < "$file" > "$tmp/gz"
  size=$(stat -c %s "$file")
  for ext in br gz; do
    if (( $(stat -c %s "$tmp/$ext") < size )); then
      touch -r "$file" "$tmp/$ext"
      mv -fT -- "$tmp/$ext" "$file.$ext"
      ((count+=1))
    else
      # Discard stale variants when an updated asset no longer benefits.
      rm -f -- "$file.$ext"
    fi
  done
done < "$tmp/files"
echo "Generated $count Brotli and gzip files."
