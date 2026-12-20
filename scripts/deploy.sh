#!/usr/bin/env bash
# Run from the Hugo checkout. Nginx serves the "current" link in the release directory.
set -euo pipefail
umask 022

scripts=$(cd -- "$(dirname -- "$0")" && pwd)
releases=${KVCACHE_RELEASES:-/www/wwwroot/kvcache.ai-releases}
shared=${KVCACHE_SHARED:-/www/wwwroot/kvcache.ai}
[[ -f config/_default/hugo.yaml && -d "$releases" && -d "$shared" ]] || {
  echo 'Check the Hugo checkout and the release and shared directories.' >&2
  exit 1
}
releases=$(realpath "$releases")
shared=$(realpath "$shared")
exec 9>"$releases/.deploy.lock"
flock -n 9 || { echo 'Another deployment is running.' >&2; exit 1; }

stage=$(mktemp -d "$releases/release.XXXXXXXX")
trap 'if [[ $(readlink "$releases/current" || true) != "$stage" ]]; then rm -rf -- "$stage"; fi' EXIT
hugo --gc --minify --destination "$stage"
bash "$scripts/precompress.sh" "$stage"
for file in index.html blog/index.html tools/kv-cache-hit-rate-simulator/index.html; do
  for suffix in '' .br .gz; do
    [[ -s "$stage/$file$suffix" ]] || { echo "Missing $file$suffix" >&2; exit 1; }
  done
done

# Keep certificate challenges and the separately managed archive out of Hugo builds.
for name in .well-known repo; do
  if [[ -d "$shared/$name" ]]; then ln -sT "$shared/$name" "$stage/$name"; fi
done
chmod 755 "$stage"
previous=$(readlink "$releases/previous" || true)
current=$(readlink "$releases/current" || true)
if [[ -n "$current" ]]; then
  ln -sfnT "$current" "$releases/previous"
fi
ln -sT "$stage" "$stage/.next"
mv -Tf "$stage/.next" "$releases/current"
trap - EXIT
echo "Published $stage"

# Only prune the superseded release created by this script.
if [[ "${previous%/*}" == "$releases" && "${previous##*/}" =~ ^release\.[[:alnum:]]{8}$ &&
      "$previous" != "$current" && "$previous" != "$stage" ]]; then
  rm -rf -- "$previous"
fi
