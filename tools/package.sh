#!/usr/bin/env bash
set -euo pipefail
case "$1" in
  linux-x64|linux-arm64|macos-arm64) ;;
  *) echo "unknown platform" >&2; exit 1 ;;
esac
export COPYFILE_DISABLE=1
work=$(mktemp -d build/package.XXXXXXXX)
trap 'rm -rf "$work"' EXIT
dir="$work/koneko-cpu"
mkdir -p build/dist "$dir"/{build,tools,skills} "$dir/docs/images"
cp build/{koneko-cpu,voice-encoder} "$dir/build/"
cp tools/*.py tools/filters.z "$dir/tools/"
cp -R skills/koneko-cpu "$dir/skills/"
cp LICENSE LICENSE.upstream NOTICE README.md README.ja.md "$dir/"
cp docs/images/banner.png "$dir/docs/images/"
archive="build/dist/koneko-cpu-$1.tar.gz"
tar -czf "$archive" -C "$work" koneko-cpu
mkdir "$work/extract"
tar -xzf "$archive" -C "$work/extract"
cd "$work/extract/koneko-cpu"
for cmd in setup generate clone serve; do
  python3 -S "tools/$cmd.py" --help >/dev/null
done
