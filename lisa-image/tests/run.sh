#!/bin/sh
# Checks of lisa-image that need no model: the noise, the PNG writer, the dynamic library's interface, the command
# line's refusals.
set -e
dir=$(cd "$(dirname "$0")/.." && pwd)
tmp=$dir/build/test
rm -rf "$tmp" && mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT
fail() { echo "FAIL: $1"; exit 1; }
"$dir/build/check" "$tmp/a.png" || fail "check"
sips -g pixelWidth -g hasAlpha "$tmp/a.png" | grep -q 'pixelWidth: 32' || fail "png size"
sips -g hasAlpha "$tmp/a.png" | grep -q 'hasAlpha: no' || fail "an opaque png has no alpha"
"$dir/build/library" "$dir/build/liblisa-image.dylib" > "$tmp/out" || { cat "$tmp/out"; fail "library"; }
image=$dir/build/lisa-image
"$image" --help | grep -q '^usage: lisa image' || fail "help"
refuses() { what=$1; shift; if "$image" "$@" > "$tmp/out" 2>&1; then fail "$what accepted"; fi; grep -q -- "$what" "$tmp/out" || { cat "$tmp/out"; fail "$what: no message"; }; }
refuses 'usage' -o "$tmp/x.png"
refuses 'nearest is 1920x1088' -p x --size 1920x1080
refuses 'nearest is 992x992' -p x --size 1000
refuses 'multiples of 32' -p x --size 4096x4096
refuses 'multiples of 32' -p x --size 128
refuses 'multiples of 32' -p x --size 512x
refuses 'multiples of 32' -p x --size 512px
refuses '--seed takes' -p x --seed -1
refuses 'unknown option' -p x --steps 4
refuses 'cannot write' -p x -o /nonexistent/x.png
refuses 'cannot read' -p x -i /nonexistent/a.png
refuses 'not an image file' -p x -i "$0" -o "$tmp/x.png"
refuses 'at most 4 pictures' -p x -i a -i a -i a -i a -i a
refuses 'a side up to 2048' -p x -i "$tmp/a.png" --size 2080
refuses 'not in the Hugging Face cache' -p x -i "$tmp/a.png" -o "$tmp/x.png" -m no/such-model
refuses 'not in the Hugging Face cache' -p x -o "$tmp/x.png" -m no/such-model
refuses 'not in the Hugging Face cache' -p x -o "$tmp/x.png" -m no/such-klein
mkdir "$tmp/klein" && refuses 'has no flux-2-klein' -p x -o "$tmp/x.png" -m "$tmp/klein"
[ ! -e "$tmp/x.png" ] || fail "a refused run leaves a file"
echo "PASS image"
