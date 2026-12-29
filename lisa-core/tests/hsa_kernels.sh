#!/bin/bash
# Which kernels compile for the AMD card (no GPU needed), each on its own, its constants set to one format.
# Usage, from the repository's root: lisa-core/tests/hsa_kernels.sh [workdir]. JOBS: how many at once.
set -e; ulimit -c 0
W=${1:-$(mktemp -d)}; H=lisa-core/src/backends/hsa; mkdir -p "$W/k"
cat > "$W/src.c" <<'C'
#include "source.h"
jmp_buf *fatal_jmp; char fatal_msg[256];
_Noreturn void fatal(const char *f, ...) { va_list v; va_start(v, f); vfprintf(stderr, f, v); va_end(v); fputc('\n', stderr); exit(1); }
int main(int n, char **a) { // unit kernel constant, or an LLVM text to repair
    static char s[64 << 20]; FILE *f = fopen(a[1], "r"); s[fread(s, 1, sizeof s - 1, f)] = 0;
    if (n == 2) { fputs(source_repair(s), stdout); return 0; }
    unsigned c[16]; for (int i = 0; i < 16; i++) c[i] = (unsigned)atoi(a[3]);
    char *o = source_kernel(s, a[2], c, 16, 256); if (!o) return 1;
    fputs(o, stdout); return 0;
}
C
clang -std=gnu2x -O1 -w -I$H "$W/src.c" $H/source.c -o "$W/src"
: > "$W/list"
for u in $(find lisa-core/src/kernels/amd lisa-text/src/kernels/amd -name '*.clcpp' | sort); do
    b=$(basename "$u" .clcpp)
    clang -E -P -x c++ -std=c++17 -nostdinc -Ilisa-core/src -Ilisa-text/src "$u" -o "$W/$b.i" 2> "$W/$b.err" || { echo "$b: not preprocessed"; continue; }
    c=${CONSTANT:-1}; grep -q 'constant uint TY' "$W/$b.i" && c=23
    grep -oE 'kernel __attribute__\(\([^{]*\)\)\) void +[A-Za-z_0-9]+' "$W/$b.i" | awk -v b="$b" -v c=$c '{print b, $NF, c}' | sort -u >> "$W/list"
done
sort -k1,1 "$W/list" | awk '{k = $2 in at; at[$2] = 1} !k' > "$W/once"; mv "$W/once" "$W/list" # a unit that includes another holds its kernels too
export W H
one() {
    local o="$W/k/$2" t="-w --target=amdgcn-amd-amdhsa -mcpu=gfx1201 -O3"
    "$W/src" "$W/$1.i" "$2" "$3" > "$o.clcpp" 2> "$o.err" &&
    clang -x clcpp -cl-std=clc++2021 $t -cl-unsafe-math-optimizations -cl-mad-enable -cl-no-signed-zeros -Xclang -disable-llvm-passes -S -emit-llvm "$o.clcpp" -o "$o.raw.ll" 2>> "$o.err" &&
    "$W/src" "$o.raw.ll" > "$o.ll" 2>> "$o.err" && rm "$o.raw.ll" &&
    clang -x ir $t -mllvm -amdgpu-function-calls=false -S "$o.ll" -o "$o.s" 2>> "$o.err" && echo "ok $1 $2" || echo "no $1 $2"
}
export -f one
xargs -P ${JOBS:-12} -L 1 bash -c 'one "$@"' _ < "$W/list" 2> /dev/null | sort -k2 > "$W/result"
awk '{t[$2]++; if ($1 == "ok") k[$2]++; n[$1]++} END {for (u in t) printf "%-24s %d of %d\n", u, k[u], t[u] | "sort"; close("sort"); printf "%d of %d kernels compile\n", n["ok"], n["ok"] + n["no"]}' "$W/result"
