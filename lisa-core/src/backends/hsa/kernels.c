// lisa-core: the kernels of src/kernels/amd (C++ for OpenCL) as code objects. A release holds the preprocessed sources and the
// code of the kernels its models are known to use (KERNEL_PACK, which tools/hsapack.c makes); any other is compiled at its
// first use, by clang and LLVM's lld, into ~/.cache/lisa. A development build reads the sources where they are.
// LISA_KERNELS: the source roots, read instead of what the program holds; LISA_LLD: the linker.
#include "kernels.h"
#include "source.h"
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
#ifndef KERNEL_ROOTS
#define KERNEL_ROOTS ""
#endif
#define FLAGS "-O3 -cl-unsafe-math-optimizations -cl-mad-enable -cl-no-signed-zeros" // not -cl-fast-relaxed-math: kernels search maxima from -infinity
#define CALLS "-mllvm -amdgpu-function-calls=false" // everything inline: calls would need a stack

// The pack: the numbers of files and of code objects, then each as its name (0 for a file), its length and its bytes, on 8 bytes.
// A release holds it compressed by zstd, a tenth of its size, and unpacks it into memory at the first use.
#ifdef KERNEL_PACK
__asm__(".section .rodata\n.balign 16\nkernel_pack: .incbin \"" KERNEL_PACK "\"\nkernel_pack_end: .byte 0\n.previous\n");
extern const char kernel_pack[] __attribute__((visibility("hidden"))), kernel_pack_end[] __attribute__((visibility("hidden")));
static const uint64_t *pack(void) { // libzstd opened at run time: every distribution's package manager brings it, not its headers
    static uint64_t *p;
    if (p) return p;
    void *lib = dlopen("libzstd.so.1", RTLD_NOW);
    unsigned long long (*size)(const void *, size_t) = lib ? dlsym(lib, "ZSTD_getFrameContentSize") : NULL;
    size_t (*decode)(void *, size_t, const void *, size_t) = lib ? dlsym(lib, "ZSTD_decompress") : NULL;
    if (!size || !decode) fatal("libzstd.so.1 is missing: the kernels are compressed with it (Ubuntu and Debian: sudo apt install libzstd1)");
    const size_t z = (size_t)(kernel_pack_end - kernel_pack), n = size(kernel_pack, z);
    uint64_t *to = n < 1u << 30 ? malloc(n) : NULL;
    if (!to || decode(to, n, kernel_pack, z) != n) fatal("the kernels in the program are damaged");
    return p = to;
}
#else
static const uint64_t *pack(void) { static const uint64_t none[2]; return none; }
#endif
static const char *packed(uint64_t name, int nth, size_t *n) { // the code of that name; for name 0 the nth file
    const uint64_t *const all = pack(), *p = all + 2;
    for (uint64_t i = 0; i < all[0] + all[1]; i++, p += 2 + (p[1] + 7) / 8)
        if (p[0] == name && (name || !nth--)) { *n = p[1]; return (const char *)(p + 2); }
    return NULL;
}
static char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); *n = (size_t)ftell(f); rewind(f);
    char *b = malloc(*n + 1);
    if (!b || fread(b, 1, *n, f) != *n) fatal("%s: cannot be read", path);
    fclose(f); b[*n] = 0;
    return b;
}
static void sh(const char *what, const char *f, ...) {
    char c[4096]; va_list v; va_start(v, f); const int n = vsnprintf(c, sizeof c, f, v); va_end(v);
    if (n >= (int)sizeof c || system(c)) fatal("%s: cannot be compiled for the GPU; a kernel this program does not hold needs clang and lld 21", what);
}
static const char *cache(void) {
    static char dir[512]; const char *x = getenv("XDG_CACHE_HOME"), *home = getenv("HOME");
    if (*dir) return dir;
    if (x && *x) snprintf(dir, sizeof dir, "%s", x); else snprintf(dir, sizeof dir, "%.480s/.cache", home ? home : "/tmp");
    mkdir(dir, 0755); strcat(dir, "/lisa"); mkdir(dir, 0755);
    return dir;
}
static const char *linker(void) {
    static char path[600]; const char *env = getenv("LISA_LLD");
    if (env) return env;
    if (*path) return path;
    FILE *p = popen("command -v ld.lld-21 ld.lld lld-21 lld /usr/lib/llvm-21/bin/lld 2>/dev/null | head -1", "r");
    if (p) { if (!fgets(path, sizeof path, p)) *path = 0; pclose(p); path[strcspn(path, "\n")] = 0; }
    if (!*path) snprintf(path, sizeof path, "ld.lld");
    return path;
}

char *const *kernel_units(int *n) {
    static char *unit[64]; static int units;
    const char *r = getenv("LISA_KERNELS"); size_t len; const char *t;
    if (!units && !r) for (; units < 64 && (t = packed(0, units, &len)); units++) unit[units] = (char *)t;
    if (!units) { // each file as one text, its includes in it
        if (!r) r = KERNEL_ROOTS;
        char in[1536] = "", roots[1024], list[600], tmp[600];
        snprintf(roots, sizeof roots, "%s", r);
        for (char *c = roots, *e; *c; c = e) {
            e = c + strcspn(c, ":"); if (*e) *e++ = 0;
            const size_t at = strlen(in); snprintf(in + at, sizeof in - at, " -I'%s'", c);
        }
        snprintf(roots, sizeof roots, "%s", r);
        for (char *c = roots; *c; c++) if (*c == ':') *c = ' ';
        snprintf(list, sizeof list, "%s/units.%d", cache(), (int)getpid());
        sh("the kernels' list", "find %s -path '*/kernels/amd/*' -name '*.clcpp' | sort > '%s'", roots, list);
        char *l = slurp(list, &len); unlink(list);
        for (char *p = l, *e; p && (e = strchr(p, '\n')); p = e + 1) {
            *e = 0; snprintf(tmp, sizeof tmp, "%s/unit.%d", cache(), (int)getpid());
            if (units == 64) fatal("too many kernel files");
            sh(p, "clang -E -P -x c++ -std=c++17 -nostdinc%s '%s' -o '%s'", in, p, tmp);
            unit[units++] = slurp(tmp, &len); unlink(tmp);
        }
        free(l);
    }
    if (!units) fatal("no kernel sources in %s", r);
    *n = units;
    return unit;
}
static char *source_of(const char *key) { // the kernel's own source
    char fn[96]; unsigned c[16]; int n = 0, units; const char *p = key + strcspn(key, " /");
    snprintf(fn, sizeof fn, "%.*s", (int)(p - key), key);
    while (*p == ' ' && n < 16) c[n++] = (unsigned)strtoul(p, (char **)&p, 10);
    if (*p != '/') fatal("%s: not a kernel's key", key);
    char *const *unit = kernel_units(&units), *src = NULL;
    for (int i = 0; i < units && !src; i++) src = source_kernel(unit[i], fn, c, n, atoi(p + 1));
    if (!src) fatal("%s: no such kernel", fn);
    return src;
}
static uint64_t name_of(const char *src) {
    uint64_t h = 14695981039346656037ull;
    for (const char *s = FLAGS CALLS " repaired"; *s; s++) h = (h ^ (uint8_t)*s) * 1099511628211ull;
    for (const char *s = src; *s; s++) h = (h ^ (uint8_t)*s) * 1099511628211ull;
    return h | 1; // 0 names no code
}
uint64_t kernel_name(const char *key) { char *src = source_of(key); const uint64_t h = name_of(src); free(src); return h; }

const char *kernel_code(const char *key, size_t *size) {
#ifdef LISA_CHECKS
    const char *used = getenv("LISA_KEYS"); // a file that gets the key of every kernel used: src/kernels/amd/compiled.txt's lines
    if (used) { FILE *f = fopen(used, "a"); if (f) { fprintf(f, "%s\n", key); fclose(f); } }
#endif
    char *src = source_of(key); const uint64_t h = name_of(src);
    const char *own = packed(h, 0, size);
    if (own) { free(src); return own; }
    char tmp[600], out[600], path[640], ir[640]; size_t n;
    snprintf(out, sizeof out, "%s/%016llx.hsaco", cache(), (unsigned long long)h);
    char *co = slurp(out, size);
    if (!co) {
        snprintf(tmp, sizeof tmp, "%s/%016llx.%d", cache(), (unsigned long long)h, (int)getpid());
        snprintf(path, sizeof path, "%s.clcpp", tmp); snprintf(ir, sizeof ir, "%s.ll", tmp);
        FILE *f = fopen(path, "w"); if (!f || fputs(src, f) < 0 || fclose(f)) fatal("%s: cannot be written", path);
        sh(key, "clang -x clcpp -cl-std=clc++2021 -w --target=amdgcn-amd-amdhsa -mcpu=gfx1201 " FLAGS " -Xclang -disable-llvm-passes -S -emit-llvm '%s' -o '%s'", path, ir);
        char *ll = slurp(ir, &n), *fixed = source_repair(ll);
        if (!(f = fopen(ir, "w")) || fputs(fixed, f) < 0 || fclose(f)) fatal("%s: cannot be written", ir);
        free(ll); free(fixed);
        sh(key, "clang -x ir -w --target=amdgcn-amd-amdhsa -mcpu=gfx1201 -O3 " CALLS " -c '%s' -o '%s.o'", ir, tmp);
        const char *lld = linker(), *base = strrchr(lld, '/'); base = base ? base + 1 : lld;
        sh(key, "'%s'%s -shared '%s.o' -o '%s.so' && mv '%s.so' '%s' && rm '%s.o' '%s' '%s'", lld, strncmp(base, "ld.", 3) ? " -flavor gnu" : "", tmp, tmp, tmp, out, tmp, path, ir);
        if (!(co = slurp(out, size))) fatal("%s: no code", key);
    }
    free(src);
    return co;
}
