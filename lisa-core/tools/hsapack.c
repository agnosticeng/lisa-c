// hsapack: what a release for AMD cards holds of its kernels (src/backends/hsa/kernels.c). Usage: hsapack keys out
// keys: the kernels to compile, a line each (src/kernels/amd/compiled.txt). As many at once as JOBS or the processor's threads.
#include "../src/backends/hsa/kernels.h"
#include <sys/wait.h>
#include <unistd.h>
jmp_buf *fatal_jmp; char fatal_msg[256];
_Noreturn void fatal(const char *f, ...) { va_list v; va_start(v, f); vfprintf(stderr, f, v); va_end(v); fputc('\n', stderr); exit(1); }
static void entry(FILE *o, uint64_t name, const void *b, size_t n) {
    const uint64_t head[2] = {name, n}, zero = 0;
    fwrite(head, 8, 2, o); fwrite(b, 1, n, o); fwrite(&zero, 1, (8 - n % 8) % 8, o);
}
int main(int c, char **v) {
    if (c != 3) fatal("usage: hsapack keys out");
    static char key[4096][112]; static uint64_t name[4096]; int n = 0, units, bad = 0, live = 0;
    FILE *f = fopen(v[1], "r"); if (!f) fatal("%s: cannot be read", v[1]);
    for (char l[1024]; fgets(l, sizeof l, f); ) {
        l[strcspn(l, "\n")] = 0;
        if (*l && *l != '#') { if (n == 4096 || strlen(l) >= sizeof *key) fatal("%s: too long", l); strcpy(key[n++], l); }
    }
    fclose(f);
    char *const *unit = kernel_units(&units); const char *j = getenv("JOBS"); const int jobs = j ? atoi(j) : (int)sysconf(_SC_NPROCESSORS_ONLN);
    for (int i = 0, st; i < n || live; ) {
        if (i < n && live < jobs) { if (!fork()) { size_t s; kernel_code(key[i], &s); _exit(0); } i++; live++; continue; }
        if (wait(&st) < 0) fatal("a compiler was lost");
        live--; bad |= st;
    }
    if (bad) fatal("not every kernel compiles");
    int codes = 0;
    for (int i = 0; i < n; i++) { const uint64_t h = kernel_name(key[i]); int k = 0; while (k < codes && name[k] != h) k++; if (k == codes) { name[codes] = h; memmove(key[codes++], key[i], sizeof *key); } }
    FILE *o = fopen(v[2], "wb"); if (!o) fatal("%s: cannot be written", v[2]);
    const uint64_t head[2] = {(uint64_t)units, (uint64_t)codes}; fwrite(head, 8, 2, o);
    for (int i = 0; i < units; i++) entry(o, 0, unit[i], strlen(unit[i]) + 1);
    for (int i = 0; i < codes; i++) { size_t s; const char *b = kernel_code(key[i], &s); entry(o, name[i], b, s); }
    const long size = ftell(o);
    if (fclose(o)) fatal("%s: cannot be written", v[2]);
    fprintf(stderr, "kernels: %d files, %d compiled, %.1f MB\n", units, codes, (double)size / 1e6);
}
