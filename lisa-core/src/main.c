// lisa-core command line (lisa run): one session per prompt, greedy, through the library (include/lisa.h). The
// sessions decode together; MTP drafts at the auto depth unless --depth fixes it.
#include "../include/lisa.h"
#include "core/util.h"
#include "core/gpu.h"
#include "core/ops.h"

enum { MAXS = 64 };

#ifndef MAIN
#define MAIN main
#endif
int MAIN(int argc, char **argv) {
    const char *prompts[MAXS];
    lisa_config c = {0};
    int ns = 0, ngen = 128, chat = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) c.model = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc && ns < MAXS) prompts[ns++] = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) ngen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) c.ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-c")) chat = 1;
        else if (!strcmp(argv[i], "--draft") && i + 1 < argc) c.draft = argv[++i];
        else if (!strcmp(argv[i], "--depth") && i + 1 < argc) { const char *d = argv[++i];
            c.mtp = !strcmp(d, "auto") ? 0 : atoi(d) ? atoi(d) : -1;
            if (strcmp(d, "auto") && (d[0] < '0' || d[0] > '3' || d[1])) fatal("--depth is auto or 0 to 3"); }
        else fatal("usage: lisa run [-m model] [-p prompt]... [-n tokens] [-c] [--ctx tokens] [--depth auto|0-3] [--draft dflash2]");
    }
    if (!ns) prompts[ns++] = "Hello";
    c.sessions = ns;
    double t0 = now();
    if (lisa_load(&c)) fatal("%s", lisa_error());
    double t1 = now(), t2 = 0, c2 = 0;
    const double c1 = gpu_compile_s; // the load's compiles are not the prefill's
    long first = 0; // the first step's tokens
    fprintf(stderr, "loaded in %.2f s: %d session%s\n", t1 - t0, ns, ns > 1 ? "s" : "");
    int sess[MAXS], live[MAXS], got[MAXS], ptot = 0, cap = 1 << 20, *tok = malloc(sizeof(int) * cap);
    for (int s = 0; s < ns; s++) {
        char *text = malloc(strlen(prompts[s]) + 128);
        sprintf(text, chat ? "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n" : "%s", prompts[s]);
        int n = lisa_tokenize(text, (int)strlen(text), 1, tok, cap);
        if (n > cap) fatal("prompt too long");
        sess[s] = lisa_session(); live[s] = 1; got[s] = 0; ptot += n;
        if (sess[s] < 0 || lisa_append(sess[s], tok, n)) fatal("%s", lisa_error());
        free(text);
    }
    // output: one session streams; several are printed at the end
    int *outs = malloc(sizeof(int) * ns * (ngen + LISA_STEP)), out[MAXS * LISA_STEP], nout[MAXS], steps = 0;
    for (;;) {
        int m = 0, ss[MAXS], idx[MAXS];
        for (int s = 0; s < ns; s++) if (live[s]) { idx[m] = s; ss[m++] = sess[s]; }
        if (!m) break;
        if (lisa_decode(m, ss, NULL, out, nout)) fatal("%s", lisa_error());
        if (!steps++) { t2 = now(); c2 = gpu_compile_s; if (checks.prof) { fprintf(stderr, "\nprefill and first step:\n"); gpu_report(1); } }
        for (int j = 0; j < m; j++) {
            int s = idx[j];
            for (int k = 0; k < nout[j] && live[s]; k++) {
                int t = out[j * LISA_STEP + k];
                if (lisa_eog(t) || got[s] + 1 >= ngen) live[s] = 0;
                if (lisa_eog(t)) break;
                outs[s * (ngen + LISA_STEP) + got[s]++] = t;
                if (ns == 1) { char b[256]; fwrite(b, 1, lisa_piece(t, b, sizeof b), stdout); fflush(stdout); }
            }
        }
        if (steps == 1) for (int s = 0; s < ns; s++) first += got[s];
    }
    double t3 = now();
    long total = 0;
    for (int s = 0; s < ns; s++) {
        total += got[s];
        if (ns == 1) continue;
        printf("%s--- session %d\n", s ? "\n" : "", s);
        for (int i = 0; i < got[s]; i++) { char b[256]; fwrite(b, 1, lisa_piece(outs[s * (ngen + LISA_STEP) + i], b, sizeof b), stdout); }
    }
    if (checks.prof) gpu_report(steps - 1);
    // prefill time ends with the first step, which waits for the prompts; decode speed counts the steps after it and
    // their tokens (a draft's first step yields several a session); both
    // without the time compiling kernels, reported apart
    fprintf(stderr, "\nprefill %d tok %.1f tok/s, decode %ld tok in %d steps, %.2f tok/s aggregate, kernels compiled in %.2f s\n",
            ptot, ptot / (t2 - t1 - (c2 - c1)), total - first, steps - 1, (total - first) / (t3 - t2 - (gpu_compile_s - c2)), gpu_compile_s);
    return 0;
}
