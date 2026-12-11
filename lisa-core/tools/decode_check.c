// decode_check: through the library API, every session decoded alone must produce the same tokens as when it
// decodes together with others (MTP drafts and verify rows of several sessions in one step), and reports the
// aggregate decode speed for each group size. With --draft, a session alone decodes by DFlash2 blocks and sessions
// together by plain steps. As Splash's decode, rows are not batch-invariant (the column tile at up to 2 rows, the
// matrix tile from 3; a verify tree's or a plain step's order of sums): where a session's tokens part from its tokens
// alone, the two tokens must be a near tie there, their logits from the common prefix (an exact session, a third order
// of sums) within --tie nats; the rest of that session then goes its own way and is not compared. The default, 1 nat,
// is above the drift of tens of tokens between these paths (up to 0.7 nats measured, either side the better), and well
// under a broken row's.
// Usage: decode_check [-n tokens] [--ctx tokens] [--mtp -1..3, 0 auto] [--draft id] [--tie nats] [-m model]
#include <lisa.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char *prompts[] = {
    "Write a C function that reverses a singly linked list, then explain it in three sentences.",
    "List the planets of the solar system with one fact about each.",
    "What is 1234 * 5678? Show the steps.",
    "Écris un court poème sur la mer en français.",
    "Explain the difference between TCP and UDP for a beginner.",
    "Give me a Python one-liner that counts word frequencies in a file.",
    "Summarize the plot of Romeo and Juliet in five bullet points.",
    "Why is the sky blue? Answer precisely.",
};
enum { NP = 8, MAXG = 4096 };

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static int prompt(int p, int longp, int *tok, int cap) { // prompt p's tokens (after a long filler with longp)
    static char text[200000];
    char filler[120000] = "";
    if (longp) for (int i = 0; i < 600; i++) strcat(filler, "The quick brown fox jumps over the lazy dog again. ");
    snprintf(text, sizeof text, "<|im_start|>user\n%s%s<|im_end|>\n<|im_start|>assistant\n<think>\n", filler, prompts[p]);
    return lisa_tokenize(text, (int)strlen(text), 1, tok, cap);
}
static int start(int p, int longp) {
    static int tok[200000];
    int n = prompt(p, longp, tok, 200000), s = lisa_session();
    if (s < 0 || lisa_append(s, tok, n)) { fprintf(stderr, "%s\n", lisa_error()); exit(1); }
    return s;
}
// The logit of token a less token b's (nats) after prompt p (index as run's) and the k tokens ref, from an exact session.
static float gap(int p, const int *ref, int k, int a, int b) {
    static int tok[200000 + MAXG];
    int n = prompt(p % NP, p >= NP, tok, 200000), s = lisa_session();
    memcpy(tok + n, ref, sizeof(int) * k);
    if (s < 0) { fprintf(stderr, "%s\n", lisa_error()); exit(1); }
    lisa_exact(s, 1);
    if (lisa_append(s, tok, n + k)) { fprintf(stderr, "%s\n", lisa_error()); exit(1); }
    const float *lg = lisa_logits(s);
    float g = lg ? lg[a] - lg[b] : 1e9f;
    lisa_free(s);
    return g;
}

// Decode the sessions together until each has gen tokens or ended; tokens into got[i].
static double run(int n, const int *ps, int gen, int got[][MAXG], int *ng) {
    int sess[NP], live[NP], idx[NP], out[NP * LISA_STEP], nout[NP];
    for (int i = 0; i < n; i++) { sess[i] = start(ps[i] % NP, ps[i] >= NP); live[i] = 1; ng[i] = 0; }
    double t0 = 0;
    long total = 0;
    for (int step = 0;; step++) {
        if (step == 1) t0 = now(), total = 0; // the first step waits for the prompts
        int m = 0, ss[NP];
        for (int i = 0; i < n; i++) if (live[i]) { idx[m] = i; ss[m++] = sess[i]; }
        if (!m) break;
        if (lisa_decode(m, ss, NULL, out, nout)) { fprintf(stderr, "%s\n", lisa_error()); exit(1); }
        for (int j = 0; j < m; j++) {
            int i = idx[j];
            for (int k = 0; k < nout[j] && live[i]; k++) {
                int t = out[j * LISA_STEP + k];
                got[i][ng[i]++] = t; total++;
                if (lisa_eog(t) || ng[i] >= gen) live[i] = 0;
            }
        }
    }
    double el = now() - t0;
    for (int i = 0; i < n; i++) lisa_free(sess[i]);
    return total / el;
}

int main(int argc, char **argv) {
    lisa_config c = {.sessions = 9, .ctx = 16384};
    int gen = 160;
    float tie = 1.f;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) c.ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) c.model = argv[++i];
        else if (!strcmp(argv[i], "--mtp") && i + 1 < argc) c.mtp = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--draft") && i + 1 < argc) c.draft = argv[++i];
        else if (!strcmp(argv[i], "--tie") && i + 1 < argc) tie = (float)atof(argv[++i]);
    }
    if (lisa_load(&c)) { fprintf(stderr, "%s\n", lisa_error()); return 1; }
    static int ref[NP + 1][MAXG], got[NP][MAXG];
    int rn[NP + 1], ng[NP], bad = 0;
    // reference: each prompt alone (prompt 8 is prompt 0 after a long filler, past the dense QSA range)
    double solo = 0;
    for (int p = 0; p <= NP; p++) { int ps = p == NP ? NP : p, one[1]; solo += run(1, &ps, gen, (int (*)[MAXG])ref[p], &rn[p]); (void)one; }
    printf("alone: %.1f tok/s per session (mean of %d)\n", solo / (NP + 1), NP + 1);
    static const int groups[][NP] = {{0, 1}, {2, 8, 3}, {4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 7}};
    static const int gn[] = {2, 3, 4, 8};
    for (int g = 0; g < 4; g++) {
        int n = gn[g];
        double tps = run(n, groups[g], gen, got, ng);
        int ok = 1, ties = 0;
        for (int i = 0; i < n; i++) {
            int p = groups[g][i];
            if (ng[i] != rn[p] || memcmp(got[i], ref[p], sizeof(int) * ng[i])) {
                int k = 0; while (k < ng[i] && k < rn[p] && got[i][k] == ref[p][k]) k++;
                const float d = k < ng[i] && k < rn[p] ? gap(p, ref[p], k, ref[p][k], got[i][k]) : 1e9f; // a length difference: no tie
                const char *by = d >= 0 ? "alone's" : "together's";
                if (fabsf(d) <= tie) { printf("  near tie: prompt %d in a group of %d parts at token %d (%s token by %.3f nats)\n", p, n, k, by, fabsf(d)); ties++; continue; }
                printf("  MISMATCH: prompt %d in a group of %d differs at token %d (%d vs %d tokens; %s token by %.3f nats)\n", p, n, k, ng[i], rn[p], by, fabsf(d));
                ok = 0;
            }
        }
        bad |= !ok;
        printf("%d together: %.1f tok/s aggregate, %s\n", n, tps, !ok ? "NOT EQUAL" : ties ? "equal to alone up to near ties" : "all equal to alone");
    }
    return bad;
}
