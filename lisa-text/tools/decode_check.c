// decode_check: through the library API, every session decoded alone must produce the same tokens as when it
// decodes together with others (MTP drafts and verify rows of several sessions in one step), and reports the
// aggregate decode speed for each group size. With --draft, a session alone decodes by DFlash2 cycles, 2 to 4 together by
// a lane each of one cycle, and more by MTP's verify. As Splash's decode, rows are not batch-invariant (the column tile at up to 2 rows, the
// matrix tile from 3; a verify tree's or a plain step's order of sums): where a session's tokens part from its tokens
// alone, the two tokens must be a near tie there, their logits from the common prefix (an exact session that decodes it
// a row at a time, a third order of sums) within --tie nats; the rest of that session then goes its own way and is not
// compared. The default, 1 nat (2 with --draft), is above the drift of tens of tokens between these paths (up to 0.7 nats measured
// between MTP's rows, 1.4 with a draft's trees, either side the better), and well under a broken row's. A few positions are unstable: the tiles alone move their two
// tokens' logits by more than a nat (Splash's own next-token distribution moves by a KL of 1 to 1.5 there when only
// its prefill's end or its KV format changes); a parting past the tie passes where a second referee, which takes the
// prefix in a prompt forward, calls it a tie or prefers the other token.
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
// The logit of token a less token b's (nats) after prompt p (index as run's) and the k tokens ref, from an exact
// session that takes the last `bulk` of them with the prompt, in one prompt forward, and the others a row at a time.
static float gap(int p, const int *ref, int k, int a, int b, int bulk) {
    static int tok[200000 + MAXG];
    int n = prompt(p % NP, p >= NP, tok, 200000), s = lisa_session();
    memcpy(tok + n, ref, sizeof(int) * k);
    if (s < 0) { fprintf(stderr, "%s\n", lisa_error()); exit(1); }
    lisa_exact(s, 1);
    // bulk 0: the prompt as the sessions took it, then the common prefix a row at a time, as they decoded it
    if (bulk > k) bulk = k;
    if (lisa_append(s, tok, bulk ? n + k : n)) { fprintf(stderr, "%s\n", lisa_error()); exit(1); }
    for (int i = 0; i < k && !bulk; i++) if (lisa_append(s, tok + n + i, 1)) { fprintf(stderr, "%s\n", lisa_error()); exit(1); }
    const float *lg = lisa_logits(s);
    float g = lg ? lg[a] - lg[b] : 1e9f;
    lisa_free(s);
    return g;
}

// The prompts in one forward (lisa_append_joined). how 2: each one's state captured inside it, the sessions then new ones
// restored from the captures that take the rest of their prompts on their own.
static void start_joined(int n, const int *ps, int how, int *sess) {
    static int tok[NP][4096];
    LisaPrompt q[NP];
    for (int i = 0; i < n; i++) {
        const int k = prompt(ps[i], 0, tok[i], 4096), s = lisa_session();
        q[i] = (LisaPrompt){s, tok[i], k, how == 2 ? k / 2 / 4 * 4 : 0};
        if (s < 0 || !lisa_joins(s, k, q[i].at)) { fprintf(stderr, "prompt %d does not join\n", ps[i]); exit(1); }
        sess[i] = s;
    }
    if (lisa_append_joined(n, q)) { fprintf(stderr, "%s\n", lisa_error()); exit(1); }
    if (how != 2) return;
    void *d[NP]; size_t b[NP];
    for (int i = 0; i < n; i++) if (lisa_take_capture(sess[i], &d[i], &b[i])) { fprintf(stderr, "%s\n", lisa_error()); exit(1); }
    for (int i = 0; i < n; i++) lisa_free(sess[i]);
    for (int i = 0; i < n; i++) {
        sess[i] = lisa_session();
        if (lisa_unstash(sess[i], d[i], b[i]) || lisa_len(sess[i]) != q[i].at ||
            lisa_append(sess[i], q[i].tok + q[i].at, q[i].n - q[i].at)) { fprintf(stderr, "a capture: %s\n", lisa_error()); exit(1); }
        lisa_stash_free(d[i], b[i]);
    }
}

// Decode the sessions together until each has gen tokens or ended; tokens into got[i].
static double run(int n, const int *ps, int gen, int got[][MAXG], int *ng, int how) { // how 0: each prompt by itself
    int sess[NP], live[NP], idx[NP], out[NP * LISA_STEP], nout[NP];
    if (how) start_joined(n, ps, how, sess);
    for (int i = 0; i < n; i++) { if (!how) sess[i] = start(ps[i] % NP, ps[i] >= NP); live[i] = 1; ng[i] = 0; }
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
    float tie = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) c.ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) c.model = argv[++i];
        else if (!strcmp(argv[i], "--mtp") && i + 1 < argc) c.mtp = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--draft") && i + 1 < argc) c.draft = argv[++i];
        else if (!strcmp(argv[i], "--tie") && i + 1 < argc) tie = (float)atof(argv[++i]);
    }
    // the draft's trees move a close call's two logits more than MTP's verify rows do: by 1.4 nats at most on three
    // 160-token outputs (2.2 at an unstable position), where Splash's own move by 2.3 to 3.8 between its prefill ends
    if (tie <= 0) tie = c.draft ? 2.f : 1.f;
    if (lisa_load(&c)) { fprintf(stderr, "%s\n", lisa_error()); return 1; }
    static int ref[NP + 1][MAXG], got[NP][MAXG];
    int rn[NP + 1], ng[NP], bad = 0;
    // reference: each prompt alone (prompt 8 is prompt 0 after a long filler, past the dense QSA range)
    double solo = 0;
    for (int p = 0; p <= NP; p++) { int ps = p == NP ? NP : p, one[1]; solo += run(1, &ps, gen, (int (*)[MAXG])ref[p], &rn[p], 0); (void)one; }
    printf("alone: %.1f tok/s per session (mean of %d)\n", solo / (NP + 1), NP + 1);
    static const int groups[][NP] = {{0, 1}, {2, 8, 3}, {4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 7}, {1, 4}, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 7}};
    static const int gn[] = {2, 3, 4, 8, 2, 8, 8}, how[] = {0, 0, 0, 0, 1, 1, 2}; // with a draft, prompts joined too
    for (int g = 0; g < (c.draft ? 7 : 4); g++) {
        int n = gn[g];
        double tps = run(n, groups[g], gen, got, ng, how[g]);
        if (how[g]) printf(how[g] == 1 ? "prompts joined, " : "from states captured in joined prompts, ");
        int ok = 1, ties = 0;
        for (int i = 0; i < n; i++) {
            int p = groups[g][i];
            if (ng[i] != rn[p] || memcmp(got[i], ref[p], sizeof(int) * ng[i])) {
                int k = 0; while (k < ng[i] && k < rn[p] && got[i][k] == ref[p][k]) k++;
                const int both = k < ng[i] && k < rn[p];
                const float d = both ? gap(p, ref[p], k, ref[p][k], got[i][k], 0) : 1e9f; // a length difference: no tie
                const char *by = d >= 0 ? "alone's" : "together's";
                // past the tie, a second referee whose rows take the prompt tiles: where the two referees disagree on
                // the better token, or the second finds a tie, the position is unstable, its two tokens' logits moved
                // by more than their gap by the tiles alone (Splash moves by a KL of 1 there between its own formats)
                const float d2 = both && fabsf(d) > tie ? gap(p, ref[p], k, ref[p][k], got[i][k], 1) : d;
                if (fabsf(d) > tie && (fabsf(d2) <= tie || (d2 < 0) != (d < 0))) {
                    printf("  unstable position: prompt %d in a group of %d parts at token %d (%s token by %.3f nats row by row, %.3f in a prompt forward)\n", p, n, k, by, fabsf(d), d2 * (d < 0 ? -1 : 1));
                    ties++; continue;
                }
                if (fabsf(d) <= tie) { printf("  near tie: prompt %d in a group of %d parts at token %d (%s token by %.3f nats)\n", p, n, k, by, fabsf(d)); ties++; continue; }
                printf("  MISMATCH: prompt %d in a group of %d differs at token %d (%d vs %d tokens; %s token by %.3f nats row by row, %.3f in a prompt forward)\n", p, n, k, ng[i], rn[p], by, fabsf(d), d2 * (d < 0 ? -1 : 1));
                ok = 0;
            }
        }
        bad |= !ok;
        printf("%d together: %.1f tok/s aggregate, %s\n", n, tps, !ok ? "NOT EQUAL" : ties ? "equal to alone up to near ties" : "all equal to alone");
    }
    return bad;
}
