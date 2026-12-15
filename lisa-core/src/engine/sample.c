// lisa-core: a session's pick from its logits on the host (the GPU picks by the same rules, kernels/model/sampling.metal).
#include "engine.h"
#include <math.h>

int sampled(int s) { return S[s].smp.temperature > 0 && !S[s].exact; }
// The session's sampler and turn-end floor into the GPU's table, before a forward that picks for it.
void smp_gpu(int s) {
    const lisa_sampler *p = &S[s].smp;
    if (sampled(s)) q4_sampler(s, p->temperature, p->top_k, p->top_p, p->min_p, p->seed, S[s].until);
    else q4_sampler(s, 0, 0, 0, 0, 0, S[s].until);
    S[s].gver = S[s].ver;
}
// A turn end the session may not take yet, at tokens[pos], replaced by the best other token of its logits row.
void no_end(int s, int pos, int *tok, int row) {
    if (pos >= S[s].until || !lisa_eog(*tok) || row < 0) return;
    const float *lg = q4_logits(row);
    int b = -1, nv = q4_vocab();
    for (int t = 0; t < nv; t++) if (!lisa_eog(t) && (b < 0 || lg[t] > lg[b])) b = t;
    *tok = b;
}

// The sampled token at tokens[pos] from a logits row: temperature, then min_p, top_k and top_p over the best tokens,
// then inverse-CDF with one uniform from the seed and the position, so the pick is a function of the distribution, the
// seed and the position alone. A turn end the session may not take yet weighs nothing.
typedef struct { float l; int t; } Cand;
uint64_t mix64(uint64_t z) {
    z += 0x9e3779b97f4a7c15ull; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static void sift(Cand *h, int n, int i) { // min-heap by logit
    for (;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < n && h[l].l < h[m].l) m = l;
        if (r < n && h[r].l < h[m].l) m = r;
        if (m == i) return;
        Cand t = h[i]; h[i] = h[m]; h[m] = t; i = m;
    }
}
static int cand_cmp(const void *a, const void *b) { float x = ((const Cand *)a)->l, y = ((const Cand *)b)->l; return x < y ? 1 : x > y ? -1 : 0; }
#define ENDS(t) ((t) == Q4_EOS || (t) == Q4_EOT)
static int top(const float *lg, int nv, int noend, int k, Cand *h) { // the k best tokens, best first
    int n = 0;
    for (int t = 0; t < nv; t++) {
        if (n == k && lg[t] <= h[0].l) continue;
        if (noend && ENDS(t)) continue;
        if (n < k) { h[n++] = (Cand){lg[t], t}; if (n == k) for (int i = k / 2 - 1; i >= 0; i--) sift(h, k, i); }
        else { h[0] = (Cand){lg[t], t}; sift(h, k, 0); }
    }
    qsort(h, (size_t)n, sizeof *h, cand_cmp);
    return n;
}
// The cuts over the best m tokens (best first), then the pick: z is the normalizer relative to the best token, 0 for
// the sum of the m.
static int pick_prefix(const Cand *c, int m, const lisa_sampler *sp, float z, double u, float inv) {
    static float *w;
    if (!w) w = malloc(sizeof(float) * (size_t)q4_vocab());
    float mass = 0, kept = 0;
    for (int i = 0; i < m; i++) w[i] = expf((c[i].l - c[0].l) * inv);
    // Splash's distribution_end: min_p against the heaviest, then top_k (the m), then the top_p nucleus of the mass
    // those two keep, ending at the first token past it (walked > nucleus); probabilities descend: each keeps a prefix
    for (int i = 1; sp->min_p > 0 && i < m; i++) if (w[i] < sp->min_p) { m = i; break; }
    for (int i = 0; i < m; i++) mass += w[i];
    if (z <= 0 || sp->min_p > 0) z = mass;
    if (sp->top_p > 0 && sp->top_p < 1) {
        float walked = 0;
        for (int i = 0; i < m; i++) if ((walked += w[i]) > sp->top_p * z) { m = i + 1; break; }
    }
    for (int i = 0; i < m; i++) kept += w[i];
    float acc = 0, want = (float)u * kept;
    for (int i = 0; i < m; i++) if ((acc += w[i]) >= want) return c[i].t;
    return c[m - 1].t;
}

// Order as Splash's: min_p, then top_k, then top_p over the mass those keep; without either, over the whole vocabulary.
int sample_at(int s, int pos, int row) {
    static Cand *c;
    int nv = q4_vocab(), noend = pos < S[s].until;
    if (!c) c = malloc(sizeof(Cand) * (size_t)nv);
    const lisa_sampler *sp = &S[s].smp;
    const float *lg = q4_logits(row);
    float T = sp->temperature, inv = 1 / T;
    double u = ((mix64(sp->seed ^ mix64((uint64_t)pos)) >> 11) + 0.5) * 0x1.0p-53;
    int topp = sp->top_p > 0 && sp->top_p < 1, m;
    if (sp->top_k > 0) m = top(lg, nv, noend, sp->top_k, c);
    else {
        float mx = -INFINITY;
        for (int t = 0; t < nv; t++) mx = lg[t] > mx ? lg[t] : mx;
        if (noend && (lg[Q4_EOS] == mx || lg[Q4_EOT] == mx)) { mx = -INFINITY; for (int t = 0; t < nv; t++) if (!ENDS(t) && lg[t] > mx) mx = lg[t]; }
        float z = 0;
        for (int t = 0; t < nv; t++) z += expf((lg[t] - mx) * inv);
        if (noend) z -= expf((lg[Q4_EOS] - mx) * inv) + expf((lg[Q4_EOT] - mx) * inv);
        if (!topp && sp->min_p <= 0) { // the whole vocabulary, in token order
            float acc = 0, want = (float)u * z;
            int last = 0;
            for (int t = 0; t < nv; t++) {
                if (noend && ENDS(t)) continue;
                last = t;
                if ((acc += expf((lg[t] - mx) * inv)) >= want) return t;
            }
            return last;
        }
        // the best k tokens, k growing until the cuts fall inside them: top_p's mass, min_p's floor
        for (int k = 64;; k *= 4) {
            m = top(lg, nv, noend, k < nv ? k : nv, c);
            if (m < k) break;
            float cum = 0;
            for (int i = 0; topp && i < m; i++) cum += expf((c[i].l - mx) * inv) / z;
            int more = (topp && cum <= sp->top_p) || (sp->min_p > 0 && expf((c[m - 1].l - mx) * inv) >= sp->min_p);
            if (!more) break;
        }
        return pick_prefix(c, m, sp, z, u, inv); // probabilities over the whole vocabulary
    }
    return pick_prefix(c, m, sp, 0, u, inv); // over what top_k kept, renormalized
}
