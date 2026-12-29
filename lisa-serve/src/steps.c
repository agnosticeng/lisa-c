// lisa serve: a pass of the loop on the model: a prompt chunk, a decode step, and the completions that end.
#include "serve.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

// An exact session's next token, from the logits after its last: sampled, or constrained to the schema once the reasoning
// is over, with its logprob entry; `greedy`, the engine's own, where it stands. -1 when the schema allows no token.
static int choice(Slot *x, int greedy) {
    long c = content_at(x);
    int cons = x->json && c >= 0;
    int heal = x->nheal && !x->gen, early = x->no_eos || x->gen < x->min_gen, adjust = heal || x->count || x->nbias || early;
    if (!cons && !adjust && x->sp.temperature <= 0 && !x->lp) return greedy;
    const float *lg = lisa_logits(x->s);
    if (!lg) return greedy;
    int nv = lisa_vocab();
    float *masked = NULL;
    if (adjust) {
        masked = malloc(sizeof(float) * nv);
        memcpy(masked, lg, sizeof(float) * nv);
        for (int t = 0; x->count && t < nv; t++) {
            int c = x->count[t];
            if (x->rep != 1 && (c || x->seen[t])) masked[t] = masked[t] > 0 ? masked[t] / x->rep : masked[t] * x->rep;
            if (c) masked[t] -= x->freq * c + x->pres;
        }
        for (int i = 0; i < x->nbias; i++) masked[x->bias_tok[i]] += x->bias[i];
        for (int t = 0; early && t < nv; t++) if (lisa_eog(t)) masked[t] = -1e30f; // not the end yet
        for (int t = 0; heal && t < nv; t++) { // only the tokens that write the fragment again, and maybe more
            int len;
            const char *pc = vocab_piece(t, &len);
            if (len < x->nheal || memcmp(pc, x->heal, x->nheal)) masked[t] = -1e30f;
        }
        lg = masked;
    }
    int tok = choose(lg, nv, &x->sp, cons ? x->schema : NULL, cons ? x->text.p + c : NULL, cons ? (int)(x->text.n - c) : 0);
    if (tok < 0) { free(masked); return -1; }
    if (x->lp) { x->pend.n = 0; logprob_entry(&x->pend, lg, nv, tok, x->top); }
    free(masked);
    return tok;
}
// The first, after an append: 0, or -1 when the schema allows no token
static int pick(Slot *x) {
    const int stands = INT_MIN, t = choice(x, stands);
    if (t >= 0) lisa_pick(x->s, t);
    return t == -1 ? -1 : 0;
}

// A decoded token into the slot's text, with its logprob entry when one was made.
static void take(Slot *x, int t) {
    size_t beg = x->text.n;
    char pc[256];
    int n = lisa_piece(t, pc, sizeof pc), skip = 0;
    if (n > (int)sizeof pc) n = sizeof pc;
    if (x->nheal && !x->gen) { // the fragment the prompt gave back: the client has it already
        skip = n >= x->nheal && !memcmp(pc, x->heal, x->nheal) ? x->nheal : 0;
        x->nheal = 0;
    }
    bput(&x->text, pc + skip, n - skip);
    x->gen++;
    if (x->count && t >= 0 && t < lisa_vocab()) x->count[t]++;
    if (x->lp && x->pend.n) {
        x->lpbeg = realloc(x->lpbeg, sizeof(int) * (x->nlp + 1));
        x->lpend = realloc(x->lpend, sizeof(int) * (x->nlp + 1));
        x->lpoff = realloc(x->lpoff, sizeof(int) * (x->nlp + 1));
        bput(&x->lpe, x->pend.p, x->pend.n);
        x->lpbeg[x->nlp] = (int)beg; x->lpend[x->nlp] = (int)x->text.n; x->lpoff[x->nlp++] = (int)x->lpe.n;
        x->pend.n = 0;
    }
}

// After a step: 1 when the completion ends here (a stop string, the first call with parallel calls off).
static int ended_by_text(Slot *x) {
    long c = content_at(x);
    if (c < 0) return 0;
    char *t = x->text.p ? x->text.p : "";
    for (int k = 0; k < x->nstop; k++) {
        char *f = strstr(t + c, x->stop[k]);
        if (f) { x->text.n = f - t; t[x->text.n] = 0; return 1; }
    }
    if (x->onecall && !x->json && !x->nocalls) {
        char *f = strstr(t + c, chat->tool_close);
        if (f) { x->text.n = f - t + strlen(chat->tool_close); t[x->text.n] = 0; return 1; }
    }
    return 0;
}

// A JSON answer must fit: once the budget left is only the answer's reserve, the reasoning is closed for the model.
static int json_due(const Slot *x) {
    int reserve = x->max / 2 < 256 ? x->max / 2 : 256;
    return x->json && x->think && content_at(x) < 0 && x->max - x->gen <= reserve;
}
static int close_reasoning(Slot *x) {
    Buf b = {0};
    bprintf(&b, "%s\n\n", chat->think_close);
    int k, *t = tokens(b.p, 1, &k), r = lisa_append(x->s, t, k);
    free(t);
    if (!r) { bputs(&x->text, b.p); x->gen += k; }
    bfree(&b);
    return r;
}

// The engine asks what follows token t of an exact session, for each a step returns (lisa_choose)
int choose_next(void *slot, int s, int t, int greedy) {
    Slot *x = slot; (void)s;
    if (lisa_eog(t)) { x->over = "stop"; return -1; }
    take(x, t);
    if (ended_by_text(x)) x->over = "stop";
    else if (x->gen >= x->max) x->over = "length";
    else if ((x->force && content_at(x) >= 0) || json_due(x)) x->write = 1;
    else if ((t = choice(x, greedy)) < 0) x->over = "stop";
    else return t;
    return -1;
}

// The reasoning just ended and a tool call is forced: write its start for the model. 0, or -1 if the context is full.
static int force_call(Slot *x) {
    int k, *ft = tokens(x->force, 1, &k), r = lisa_append(x->s, ft, k);
    free(ft);
    if (r) return -1;
    bputs(&x->text, x->force);
    x->gen += k;
    free(x->force); x->force = NULL;
    return 0;
}

// A stream's first token as soon as its prompt is in, as Splash sends it: the pending pick, before the first step drafts
// past it (that step returns it again, and the decode loop skips it). A turn end is left to the step.
static void first_token(Slot *x) {
    int t = lisa_next(x->s);
    if (t < 0 || lisa_eog(t)) return;
    take(x, t); x->early = t;
    if (ended_by_text(x)) finish(x, "stop");
    else if (x->gen >= x->max) finish(x, "length");
    else if (stream_more(x, 0)) { fprintf(stderr, "lisa serve: %s: the client left\n", x->id); close(x->fd); x->done = 1; }
}
// The waiting prompts that end within one forward, from slot `first` (the least left) on by what is left, run together as
// Splash's scheduler joins them: 512 rows beside running completions, else the engine's most. Returns the rows run, or 0
// where fewer than two join (the caller then runs the one).
static int join_prompts(int first) {
    LisaPrompt p[8]; Slot *xs[8]; int kinds[8], cps[8], n = 0, T = 0, busy = 0;
    for (int i = 0; i < nslots; i++) busy |= !slots[i]->done && slots[i]->fill == slots[i]->np;
    const int most = busy ? 512 : lisa_prompt_rows();
    for (Slot *x = slots[first]; x && n < 8;) {
        const int k = x->np - x->fill;
        int kind, cp = next_point(x, &kind), at = cp > x->fill && cp < x->np ? cp - x->fill : 0;
        if (at) { // a second point inside the prompt: it does not join
            const int f0 = x->fill; int k2;
            x->fill = cp; const int c2 = next_point(x, &k2); x->fill = f0;
            if (c2 > cp && c2 <= x->np) break;
        }
        if (T + k > most || !lisa_joins(x->s, k, at)) break;
        p[n] = (LisaPrompt){x->s, x->ptok + x->fill, k, at}; kinds[n] = kind; cps[n] = cp; xs[n++] = x; T += k;
        Slot *next = NULL; // the next by what is left
        for (int i = 0; i < nslots; i++) {
            Slot *y = slots[i];
            int in = y->done || y->fill >= y->np;
            for (int j = 0; j < n && !in; j++) in = xs[j] == y;
            if (!in && (!next || y->np - y->fill < next->np - next->fill)) next = y;
        }
        x = next;
    }
    if (n < 2 || lisa_append_joined(n, p)) return 0;
    for (int j = 0; j < n; j++) xs[j]->fill = xs[j]->np;
    for (int j = 0; j < n; j++) if (xs[j]->stream) first_token(xs[j]);
    for (int j = 0; j < n; j++) {
        void *d = NULL; size_t b = 0;
        if (p[j].at && !lisa_take_capture(p[j].s, &d, &b)) publish(xs[j], kinds[j], cps[j], d, b);
        else if (cps[j] == xs[j]->np) publish(xs[j], kinds[j], cps[j], NULL, 0); // a point at the prompt's end
    }
    return T;
}

// One prompt chunk, of the waiting prompt with the least left: a long prompt stalls neither the running
// completions nor the short prompts that arrive while it prefills. Returns the rows run.
int prompt_step(void) {
    int pi = -1;
    for (int i = 0; i < nslots; i++) {
        Slot *x = slots[i];
        if (!x->done && x->fill < x->np && (pi < 0 || x->np - x->fill < slots[pi]->np - slots[pi]->fill)) pi = i;
    }
    if (pi < 0) return 0;
    const int joined = join_prompts(pi);
    if (joined) return joined;
    Slot *x = slots[pi];
    // a prompt alone takes the engine's largest forward (its experts' weights are read once per chunk); beside
    // running completions it takes 512 rows, so their streams keep flowing
    int busy = 0;
    for (int i = 0; i < nslots; i++) busy |= !slots[i]->done && slots[i]->fill == slots[i]->np;
    int most = busy ? 512 : lisa_prompt_rows();
    int kind, cp = next_point(x, &kind);
    int k = x->np - x->fill < most ? x->np - x->fill : most;
    void *d = NULL; size_t b = 0;
    int kind2 = 0, end = 0; // a second point, which ends the chunk
    if (cp > x->fill && cp < x->fill + k) { // the chunk captures the point inside it, as Splash's does
        int f0 = x->fill, k2, c2;
        x->fill = cp; c2 = next_point(x, &k2); x->fill = f0;
        if (c2 > cp && c2 < x->fill + k) k = c2 - x->fill, end = c2, kind2 = k2;
    }
    // a capture in the prompt's last chunk is serialized once its first token is out
    const int at = cp > x->fill && cp < x->fill + k, later = at && x->fill + k == x->np;
    int bad = at ? lisa_append_at(x->s, x->ptok + x->fill, k, cp - x->fill, later ? NULL : &d, &b)
                 : lisa_append(x->s, x->ptok + x->fill, k);
    if (bad) { // a stream has sent its headers: it can only end
        lisa_stash_free(d, b);
        if (x->stream) close(x->fd); else error(x->fd, 503, lisa_error());
        x->done = 1;
    } else {
        x->fill += k;
        if (d) publish(x, kind, cp, d, b);
        else if (x->fill == cp) publish(x, kind, cp, NULL, 0);
        if (end) publish(x, kind2, end, NULL, 0);
        if (x->fill == x->np) {
            if (x->exact && pick(x)) { finish(x, "stop"); } // the first pick, before anything else runs the model
            else if (!x->exact && x->stream) first_token(x);
        }
        if (later && !lisa_take_capture(x->s, &d, &b)) publish(x, kind, cp, d, b);
    }
    return k;
}

// A client that hung up (a timeout, a cancel) ends its completion: nothing else would stop it before the
// context fills. A stream notices on its next write; a plain request only by peeking at its socket.
void drop_gone(void) {
    for (int i = 0; i < nslots; i++) {
        Slot *x = slots[i];
        char c;
        if (!x->done && !x->stream && recv(x->fd, &c, 1, MSG_PEEK | MSG_DONTWAIT) == 0) {
            fprintf(stderr, "lisa serve: %s: the client left\n", x->id);
            close(x->fd);
            x->done = 1;
        }
    }
}

double pass_decoded; int pass_lanes; // the last decode step's end and sessions (LISA_SSTAT)
// One decode step for every running completion: the speculative ones together, the exact ones (whose tokens the
// server picks, inside the step) in groups of at most 8
void decode_step(void) {
    int idx[64], n = 0, out[64 * LISA_STEP], nout[64];
    pass_lanes = 0;
    for (int pass = 0; pass < 2; pass++) {
        n = 0;
        for (int i = 0; i < nslots; i++)
            if (!slots[i]->done && slots[i]->fill == slots[i]->np && slots[i]->exact == pass) idx[n++] = i;
        for (int a = 0; a < n; a += pass ? 8 : 64) {
            int m = n - a < (pass ? 8 : 64) ? n - a : (pass ? 8 : 64), grp[64];
            for (int j = 0; j < m; j++) grp[j] = slots[idx[a + j]]->s;
            int fail = lisa_decode(m, grp, NULL, out, nout);
            pass_decoded = now(); pass_lanes = m;
            int forced[8], nf = 0;
            for (int j = 0; j < m; j++) {
                Slot *x = slots[idx[a + j]];
                if (fail) { finish(x, "length"); continue; }
                x->steps++;
                int ended = 0, k0 = 0;
                if (x->early >= 0 && nout[j] > 0) { // first_token sent this step's first token
                    if (out[j * LISA_STEP] != x->early) fprintf(stderr, "lisa serve: %s: the first step's token differs from the one sent\n", x->id);
                    x->early = -1; k0 = 1;
                }
                for (int k = k0; !pass && k < nout[j] && !ended && x->gen < x->max; k++) { // accepted drafts past the cap are dropped
                    int t = out[j * LISA_STEP + k];
                    if (lisa_eog(t)) { ended = 1; break; }
                    take(x, t);
                }
                if (!pass) ended |= ended_by_text(x); // also when the step ended the turn: it may hold a stop string
                if (x->over) finish(x, x->over);
                else if (ended) finish(x, "stop");
                else if (x->gen >= x->max || lisa_len(x->s) >= lisa_ctx() - LISA_STEP) finish(x, "length");
                else if (x->stream && stream_more(x, 0)) { fprintf(stderr, "lisa serve: %s: the client left\n", x->id); close(x->fd); x->done = 1; }
                else if (x->write) x->write = 0, forced[nf++] = j; // after the others: it appends
            }
            for (int f = 0; f < nf; f++) {
                Slot *x = slots[idx[a + forced[f]]];
                if (x->force ? force_call(x) : close_reasoning(x)) finish(x, "length");
                else if (pick(x)) finish(x, "stop");
            }
        }
    }
}

// The completions that ended: their states kept, their sessions free.
void retire(void) {
    for (int i = 0; i < nslots; i++) {
        Slot *x = slots[i];
        if (!x->done) continue;
        // the reply's state, as Splash keeps one when a request ends: a follow-up whose prompt renders the reply
        // back token for token resumes there. lisa can keep a session's state only at its length.
        if (x->fill == x->np && x->steps && lisa_len(x->s) > x->np) keep(x->s, NULL, 0, PT_STATE, 0);
        lisa_free(x->s);
        slot_free(x);
        slots[i--] = slots[--nslots];
    }
}
