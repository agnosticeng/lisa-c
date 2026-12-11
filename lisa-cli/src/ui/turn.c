// A streamed turn: collapsed reasoning, answer lines, the spinner with prefill and decode speeds, interrupts.
#include "internal.h"
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>

static int think_mode;
static int think_rows;
static int agents_now;
static Buf pend;
static Buf tpend;
static Buf thought;
static double t_first;
static double t_draw;
static double t_think;
static long tok_now;
static const char *spin[10] = {"·", "✢", "✳", "✶", "✻", "✽", "✻", "✶", "✳", "✢"};

static int main_turn; // the main agent is in a turn (smart-mode loops have none)

void ui_turn(const char *who) {
    if (who) return;
    main_turn = 1;
    first_line = 1; think_mode = 1; pend.n = 0; blanks = 0; thought.n = 0; tpend.n = 0; t_think = 0; think_rows = 0;
    if (!tty) printf(DIM);
    else bputs(&O, "\033[?25l");
}

static void think_row(void) { // verbose: a complete line of reasoning, dimmed
    Buf o = {0}, x = {0};
    if (!think_rows++) { block(); bputs(&o, FAINT "∴" RESET " "); } else bputs(&o, "  ");
    bputs(&x, FAINT ITAL);
    clean(&x, tpend.p, tpend.n);
    wrap(&o, bstr(&x), x.n, 2, cols() - 1, 2);
    bputs(&o, RESET "\n");
    commit(o.p);
    tpend.n = 0;
    bfree(&o); bfree(&x);
}

static void think_end(void) {
    if (!t_think) return;
    size_t i = 0;
    while (i < thought.n && isspace((unsigned char)thought.p[i])) i++;
    if (i < thought.n) {
        double d = now() - t_think;
        if (verbose) { if (tpend.n) think_row(); }
        else {
            Buf o = {0};
            block();
            if (d < 1) bputs(&o, FAINT "∴ " ITAL "Thought briefly" RESET FAINT " · ctrl+r to expand" RESET "\n");
            else bprintf(&o, FAINT "∴ " ITAL "Thought for %.0fs" RESET FAINT " · ctrl+r to expand" RESET "\n", d);
            commit(o.p);
            bfree(&o);
        }
        fold_add("Thinking", thought.p + i, thought.n - i);
    }
    thought.n = 0; tpend.n = 0; t_think = 0; think_rows = 0;
}

void ui_think(const char *s, size_t n) {
    if (!tty) { fwrite(s, 1, n, stdout); return; }
    if (!t_think) t_think = now();
    if (thought.n < (1 << 20)) bput(&thought, s, n);
    if (!verbose) return;
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '\n') { if (tpend.n) think_row(); }
        else bput(&tpend, s + i, 1);
    }
}

void ui_text(const char *s, size_t n) {
    if (!tty) { if (think_mode) { printf(RESET); think_mode = 0; } fwrite(s, 1, n, stdout); return; }
    if (think_mode) { think_mode = 0; think_end(); }
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '\n') {
            if (!pend.n && !in_code) { blanks += !first_line; continue; }
            md_commit(bstr(&pend), pend.n);
            pend.n = 0;
            continue;
        }
        if (s[i] != '\r') bput(&pend, s + i, 1);
    }
}

void ui_turn_end(void) {
    main_turn = 0;
    if (!tty) { printf(RESET "\n"); fflush(stdout); return; }
    think_end();
    if (pend.n) md_commit(pend.p, pend.n);
    pend.n = 0;
    if (tbl.n) table_flush();
    if (in_code) { Buf o = {0}; bputs(&o, "  "); code_row(&o, "", 0, cols() - 1); bputs(&o, "\n"); commit(o.p); bfree(&o); }
    in_code = 0; blanks = 0;
    flush();
}

static void rows_from(Buf *x, int max) { // the last max rows of x as live rows
    int n = 1;
    for (size_t i = 0; i < x->n; i++) n += x->p[i] == '\n';
    char *s = bstr(x)[0] ? x->p : (char *)"";
    for (int r = 0; s; r++) {
        char *e = strchr(s, '\n');
        if (e) *e = 0;
        if (r >= n - max) lrow(s);
        s = e ? e + 1 : NULL;
    }
}

// "prefill N tok/s · decode N tok/s": the last long prefill, and decoding over the last half second.
static void speeds(Buf *s) {
    char b[24];
    if (pf_rate > 0) bprintf(s, " · prefill %s tok/s", rfmt(b, pf_rate));
    if (dec_rate > 0) bprintf(s, " · decode %s tok/s", rfmt(b, dec_rate));
}

void ui_prefill(int n, double sec) {
    if (!tty) return;
    if (sec > 0) { pf_rate = last_pf_rate = n / sec; dirty = 1; return; }
    char k[32];
    kfmt(k, sizeof k, n);
    Buf r = {0};
    bprintf(&r, ACCENT "%s Prefilling %s tokens…" RESET GREY, spin[(int)(now() * 8) % 10], k);
    if (last_pf_rate > 0) bprintf(&r, " (about %.0fs at %.0f tok/s)", n / last_pf_rate, last_pf_rate);
    Buf f = {0};
    fit(&f, r.p, r.n, cols() - 1);
    lrow(f.p);
    lrow("");
    plan_rows();
    int col;
    box_rows(&(Buf){0}, 0, NULL, 0, 0, 0, 1, &col);
    live_show(Ln - 1, 0);
    flush();
    dirty = 1;
    bfree(&r); bfree(&f);
}

void ui_decode(int n, double sec) {
    if (!tty) return;
    dec_tok += n; dec_s += sec; win_tok += n; win_s += sec;
    if (win_s >= 0.5 || !dec_rate) { if (win_s > 0) dec_rate = win_tok / win_s; if (win_s >= 0.5) win_tok = win_s = 0; }
}

static void turn_draw(double t) {
    int W = cols() - 1, H = lines();
    Buf r = {0}, x = {0};
    if (verbose && tpend.n) {
        bputs(&x, think_rows ? "  " : FAINT "∴ ");
        Buf y = {0};
        bputs(&y, FAINT ITAL);
        clean(&y, tpend.p, tpend.n);
        wrap(&x, y.p, y.n, 2, W, 2);
        bfree(&y);
        rows_from(&x, H / 3);
    }
    size_t ind = 0;
    while (ind < pend.n && pend.p[ind] == ' ') ind++;
    int fence = pend.n - ind >= 3 && !memcmp(pend.p + ind, "```", 3);
    if (pend.n && (in_code || (!fence && pend.p[ind] != '|'))) {
        if (first_line && !at_blank) lrow("");
        x.n = 0;
        render(&x, pend.p, pend.n, first_line ? "⏺ " : "  ", in_code);
        rows_from(&x, H / 2);
    }
    if (Ln) lrow("");
    if (run_call) {
        char d[32];
        if (!Ln && !at_blank) lrow("");
        dfmt(d, sizeof d, t - t_tool);
        bprintf(&r, "%s⏺" RESET " ", ((int)(t * 2.5)) & 1 ? ACCENT : FAINT);
        bputs(&r, bstr(&run_head));
        bprintf(&r, FAINT " %s", d);
        lrow(r.p);
        lrow("");
    }
    if (!verbose && think_mode && thought.n) { // the last words of the reasoning
        Buf y = {0};
        size_t from = thought.n > 600 ? thought.n - 600 : 0;
        while (from < thought.n && (thought.p[from] & 0xc0) == 0x80) from++;
        int sp = 0;
        for (size_t i = from; i < thought.n; i++) {
            int s = isspace((unsigned char)thought.p[i]);
            if (s && !sp) bputs(&y, " ");
            else if (!s) bput(&y, thought.p + i, 1);
            sp = s;
        }
        r.n = 0;
        bputs(&r, FAINT "∴ " ITAL);
        fit_tail(&r, bstr(&y), y.n, W - 4);
        lrow(r.p);
        bfree(&y);
    }
    char verb[48], el[32], tk[32];
    if (agents_now > 1) snprintf(verb, sizeof verb, "Working · %d agents", agents_now);
    else snprintf(verb, sizeof verb, "%s", run_call ? "Running" : !main_turn ? "Working" : think_mode ? "Thinking" : "Writing");
    if (!Ln && !at_blank) lrow("");
    long k = tok_now - tok_start;
    dfmt(el, sizeof el, t - t_start);
    kfmt(tk, sizeof tk, k);
    r.n = 0;
    Buf s = {0};
    bprintf(&s, ACCENT "%s %s…" RESET GREY " (%s · ↓ %s tokens", spin[(int)(t * 8) % 10], verb, el, tk);
    speeds(&s);
    bputs(&s, ")");
    fit(&r, s.p, s.n, W);
    lrow(r.p);
    if (Ln) lrow("");
    plan_rows();
    Buf ta = {0}; // the input box stays under the turn, with what was typed ahead
    clean(&ta, bstr(&typeahead), typeahead.n);
    int col;
    box_rows(&ta, ta.n, NULL, 0, 0, 0, 1, &col);
    bfree(&ta);
    live_show(Ln - 1, 0);
    bfree(&r); bfree(&x); bfree(&s);
}

void ui_tick(long tokens, int used, int max, int agents) {
    if (!tty) return;
    double t = now();
    if (!t_start) t_start = t;
    if (tok_start < 0) { tok_start = tokens; t_first = t; }
    tok_now = tokens; ctx_used = used; agents_now = agents;
    if (max && !S.ctx) S.ctx = max;
    if (!dirty && !resized && t - t_draw < 0.08) return;
    t_draw = t; dirty = 0; resized = 0;
    turn_draw(t);
    flush();
}

int ui_interrupted(void) {
    if (!tty) return 0;
    for (int c; (c = rawbyte(0)) >= 0;) {
        if (c == 3) { if (now() - last_ctrlc < 1) quit_now = 1; last_ctrlc = now(); interrupted = 1; }
        else if (c == 18) { verbose = !verbose; dirty = 1; }
        else if (c == 27) {
            int d = rawbyte(20);
            if (d == -2) interrupted = 1; // Esc alone
            else { bput(&typeahead, "\033", 1); if (d >= 0) { char ch = (char)d; bput(&typeahead, &ch, 1); } }
        } else { char ch = (char)c; bput(&typeahead, &ch, 1); }
    }
    return interrupted;
}

void ui_done(void) {
    if (!tty) { fflush(stdout); return; }
    if (dec_s > 0) last_tps = dec_tok / dec_s;
    run_call = NULL;
    live_clear();
    flush();
}
