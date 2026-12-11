// The input box: a line editor with history, multi-line input, paste, / and @ completion popups, a status line.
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

static char **hist;
static int nhist;

static void insert(Buf *b, size_t *cur, const char *s, size_t n) {
    bput(b, s, n); // grow
    memmove(b->p + *cur + n, b->p + *cur, b->n - n - *cur);
    memcpy(b->p + *cur, s, n);
    b->p[b->n] = 0;
    *cur += n;
}
static void erase(Buf *b, size_t from, size_t to, size_t *cur) {
    memmove(b->p + from, b->p + to, b->n - to);
    b->n -= to - from;
    b->p[b->n] = 0;
    *cur = from;
}
static size_t prev_char(const Buf *b, size_t i) { while (i > 0 && (b->p[--i] & 0xc0) == 0x80) {} return i; }
static size_t next_char(const Buf *b, size_t i) { if (i < b->n) i++; while (i < b->n && (b->p[i] & 0xc0) == 0x80) i++; return i; }
static size_t line_start(const Buf *b, size_t i) { while (i && b->p[i - 1] != '\n') i--; return i; }
static size_t line_end(const Buf *b, size_t i) { while (i < b->n && b->p[i] != '\n') i++; return i; }
static size_t word_left(const Buf *b, size_t i) {
    while (i && !isalnum((unsigned char)b->p[i - 1]) && !(b->p[i - 1] & 0x80)) i--;
    while (i && (isalnum((unsigned char)b->p[i - 1]) || (b->p[i - 1] & 0x80))) i--;
    return i;
}
static size_t word_right(const Buf *b, size_t i) {
    while (i < b->n && !isalnum((unsigned char)b->p[i]) && !(b->p[i] & 0x80)) i++;
    while (i < b->n && (isalnum((unsigned char)b->p[i]) || (b->p[i] & 0x80))) i++;
    return i;
}
// The cursor one line up or down at the same column; 0 when there is no such line.
static int vmove(const Buf *b, size_t *cur, int dir) {
    size_t ls = line_start(b, *cur), col = 0, t;
    for (size_t i = ls; i < *cur; i = next_char(b, i)) col++;
    if (dir < 0) { if (!ls) return 0; t = line_start(b, ls - 1); }
    else { size_t le = line_end(b, *cur); if (le == b->n) return 0; t = le + 1; }
    for (size_t e = line_end(b, t); col && t < e; col--) t = next_char(b, t);
    *cur = t;
    return 1;
}

static int ch_w(const char *s, size_t n, int *len) { // a character's columns in the input box (tabs: 4)
    if (*s == '\t') { *len = 1; return 4; }
    return cp_w(u8dec(s, n, len));
}

// Rows of at most tw columns: starts[r] is where row r begins; the cursor's row and column.
static int layout(const Buf *b, size_t cur, int tw, size_t *starts, int max, int *crow, int *ccol) {
    int r = 0, col = 0;
    starts[0] = 0;
    *crow = 0; *ccol = 0;
    for (size_t i = 0;;) {
        if (i == cur) { *crow = r; *ccol = col; }
        if (i >= b->n) break;
        if (b->p[i] == '\n') { if (r + 1 < max) starts[++r] = i + 1; col = 0; i++; continue; }
        int l, w = ch_w(b->p + i, b->n - i, &l);
        if (col + w > tw && r + 1 < max) { starts[++r] = i; col = 0; }
        col += w; i += l;
    }
    return r + 1;
}

// A completion popup: slash commands, or paths after @.
static int by_name(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

static void popup(const Buf *b, size_t cur, Pop *p) {
    p->n = p->kind = 0;
    if (!b->n) return;
    if (b->p[0] == '/' && !memchr(b->p, ' ', b->n) && !memchr(b->p, '\n', b->n)) {
        p->kind = 1;
        for (const char *const *c = S.commands; c && *c && p->n < 8; c++) {
            const char *tab = strchr(*c, '\t');
            size_t nl = tab ? (size_t)(tab - *c) : strlen(*c);
            if (nl < b->n || strncmp(*c, b->p, b->n)) continue;
            snprintf(p->item[p->n], sizeof p->item[0], "%.*s", (int)nl, *c);
            snprintf(p->desc[p->n++], sizeof p->desc[0], "%s", tab ? tab + 1 : "");
        }
        return;
    }
    size_t s = cur;
    while (s && b->p[s - 1] != ' ' && b->p[s - 1] != '\n') s--;
    if (s == cur || b->p[s] != '@' || !S.wd) return;
    char pre[512];
    snprintf(pre, sizeof pre, "%.*s", (int)(cur - s - 1), b->p + s + 1);
    char *slash = strrchr(pre, '/'), dir[1024], base[512];
    snprintf(base, sizeof base, "%s", slash ? slash + 1 : pre);
    if (slash) slash[1] = 0; else pre[0] = 0;
    snprintf(dir, sizeof dir, "%s/%s", S.wd, pre);
    DIR *d = opendir(dir);
    if (!d) return;
    char *names[256];
    int nn = 0;
    for (struct dirent *e; (e = readdir(d)) && nn < 256;) {
        if (strncmp(e->d_name, base, strlen(base)) || !strcmp(e->d_name, ".") || !strcmp(e->d_name, "..") ||
            !strcmp(e->d_name, ".git") || (e->d_name[0] == '.' && base[0] != '.'))
            continue;
        names[nn++] = xstrdup(e->d_name);
    }
    closedir(d);
    qsort(names, nn, sizeof *names, by_name);
    for (int i = 0; i < nn; i++) {
        if (p->n < 8) {
            char full[2048];
            struct stat st;
            snprintf(full, sizeof full, "%s%s", dir, names[i]);
            int isdir = !stat(full, &st) && S_ISDIR(st.st_mode);
            snprintf(p->item[p->n], sizeof p->item[0], "%s%s%s", pre, names[i], isdir ? "/" : "");
            snprintf(p->desc[p->n++], sizeof p->desc[0], "%s", isdir ? "directory" : "");
        }
        free(names[i]);
    }
    p->kind = 2;
    p->from = s;
}

static void complete(Buf *b, size_t *cur, const Pop *p, int sel) {
    const char *it = p->item[sel];
    size_t l = strlen(it);
    if (p->kind == 1) { b->n = 0; bputs(b, it); *cur = b->n; return; }
    erase(b, p->from + 1, *cur, cur);
    insert(b, cur, it, l);
    if (l && it[l - 1] != '/') insert(b, cur, " ", 1);
}

static void status_row(Buf *r, int W, int armed, int help, int running) {
    Buf right = {0};
    bprintf(&right, GREY "%s", S.mode ? S.mode : "classic");
    int max = S.ctx ? S.ctx : 0;
    if (max && ctx_used) bprintf(&right, FAINT " · " GREY "ctx %d%% (%.1fk/%dk)", (int)((long)ctx_used * 100 / max), ctx_used / 1000.0, max / 1000);
    else if (max) bprintf(&right, FAINT " · " GREY "%dk context", max / 1000);
    char rb[24];
    if (last_pf_rate > 0) bprintf(&right, FAINT " · " GREY "prefill %s tok/s", rfmt(rb, last_pf_rate));
    if (last_tps > 0) bprintf(&right, FAINT " · " GREY "decode %s tok/s", rfmt(rb, last_tps));
    if (verbose) bputs(&right, FAINT " · " ACCENT "verbose");
    const char *left = armed ? ACCENT "Press Ctrl-C again to exit" : running ? FAINT "esc to interrupt · ctrl+r verbose"
                     : help ? "" : FAINT "? for shortcuts";
    int lw = strw(left), rw = strw(right.p);
    bputs(r, "  ");
    bputs(r, left);
    bputs(r, RESET);
    if (2 + lw + 2 + rw + 1 <= W) { pad(r, W - 1 - lw - rw - 2); bputs(r, right.p); }
    bfree(&right);
}

// The input box with its status line and popup, composed as live rows after those already composed; the cursor's
// row among all the live rows, and its column. running: during a turn (typed-ahead text, no popup).
static char *hint; // what the next prompt asks for, in place of the usual placeholder

void ui_hint(const char *text) {
    if (!tty) { printf("  %s\n", text); fflush(stdout); return; }
    free(hint);
    hint = text ? xstrdup(text) : NULL;
}

int box_rows(const Buf *b, size_t cur, const Pop *pop, int sel, int help, int armed, int running, int *col) {
    enum { VIS = 12, MAXR = 1024 };
    int W = cols() - 1, tw = W - 6, crow, ccol;
    static size_t st[MAXR];
    int nr = layout(b, cur, tw, st, MAXR, &crow, &ccol), base = Ln;
    int top = crow >= VIS ? crow - VIS + 1 : 0, end = top + VIS < nr ? top + VIS : nr;
    Buf r = {0};
    bputs(&r, FAINT); rule(&r, "╭", "╮", W); lrow(r.p);
    for (int i = top; i < end; i++) {
        r.n = 0;
        bputs(&r, FAINT "│" RESET " ");
        bputs(&r, i == 0 ? ACCENT BOLD "❯" RESET " " : "  ");
        int w = 0;
        if (!b->n) {
            const char *ph = running ? "Type ahead: it is sent when lisa finishes"
                             : hint ? hint : "Try \"explain this project\" · / for commands · @ for files";
            bputs(&r, hint && !running ? ACCENT : FAINT); w = fit(&r, ph, strlen(ph), tw); bputs(&r, RESET);
        } else {
            size_t e = i + 1 < nr ? st[i + 1] : b->n;
            if (e > st[i] && b->p[e - 1] == '\n') e--;
            for (size_t k = st[i]; k < e;) {
                int l, cw = ch_w(b->p + k, e - k, &l);
                if (b->p[k] == '\t') bputs(&r, "    "); else bput(&r, b->p + k, l);
                w += cw; k += l;
            }
        }
        pad(&r, tw - w);
        bputs(&r, " " FAINT "│");
        lrow(r.p);
    }
    r.n = 0; bputs(&r, FAINT); rule(&r, "╰", "╯", W); lrow(r.p);
    r.n = 0; status_row(&r, W, armed, help, running); lrow(r.p);
    if (help) {
        int two = W >= 84, half = (NKEYS + 1) / 2;
        for (int i = 0; i < (two ? half : NKEYS); i++) {
            r.n = 0;
            for (int k = i; k < NKEYS && (k == i || k == i + half); k += half) {
                bprintf(&r, "  %s", keys[k][0]);
                pad(&r, 24 - strw(keys[k][0]));
                bprintf(&r, GREY "%-18s" RESET, keys[k][1]);
                if (!two) break;
            }
            lrow(r.p);
        }
    }
    int iw = 0;
    for (int i = 0; pop && i < pop->n; i++) if (strw(pop->item[i]) > iw) iw = strw(pop->item[i]);
    if (iw > 40) iw = 40;
    for (int i = 0; pop && i < pop->n; i++) {
        r.n = 0;
        bputs(&r, i == sel ? ACCENT "  ❯ " BOLD : "    ");
        int w = fit(&r, pop->item[i], strlen(pop->item[i]), iw);
        bputs(&r, RESET);
        pad(&r, iw - w + 3);
        bputs(&r, GREY);
        fit(&r, pop->desc[i], strlen(pop->desc[i]), W - iw - 8 > 4 ? W - iw - 8 : 4);
        lrow(r.p);
    }
    bfree(&r);
    *col = 4 + ccol;
    return base + 1 + crow - top;
}
static void box(const Buf *b, size_t cur, const Pop *pop, int sel, int help, int armed) {
    int col, row = box_rows(b, cur, pop, sel, help, armed, 0, &col);
    live_show(row, col);
}

// The submitted message, in the scrollback.
static void echo(const Buf *b) {
    Buf o = {0}, x = {0};
    int W = cols() - 1;
    block();
    for (const char *l = b->p; l;) {
        const char *e = strchr(l, '\n');
        size_t len = e ? (size_t)(e - l) : strlen(l);
        x.n = 0;
        clean(&x, l, len);
        bputs(&o, l == b->p ? FAINT "❯" RESET " " : "  ");
        wrap(&o, bstr(&x), x.n, 2, W, 2);
        bputs(&o, "\n");
        l = e ? e + 1 : NULL;
    }
    commit(o.p);
    bfree(&o); bfree(&x);
}

char *ui_read(void) {
    interrupted = 0;
    if (!tty) {
        static char line[1 << 16];
        printf("\n> "); fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) return NULL;
        size_t l = strlen(line);
        if (l && line[l - 1] == '\n') line[--l] = 0;
        return xstrdup(line);
    }
    if (quit_now) { quit_now = 0; return NULL; }
    live_clear();
    block();
    bputs(&O, "\033[?25h");
    Buf b = {0}, draft = {0};
    bput(&b, "", 0);
    size_t cur = 0;
    int h = nhist, sel = 0, help = 0, nopop = 0, redraw = 1, last_kind = 0;
    double armed = now() - last_ctrlc < 2 ? last_ctrlc : 0; // a Ctrl-C that just interrupted a turn arms the exit
    Pop pop = {0};
    for (;;) {
        if (redraw) {
            if (armed && now() - armed >= 2) armed = 0;
            if (nopop) pop.n = 0; else popup(&b, cur, &pop);
            if (pop.kind != last_kind || sel >= pop.n) sel = 0;
            last_kind = pop.kind;
            if (!more_input()) { box(&b, cur, &pop, sel, help, armed != 0); flush(); }
        }
        redraw = 1;
        int c = getbyte(250);
        if (c == -2) { if (resized) { resized = 0; flush(); } else if (!armed) redraw = 0; continue; }
        if (c < 0) goto eof;
        if (c != 3) armed = 0;
        if (c != '?') help = 0;
        if (c != 27 && c != 9 && c != '\r') nopop = 0;
        if (c == '\r') {
            if (pop.n) {
                if (pop.kind == 2) { complete(&b, &cur, &pop, sel); continue; }
                if (strcmp(b.p, pop.item[sel])) complete(&b, &cur, &pop, sel);
                break;
            }
            if (cur == b.n && b.n && b.p[b.n - 1] == '\\') { erase(&b, cur - 1, cur, &cur); insert(&b, &cur, "\n", 1); }
            else break;
        } else if (c == '\n') insert(&b, &cur, "\n", 1);
        else if (c == 127 || c == 8) { if (cur) erase(&b, prev_char(&b, cur), cur, &cur); }
        else if (c == 1) cur = line_start(&b, cur);
        else if (c == 5) cur = line_end(&b, cur);
        else if (c == 21) erase(&b, line_start(&b, cur), cur, &cur);
        else if (c == 11) { size_t k = cur; erase(&b, cur, line_end(&b, cur), &k); }
        else if (c == 23) erase(&b, word_left(&b, cur), cur, &cur);
        else if (c == 18) folds_show();
        else if (c == 12) { /* redraw */ }
        else if (c == 4) { if (!b.n) goto eof; if (cur < b.n) { size_t k = cur; erase(&b, cur, next_char(&b, cur), &k); } }
        else if (c == 3) {
            if (b.n) { b.n = 0; b.p[0] = 0; cur = 0; }
            else if (armed) goto eof;
            else armed = now();
        } else if (c == '\t') { if (pop.n) complete(&b, &cur, &pop, sel); else insert(&b, &cur, "\t", 1); }
        else if (c == '?' && !b.n) help = !help;
        else if (c == 27) {
            int c1 = getbyte(30);
            if (c1 == -2) { if (pop.n) nopop = 1; continue; } // Esc alone closes the popup
            if (c1 == '\r') insert(&b, &cur, "\n", 1); // Alt-Enter
            else if (c1 == 'b') cur = word_left(&b, cur);
            else if (c1 == 'f') cur = word_right(&b, cur);
            else if (c1 == 127) erase(&b, word_left(&b, cur), cur, &cur);
            else if (c1 == '[' || c1 == 'O') {
                int prm[4] = {0}, np = 0, c2;
                while ((c2 = getbyte(100)) >= 0 && ((c2 >= '0' && c2 <= '9') || c2 == ';')) {
                    if (c2 == ';') { if (np < 3) np++; } else prm[np] = prm[np] * 10 + c2 - '0';
                }
                int up = c2 == 'A', mod = prm[1] == 5 || prm[1] == 3;
                if ((c2 == 'A' || c2 == 'B') && pop.n) sel = (sel + (up ? pop.n - 1 : 1)) % pop.n;
                else if (c2 == 'A' || c2 == 'B') {
                    if (vmove(&b, &cur, up ? -1 : 1)) continue;
                    if (up && h > 0) { if (h == nhist) { draft.n = 0; bputs(&draft, b.p); } h--; b.n = 0; bputs(&b, hist[h]); cur = b.n; }
                    else if (!up && h < nhist) { h++; b.n = 0; bputs(&b, h < nhist ? hist[h] : bstr(&draft)); cur = b.n; }
                } else if (c2 == 'C') cur = mod ? word_right(&b, cur) : next_char(&b, cur);
                else if (c2 == 'D') cur = mod ? word_left(&b, cur) : prev_char(&b, cur);
                else if (c2 == 'H' || (c2 == '~' && (prm[0] == 1 || prm[0] == 7))) cur = line_start(&b, cur);
                else if (c2 == 'F' || (c2 == '~' && (prm[0] == 4 || prm[0] == 8))) cur = line_end(&b, cur);
                else if (c2 == '~' && prm[0] == 3 && cur < b.n) { size_t k = cur; erase(&b, cur, next_char(&b, cur), &k); }
                else if (c2 == 'u' && prm[0] == 13) insert(&b, &cur, "\n", 1); // Shift-Enter (kitty protocol)
                else if (c2 == '~' && prm[0] == 200) { // bracketed paste: insert until ESC [201~
                    Buf p = {0};
                    for (int d; (d = getbyte(-1)) >= 0;) {
                        bput(&p, d == '\r' ? "\n" : (char[]){(char)d}, 1);
                        if (p.n >= 6 && !memcmp(p.p + p.n - 6, "\033[201~", 6)) { p.n -= 6; break; }
                    }
                    insert(&b, &cur, bstr(&p), p.n);
                    bfree(&p);
                }
            }
        } else if (c >= 32) { // a character, read whole so that the box never shows half of one
            char ch[4] = {(char)c};
            int l = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 1, k = 1;
            for (int d; k < l && (d = getbyte(50)) >= 0; k++) ch[k] = (char)d;
            insert(&b, &cur, ch, k);
        }
    }
    live_clear();
    if (b.n) {
        echo(&b);
        hist = realloc(hist, sizeof *hist * (nhist + 1));
        hist[nhist++] = xstrdup(b.p);
        folds_clear();
    }
    bputs(&O, "\033[?25l");
    scroll_end(); // what was sent is shown
    free(hint);
    hint = NULL;
    flush();
    bfree(&draft);
    t_start = now(); tok_start = -1;
    dec_tok = dec_s = win_tok = win_s = dec_rate = pf_rate = 0;
    return b.p ? b.p : xstrdup("");
eof:
    live_clear();
    flush();
    bfree(&b); bfree(&draft);
    return NULL;
}
