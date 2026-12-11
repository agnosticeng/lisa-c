// Markdown answers: inline styles, headings, lists, quotes, rules, fenced code on a background, tables.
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

static void style(Buf *o, const char *base, int bold, int it, int code) {
    bputs(o, RESET); bputs(o, base);
    if (bold) bputs(o, BOLD);
    if (it) bputs(o, ITAL);
    if (code) bputs(o, ICODE);
}

// Inline markdown: **bold**, *italic*, `code`, [links](url).
static void inline_md(Buf *o, const char *s, size_t n, const char *base) {
    int bold = 0, it = 0, code = 0;
    bputs(o, base);
    for (size_t i = 0; i < n; i++) {
        char c = s[i];
        if (c == '`') { code = !code; style(o, base, bold, it, code); continue; }
        if (code) { bput(o, &c, 1); continue; }
        if (c == '*' && i + 1 < n && s[i + 1] == '*') { bold = !bold; i++; style(o, base, bold, it, 0); continue; }
        if (c == '*') {
            int open = !it && i + 1 < n && s[i + 1] != ' ' && (!i || !isalnum((unsigned char)s[i - 1])) && memchr(s + i + 1, '*', n - i - 1);
            int close = it && i && s[i - 1] != ' ';
            if (open || close) { it = !it; style(o, base, bold, it, 0); continue; }
        }
        if (c == '[') {
            const char *rb = memchr(s + i, ']', n - i), *end = NULL;
            if (rb && rb + 1 < s + n && rb[1] == '(') end = memchr(rb, ')', s + n - rb);
            if (end) {
                size_t tl = rb - s - i - 1, ul = end - rb - 2;
                bputs(o, UNDER); bput(o, s + i + 1, tl); style(o, base, bold, it, 0);
                if (ul != tl || memcmp(rb + 2, s + i + 1, ul)) { bputs(o, FAINT " "); bput(o, rb + 2, ul); style(o, base, bold, it, 0); }
                i = end - s;
                continue;
            }
        }
        bput(o, &c, 1);
    }
    bputs(o, RESET);
}

void code_row(Buf *o, const char *s, size_t n, int W) {
    int inner = W - 4;
    Buf t = {0};
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '\t') bputs(&t, "    ");
        else if (s[i] != '\r') bput(&t, s + i, 1);
    }
    bputs(o, CODEBG " ");
    int w = fit(o, bstr(&t), t.n, inner);
    pad(o, inner - w);
    bputs(o, " " RESET);
    bfree(&t);
}

static int is_rule(const char *t, size_t m) {
    int k = 0;
    for (size_t i = 0; i < m; i++) { if (t[i] == t[0]) k++; else if (t[i] != ' ') return 0; }
    return k >= 3 && (t[0] == '-' || t[0] == '*' || t[0] == '_');
}

// One complete markdown line into o as rows separated by "\n", the first one after lead (two columns).
void render(Buf *o, const char *s, size_t n, const char *lead, int code) {
    int W = cols() - 1, col = 2, hang = 2;
    bputs(o, lead);
    if (code) { code_row(o, s, n, W); return; }
    size_t ind = 0;
    while (ind < n && s[ind] == ' ') ind++;
    const char *t = s + ind;
    size_t m = n - ind, k = 0;
    Buf x = {0};
    if (m > 1 && t[0] == '#') {
        while (k < m && t[k] == '#') k++;
        int lvl = (int)k;
        while (k < m && t[k] == ' ') k++;
        inline_md(&x, t + k, m - k, lvl == 1 ? BOLD UNDER ACCENT : lvl == 2 ? BOLD ACCENT : BOLD);
    } else if (is_rule(t, m)) {
        bputs(o, FAINT);
        for (int i = 0; i < W - 2; i++) bputs(o, "─");
        bputs(o, RESET);
        return;
    } else if (m > 1 && (t[0] == '-' || t[0] == '*' || t[0] == '+') && t[1] == ' ') {
        bprintf(o, "%*s" ACCENT "•" RESET " ", (int)ind, "");
        col = hang = 2 + (int)ind + 2;
        inline_md(&x, t + 2, m - 2, "");
    } else if (m > 2 && isdigit((unsigned char)t[0]) && ((k = strspn(t, "0123456789")) < m - 1) && (t[k] == '.' || t[k] == ')') && t[k + 1] == ' ') {
        bprintf(o, "%*s" ACCENT "%.*s" RESET " ", (int)ind, "", (int)k + 1, t);
        col = hang = 2 + (int)ind + (int)k + 2;
        inline_md(&x, t + k + 2, m - k - 2, "");
    } else if (m && t[0] == '>') {
        k = 1 + (m > 1 && t[1] == ' ');
        bputs(o, FAINT "▎" RESET " ");
        col = hang = 4;
        inline_md(&x, t + k, m - k, GREY ITAL);
    } else inline_md(&x, s, n, "");
    wrap(o, bstr(&x), x.n, col, W, hang);
    bfree(&x);
}

static const char *next_lead(void) {
    if (!first_line) return "  ";
    block();
    first_line = 0;
    return "⏺ ";
}
static void flush_blanks(void) { if (blanks) { block(); blanks = 0; } }

// A buffered markdown table, drawn with box characters when it fits the width.
void table_flush(void) {
    enum { MC = 12, MR = 200 };
    char *cell[MR][MC] = {{0}};
    int cw[MC] = {0}, nr = 0, nc = 0, header = 0, W = cols() - 1;
    for (char *l = tbl.p, *e; l && *l && nr < MR; l = e + 1) {
        e = strchr(l, '\n');
        *e = 0;
        char *p = l;
        while (*p == ' ') p++;
        if (*p == '|') p++;
        size_t len = strlen(p);
        while (len && (p[len - 1] == ' ' || p[len - 1] == '|')) len--;
        p[len] = 0;
        if (strspn(p, "-:| ") == len && len) { header = nr == 1; continue; }
        int c = 0;
        for (char *q = p; c < MC; c++) {
            char *bar = strchr(q, '|');
            if (bar) *bar = 0;
            while (*q == ' ') q++;
            size_t ql = strlen(q);
            while (ql && q[ql - 1] == ' ') q[--ql] = 0;
            Buf x = {0};
            inline_md(&x, q, ql, "");
            cell[nr][c] = x.p ? x.p : xstrdup("");
            if (strw(cell[nr][c]) > cw[c]) cw[c] = strw(cell[nr][c]);
            if (!bar) { c++; break; }
            q = bar + 1;
        }
        if (c > nc) nc = c;
        nr++;
    }
    int total = 3;
    for (int c = 0; c < nc; c++) total += cw[c] + 3;
    Buf o = {0};
    const char *lead = next_lead();
    if (total > W || !nc) { // too wide: the rows as they are
        for (int r = 0; r < nr; r++) {
            bputs(&o, r ? "  " : lead);
            for (int c = 0; c < nc; c++) bprintf(&o, "%s%s", c ? FAINT " │ " RESET : "", cell[r][c] ? cell[r][c] : "");
            bputs(&o, "\n");
        }
    } else {
        const char *edge[3][3] = {{"┌", "┬", "┐"}, {"├", "┼", "┤"}, {"└", "┴", "┘"}};
        for (int r = 0; r <= nr; r++) {
            int kind = r == 0 ? 0 : r == nr ? 2 : 1;
            if (r == 0 || r == nr || (r == 1 && header)) {
                bprintf(&o, "%s" FAINT "%s", r ? "  " : lead, edge[kind][0]);
                for (int c = 0; c < nc; c++) {
                    for (int i = 0; i < cw[c] + 2; i++) bputs(&o, "─");
                    bputs(&o, c + 1 < nc ? edge[kind][1] : edge[kind][2]);
                }
                bputs(&o, RESET "\n");
            }
            if (r == nr) break;
            bputs(&o, "  " FAINT "│" RESET);
            for (int c = 0; c < nc; c++) {
                const char *v = cell[r][c] ? cell[r][c] : "";
                bprintf(&o, " %s%s" RESET, r == 0 && header ? BOLD : "", v);
                pad(&o, cw[c] - strw(v));
                bputs(&o, " " FAINT "│" RESET);
            }
            bputs(&o, "\n");
        }
    }
    commit(o.p);
    bfree(&o);
    for (int r = 0; r < nr; r++) for (int c = 0; c < MC; c++) free(cell[r][c]);
    tbl.n = 0;
}

// A complete line of the answer: committed to the scrollback.
void md_commit(const char *s, size_t n) {
    size_t ind = 0;
    while (ind < n && s[ind] == ' ') ind++;
    int fence = n - ind >= 3 && !memcmp(s + ind, "```", 3);
    if (!in_code && !fence && n > ind && s[ind] == '|') {
        if (!tbl.n) flush_blanks();
        bput(&tbl, s, n); bputs(&tbl, "\n");
        return;
    }
    if (tbl.n) table_flush();
    flush_blanks();
    Buf o = {0};
    const char *lead = next_lead();
    int W = cols() - 1;
    if (fence) {
        in_code = !in_code;
        bputs(&o, lead);
        Buf lab = {0};
        if (in_code && n - ind > 3) { bputs(&lab, "\033[38;5;244m"); bput(&lab, s + ind + 3, n - ind - 3); }
        code_row(&o, bstr(&lab), lab.n, W);
        bfree(&lab);
    } else render(&o, s, n, lead, in_code);
    bputs(&o, "\n");
    commit(o.p);
    bfree(&o);
}
