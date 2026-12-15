// The welcome box, /help, the ctrl+r expansion of collapsed content and the ui_pick list.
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

typedef struct { char *title, *text; } Fold;
static Fold folds[48];
static int nfolds;

void fold_add(const char *title, const char *text, size_t n) {
    if (nfolds == 48) { free(folds[0].title); free(folds[0].text); memmove(folds, folds + 1, sizeof *folds * 47); nfolds--; }
    char *t = malloc(n + 1);
    memcpy(t, text, n); t[n] = 0;
    folds[nfolds++] = (Fold){xstrdup(title), t};
}
void folds_clear(void) { for (int i = 0; i < nfolds; i++) { free(folds[i].title); free(folds[i].text); } nfolds = 0; }

void folds_show(void) {
    int W = cols() - 1;
    if (!nfolds) { block(); commit(FAINT "  nothing collapsed to expand yet" RESET "\n"); return; }
    for (int i = 0; i < nfolds; i++) {
        Buf o = {0};
        block();
        bprintf(&o, ACCENT "⏷" RESET " " BOLD "%s" RESET "\n", folds[i].title);
        int k = 0;
        for (const char *l = folds[i].text; l && *l; k++) {
            const char *e = strchr(l, '\n');
            size_t len = e ? (size_t)(e - l) : strlen(l);
            if (k == 400) { bprintf(&o, FAINT "    … more lines not shown" RESET "\n"); break; }
            Buf x = {0};
            bputs(&x, GREY);
            clean(&x, l, len);
            bputs(&o, "    ");
            wrap(&o, bstr(&x), x.n, 4, W, 4);
            bputs(&o, RESET "\n");
            bfree(&x);
            l = e ? e + 1 : NULL;
        }
        commit(o.p);
        bfree(&o);
    }
    block();
}

const char *keys[NKEYS][2] = {
    {"enter", "send"}, {"\\ enter · alt+enter", "new line"}, {"/", "commands"}, {"@", "mention a file"},
    {"↑ ↓", "history"}, {"tab", "complete"}, {"esc · ctrl+c", "interrupt the agent"},
    {"ctrl+r", "expand thinking and output"}, {"ctrl+c twice · ctrl+d", "quit"}, {"ctrl+a e u k w", "edit the line"},
};

static void box_line(Buf *o, const char *s, int bw) { // "│ s … │" in the welcome box
    bputs(o, ACCENT "│" RESET " ");
    int w = fit(o, s, strlen(s), bw - 4);
    bputs(o, RESET);
    pad(o, bw - 4 - w);
    bputs(o, " " ACCENT "│" RESET "\n");
}

// The welcome box, built again at each width: a header fixed at the top of the screen.
static char *b_title, **b_rows;
static void banner(Buf *o, int W) {
    int bw = W - 1;
    Buf r = {0};
    bputs(o, ACCENT);
    rule(o, "╭", "╮", bw);
    bputs(o, RESET "\n");
    bprintf(&r, ACCENT "✻" RESET " Welcome to " BOLD "%s" RESET, b_title);
    box_line(o, r.p, bw);
    box_line(o, GREY ITAL "  /help for help · ? for shortcuts · @ to mention a file", bw);
    if (session_info.model) {
        char ctx[96];
        snprintf(ctx, sizeof ctx, "%dk tokens", session_info.ctx / 1000);
        const char *kv[][2] = {{"model", session_info.model}, {"context", ctx}, {"cwd", session_info.cwd}, {"workspace", session_info.where}};
        for (int i = 0; i < 4; i++) {
            if (!kv[i][1]) continue;
            r.n = 0;
            bprintf(&r, "  " FAINT "%-10s" RESET, kv[i][0]);
            if (i == 2) fit_tail(&r, kv[i][1], strlen(kv[i][1]), bw - 16); // paths keep their end
            else bputs(&r, kv[i][1]);
            box_line(o, r.p, bw);
        }
    } else for (char **p = b_rows; p && *p; p++) { r.n = 0; bprintf(&r, "  " GREY "%s", *p); box_line(o, r.p, bw); }
    bputs(o, ACCENT);
    rule(o, "╰", "╯", bw);
    bputs(o, RESET "\n");
    bfree(&r);
}

void ui_banner(const char *title, const char *const *rows) {
    if (!tty) { printf("%s\n", title); for (; *rows; rows++) printf("  %s\n", *rows); return; }
    ui_clear(); // lisa takes the whole screen: the welcome box on top, the prompt on the last rows
    free(b_title);
    b_title = xstrdup(title);
    int n = 0;
    while (rows[n]) n++;
    b_rows = calloc(n + 1, sizeof *b_rows);
    for (int i = 0; i < n; i++) b_rows[i] = xstrdup(rows[i]);
    header = banner;
    flush();
}

void ui_help(void) {
    if (!tty) return;
    Buf o = {0};
    block();
    bputs(&o, BOLD "  Commands" RESET "\n");
    for (const char *const *c = session_info.commands; c && *c; c++) {
        const char *tab = strchr(*c, '\t');
        int nl = tab ? (int)(tab - *c) : (int)strlen(*c);
        bprintf(&o, "    " ACCENT "%-10.*s" RESET GREY "%s" RESET "\n", nl, *c, tab ? tab + 1 : "");
    }
    bputs(&o, "\n" BOLD "  Shortcuts" RESET "\n");
    for (int i = 0; i < NKEYS; i++) {
        bprintf(&o, "    %s", keys[i][0]);
        pad(&o, 24 - strw(keys[i][0]));
        bprintf(&o, GREY "%s" RESET "\n", keys[i][1]);
    }
    commit(o.p);
    flush();
    bfree(&o);
}

int ui_pick(const char *title, const char *const *items, const char *const *descs, int def) {
    if (!tty) return def;
    int n = 0, sel = def, iw = 0;
    while (items[n]) { if (strw(items[n]) > iw) iw = strw(items[n]); n++; }
    bputs(&O, "\033[?25l");
    for (int redraw = 1;;) {
        if (redraw) {
            int W = cols() - 1;
            Buf r = {0};
            bprintf(&r, ACCENT "?" RESET " " BOLD "%s" RESET, title);
            lrow(r.p);
            for (int i = 0; i < n; i++) {
                r.n = 0;
                bputs(&r, i == sel ? ACCENT "  ❯ " BOLD : "    ");
                int w = fit(&r, items[i], strlen(items[i]), W / 2);
                bputs(&r, RESET);
                if (iw > W / 2) iw = W / 2;
                if (descs && descs[i] && *descs[i]) { pad(&r, iw - w + 3); bputs(&r, i == sel ? GREY : FAINT); fit(&r, descs[i], strlen(descs[i]), W - iw - 8); }
                lrow(r.p);
            }
            r.n = 0;
            bputs(&r, FAINT "  ↑↓ to move · enter to select · esc to quit");
            lrow(r.p);
            live_show(Ln - 1, 0);
            flush();
            bfree(&r);
        }
        redraw = 1;
        int c = getbyte(250);
        if (c == -2) { if (resized) { resized = 0; flush(); } else redraw = 0; continue; }
        if (c < 0 || c == 3 || c == 4) { sel = -1; break; }
        if (c == '\r') break;
        if (c >= '1' && c <= '9' && c - '1' < n) { sel = c - '1'; break; }
        if (c == 'k' || c == 'j') sel = (sel + (c == 'k' ? n - 1 : 1)) % n;
        if (c == 27) {
            int c1 = getbyte(30);
            if (c1 == -2) { sel = -1; break; }
            int c2 = c1 == '[' || c1 == 'O' ? getbyte(100) : 0;
            if (c2 == 'A') sel = (sel + n - 1) % n;
            if (c2 == 'B') sel = (sel + 1) % n;
        }
    }
    live_clear();
    Buf o = {0};
    if (sel >= 0) bprintf(&o, OK "✔" RESET " " BOLD "%s" RESET " " GREY "%s" RESET "\n", title, items[sel]);
    commit(o.p ? o.p : "");
    bputs(&O, "\033[?25h");
    flush();
    bfree(&o);
    return sel;
}
