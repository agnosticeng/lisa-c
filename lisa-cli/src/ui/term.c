// Terminal setup, the screen and raw input. On a terminal lisa runs on the alternate screen and draws all of it: the
// transcript (everything commit wrote) fills the rows above the live rows (spinner, checklist, input box, status),
// and scrolls on its own with the mouse wheel, PgUp/PgDn and shift+up/down. Frames only rewrite the rows that changed.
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

int tty;
int interrupted;
int verbose;
int dirty;
int quit_now;
int in_code;
int first_line;
int blanks;
int at_blank = 1;
int ctx_used;
volatile sig_atomic_t resized;
static struct termios orig;
Buf O;
Buf typeahead;
Buf tbl;
double t_start;
double t_tool;
double last_ctrlc;
double last_tps;
long tok_start = -1;
UiSetup session_info;
const Call *run_call;
Buf run_head;
double pf_rate;
double dec_tok;
double dec_s;
double win_tok;
double win_s;
double dec_rate;
double last_pf_rate;

int cols(void) { struct winsize w; return !ioctl(1, TIOCGWINSZ, &w) && w.ws_col > 20 ? w.ws_col : 80; }
int lines(void) { struct winsize w; return !ioctl(1, TIOCGWINSZ, &w) && w.ws_row > 5 ? w.ws_row : 24; }

static void paint(void);
void (*header)(Buf *o, int W); // fixed rows at the top of the screen (the welcome box), or NULL
static int need; // the screen must be drawn again
void flush(void) {
    if (tty && need) paint();
    if (O.n) fwrite(O.p, 1, O.n, stdout);
    O.n = 0;
    fflush(stdout);
}

#define SCREEN_ON "\033[?1049h\033[?1002h\033[?1006h\033[?2004h"  // alternate screen, mouse (wheel, drag), paste
#define SCREEN_OFF "\033[?2004l\033[?1006l\033[?1002l\033[0m\033[?25h\033[?1049l"

// While the screen is up, stderr (warnings, a child's error, die()) goes to a hidden file: a stray line would
// scroll the screen under the painter. restore() puts it back and replays what was written.
static int err_fd = -1, err_tmp = -1;
static void err_capture(void) {
    char path[] = "/tmp/lisa-stderr-XXXXXX";
    if ((err_tmp = mkstemp(path)) < 0) return;
    unlink(path);
    fflush(stderr);
    err_fd = dup(2);
    dup2(err_tmp, 2);
}
static void err_release(int replay) {
    if (err_fd < 0) return;
    fflush(stderr);
    dup2(err_fd, 2);
    close(err_fd); err_fd = -1;
    char b[4096];
    ssize_t n;
    if (replay && lseek(err_tmp, 0, SEEK_SET) == 0)
        while ((n = read(err_tmp, b, sizeof b)) > 0) if (write(2, b, n) < 0) break;
    close(err_tmp); err_tmp = -1;
}

static void restore(void) {
    if (!tty) return;
    flush();
    printf(SCREEN_OFF);
    fflush(stdout);
    tcsetattr(0, TCSAFLUSH, &orig);
    err_release(1);
}
static void cbreak(void) {
    struct termios t = orig;
    t.c_lflag &= ~(ICANON | ECHO | ISIG | IEXTEN);
    t.c_iflag &= ~(IXON | ICRNL);
    t.c_cc[VMIN] = 1; t.c_cc[VTIME] = 0;
    tcsetattr(0, TCSAFLUSH, &t);
}
static void on_winch(int sig) { (void)sig; resized = 1; }

// A fatal or terminating signal: give the terminal back (async-signal-safe calls only), then die of the signal.
static void on_fatal(int sig) {
    static const char seq[] = SCREEN_OFF;
    if (write(1, seq, sizeof seq - 1) < 0) {}
    tcsetattr(0, TCSANOW, &orig);
    if (err_fd >= 0) dup2(err_fd, 2);
    signal(sig, SIG_DFL);
    raise(sig);
}

static int inited, at_exit;
void ui_init(void) {
    if (inited > 0) return;
    inited = 1;
    tty = isatty(0) && isatty(1);
    if (!tty) return;
    tcgetattr(0, &orig);
    if (!at_exit++) atexit(restore);
    cbreak();
    setvbuf(stdout, NULL, _IOFBF, 1 << 16); // each frame goes out in one write
    struct sigaction sa = {0};
    sa.sa_handler = on_winch;
    sa.sa_flags = SA_RESTART; // other reads (commands' pipes) must not see EINTR
    sigaction(SIGWINCH, &sa, NULL);
    int fatal[] = {SIGINT, SIGTERM, SIGHUP, SIGQUIT, SIGSEGV, SIGBUS, SIGABRT, SIGFPE, SIGILL};
    for (size_t i = 0; i < sizeof fatal / sizeof *fatal; i++) signal(fatal[i], on_fatal);
    printf(SCREEN_ON "\033[2J");
    fflush(stdout);
    err_capture();
    need = 1;
}
int ui_tty(void) { return tty; }
void ui_end(void) { restore(); tty = 0; inited = 0; } // back to the terminal's own screen; ui_init may start again

static char *dup0(const char *s) { return s ? xstrdup(s) : NULL; }
void ui_setup(const UiSetup *s) {
    session_info = *s;
    session_info.model = dup0(s->model); session_info.cwd = dup0(s->cwd); session_info.where = dup0(s->where); session_info.wd = dup0(s->wd);
}

// The transcript: lines (with escapes), the last one open until a newline ends it; and the screen rows each takes
// at the width they were counted for.
static char **tl;
static int *trows, tn, tcap, tw, topen, total, scroll_up;

// Calls fn for each character of s with its column width, and for each escape sequence with width -1.
#define EACH(s, body)                                                                                          \
    for (size_t i_ = 0, n_ = strlen(s); i_ < n_;) {                                                            \
        size_t e_ = esc_len(s + i_, n_ - i_), len_ = e_;                                                       \
        int w_ = -1;                                                                                           \
        if (!e_) { int l_; w_ = cp_w(u8dec(s + i_, n_ - i_, &l_)); len_ = l_; if (w_ < 0) w_ = 0; }            \
        const char *p_ = s + i_;                                                                               \
        (void)p_;                                                                                              \
        body;                                                                                                  \
        i_ += len_;                                                                                            \
    }

static int line_rows(const char *s, int W) {
    int rows = 1, col = 0;
    EACH(s, { if (w_ >= 0) { if (col + w_ > W) { rows++; col = 0; } col += w_; } });
    return rows;
}

// Screen row k of line s at width W, starting with the styles in effect there.
static void line_row(Buf *o, const char *s, int W, int k) {
    Buf st = {0};
    int row = 0, col = 0;
    EACH(s, {
        if (w_ < 0) {
            if (row == k) bput(o, p_, len_);
            else if (!strncmp(p_, "\033[0m", 4) || !strncmp(p_, "\033[m", 3)) st.n = 0;
            else if (p_[len_ - 1] == 'm') bput(&st, p_, len_);
        } else {
            if (col + w_ > W) { row++; col = 0; if (row > k) break; if (row == k) bput(o, st.p, st.n); }
            if (row == k) bput(o, p_, len_);
            col += w_;
        }
    });
    bfree(&st);
}

static void recount(int W) {
    total = 0;
    for (int i = 0; i < tn; i++) total += trows[i] = line_rows(tl[i], W);
    tw = W;
}

static void tadd(const char *s, size_t n) { // text without newlines, onto the open line
    if (!topen) {
        if (tn == tcap) { tcap = tcap ? tcap * 2 : 256; tl = realloc(tl, tcap * sizeof *tl); trows = realloc(trows, tcap * sizeof *trows); }
        tl[tn] = xstrdup(""); trows[tn] = 1; tn++; total++; topen = 1;
    }
    size_t m = strlen(tl[tn - 1]);
    tl[tn - 1] = realloc(tl[tn - 1], m + n + 1);
    memcpy(tl[tn - 1] + m, s, n);
    tl[tn - 1][m + n] = 0;
    int r = line_rows(tl[tn - 1], tw ? tw : cols());
    total += r - trows[tn - 1];
    if (scroll_up) scroll_up += r - trows[tn - 1]; // a reader scrolled up keeps their place
    trows[tn - 1] = r;
}

void ui_clear(void) {
    if (!tty) return;
    for (int i = 0; i < tn; i++) free(tl[i]);
    tn = total = topen = scroll_up = 0;
    header = NULL;
    at_blank = 1;
    need = 1;
}

enum { MAXROWS = 512, MAXH = 512 };
static Buf L;                                     // the live rows being composed
int Ln;                                           // rows composed so far
long commits;                                     // writes to the transcript so far
static Buf S_rows;                                // the live rows shown, separated by '\n'
static int S_n, S_row, S_col;                     // their count and the cursor in them (row -1: no cursor)
static Buf F[MAXH];                               // the rows on the screen
static int FH, FW;

void lrow(const char *s) {
    if (Ln >= MAXROWS) return;
    if (Ln) bputs(&L, "\n");
    bputs(&L, s);
    bputs(&L, RESET);
    Ln++;
}

// The live rows go; on the session screen the input box and status line stay (lisa is working: type ahead).
void live_clear(void) {
    if (S_n) { S_n = 0; S_rows.n = 0; need = 1; }
    if (!header || Ln) return;
    int col;
    lrow("");
    box_rows(&(Buf){0}, 0, NULL, 0, 0, 0, 1, &col);
    live_show(-1, 0);
}

// Show the composed live rows at the bottom of the screen, the cursor at (row, col) in them.
void live_show(int row, int col) {
    S_rows.n = 0;
    bput(&S_rows, L.p, L.n);
    bputs(&S_rows, "");
    S_n = Ln; S_row = row; S_col = col;
    L.n = 0; Ln = 0;
    need = 1;
}

// Add s to the transcript, above the live rows.
void commit(const char *s) {
    for (const char *p = s; *p;) {
        const char *e = strchr(p, '\n');
        size_t n = e ? (size_t)(e - p) : strlen(p);
        if (n || !topen) tadd(p, n);
        if (!e) break;
        topen = 0;
        p = e + 1;
    }
    size_t n = strlen(s);
    if (n) at_blank = !strcmp(s, "\n") || (n >= 2 && !strcmp(s + n - 2, "\n\n"));
    dirty = 1;
    need = 1;
    commits++;
}
void block(void) { if (!at_blank) commit("\n"); } // blocks are separated by one blank line

void scroll_end(void) { if (scroll_up) { scroll_up = 0; need = 1; } }
// Mouse selection: the terminal gives lisa the mouse (for the wheel), so lisa selects itself: drag to highlight,
// release to copy (pbcopy, wl-copy or xclip, and OSC 52 for terminals over ssh). Screen coordinates, 0-based; sel_on: shown.
static int sel_on, sel_y0, sel_x0, sel_y1, sel_x1;
static const char *toast;

static void sel_clear(void) { if (sel_on || toast) { sel_on = 0; toast = NULL; need = 1; } }

// Row s with columns [c0, c1) on the selection background.
#define SELBG "\033[48;5;24m"
static void highlight(Buf *o, const char *s, int c0, int c1) {
    int col = 0, on = 0;
    EACH(s, {
        if (w_ >= 0) {
            if (!on && col >= c0 && col < c1) { bputs(o, SELBG); on = 1; }
            if (on && col >= c1) { bputs(o, "\033[49m"); on = 0; }
            col += w_;
        }
        bput(o, p_, len_);
        if (w_ < 0 && on) bputs(o, SELBG); // a style change inside keeps the selection
    });
    if (on) bputs(o, "\033[49m");
}

static void sel_span(int y, int *c0, int *c1) { // the selected columns of screen row y
    int y0 = sel_y0, x0 = sel_x0, y1 = sel_y1, x1 = sel_x1;
    if (y0 > y1 || (y0 == y1 && x0 > x1)) { int a = y0, b = x0; y0 = y1; x0 = x1; y1 = a; x1 = b; }
    *c0 = *c1 = 0;
    if (sel_on != 1 || y < y0 || y > y1) return;
    *c0 = y == y0 ? x0 : 0;
    *c1 = y == y1 ? x1 + 1 : 4096;
}

static void sel_copy(void) {
    Buf txt = {0};
    for (int y = 0; y < FH; y++) {
        int c0, c1;
        sel_span(y, &c0, &c1);
        if (c0 >= c1) continue;
        Buf row = {0};
        int col = 0;
        EACH(bstr(&F[y]), { if (w_ >= 0) { if (col >= c0 && col < c1) bput(&row, p_, len_); col += w_; } });
        while (row.n && row.p[row.n - 1] == ' ') row.n--;
        if (txt.n) bputs(&txt, "\n");
        bput(&txt, row.p, row.n);
        bfree(&row);
    }
    if (txt.n) {
#ifdef __linux__
        FILE *p = popen("{ if [ -n \"$WAYLAND_DISPLAY\" ] && command -v wl-copy; then wl-copy; elif [ -n \"$DISPLAY\" ] && command -v xclip; then xclip -selection clipboard; else cat; fi; } >/dev/null 2>&1", "w");
#else
        FILE *p = popen("LANG=en_US.UTF-8 pbcopy", "w");
#endif
        if (p) { fwrite(txt.p, 1, txt.n, p); pclose(p); }
        static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        bputs(&O, "\033]52;c;");
        for (size_t i = 0; i < txt.n; i += 3) {
            unsigned v = (unsigned char)txt.p[i] << 16 | (i + 1 < txt.n ? (unsigned char)txt.p[i + 1] << 8 : 0) |
                         (i + 2 < txt.n ? (unsigned char)txt.p[i + 2] : 0);
            char q[4] = {b64[v >> 18 & 63], b64[v >> 12 & 63], i + 1 < txt.n ? b64[v >> 6 & 63] : '=', i + 2 < txt.n ? b64[v & 63] : '='};
            bput(&O, q, 4);
        }
        bputs(&O, "\a");
        toast = "copied to the clipboard";
    }
    bfree(&txt);
    need = 1;
}

static void scroll_by(int n) { sel_clear(); scroll_up += n; if (scroll_up < 0) scroll_up = 0; need = 1; }

// Draw the screen: the transcript's last rows (or the ones scrolled to) above the live rows.
static void paint(void) {
    need = 0;
    int H = lines(), W = cols();
    if (H > MAXH) H = MAXH;
    if (W != tw) recount(W);
    if (H != FH || W != FW) { for (int i = 0; i < MAXH; i++) F[i].n = 0; bputs(&O, "\033[2J"); FH = H; FW = W; }
    char *live[MAXH];
    int nl = 0;
    for (char *p = S_rows.p; p && nl < S_n && nl < H; nl++) { live[nl] = p; p = strchr(p, '\n'); if (p) *p++ = 0; }
    static Buf hb;
    char *head[64];
    int nh = 0;
    hb.n = 0;
    if (header) {
        header(&hb, W);
        bputs(&hb, "");
        for (char *p = hb.p; p && *p && nh < 63; nh++) { head[nh] = p; p = strchr(p, '\n'); if (p) *p++ = 0; }
        head[nh++] = ""; // a blank row under it
        if (H - nl - nh < 6) nh = 0; // too short a screen: the conversation first
    }
    int vh = H - nl - nh, max = total - vh > 0 ? total - vh : 0;
    if (!header && total < vh) vh = total; // no header (the launcher): the live rows follow the text
    if (scroll_up > max) scroll_up = max;
    int top = total - vh - scroll_up; // transcript row on the first screen row
    if (top < 0) top = 0;
    int li = 0, lr = 0; // the line and its row at `top`
    for (int g = 0; li < tn; li++) {
        if (g + trows[li] > top) { lr = top - g; break; }
        g += trows[li];
    }
    Buf r = {0};
    bputs(&O, "\033[?2026h"); // one frame (terminals that synchronize output)
    for (int y = 0; y < H; y++) {
        r.n = 0;
        if (y < nh) bputs(&r, head[y]);
        else if (y < nh + vh) {
            if (scroll_up && y == nh + vh - 1) {
                char m[96];
                snprintf(m, sizeof m, FAINT "  ↓ %d more line%s · scroll or PgDn to go back" RESET, scroll_up, scroll_up == 1 ? "" : "s");
                bputs(&r, m);
            } else if (li < tn) {
                line_row(&r, tl[li], W, lr);
                if (++lr >= trows[li]) { li++; lr = 0; }
            }
        } else if (y - nh - vh < nl) bputs(&r, live[y - nh - vh]);
        bputs(&r, RESET);
        if (toast && y == nh + vh - 1) { r.n = 0; bprintf(&r, OK "  ✔ %s" RESET, toast); }
        int c0, c1;
        sel_span(y, &c0, &c1);
        if (c0 < c1) { Buf h = {0}; highlight(&h, bstr(&r), c0, c1); r.n = 0; bput(&r, h.p, h.n); bfree(&h); }
        if (F[y].n == r.n && !memcmp(F[y].p, r.p, r.n)) continue;
        bprintf(&O, "\033[%d;1H%s\033[K", y + 1, bstr(&r));
        F[y].n = 0;
        bput(&F[y], r.p, r.n);
    }
    for (int i = 0; i < nl - 1; i++) live[i][strlen(live[i])] = '\n'; // the rows stay as they were
    if (S_n && S_row >= 0 && nh + vh + S_row < H) bprintf(&O, "\033[%d;%dH", nh + vh + S_row + 1, S_col + 1);
    else bprintf(&O, "\033[%d;1H", H);
    bputs(&O, "\033[?2026l");
    bfree(&r);
}

void ui_printf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    Buf b = {0};
    char tmp[8192];
    vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    bputs(&b, tmp);
    if (!b.n || b.p[b.n - 1] != '\n') bputs(&b, "\n");
    if (tty) { // a "⏺" block starts after one blank line, whatever newlines the caller put first
        const char *p = b.p;
        while (*p == '\n') p++;
        const char *q = p;
        while (*q == 27) q += esc_len(q, strlen(q));
        if (!strncmp(q, "⏺", strlen("⏺"))) { memmove(b.p, p, strlen(p) + 1); b.n = strlen(b.p); block(); }
    }
    if (tty && run_call) { // a command stopped before its result (interrupted): keep its line
        Buf h = {0};
        block();
        bputs(&h, BAD "⏺" RESET " ");
        bputs(&h, bstr(&run_head));
        bputs(&h, "\n");
        commit(h.p);
        bfree(&h);
        run_call = NULL;
    }
    if (tty) { commit(b.p); flush(); }
    else { fputs(b.p, stdout); fflush(stdout); }
    bfree(&b);
}

// Raw input, with the scroll keys and mouse events taken out (they scroll the transcript).
static Buf inq;

static int fill(int ms) { // read what is there within ms; 0: nothing, -1: end of input
    struct pollfd p = {0, POLLIN, 0};
    for (;;) {
        int r = poll(&p, 1, ms);
        if (r == 0) return 0;
        if (r < 0) return errno == EINTR ? 0 : -1;
        char b[256];
        ssize_t k = read(0, b, sizeof b);
        if (k > 0) { bput(&inq, b, k); return 1; }
        if (k < 0 && errno == EINTR) continue;
        return -1;
    }
}

static void take(size_t at, size_t n) { memmove(inq.p + at, inq.p + at + n, inq.n - at - n); inq.n -= n; }
static size_t ready;

// Scroll keys and mouse reports out of inq: \e[<b;x;yM (wheel 64 up, 65 down), \e[5~ \e[6~, \e[1;2A \e[1;2B.
// A sequence cut by a read is held back (ready stops before it) until the rest comes, so it never leaks as text.
// (ready: the bytes of inq that can be handed out)
static double held_at;   // when the held tail started waiting
static void filter(void) {
    for (size_t i = 0; i + 1 < inq.n; i++) {
        if (inq.p[i] != 27 || inq.p[i + 1] != '[') continue;
        size_t j = i + 2;
        int mouse = j < inq.n && inq.p[j] == '<';
        if (mouse) j++;
        while (j < inq.n && ((inq.p[j] >= '0' && inq.p[j] <= '9') || inq.p[j] == ';')) j++;
        if (j >= inq.n) break;
        char f = inq.p[j];
        size_t n = j + 1 - i;
        int H = lines(), page = H > 12 ? H - 8 : 4;
        if (mouse && (f == 'M' || f == 'm')) {
            int b = 0, x = 1, y = 1;
            sscanf(inq.p + i + 3, "%d;%d;%d", &b, &x, &y);
            x--; y--;
            if (f == 'M' && (b & 64)) scroll_by(b & 1 ? -3 : 3);
            else if (f == 'M' && (b & ~3) == 0 && (b & 3) == 0) { sel_clear(); sel_y0 = sel_y1 = y; sel_x0 = sel_x1 = x; sel_on = 2; }
            else if (f == 'M' && (b & 32) && sel_on) { sel_y1 = y; sel_x1 = x; sel_on = 1; need = 1; }
            else if (f == 'm' && sel_on) { if (sel_on == 2) sel_on = 0; else sel_copy(); need = 1; }
            take(i, n); i--;
        } else if (n == 4 && f == '~' && (inq.p[i + 2] == '5' || inq.p[i + 2] == '6')) {
            scroll_by(inq.p[i + 2] == '5' ? page : -page); take(i, n); i--;
        } else if (n == 6 && !memcmp(inq.p + i + 2, "1;2", 3) && (f == 'A' || f == 'B')) {
            scroll_by(f == 'A' ? 1 : -1); take(i, n); i--;
        }
    }
    size_t h = inq.n; // an unfinished escape sequence at the end
    for (size_t i = inq.n; i-- > 0 && inq.n - i < 48;) {
        if (inq.p[i] != 27) continue;
        size_t j = i + 1;
        if (j < inq.n && inq.p[j] == '[') {
            j++;
            if (j < inq.n && inq.p[j] == '<') j++;
            while (j < inq.n && ((inq.p[j] >= '0' && inq.p[j] <= '9') || inq.p[j] == ';')) j++;
        }
        if (j >= inq.n) h = i;
        break;
    }
    static int holding;
    if (h < inq.n && !holding) held_at = now();
    holding = h < inq.n;
    ready = h;
    if (need) flush();
}

// A byte of input, not typed ahead. -1: end of input; -2: nothing within ms (or only a resize, a scroll, a click).
int rawbyte(int ms) {
    double end = now() + (ms < 0 ? 1e9 : ms / 1000.0);
    for (;;) {
        if (ready) {
            int c = (unsigned char)inq.p[0];
            take(0, 1);
            ready--;
            sel_clear();
            return c;
        }
        if (inq.n && now() - held_at > 0.15) { ready = inq.n; continue; } // a lone Esc, or a tail that never ended
        double left = end - now();
        if (left <= 0 && (!inq.n || ms == 0)) return -2; // a held tail waits for the next call
        int r = fill(inq.n ? 10 : (int)(left * 1000));
        if (r < 0) return -1;
        if (r > 0) filter();
        else if (!inq.n) return -2;
        if (resized) return -2;
    }
}

// A byte of input: typed ahead during a turn first.
int getbyte(int ms) {
    if (typeahead.n) {
        int c = (unsigned char)typeahead.p[0];
        memmove(typeahead.p, typeahead.p + 1, --typeahead.n);
        typeahead.p[typeahead.n] = 0;
        return c;
    }
    return rawbyte(ms);
}
int more_input(void) { struct pollfd p = {0, POLLIN, 0}; return typeahead.n || ready || poll(&p, 1, 0) > 0; }
