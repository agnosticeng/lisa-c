// Text in terminal columns: UTF-8 decoding, character widths, fitting, word wrapping; number formats.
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

uint32_t u8dec(const char *s, size_t n, int *len) {
    unsigned char c = s[0];
    int l = c < 0x80 ? 1 : c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 1;
    if ((size_t)l > n) l = 1;
    uint32_t cp = l == 1 ? c : c & (0x7f >> l);
    for (int i = 1; i < l; i++) {
        if ((s[i] & 0xc0) != 0x80) { l = 1; cp = c; break; }
        cp = cp << 6 | (s[i] & 0x3f);
    }
    *len = l;
    return cp;
}

int cp_w(uint32_t c) {
    if (c < 32 || c == 0x7f || (c >= 0x300 && c <= 0x36f) || (c >= 0x200b && c <= 0x200f) || (c >= 0xfe00 && c <= 0xfe0f))
        return 0;
    if ((c >= 0x1100 && c <= 0x115f) || (c >= 0x2e80 && c <= 0xa4cf && c != 0x303f) || (c >= 0xac00 && c <= 0xd7a3) ||
        (c >= 0xf900 && c <= 0xfaff) || (c >= 0xfe30 && c <= 0xfe4f) || (c >= 0xff00 && c <= 0xff60) ||
        (c >= 0xffe0 && c <= 0xffe6) || (c >= 0x1f300 && c <= 0x1f64f) || (c >= 0x1f680 && c <= 0x1f6ff) ||
        (c >= 0x1f900 && c <= 0x1f9ff) || (c >= 0x20000 && c <= 0x3fffd))
        return 2;
    return 1;
}

size_t esc_len(const char *s, size_t n) { // the escape sequence at s, 0 if none
    if (n < 2 || s[0] != 27) return 0;
    if (s[1] != '[') return 2;
    size_t i = 2;
    while (i < n && !(s[i] >= 0x40 && s[i] <= 0x7e)) i++;
    return i < n ? i + 1 : n;
}

int str_w(const char *s, size_t n) {
    int w = 0;
    for (size_t i = 0; i < n;) {
        size_t e = esc_len(s + i, n - i);
        if (e) { i += e; continue; }
        int l;
        w += cp_w(u8dec(s + i, n - i, &l));
        i += l;
    }
    return w;
}
int strw(const char *s) { return s ? str_w(s, strlen(s)) : 0; }

// Copy s to o, cut to at most max columns with an ellipsis; returns the columns written.
int fit(Buf *o, const char *s, size_t n, int max) {
    int all = str_w(s, n);
    if (all <= max) { bput(o, s, n); return all; }
    int w = 0;
    for (size_t i = 0; i < n;) {
        size_t e = esc_len(s + i, n - i);
        if (e) { bput(o, s + i, e); i += e; continue; }
        int l, cw = cp_w(u8dec(s + i, n - i, &l));
        if (w + cw > max - 1) break;
        bput(o, s + i, l); w += cw; i += l;
    }
    bputs(o, "…");
    return w + 1;
}
// The end of s in at most max columns, with a leading ellipsis when cut (paths, the last words of reasoning).
int fit_tail(Buf *o, const char *s, size_t n, int max) {
    int all = str_w(s, n);
    if (all <= max) { bput(o, s, n); return all; }
    size_t i = 0;
    while (i < n && all > max - 1) { int l; all -= cp_w(u8dec(s + i, n - i, &l)); i += l; }
    bputs(o, "…");
    bput(o, s + i, n - i);
    return all + 1;
}
void pad(Buf *o, int n) { for (; n > 0; n--) bputs(o, " "); }
void rule(Buf *o, const char *l, const char *r, int w) {
    bputs(o, l);
    for (int i = 0; i < w - 2; i++) bputs(o, "─");
    bputs(o, r);
}

// Printable text only: tabs as four spaces, no control characters or escape sequences (command output).
void clean(Buf *o, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = s[i];
        if (c == 27) { size_t e = esc_len(s + i, n - i); i += (e ? e : 1) - 1; continue; }
        if (c == '\t') bputs(o, "    ");
        else if (c >= 32 && c != 127) bput(o, s + i, 1);
    }
}

// Append styled text s to o, word-wrapped at width columns; col: where s starts; later rows start with indent spaces.
void wrap(Buf *o, const char *s, size_t n, int col, int width, int indent) {
    for (size_t i = 0; i < n;) {
        if (s[i] == ' ') { if (col < width) { bputs(o, " "); col++; } i++; continue; }
        size_t j = i;
        while (j < n && s[j] != ' ') j++;
        int ww = str_w(s + i, j - i);
        if (col + ww > width && col > indent) { bprintf(o, "\n%*s", indent, ""); col = indent; }
        if (col + ww <= width) { bput(o, s + i, j - i); col += ww; i = j; continue; }
        while (i < j) { // a word longer than the row breaks anywhere
            size_t e = esc_len(s + i, j - i);
            if (e) { bput(o, s + i, e); i += e; continue; }
            int l, cw = cp_w(u8dec(s + i, j - i, &l));
            if (col + cw > width && col > indent) { bprintf(o, "\n%*s", indent, ""); col = indent; }
            bput(o, s + i, l); col += cw; i += l;
        }
    }
}

void kfmt(char *b, size_t n, long v) { if (v < 1000) snprintf(b, n, "%ld", v); else snprintf(b, n, "%.1fk", v / 1000.0); }
void dfmt(char *b, size_t n, double s) { if (s < 60) snprintf(b, n, "%.0fs", s); else snprintf(b, n, "%dm %02ds", (int)s / 60, (int)s % 60); }
const char *rfmt(char *b, double v) { // 41.3, 812, 12.4k
    snprintf(b, 24, v < 100 ? "%.1f" : v < 10000 ? "%.0f" : "%.1fk", v < 10000 ? v : v / 1000);
    return b;
}
