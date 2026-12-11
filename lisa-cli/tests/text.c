// The terminal text helpers: display widths (wide characters, escape sequences), fitting with an ellipsis,
// one-line summaries, word wrap and number formats. No terminal needed.
#include "../src/ui/internal.h"
#include <stdio.h>
#include <string.h>

static int failed;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); failed = 1; } } while (0)

static const char *fitted(const char *s, int max) {
    static Buf o;
    o.n = 0;
    fit(&o, s, strlen(s), max);
    return bstr(&o);
}

int main(void) {
    CHECK(strw("hello") == 5);
    CHECK(strw("日本語") == 6);                       // wide characters take two columns
    CHECK(strw("\033[1;38;5;173mbold\033[0m") == 4); // escape sequences take none
    CHECK(strw("é·⏺✔") == 4);

    CHECK(!strcmp(fitted("short", 10), "short"));
    CHECK(strw(fitted("a long line that does not fit", 10)) <= 10);
    CHECK(strstr(fitted("a long line that does not fit", 10), "…"));
    CHECK(strw(fitted("日本語日本語日本語", 7)) <= 7);  // a wide character is never cut in half

    Buf o = {0};
    ui_shorten(&o, "Replace the greeting. Then keep it on one line.", 70);
    CHECK(!strcmp(bstr(&o), "Replace the greeting"));      // the first sentence
    o.n = 0;
    ui_shorten(&o, "line one\nline two", 70);
    CHECK(!strcmp(bstr(&o), "line one"));                  // one line
    o.n = 0;
    ui_shorten(&o, "a very long task description without any sentence end at all, going on and on", 30);
    CHECK(strw(bstr(&o)) <= 30 && strstr(bstr(&o), "…"));

    o.n = 0;
    wrap(&o, "one two three four five six seven", 33, 0, 10, 2);
    int widest = 0;
    for (const char *l = bstr(&o), *e; *l; l = e + 1) {
        e = strchr(l, '\n');
        if (!e) e = l + strlen(l);
        Buf x = {0};
        bput(&x, l, e - l);
        if (strw(bstr(&x)) > widest) widest = strw(bstr(&x));
        bfree(&x);
        if (!*e) break;
    }
    CHECK(widest <= 10);
    CHECK(strstr(bstr(&o), "\n  "));                       // continuation lines are indented
    bfree(&o);

    char b[32];
    kfmt(b, sizeof b, 999);
    CHECK(!strcmp(b, "999"));
    kfmt(b, sizeof b, 7500);
    CHECK(!strcmp(b, "7.5k"));

    if (!failed) printf("PASS text\n");
    return failed;
}
