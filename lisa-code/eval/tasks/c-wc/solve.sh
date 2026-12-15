cat > wc.c <<'C'
#include <ctype.h>
#include <stdio.h>
#include <string.h>
static void count(FILE *f, long *l, long *w, long *c) {
    int in = 0, ch; *l = *w = *c = 0;
    while ((ch = getc(f)) != EOF) { (*c)++; if (ch == '\n') (*l)++;
        if (isspace(ch)) in = 0; else if (!in) { in = 1; (*w)++; } }
}
static int L, W, C;
static void out(long l, long w, long c, const char *name) {
    int first = 1;
    if (L) { printf("%ld", l); first = 0; }
    if (W) { printf(first ? "%ld" : " %ld", w); first = 0; }
    if (C) { printf(first ? "%ld" : " %ld", c); first = 0; }
    if (name) printf(" %s", name);
    printf("\n");
}
int main(int argc, char **argv) {
    int i = 1, rc = 0;
    for (; i < argc && argv[i][0] == '-' && argv[i][1]; i++)
        for (char *s = argv[i] + 1; *s; s++) {
            if (*s == 'l') L = 1; else if (*s == 'w') W = 1; else if (*s == 'c') C = 1;
            else { fprintf(stderr, "wc: unknown option %c\n", *s); return 2; }
        }
    if (!L && !W && !C) L = W = C = 1;
    long l, w, c, tl = 0, tw = 0, tc = 0; int files = argc - i;
    if (!files) { count(stdin, &l, &w, &c); out(l, w, c, NULL); return 0; }
    for (; i < argc; i++) {
        FILE *f = fopen(argv[i], "r");
        if (!f) { perror(argv[i]); rc = 1; continue; }
        count(f, &l, &w, &c); fclose(f); tl += l; tw += w; tc += c; out(l, w, c, argv[i]);
    }
    if (files > 1) out(tl, tw, tc, "total");
    return rc;
}
C
cat >> tests/run.sh <<'SH'
[ "$(./wc -l /tmp/wc_a.txt)" = "2 /tmp/wc_a.txt" ]
[ "$(./wc -lc /tmp/wc_a.txt)" = "2 14 /tmp/wc_a.txt" ]
echo PASS2
SH
