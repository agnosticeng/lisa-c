cat > calc.c <<'C'
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
static const char *p;
static void fail(const char *m) { fprintf(stderr, "error: %s\n", m); exit(1); }
static void sp(void) { while (isspace((unsigned char)*p)) p++; }
static long sum(void);
static long unary(void) {
    sp();
    if (*p == '-') { p++; return -unary(); }
    if (*p == '(') { p++; long v = sum(); sp(); if (*p != ')') fail("syntax"); p++; return v; }
    if (!isdigit((unsigned char)*p)) fail("syntax");
    long v = 0; while (isdigit((unsigned char)*p)) v = v * 10 + (*p++ - '0');
    return v;
}
static long prod(void) {
    long v = unary();
    for (;;) { sp(); char o = *p; if (o != '*' && o != '/') return v; p++; long r = unary();
        if (o == '*') v *= r; else { if (!r) fail("division by zero"); v /= r; } }
}
static long sum(void) {
    long v = prod();
    for (;;) { sp(); char o = *p; if (o != '+' && o != '-') return v; p++; long r = prod(); v = o == '+' ? v + r : v - r; }
}
int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: calc EXPR\n"); return 2; }
    p = argv[1]; long v = sum(); sp(); if (*p) fail("syntax");
    printf("%ld\n", v); return 0;
}
C
