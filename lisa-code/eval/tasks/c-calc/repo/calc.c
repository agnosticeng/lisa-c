// calc: evaluates the integer expression given as its argument and prints the result.
//   calc "2+3*4"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>

static const char *p;

static long number(void) {
    while (isspace((unsigned char)*p)) p++;
    long v = 0;
    while (isdigit((unsigned char)*p)) v = v * 10 + (*p++ - '0');
    return v;
}

static long expr(void) {
    long v = number();
    for (;;) {
        while (isspace((unsigned char)*p)) p++;
        char op = *p;
        if (op != '+' && op != '-' && op != '*' && op != '/') return v;
        p++;
        long r = number();
        if (op == '+') v += r;
        else if (op == '-') v -= r;
        else if (op == '*') v *= r;
        else v /= r;
    }
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: calc EXPR\n"); return 2; }
    p = argv[1];
    printf("%ld\n", expr());
    return 0;
}
