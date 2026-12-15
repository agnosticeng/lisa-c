// mini word count: wc [-w] [FILE...]   prints the word count of each file (or stdin), then a total line.
#include <ctype.h>
#include <stdio.h>
#include <string.h>

static long words(FILE *f) {
    long n = 0;
    int in = 0, c;
    while ((c = getc(f)) != EOF) {
        if (isspace(c)) in = 0;
        else if (!in) { in = 1; n++; }
    }
    return n;
}

int main(int argc, char **argv) {
    int i = 1;
    if (i < argc && !strcmp(argv[i], "-w")) i++;
    long total = 0;
    int files = argc - i;
    if (!files) { printf("%ld\n", words(stdin)); return 0; }
    for (; i < argc; i++) {
        FILE *f = fopen(argv[i], "r");
        if (!f) { perror(argv[i]); return 1; }
        long n = words(f);
        fclose(f);
        total += n;
        printf("%ld %s\n", n, argv[i]);
    }
    if (files > 1) printf("%ld total\n", total);
    return 0;
}
