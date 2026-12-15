#include "sb.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(void) {
    Sb s; sb_init(&s);
    sb_append(&s, "1234567");      // exactly fills the first 8 bytes with the NUL
    sb_append(&s, "8");
    if (strcmp(s.buf, "12345678")) return 1;
    sb_appendf_int(&s, LONG_MIN);
    char want[64]; snprintf(want, sizeof want, "12345678%ld", LONG_MIN);
    if (strcmp(s.buf, want)) return 2;
    for (int i = 0; i < 1000; i++) sb_append(&s, "xyz");
    char *t = sb_take(&s); free(t);
    t = sb_take(&s); if (strcmp(t, "")) return 3; free(t);
    const char *p[] = {"aaaaaaa", "b"}; sb_join(&s, p, 2, "-------");
    if (strcmp(s.buf, "aaaaaaa-------b")) return 4;
    sb_free(&s);
    puts("ok");
    return 0;
}
