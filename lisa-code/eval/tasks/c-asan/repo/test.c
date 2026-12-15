#include "sb.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    Sb s; sb_init(&s);
    sb_append(&s, "hello");
    sb_append(&s, ", world");
    assert(!strcmp(s.buf, "hello, world"));
    sb_appendf_int(&s, -42);
    assert(!strcmp(s.buf, "hello, world-42"));
    char *t = sb_take(&s);
    assert(!strcmp(t, "hello, world-42") && s.len == 0);
    free(t);
    const char *parts[] = {"a", "bb", "ccc"};
    sb_join(&s, parts, 3, ", ");
    assert(!strcmp(s.buf, "a, bb, ccc"));
    sb_free(&s);
    puts("ok");
    return 0;
}
