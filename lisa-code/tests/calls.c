// lisa_calls on turns whose values hold tool-call markup themselves (built with the stub engine's chat format).
#include "lisa.h"
#include <stdio.h>
#include <string.h>

static int fails;
static void expect(int ok, const char *what) {
    if (!ok) { printf("FAIL: %s\n", what); fails++; }
}
static const char *val(const lisa_call *c, const char *key) {
    for (int i = 0; i < c->n; i++) if (!strcmp(c->key[i], key)) return c->val[i];
    return NULL;
}

int main(void) {
    lisa_call k[8];
    char plain[] = "Let me look.\n<tool_call>\n<function=read>\n<parameter=path>\na.c\n</parameter>\n</function>\n</tool_call>";
    expect(lisa_calls(plain, k, 8) == 1 && !strcmp(k[0].name, "read") && !strcmp(val(&k[0], "path"), "a.c"), "plain call");

    // a write whose content is a script of tool calls, followed by a second call
    char nested[] =
        "<tool_call>\n<function=write>\n<parameter=path>\ntests/undo.txt\n</parameter>\n<parameter=content>\n"
        "<tool_call>\n<function=write>\n<parameter=path>\nnote.txt\n</parameter>\n<parameter=content>\nhi\n"
        "</parameter>\n</function>\n</tool_call>\n----\nDone.\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=bash>\n<parameter=command>\nmake test\n</parameter>\n</function>\n</tool_call>\n";
    int n = lisa_calls(nested, k, 8);
    expect(n == 2, "nested: two calls");
    if (n == 2) {
        expect(!strcmp(k[0].name, "write") && k[0].n == 2, "nested: outer write has two parameters");
        expect(!strcmp(val(&k[0], "path"), "tests/undo.txt"), "nested: outer path");
        const char *c = val(&k[0], "content");
        expect(c && !strncmp(c, "<tool_call>\n<function=write>", 28) && strstr(c, "</tool_call>\n----\nDone."),
               "nested: content keeps the inner call");
        expect(!strcmp(k[1].name, "bash") && !strcmp(val(&k[1], "command"), "make test"), "nested: second call");
    }

    // a content that closes a parameter and names one the call already has
    char dup[] = "<tool_call>\n<function=write>\n<parameter=path>\nx.md\n</parameter>\n<parameter=content>\n"
                 "a </parameter>\n<parameter=path>\nb\n</parameter>\n</function>\n</tool_call>";
    expect(lisa_calls(dup, k, 8) == 1 && k[0].n == 2 && !strcmp(val(&k[0], "path"), "x.md") &&
           strstr(val(&k[0], "content"), "<parameter=path>"), "repeated parameter stays in the value");

    // a write whose content scripts an edit call: with the schemas, old_string is not one of write's parameters
    const char *schemas =
        "{\"type\":\"function\",\"function\":{\"name\":\"write\",\"parameters\":{\"type\":\"object\",\"properties\":"
        "{\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}}}}}\n"
        "{\"type\":\"function\",\"function\":{\"name\":\"edit\",\"parameters\":{\"type\":\"object\",\"properties\":"
        "{\"path\":{\"type\":\"string\"},\"old_string\":{\"type\":\"string\"},\"new_string\":{\"type\":\"string\"}}}}}\n";
    char script[] = "<tool_call>\n<function=write>\n<parameter=path>\ns.txt\n</parameter>\n<parameter=content>\n"
                    "<tool_call>\n<function=edit>\n<parameter=path>\nhello.txt\n</parameter>\n<parameter=old_string>\nhello\n"
                    "</parameter>\n<parameter=new_string>\nbye\n</parameter>\n</function>\n</tool_call>\n----\nDone.\n"
                    "</parameter>\n</function>\n</tool_call>";
    expect(lisa_calls_for(script, k, 8, schemas) == 1 && k[0].n == 2 && !strcmp(val(&k[0], "path"), "s.txt") &&
           strstr(val(&k[0], "content"), "<parameter=old_string>") && strstr(val(&k[0], "content"), "----\nDone."),
           "schemas: a scripted edit stays inside the content");

    // text after the last call
    char trailing[] = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>\nok";
    expect(lisa_calls(trailing, k, 8) == 1 && !strcmp(val(&k[0], "command"), "ls"), "text after the call");

    // an unfinished call is not a call
    char cut[] = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n";
    expect(lisa_calls(cut, k, 8) == 0, "unfinished call");

    if (!fails) printf("PASS calls\n");
    return fails != 0;
}
