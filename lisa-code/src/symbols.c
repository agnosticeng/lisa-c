// Definitions and their line ranges, found by patterns: Python by indentation, brace languages (C, Objective-C,
// Metal, C++, JavaScript, TypeScript, Go, Rust, Java, Swift) by matching braces. Good enough for anchors; not a parser.
#include "symbols.h"
#include <ctype.h>
#include <stdio.h>
#include <string.h>

static int ident(const char *s, char *out, int cap) {
    int n = 0;
    while (isalnum((unsigned char)s[n]) || s[n] == '_') { if (n < cap - 1) out[n] = s[n]; n++; }
    out[n < cap ? n : cap - 1] = 0;
    return n;
}
static const char *word(const char *s, const char *w) { // s starts with keyword w followed by a space
    size_t l = strlen(w);
    return !strncmp(s, w, l) && (s[l] == ' ' || s[l] == '\t') ? s + l + 1 : NULL;
}
static int indent(const char *s) { int i = 0; while (s[i] == ' ' || s[i] == '\t') i += s[i] == '\t' ? 4 : 1; return i; }
static int blank(const char *s) { while (*s == ' ' || *s == '\t' || *s == '\r') s++; return !*s || *s == '\n' || *s == '#'; }

// Split text into lines (pointers into a copy the caller frees through *buf).
static int lines(const char *text, char ***out, char **buf) {
    *buf = strdup(text);
    int n = 1, k = 0;
    for (const char *p = text; *p; p++) n += *p == '\n';
    *out = malloc(sizeof(char *) * (n + 1));
    for (char *p = *buf;; ) { (*out)[k++] = p; char *e = strchr(p, '\n'); if (!e) break; *e = 0; p = e + 1; }
    return k;
}

static int python(char **L, int n, Sym *o, int max) {
    int k = 0;
    for (int i = 0; i < n && k < max; i++) {
        const char *s = L[i] + strspn(L[i], " \t"), *r;
        const char *kind = (r = word(s, "def")) ? "function" : (r = word(s, "class")) ? "class" : NULL;
        if (!kind && (r = word(s, "async")) && (r = word(r, "def"))) kind = "function";
        if (!kind || !ident(r, o[k].name, sizeof o[k].name)) continue;
        int in = indent(L[i]), e = i;
        for (int j = i + 1; j < n; j++) { if (blank(L[j])) continue; if (indent(L[j]) <= in) break; e = j; }
        strcpy(o[k].kind, kind); o[k].start = i + 1; o[k].end = e + 1; o[k].parent[0] = 0;
        for (int p = k - 1; p >= 0; p--) // the innermost enclosing class
            if (!strcmp(o[p].kind, "class") && o[p].start < o[k].start && o[p].end >= o[k].end) { strcpy(o[k].parent, o[p].name); break; }
        k++;
    }
    return k;
}

// Line of the brace that closes the one opened first at or after line i; -1 when none.
static int close_brace(char **L, int n, int i) {
    int d = 0, open = 0;
    for (int j = i; j < n; j++) {
        int str = 0;
        for (const char *p = L[j]; *p; p++) {
            if (str) { if (*p == '\\' && p[1]) p++; else if (*p == str) str = 0; continue; }
            if (*p == '"' || *p == '\'') { str = *p; continue; }
            if (*p == '/' && p[1] == '/') break;
            if (*p == '{') { d++; open = 1; }
            else if (*p == '}' && --d == 0 && open) return j;
        }
        if (!open && j > i + 1) return -1; // the body must open within two lines
    }
    return -1;
}

static int braces(char **L, int n, Sym *o, int max) {
    static const char *skip[] = {"if", "for", "while", "switch", "return", "else", "do", "sizeof", "catch", "defined", NULL};
    static const struct { const char *kw, *kind; } KW[] = {
        {"fn", "function"}, {"func", "function"}, {"function", "function"}, {"class", "class"}, {"struct", "struct"},
        {"enum", "enum"}, {"impl", "impl"}, {"interface", "interface"}, {"trait", "trait"}, {"kernel", "function"}};
    int k = 0;
    for (int i = 0; i < n && k < max; i++) {
        const char *s = L[i] + strspn(L[i], " \t");
        if (!*s || *s == '#' || *s == '/' || *s == '*' || *s == '}') continue;
        char name[128] = "", kind[16] = "";
        // a keyword form: [pub|export|static|async ...] fn|class|struct NAME
        const char *t = s;
        for (const char *m; ; t = m) {
            static const char *mods[] = {"pub", "export", "static", "async", "public", "private", "protected", "final", "abstract", "default", "inline", "extern", "typedef", NULL};
            m = NULL;
            for (int q = 0; mods[q] && !m; q++) m = word(t, mods[q]);
            if (!m) break;
            while (*m == ' ') m++;
        }
        for (size_t q = 0; q < sizeof KW / sizeof *KW && !name[0]; q++) {
            const char *r = word(t, KW[q].kw);
            if (!r) continue;
            while (*r == ' ') r++;
            if (*r == '(') { r = strchr(r, ')'); if (!r) continue; r++; while (*r == ' ') r++; } // Go method receiver
            if (ident(r, name, sizeof name)) strcpy(kind, KW[q].kind); else name[0] = 0;
            const char *par = strchr(r, '('), *br = strchr(r, '{');
            if (name[0] && strcmp(KW[q].kind, "function") && par && (!br || par < br)) name[0] = 0; // returns a struct
        }
        // a C-style definition: ... NAME(args) followed by a body
        if (!name[0] && L[i][0] != ' ' && L[i][0] != '\t') {
            const char *par = strchr(s, '(');
            if (!par || par == s || memchr(s, ';', par - s) || memchr(s, '=', par - s)) continue;
            const char *e = par;
            while (e > s && e[-1] == ' ') e--;
            const char *b = e;
            while (b > s && (isalnum((unsigned char)b[-1]) || b[-1] == '_')) b--;
            if (b == e || b == s) continue; // no return type before the name: a call, not a definition
            ident(b, name, sizeof name);
            int bad = 0;
            for (int q = 0; skip[q]; q++) bad |= !strcmp(name, skip[q]);
            if (bad) { name[0] = 0; continue; }
            strcpy(kind, "function");
        }
        if (!name[0]) continue;
        int e = close_brace(L, n, i);
        if (e < 0) continue;
        snprintf(o[k].name, sizeof o[k].name, "%s", name);
        strcpy(o[k].kind, kind); o[k].start = i + 1; o[k].end = e + 1; o[k].parent[0] = 0;
        for (int p = k - 1; p >= 0; p--)
            if (o[p].start < o[k].start && o[p].end >= o[k].end && strcmp(o[p].kind, "function")) { strcpy(o[k].parent, o[p].name); break; }
        if (strcmp(kind, "function")) { k++; continue; } // types: members are found inside on the next lines
        k++;
        i = e; // no nested definitions inside a function body
    }
    return k;
}

int symbols_extract(const char *path, const char *text, Sym *out, int max) {
    const char *ext = strrchr(path, '.');
    if (!ext) return 0;
    static const char *brace_ext[] = {".c", ".h", ".m", ".mm", ".metal", ".cc", ".cpp", ".hpp", ".js", ".mjs", ".jsx", ".ts",
                                      ".tsx", ".go", ".rs", ".java", ".swift", ".kt", ".cs", NULL};
    int py = !strcmp(ext, ".py"), br = 0;
    for (int i = 0; brace_ext[i]; i++) br |= !strcmp(ext, brace_ext[i]);
    if (!py && !br) return 0;
    char **L, *buf;
    int n = lines(text, &L, &buf), k = py ? python(L, n, out, max) : braces(L, n, out, max);
    free(L); free(buf);
    return k;
}
