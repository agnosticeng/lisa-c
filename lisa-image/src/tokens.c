// lisa-image: the prompt as tokens, with the checkpoint's tokenizer.json (its vocabulary, merges and control tokens).
#include "image.h"
#include "../../lisa-core/src/tokenizer/tokenizer.h"
#include <CoreFoundation/CoreFoundation.h>

static char *at;
static void expect(const char *what) { if (!(at = strstr(at, what))) fatal("tokenizer.json has no %s", what); at += strlen(what); }
static char *utf8(char *o, unsigned c) {
    if (c < 0x80) *o++ = (char)c;
    else if (c < 0x800) { *o++ = (char)(0xC0 | c >> 6); *o++ = (char)(0x80 | (c & 63)); }
    else if (c < 0x10000) { *o++ = (char)(0xE0 | c >> 12); *o++ = (char)(0x80 | (c >> 6 & 63)); *o++ = (char)(0x80 | (c & 63)); }
    else { *o++ = (char)(0xF0 | c >> 18); *o++ = (char)(0x80 | (c >> 12 & 63)); *o++ = (char)(0x80 | (c >> 6 & 63)); *o++ = (char)(0x80 | (c & 63)); }
    return o;
}
static unsigned hex4(const char *s) { char b[5] = {s[0], s[1], s[2], s[3]}; return (unsigned)strtoul(b, NULL, 16); }
// The string at the next quote, decoded where it stands; its length
static const char *string(int *n) {
    if (!(at = strchr(at, '"'))) fatal("tokenizer.json ends early");
    char *s = ++at, *o = s;
    for (; *at && *at != '"'; at++) {
        if (*at != '\\') { *o++ = *at; continue; }
        const char c = *++at;
        if (c == 'u') {
            unsigned u = hex4(at + 1); at += 4;
            if (u >> 10 == 0x36 && at[1] == '\\' && at[2] == 'u') { u = 0x10000 + ((u & 1023) << 10) + (hex4(at + 3) & 1023); at += 6; }
            o = utf8(o, u);
        } else *o++ = c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c == 'b' ? '\b' : c == 'f' ? '\f' : c;
    }
    if (!*at) fatal("tokenizer.json ends early");
    at++;
    *n = (int)(o - s);
    return s;
}
static char next(void) { while (*at && strchr(" \n\r\t,:", *at)) at++; return *at; }

void tokens_open(void) {
    enum { MOST = 200000 };
    char *text = file_text(weights_path("processor/tokenizer.json"), NULL);
    const char **s = calloc(MOST, sizeof *s), **m = malloc(MOST * sizeof *m); int *l = calloc(MOST, 4), *ml = malloc(MOST * 4), n = 0, nm = 0;
    uint8_t *type = calloc(MOST, 1);
    at = text; expect("\"added_tokens\""); expect("[");
    while (next() == '{') {
        expect("\"id\""); next(); const long id = strtol(at, &at, 10);
        expect("\"content\""); int k; const char *v = string(&k);
        if (id < 0 || id >= MOST) fatal("tokenizer.json: token %ld", id);
        s[id] = v; l[id] = k; type[id] = 3; if (id >= n) n = (int)id + 1;
        expect("}");
    }
    expect("\"vocab\""); expect("{");
    while (next() == '"') {
        int k; const char *v = string(&k);
        next(); const long id = strtol(at, &at, 10);
        if (id < 0 || id >= MOST) fatal("tokenizer.json: token %ld", id);
        if (!s[id]) s[id] = v, l[id] = k, type[id] = 1;
        if (id >= n) n = (int)id + 1;
    }
    expect("\"merges\""); expect("[");
    for (char c; (c = next()) == '[' || c == '"';) { // ["a", "b"], or "a b"
        if (nm == MOST) fatal("tokenizer.json has too many merges");
        int a, b; const char *x = string(&a);
        if (c == '"') { m[nm] = x; ml[nm++] = a; continue; }
        const char *y = string(&b);
        char *j = malloc((size_t)(a + b + 1));
        memcpy(j, x, (size_t)a); j[a] = ' '; memcpy(j + a + 1, y, (size_t)b);
        m[nm] = j; ml[nm++] = a + b + 1;
        expect("]");
    }
    for (int i = 0; i < n; i++) if (!s[i]) s[i] = "";
    tok_set(n, s, l, type, nm, m, ml); // the tables stay
}

int picture_token(void) {
    static const char slot[] = "<|image_pad|>"; int t[sizeof slot];
    if (tokenize(slot, sizeof slot - 1, 1, t) != 1) fatal("the tokenizer has no %s", slot);
    return t[0];
}
int tokens_prompt(const char *prompt, const Picture *pictures, int count, int **tok, int *system) {
    static const char head[] = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n", user[] = "<|im_start|>", tail[] = "<|im_end|>\n<|im_start|>assistant\n",
        open[] = "<|vision_start|>", close[] = "<|vision_end|>";
    CFStringRef given = CFStringCreateWithCString(NULL, *prompt ? prompt : " ", kCFStringEncodingUTF8); // an empty prompt is a blank
    if (!given) fatal("the prompt is not UTF-8");
    CFMutableStringRef nfc = CFStringCreateMutableCopy(NULL, 0, given);
    CFStringNormalize(nfc, kCFStringNormalizationFormC);
    const size_t most = (size_t)CFStringGetMaximumSizeForEncoding(CFStringGetLength(nfc), kCFStringEncodingUTF8) + 16;
    char *text = malloc(most);
    strcpy(text, count ? "" : "user\n");
    const int from = (int)strlen(text);
    if (!CFStringGetCString(nfc, text + from, (CFIndex)most - from, kCFStringEncodingUTF8)) fatal("the prompt is not UTF-8");
    CFRelease(given); CFRelease(nfc);
    const int len = (int)strlen(text); int slots = 0;
    for (int i = 0; i < count; i++) slots += picture_rows(&pictures[i]);
    int *t = malloc(sizeof *t * (size_t)(len + 256 + count * 64 + slots));
    if (!t) fatal("out of memory");
    int n = *system = tokenize(head, sizeof head - 1, 1, t);
    n += tokenize(user, sizeof user - 1, 1, t + n);
    for (int i = 0; i < count; i++) { // the pictures come before the prompt, each with its name
        char name[32]; const int slot = picture_token();
        snprintf(name, sizeof name, "%s<image%d>", i ? " " : "user\n", i + 1);
        n += tokenize(name, (int)strlen(name), 0, t + n);
        n += tokenize(open, sizeof open - 1, 1, t + n);
        for (int r = picture_rows(&pictures[i]); r--;) t[n++] = slot;
        n += tokenize(close, sizeof close - 1, 1, t + n);
    }
    n += tokenize(text, len, 0, t + n); // control tokens written in a prompt are ordinary text
    n += tokenize(tail, sizeof tail - 1, 1, t + n);
    free(text);
    if (n - slots > IM_ROWS + 64) { free(t); fatal("the prompt is %d tokens long; the most is %d", n - slots, IM_ROWS + 64); }
    *tok = t;
    return n;
}
