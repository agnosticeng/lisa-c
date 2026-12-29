// lisa serve's token choice: see constrain.h.
#include "constrain.h"
#include <lisa.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ── schema ──────────────────────────────────────────────────────────────────────────────────────

enum { S_ANY, S_OBJ, S_ARR, S_STR, S_NUM, S_INT, S_BOOL, S_NULL, S_ENUM, S_ANYOF };
enum { MAXPROPS = 64, WS = 24 }; // properties of an object; longest whitespace run (no idling on blanks)

struct Schema {
    int kind;
    int np, addl;                // object: properties, extra ones allowed (1) or not (0)
    char **names; Schema **props; uint64_t req;
    Schema *items, *extra;       // array items; the schema of extra object properties (any when NULL)
    int min, max;                // array items bounds
    char **lits; int *litn; int nlit; // enum and const: each value's JSON text
    Schema **alts; int nalt;     // anyOf
    Schema *next_alloc;          // every node of a compiled schema, to free them
};

typedef struct { const J *root; const J *key[256]; Schema *node[256]; int n; Schema *all; const char *err; } Comp;

static Schema *node(Comp *c, int kind) {
    Schema *s = calloc(1, sizeof *s);
    s->kind = kind; s->max = 1 << 30; s->next_alloc = c->all; c->all = s;
    return s;
}
static Schema *comp(Comp *c, const J *j, int depth);

static const J *resolve(Comp *c, const char *ref) {
    if (!strcmp(ref, "#")) return c->root;
    const J *at = c->root;
    if (strncmp(ref, "#/", 2)) return NULL;
    char part[256];
    for (const char *p = ref + 2; at && *p;) {
        int n = 0;
        while (*p && *p != '/' && n < 255) part[n++] = *p++;
        part[n] = 0;
        if (*p == '/') p++;
        at = jget(at, part);
    }
    return at;
}

static Schema *alt2(Comp *c, Schema *a, Schema *b) {
    Schema *s = node(c, S_ANYOF);
    s->alts = malloc(sizeof(Schema *) * 2); s->alts[0] = a; s->alts[1] = b; s->nalt = 2;
    return s;
}

static Schema *typed(Comp *c, const J *j, const char *t, int depth) {
    if (!strcmp(t, "string")) return node(c, S_STR);
    if (!strcmp(t, "number")) return node(c, S_NUM);
    if (!strcmp(t, "integer")) return node(c, S_INT);
    if (!strcmp(t, "boolean")) return node(c, S_BOOL);
    if (!strcmp(t, "null")) return node(c, S_NULL);
    if (!strcmp(t, "array")) {
        Schema *s = node(c, S_ARR);
        J *it = jget(j, "items");
        s->items = it && it->t == JOBJ ? comp(c, it, depth + 1) : node(c, S_ANY);
        s->min = (int)jnum(j, "minItems", 0);
        s->max = (int)jnum(j, "maxItems", 1 << 30);
        return s;
    }
    if (!strcmp(t, "object")) {
        Schema *s = node(c, S_OBJ);
        J *props = jget(j, "properties"), *req = jget(j, "required"), *ad = jget(j, "additionalProperties");
        s->addl = !(ad && ad->t == JBOOL && !ad->n);
        if (ad && ad->t == JOBJ) s->extra = comp(c, ad, depth + 1);
        for (J *p = props && props->t == JOBJ ? props->kid : NULL; p; p = p->next) {
            if (s->np == MAXPROPS) { c->err = "more than 64 properties in an object"; break; }
            s->names = realloc(s->names, sizeof(char *) * (s->np + 1));
            s->props = realloc(s->props, sizeof(Schema *) * (s->np + 1));
            s->names[s->np] = xstrdup(p->key);
            s->props[s->np++] = comp(c, p, depth + 1);
        }
        for (J *r = req && req->t == JARR ? req->kid : NULL; r; r = r->next)
            for (int i = 0; r->t == JSTR && i < s->np; i++) if (!strcmp(s->names[i], r->s)) s->req |= 1ull << i;
        return s;
    }
    c->err = "unknown type in the schema";
    return node(c, S_ANY);
}

static Schema *comp(Comp *c, const J *j, int depth) {
    if (depth > 64) { c->err = "the schema nests too deep"; return node(c, S_ANY); }
    if (!j || j->t == JBOOL) return node(c, S_ANY); // true (and false, which no value meets: treated as any)
    if (j->t != JOBJ) { c->err = "a schema is not an object"; return node(c, S_ANY); }
    for (int i = 0; i < c->n; i++) if (c->key[i] == j) return c->node[i]; // a $ref cycle: the node being built
    const char *ref = jstr(j, "$ref");
    if (ref) {
        const J *t = resolve(c, ref);
        if (!t) { c->err = "a $ref the schema does not define"; return node(c, S_ANY); }
        return comp(c, t, depth + 1);
    }
    Schema *s;
    J *en = jget(j, "enum"), *cn = jget(j, "const"), *any = jget(j, "anyOf");
    if (!any) any = jget(j, "oneOf");
    if (en || cn) {
        s = node(c, S_ENUM);
        for (J *v = en && en->t == JARR ? en->kid : cn; v; v = en ? v->next : NULL) {
            s->lits = realloc(s->lits, sizeof(char *) * (s->nlit + 1));
            s->litn = realloc(s->litn, sizeof(int) * (s->nlit + 1));
            s->lits[s->nlit] = strndup(v->raw, v->rawn); s->litn[s->nlit++] = (int)v->rawn;
        }
    } else if (any && any->t == JARR) {
        s = node(c, S_ANYOF);
        if (c->n < 256) { c->key[c->n] = j; c->node[c->n++] = s; }
        for (J *a = any->kid; a; a = a->next) {
            s->alts = realloc(s->alts, sizeof(Schema *) * (s->nalt + 1));
            s->alts[s->nalt++] = comp(c, a, depth + 1);
        }
        return s;
    } else {
        J *t = jget(j, "type");
        if (t && t->t == JSTR) {
            // an object or array node is registered before its children, so that a $ref back to it ends
            s = typed(c, j, t->s, depth);
        } else if (t && t->t == JARR) {
            s = node(c, S_ANYOF);
            for (J *k = t->kid; k; k = k->next) if (k->t == JSTR) {
                s->alts = realloc(s->alts, sizeof(Schema *) * (s->nalt + 1));
                s->alts[s->nalt++] = typed(c, j, k->s, depth);
            }
        } else if (jget(j, "properties")) s = typed(c, j, "object", depth);
        else if (jget(j, "items")) s = typed(c, j, "array", depth);
        else s = node(c, S_ANY);
    }
    J *nl = jget(j, "nullable");
    if (nl && nl->t == JBOOL && nl->n) s = alt2(c, s, node(c, S_NULL));
    return s;
}

Schema *schema_compile(const J *schema, const char **err) {
    Comp c = {.root = schema};
    Schema *s;
    if (!schema) { s = node(&c, S_OBJ); s->addl = 1; } // json_object: any object
    else s = comp(&c, schema, 0);
    if (c.err) { *err = c.err; schema_free(s ? c.all : NULL); return NULL; }
    // keep the whole list reachable from the root: move the root to its head
    Schema **pp = &c.all;
    while (*pp && *pp != s) pp = &(*pp)->next_alloc;
    if (*pp) { *pp = s->next_alloc; s->next_alloc = c.all; }
    return s;
}

void schema_free(Schema *s) {
    while (s) {
        Schema *n = s->next_alloc;
        for (int i = 0; i < s->np; i++) free(s->names[i]);
        for (int i = 0; i < s->nlit; i++) free(s->lits[i]);
        free(s->names); free(s->props); free(s->lits); free(s->litn); free(s->alts); free(s);
        s = n;
    }
}

// ── validation of a prefix ──────────────────────────────────────────────────────────────────────

// Each parser reads from *p (end e) and returns FAIL, MORE (the text ended inside the value: a valid prefix) or OK
// (the value ended; *p after it). With fin, the text is final: MORE becomes FAIL, except a number that may end there.
enum { FAIL = -1, MORE = 0, OK = 1 };
typedef struct { const char *e; int fin; } In;

static int ws(const char **p, const In *in) {
    int n = 0;
    while (*p < in->e && (**p == ' ' || **p == '\n' || **p == '\t' || **p == '\r')) { (*p)++; if (++n > WS) return FAIL; }
    return *p < in->e ? OK : in->fin ? OK : MORE;
}
static int lit(const char **p, const In *in, const char *w, int n) {
    int k = 0;
    while (k < n && *p + k < in->e && (*p)[k] == w[k]) k++;
    if (k == n) { *p += n; return OK; }
    if (*p + k == in->e) return in->fin ? FAIL : MORE;
    return FAIL;
}
// A JSON string; its raw bytes (quotes excluded) in [*s0, *s1).
static int str(const char **p, const In *in, const char **s0, const char **s1) {
    if (*p == in->e) return in->fin ? FAIL : MORE;
    if (**p != '"') return FAIL;
    const char *q = *p + 1;
    if (s0) *s0 = q;
    while (q < in->e) {
        unsigned char c = *q;
        if (c == '"') { if (s1) *s1 = q; *p = q + 1; return OK; }
        if (c < 0x20) return FAIL;
        if (c == '\\') {
            if (q + 1 == in->e) break;
            char x = q[1];
            if (x == 'u') {
                for (int i = 2; i < 6; i++) {
                    if (q + i == in->e) { if (s1) *s1 = in->e; return in->fin ? FAIL : MORE; }
                    char h = q[i];
                    if (!((h >= '0' && h <= '9') || ((h | 32) >= 'a' && (h | 32) <= 'f'))) return FAIL;
                }
                q += 6; continue;
            }
            if (!strchr("\"\\/bfnrt", x)) return FAIL;
            q += 2; continue;
        }
        q++;
    }
    if (s1) *s1 = in->e;
    return in->fin ? FAIL : MORE;
}
static int num(const char **p, const In *in, int integer) {
    const char *q = *p;
    int st = 0; // 0 start, 1 after '-', 2 int (0), 3 int digits, 4 '.', 5 frac, 6 'e', 7 e sign, 8 exp
    for (; q < in->e; q++) {
        char c = *q;
        int d = c >= '0' && c <= '9';
        if (st == 0 && c == '-') st = 1;
        else if ((st == 0 || st == 1) && c == '0') st = 2;
        else if ((st == 0 || st == 1) && d) st = 3;
        else if (st == 3 && d) st = 3;
        else if ((st == 2 || st == 3) && c == '.' && !integer) st = 4;
        else if ((st == 4 || st == 5) && d) st = 5;
        else if ((st == 2 || st == 3 || st == 5) && (c == 'e' || c == 'E') && !integer) st = 6;
        else if (st == 6 && (c == '+' || c == '-')) st = 7;
        else if ((st == 6 || st == 7 || st == 8) && d) st = 8;
        else break;
    }
    int done = st == 2 || st == 3 || st == 5 || st == 8;
    if (q == in->e) {
        if (in->fin) { if (!done) return FAIL; *p = q; return OK; }
        return MORE; // more digits may come
    }
    if (!done) return FAIL;
    if (st == 2 && *q >= '0' && *q <= '9') return FAIL; // no leading zeros
    *p = q;
    return OK;
}

static int val(const Schema *s, const char **p, const In *in, int depth);

static int obj(const Schema *s, const char **p, const In *in, int depth) {
    if (*p == in->e) return in->fin ? FAIL : MORE;
    if (**p != '{') return FAIL;
    (*p)++;
    uint64_t used = 0;
    int r, first = 1;
    for (;;) {
        if ((r = ws(p, in)) != OK) return r;
        if (*p == in->e) return FAIL;
        if (**p == '}') {
            if ((s->req & used) != s->req) return FAIL;
            (*p)++; return OK;
        }
        if (!first) {
            if (**p != ',') return FAIL;
            if (!s->addl && used == (s->np == 64 ? ~0ull : (1ull << s->np) - 1)) return FAIL; // nothing left to add
            (*p)++;
            if ((r = ws(p, in)) != OK) return r;
            if (*p == in->e) return FAIL;
        }
        first = 0;
        const char *k0, *k1;
        r = str(p, in, &k0, &k1);
        if (r == FAIL) return FAIL;
        // the key so far must be (a prefix of) a property not used yet, unless extra properties are allowed
        int klen = (int)(k1 - k0), match = -1, prefix = 0;
        for (int i = 0; i < s->np; i++) {
            if (used >> i & 1) continue;
            int n = (int)strlen(s->names[i]);
            if (r == OK && n == klen && !memcmp(s->names[i], k0, n)) match = i;
            if (r == MORE && klen <= n && !memcmp(s->names[i], k0, klen)) prefix = 1;
        }
        if (r == MORE) return prefix || s->addl ? MORE : FAIL;
        if (match < 0) {
            if (!s->addl) return FAIL;
            for (int i = 0; i < s->np; i++) // a used name again is a duplicate
                if ((int)strlen(s->names[i]) == klen && !memcmp(s->names[i], k0, klen)) return FAIL;
        } else used |= 1ull << match;
        if ((r = ws(p, in)) != OK) return r;
        if (*p == in->e) return FAIL;
        if (**p != ':') return FAIL;
        (*p)++;
        if ((r = ws(p, in)) != OK) return r;
        const Schema *v = match >= 0 ? s->props[match] : s->extra;
        r = v ? val(v, p, in, depth + 1) : val(NULL, p, in, depth + 1);
        if (r != OK) return r;
    }
}

static int arr(const Schema *s, const char **p, const In *in, int depth) {
    if (*p == in->e) return in->fin ? FAIL : MORE;
    if (**p != '[') return FAIL;
    (*p)++;
    int r, n = 0;
    for (;;) {
        if ((r = ws(p, in)) != OK) return r;
        if (*p == in->e) return FAIL;
        if (**p == ']') { if (n < (s ? s->min : 0)) return FAIL; (*p)++; return OK; }
        if (n) {
            if (**p != ',') return FAIL;
            (*p)++;
            if ((r = ws(p, in)) != OK) return r;
        }
        if (n >= (s ? s->max : 1 << 30)) return FAIL;
        if ((r = val(s ? s->items : NULL, p, in, depth + 1)) != OK) return r;
        n++;
    }
}

static int val(const Schema *s, const char **p, const In *in, int depth) {
    if (depth > 64) return FAIL;
    if (*p == in->e) return in->fin ? FAIL : MORE;
    int kind = s ? s->kind : S_ANY;
    char c = **p;
    switch (kind) {
    case S_ANY:
        if (c == '{') { Schema any = {.kind = S_OBJ, .addl = 1, .max = 1 << 30}; return obj(&any, p, in, depth); }
        if (c == '[') return arr(NULL, p, in, depth);
        if (c == '"') return str(p, in, NULL, NULL);
        if (c == 't') return lit(p, in, "true", 4);
        if (c == 'f') return lit(p, in, "false", 5);
        if (c == 'n') return lit(p, in, "null", 4);
        return num(p, in, 0);
    case S_OBJ: return obj(s, p, in, depth);
    case S_ARR: return arr(s, p, in, depth);
    case S_STR: return str(p, in, NULL, NULL);
    case S_NUM: return num(p, in, 0);
    case S_INT: return num(p, in, 1);
    case S_BOOL: return c == 't' ? lit(p, in, "true", 4) : lit(p, in, "false", 5);
    case S_NULL: return lit(p, in, "null", 4);
    case S_ENUM: {
        int best = -1, more = 0;
        for (int i = 0; i < s->nlit; i++) {
            const char *q = *p;
            int r = lit(&q, in, s->lits[i], s->litn[i]);
            if (r == OK && (best < 0 || s->litn[i] > s->litn[best])) best = i;
            if (r == MORE) more = 1;
        }
        if (more && !in->fin) return MORE; // a longer value may still match
        if (best < 0) return FAIL;
        *p += s->litn[best];
        return OK;
    }
    case S_ANYOF: {
        // JSON syntax decides where a value ends, so every alternative that parses ends at the same place
        int more = 0;
        const char *end = NULL;
        for (int i = 0; i < s->nalt; i++) {
            const char *q = *p;
            int r = val(s->alts[i], &q, in, depth + 1);
            if (r == OK && !end) end = q;
            if (r == MORE) more = 1;
        }
        if (end) { *p = end; return OK; }
        return more ? MORE : FAIL;
    }
    }
    return FAIL;
}

int schema_check(const Schema *s, const char *text, int n, int final) {
    In in = {text + n, final};
    const char *p = text;
    int r = ws(&p, &in);
    if (r != OK) return r == MORE ? 0 : -1;
    if (p == in.e) return final ? -1 : 0;
    r = val(s, &p, &in, 0);
    if (r != OK) return r == MORE ? 0 : -1;
    return p == in.e ? 1 : -1; // nothing after the value: the answer is the JSON, the same bytes streamed or not
}

// ── vocabulary and choice ───────────────────────────────────────────────────────────────────────

static char **pieces;
static int *plen, nvocab;

void vocab_init(void) {
    nvocab = lisa_vocab();
    pieces = malloc(sizeof(char *) * nvocab);
    plen = malloc(sizeof(int) * nvocab);
    for (int t = 0; t < nvocab; t++) {
        char b[256];
        int n = lisa_piece(t, b, sizeof b);
        pieces[t] = memcpy(malloc(n + 1), b, n); pieces[t][n] = 0; plen[t] = n;
    }
}
const char *vocab_piece(int tok, int *len) { *len = plen[tok]; return pieces[tok]; }

static uint64_t rnd(uint64_t *x) { *x ^= *x << 13; *x ^= *x >> 7; *x ^= *x << 17; return *x; }
static double unif(uint64_t *x) { return (rnd(x) >> 11) * (1.0 / 9007199254740992.0); }

// Is tok valid after content[0..n)? The end of turn only on a complete value; other tokens extend the prefix.
static Buf vb;
static int valid(const Schema *s, const char *content, int n, int tok) {
    if (lisa_eog(tok)) return schema_check(s, content, n, 1) == 1;
    if (!plen[tok]) return 0;
    vb.n = 0;
    bput(&vb, content, n); bput(&vb, pieces[tok], plen[tok]);
    return schema_check(s, vb.p, (int)vb.n, 0) >= 0;
}

typedef struct { int t; float l; } Cand;
static int by_logit(const void *a, const void *b) { const Cand *x = a, *y = b; return x->l != y->l ? (x->l < y->l ? 1 : -1) : x->t - y->t; }

// The vocabulary is read in blocks of vectors: a step's drafts wait for each pick.
#pragma GCC diagnostic ignored "-Wpsabi" // the vectors stay in this file
enum { BLOCK = 64, LANE = 8 };
typedef float Vf __attribute__((vector_size(4 * LANE)));
typedef int32_t Vi __attribute__((vector_size(4 * LANE)));
static inline Vf vload(const float *p) { Vf v; memcpy(&v, p, sizeof v); return v; }
static inline Vf vpick(Vi m, Vf a, Vf b) { return (Vf)((m & (Vi)a) | (~m & (Vi)b)); }
static float highest(const float *lg) { // of a block
    Vf m = vload(lg);
    for (int i = LANE; i < BLOCK; i += LANE) { const Vf v = vload(lg + i); m = vpick(v > m, v, m); }
    float r = m[0];
    for (int i = 1; i < LANE; i++) if (m[i] > r) r = m[i];
    return r;
}
// exp(x) for x <= 0, to about a float's precision; 0 below -87
static inline Vf vexp(Vf x) {
    const Vi in = x > -87.0f;
    x = vpick(in, x, x - x);
    const Vi k = __builtin_convertvector(x * 1.44269504f - 0.5f, Vi); // toward 0: the nearest whole number
    const Vf f = __builtin_convertvector(k, Vf), r = x - f * 0.693359375f + f * 2.12194440e-4f;
    Vf p = r * 1.9841270e-4f + 1.3888889e-3f;
    p = p * r + 8.3333333e-3f; p = p * r + 4.1666667e-2f; p = p * r + 1.6666667e-1f; p = p * r + 0.5f; p = p * r + 1.0f; p = p * r + 1.0f;
    return (Vf)((Vi)(p * (Vf)((k + 127) << 23)) & in);
}

// The k best tokens by logit, best first, the earlier token among equals.
static int topk(const float *lg, int nv, Cand *c, int k) {
    int n = 0;
    if (k >= nv) {
        for (; n < nv; n++) c[n] = (Cand){n, lg[n]};
        qsort(c, n, sizeof *c, by_logit);
        return n;
    }
    for (int t = 0; t < nv && k; t++) {
        while (n == k && t % BLOCK == 0 && t + BLOCK <= nv && highest(lg + t) <= c[n - 1].l) t += BLOCK; // most blocks hold none
        if (t == nv) break;
        if (n == k && lg[t] <= c[n - 1].l) continue;
        int i = n < k ? n++ : n - 1;
        for (; i > 0 && c[i - 1].l < lg[t]; i--) c[i] = c[i - 1];
        c[i] = (Cand){t, lg[t]};
    }
    return n;
}
// The sum of exp((logit - best) * inv) over the block at token t; over the vocabulary, block by block
static float block_mass(const float *lg, int nv, int t, float best, float inv) {
    float z = 0;
    if (t + BLOCK > nv) { for (; t < nv; t++) z += expf((lg[t] - best) * inv); return z; }
    Vf s = vexp((vload(lg + t) - best) * inv);
    for (int i = LANE; i < BLOCK; i += LANE) s += vexp((vload(lg + t + i) - best) * inv);
    for (int i = 0; i < LANE; i++) z += s[i];
    return z;
}
static double mass(const float *lg, int nv, float best, float inv) {
    double z = 0;
    for (int t = 0; t < nv; t += BLOCK) z += block_mass(lg, nv, t, best, inv);
    return z;
}

int choose(const float *lg, int nv, Sampling *sp, const Schema *s, const char *content, int n) {
    static Cand *c; static double *pr;
    if (!c) c = malloc(sizeof *c * nv), pr = malloc(sizeof *pr * nv);
    if (sp->temperature > 0) {
        // softmax at the temperature, then top_k, min_p and top_p (over what top_k kept, renormalized; without top_k, over
        // the whole vocabulary), over the best tokens only: k grows until the cuts fall inside them
        const int topp = sp->top_p < 1, cut = topp || sp->min_p > 0, most = sp->top_k > 0 ? sp->top_k : 0;
        const float inv = 1 / sp->temperature;
        double z = 0, sum, acc;
        int m, keep;
        topk(lg, nv, c, 1);
        const float best = c->l;
        if (!most) z = mass(lg, nv, best, inv);
        if (!most && !cut) { // the whole vocabulary, in token order; a refused draw is drawn again
            for (int tries = 0; tries < 16; tries++) {
                double want = unif(&sp->rng) * z, w;
                int b = 0, t;
                for (; b + BLOCK < nv && (w = block_mass(lg, nv, b, best, inv)) <= want; b += BLOCK) want -= w;
                const int end = b + BLOCK < nv ? b + BLOCK : nv;
                for (t = b; t < end && (want -= expf((lg[t] - best) * inv)) > 0; t++) {}
                if (t == end) for (t = b; b < end; b++) if (lg[b] > lg[t]) t = b; // rounding ran past the block: its likeliest
                if (!s || valid(s, content, n, t)) return t;
            }
        } else {
            for (int k = most ? most : 64;; k *= 4) {
                m = topk(lg, nv, c, k); sum = 0;
                for (int i = 0; i < m; i++) sum += pr[i] = expf((c[i].l - best) * inv);
                if (most || m < k || pr[m - 1] < sp->min_p || (topp && sum / z >= sp->top_p)) break;
            }
            if (most) z = sum;
            for (keep = 0, acc = 0; keep < m && !(keep && pr[keep] < sp->min_p) && !(topp && acc >= sp->top_p); keep++) acc += pr[keep] / z;
            for (;;) { // draw; a token the schema refuses leaves the draw, and the rest is renormalized
                int i = 0;
                sum = 0;
                for (int j = 0; j < keep; j++) sum += pr[j];
                if (sum <= 0) break;
                for (double u = unif(&sp->rng) * sum; i < keep - 1 && (u -= pr[i]) > 0; i++) {}
                if (!s || valid(s, content, n, c[i].t)) return c[i].t;
                pr[i] = 0;
            }
        }
    }
    // greedy, or nothing sampled is valid: the best valid token; rarely every likely token breaks the schema
    for (int k = s ? 64 : 1, from = 0;; k = nv) {
        const int m = topk(lg, nv, c, k);
        for (int i = from; i < m; i++) if (!s || valid(s, content, n, c[i].t)) return c[i].t;
        if (m == nv) return -1;
        from = m;
    }
}

static void piece_json(Buf *b, int tok) {
    bputs(b, "\"token\":\"");
    jesc_text(b, pieces[tok], plen[tok]);
    bputs(b, "\",\"bytes\":[");
    for (int i = 0; i < plen[tok]; i++) bprintf(b, "%s%d", i ? "," : "", (unsigned char)pieces[tok][i]);
    bputs(b, "]");
}

void logprob_entry(Buf *b, const float *lg, int nv, int tok, int top) {
    Cand c[20];
    topk(lg, nv, c, 1);
    const double lse = c->l + log(mass(lg, nv, c->l, 1));
    bputs(b, "{");
    piece_json(b, tok);
    bprintf(b, ",\"logprob\":%.6f,\"top_logprobs\":[", lg[tok] - lse);
    const int k = topk(lg, nv, c, top > 20 ? 20 : top);
    for (int i = 0; i < k; i++) {
        bputs(b, i ? ",{" : "{");
        piece_json(b, c[i].t);
        bprintf(b, ",\"logprob\":%.6f}", c[i].l - lse);
    }
    bputs(b, "]}");
}
