// lisa-text: the images of the sessions' prompts and the vision tower that reads them (Splash's ops/Vision and the
// image rows of model/Runtime): a ViT of 27 blocks over 16-pixel patches, four patches merged into a row of the model.
//
// An image's rows are tokens of their session: negative ids, which no text has, made of the image's digest, the third
// one its sides in rows. Whatever compares, hashes, copies or saves tokens thus tells images apart, and a session's
// tokens alone give its rows' RoPE positions.
#include "model.h"
#include "../../../../lisa-core/src/image/image.h"
#include <CommonCrypto/CommonDigest.h>
#include <sys/mman.h>

enum { VB = 27, VD = 1152, VHEADS = 16, VHD = 72, VQK = 80, VP = 1536, VF = 4304, VFP = 4352, VM = 4 * VD, VSIDE = 48 };

// The tower's weights, in bf16 in an extent of their own, read at the first image from the mmproj file beside the model
typedef struct { uint64_t w, b; } Affine; // a projection or a LayerNorm: its weight and bias
static struct { Affine patch, norm, up, down; uint64_t table; struct { Affine norm1, qkv, out, norm2, up, down; } blk[VB]; } V;
static uint64_t weights_at, weights_end; static uint8_t *weights_host;
static uint16_t bf16(float v) { uint32_t u; memcpy(&u, &v, 4); return (uint16_t)((u + 0x7fffu + (u >> 16 & 1u)) >> 16); }
static void narrow(const Ten *t, size_t from, size_t n, uint16_t *to) { // n values from value `from` on
    if (t->ty == 30) memcpy(to, (const uint16_t *)data(t) + from, n * 2);
    else for (size_t i = 0; i < n; i++) to[i] = bf16(t->ty ? (float)((const __fp16 *)data(t))[from + i] : ((const float *)data(t))[from + i]);
}
static const Ten *tensor(const char *name, int64_t values) {
    const Ten *t = tn("%s", name);
    if (!t || (t->ty != 0 && t->ty != 1 && t->ty != 30) || t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3] != values) fatal("the vision file's %s is missing or of another type or shape", name);
    return t;
}
static uint64_t place(size_t values, uint16_t **h) {
    const uint64_t at = weights_end;
    *h = (uint16_t *)(weights_host + (at - weights_at));
    weights_end = (at + values * 2 + 255) & ~255ull;
    return at;
}
// rows x k values, stored as rr x kk (zeros past them)
static uint64_t matrix(const char *name, int rows, int k, int rr, int kk) {
    uint16_t *h;
    const Ten *t = tensor(name, (int64_t)rows * k);
    const uint64_t at = place((size_t)rr * kk, &h);
    for (int r = 0; r < rows; r++) narrow(t, (size_t)r * k, (size_t)k, h + (size_t)r * kk);
    return at;
}
static Affine affine(const char *name, int rows, int k, int rr, int kk) {
    char w[64], b[64];
    snprintf(w, sizeof w, "%s.weight", name); snprintf(b, sizeof b, "%s.bias", name);
    return (Affine){matrix(w, rows, k, rr, kk), matrix(b, 1, rows, 1, rr)};
}
static int loaded; // 1 while it loads, and after a failure
static void load(void) {
    if (loaded == 2) return;
    if (loaded) fatal("the vision file could not be read");
    const int f = gguf_vision();
    loaded = 1;
    weights_at = weights_end = gpu_extent(fsz[f] + (32 << 20), (void **)&weights_host, 0); // more than its values and the padding
    if (!weights_at) fatal("no GPU memory for the vision tower");
    uint16_t *h; // the patch embedding: [output][channel][frame][16][16] of a weight a frame
    const Ten *frame[2] = {tensor("v.patch_embd.weight", VD * VP / 2), tensor("v.patch_embd.weight.1", VD * VP / 2)};
    V.patch.w = place(VD * VP, &h);
    for (int i = 0; i < VD * 3 * 2; i++) narrow(frame[i & 1], (size_t)(i / 2) * 256, 256, h + (size_t)i * 256);
    V.patch.b = matrix("v.patch_embd.bias", 1, VD, 1, VD);
    V.table = matrix("v.position_embd.weight", VSIDE * VSIDE, VD, VSIDE * VSIDE, VD);
    for (int l = 0; l < VB; l++) {
        const struct { Affine *to; const char *name; int rows, k, rr, kk; } part[] = {
            {&V.blk[l].norm1, "ln1", 1, VD, 1, VD}, {&V.blk[l].norm2, "ln2", 1, VD, 1, VD}, {&V.blk[l].qkv, "attn_qkv", 3 * VD, VD, 3 * VD, VD},
            {&V.blk[l].out, "attn_out", VD, VD, VD, VD}, {&V.blk[l].up, "ffn_up", VF, VD, VFP, VD}, {&V.blk[l].down, "ffn_down", VD, VF, VD, VFP}};
        for (int i = 0; i < 6; i++) {
            char name[48]; snprintf(name, sizeof name, "v.blk.%d.%s", l, part[i].name);
            if (i > 1) { *part[i].to = affine(name, part[i].rows, part[i].k, part[i].rr, part[i].kk); continue; }
            char w[64], b[64]; snprintf(w, sizeof w, "%s.weight", name); snprintf(b, sizeof b, "%s.bias", name);
            *part[i].to = (Affine){matrix(w, 1, VD, 1, VD), matrix(b, 1, VD, 1, VD)};
        }
    }
    V.norm = (Affine){matrix("v.post_ln.weight", 1, VD, 1, VD), matrix("v.post_ln.bias", 1, VD, 1, VD)};
    V.up = affine("mm.0", VM, VM, VM, VM); V.down = affine("mm.2", D, VM, D, VM);
    munmap(fmap[f], fsz[f]); fmap[f] = NULL; loaded = 2;
}

// The tower's scratch, for the largest image so far: X(name, bytes) of P patches (whole row tiles of 64, key tiles of 128)
#define TOWER(X) X(pixels, P * 768) X(patches, P * VP * 2) X(cosine, P * VHD * 4) X(sine, P * VHD * 4) X(hidden, P * VD * 4) X(normed, (P + 256) * VD * 2) \
    X(qkv, (P + 256) * 3 * VD * 2) X(inter, P * VFP * 2) X(q, P * VHEADS * VQK * 2) X(k, P * VHEADS * VQK * 2) X(v, P * VHEADS * VHD * 2) X(context, P * VD * 2)
static struct { uint64_t pixels, patches, cosine, sine, hidden, normed, qkv, inter, q, k, v, context; } tw;
static uint64_t tower_at; static uint8_t *tower_host; static size_t tower_patches;
static void tower(size_t patches) {
    if (patches <= tower_patches) return;
    size_t P = 1024, bytes = 0;
    while (P < patches) P *= 2;
    gpu_idle();
    if (tower_at) gpu_drop(tower_at);
#define SIZE(f, n) bytes += ((n) + 255) & ~(size_t)255;
    TOWER(SIZE)
    if (!(tower_at = gpu_extent(bytes, (void **)&tower_host, 0))) fatal("no GPU memory for an image of %zu patches", patches);
    uint64_t at = tower_at;
#define PLACE(f, n) tw.f = at; at += ((n) + 255) & ~(size_t)255;
    TOWER(PLACE)
    tower_patches = P;
}
#ifdef __linux__
// The scratch for the largest image, taken at a load that asks for images, before the experts fill the card:
// in the machine's memory the attention reads its keys over PCIe, many times slower. The weights, read once a layer, may lie there.
size_t vision_bytes(void) {
    size_t bytes = 0; const size_t P = PICTURE_MAX / 256;
    if (!sight) return 0;
    TOWER(SIZE)
    return bytes;
}
void vision_reserve(void) { if (sight) tower(PICTURE_MAX / 256); }
#else
size_t vision_bytes(void) { return 0; }
#endif
// Splash's dense projection (ops/DenseLinear) and LayerNorm: rows of k values at x into y's rows of n, by the tile its
// thresholds for this GPU family pick
static void dense(Affine a, int n, int k, uint64_t x, uint64_t y, int rows, const char *then) {
    const int halves = 2 * ((rows + 63) / 64) * (n / 64), wide = k >= 4096 && halves >= 12 * gpu_cores(), eight = rows <= 64 || halves < 8 * gpu_cores();
    const uint32_t p[4] = {(uint32_t)rows, (uint32_t)n, (uint32_t)k, 0};
    SP(key("dense_linear_%s%s", wide ? "m64n128s4" : eight ? "m64n64s8" : "m64n64s4", then), GRID((rows + 63) / 64, n / (wide ? 128 : 64), 1, !wide && eight ? 256 : 128), p, x, a.w, a.b, y);
}
static void norm(Affine a, int rows) {
    const struct { uint32_t width; float epsilon; } p = {VD, 1e-6f};
    SP("norm_layer", GRID(rows, 1, 1, 256), p, tw.hidden, a.w, a.b, tw.normed);
}
// gh x gw patches of the pixels at tw.pixels into out's bf16 rows of D, one for each 2 x 2 patches
static void encode(int gh, int gw, uint64_t out) {
    const int T = gh * gw, keys = (T + 127) & ~127;
    const uint32_t grid[2] = {(uint32_t)gh, (uint32_t)gw}, pad[2] = {(uint32_t)T, (uint32_t)keys}, K = (uint32_t)keys;
    const struct { uint32_t rows; float scale; uint32_t head[4], row[4]; } att = {(uint32_t)T, 1 / sqrtf(VHD), {K * VQK, K * VQK, K * VHD, VHD}, {VQK, VQK, VHD, VD}};
    SP("vision_patchify", GRID(T, 1, 1, 256), grid, tw.pixels, tw.patches);
    SP("vision_prepare_positions", GRID(T, 1, 1, 256), grid, V.table, tw.hidden, tw.cosine, tw.sine);
    dense(V.patch, VD, VP, tw.patches, tw.hidden, T, "_residual");
    for (int l = 0; l < VB; l++) {
        norm(V.blk[l].norm1, T);
        dense(V.blk[l].qkv, 3 * VD, VD, tw.normed, tw.qkv, T, "");
        SP("vision_qkv_prepare", GRID(keys, 1, 1, 256), pad, tw.qkv, tw.cosine, tw.sine, tw.q, tw.k, tw.v);
        SP("dense_attention_72", GRID((T + 31) / 32, VHEADS, 1, 128), att, tw.q, tw.k, tw.v, tw.context);
        dense(V.blk[l].out, VD, VD, tw.context, tw.hidden, T, "_residual");
        norm(V.blk[l].norm2, T);
        dense(V.blk[l].up, VFP, VD, tw.normed, tw.inter, T, "_gelu_tanh");
        dense(V.blk[l].down, VD, VFP, tw.inter, tw.hidden, T, "_residual");
    }
    norm(V.norm, T);
    dense(V.up, VM, VM, tw.normed, tw.qkv, T / 4, "_gelu_erf");
    dense(V.down, D, VM, tw.qkv, out, T / 4, "");
}

// The images known: their prepared pixels, kept while held (lisa_image) and then for reuse within a budget, as Splash's
// ImageCache. Encoded when a forward first reaches their rows, into a ring of rows; one whose rows the ring took again is
// encoded again.
enum { MARK = 8 }; // the first tokens, which tell an image
static const size_t pixel_budget = 256 << 20;
typedef struct { int mark[MARK]; Picture pic; int held, row; uint64_t used; } Image; // row: in the ring, -1: not encoded
static Image *image; static int images;
static uint64_t uses, pass, ring_at; static int ring_next, ring_rows = 4 * LISA_IMAGE_ROWS; // pass: the uses before the forward
static size_t picture_bytes(const Picture *p) { return (size_t)p->h * p->w * 3; }
static int image_find(const int *tok, int n) { // by its first tokens, n of them
    for (int i = 0; i < images; i++) if (!memcmp(image[i].mark, tok, sizeof(int) * (size_t)(n < MARK ? n : MARK))) return i;
    return -1;
}
int q4_image(const void *bytes, size_t n, int *tok, const char **err) {
    uint32_t d[8];
    CC_SHA256_CTX c;
    load();
    CC_SHA256_Init(&c);
    for (size_t at = 0, k; at < n; at += k) CC_SHA256_Update(&c, (const char *)bytes + at, (CC_LONG)(k = n - at < 1u << 30 ? n - at : 1u << 30));
    CC_SHA256_Final((unsigned char *)d, &c);
    int i = -1;
    for (int k = 0; k < images && i < 0; k++) { i = k; for (int j = 0; j < MARK; j++) if (j != 2 && image[k].mark[j] != (int)(d[j] | 1u << 31)) i = -1; }
    if (i < 0) {
        Image new = {.row = -1};
        if ((*err = picture_open(bytes, n, &new.pic))) return -1;
        for (int j = 0; j < MARK; j++) new.mark[j] = (int)((j == 2 ? (uint32_t)(new.pic.h / PICTURE_UNIT) << 12 | (uint32_t)(new.pic.w / PICTURE_UNIT) : d[j]) | 1u << 31);
        size_t total = picture_bytes(&new.pic);
        for (int k = 0; k < images; k++) total += picture_bytes(&image[k].pic);
        for (int old; total > pixel_budget; image[old] = image[--images]) { // the least recently used no one holds
            old = -1;
            for (int k = 0; k < images; k++) if (!image[k].held && (old < 0 || image[k].used < image[old].used)) old = k;
            if (old < 0) break;
            total -= picture_bytes(&image[old].pic); free(image[old].pic.rgb);
        }
        image = realloc(image, sizeof *image * (size_t)(images + 1));
        image[i = images++] = new;
    }
    image[i].held++; image[i].used = ++uses;
    const int rows = (int)(picture_bytes(&image[i].pic) / (3 * PICTURE_UNIT * PICTURE_UNIT));
    for (int r = 0; r < rows; r++) tok[r] = image[i].mark[r < MARK ? r : r % MARK == 2 ? 3 : r % MARK];
    return rows;
}
void q4_image_free(const int *tok) { const int i = image_find(tok, MARK); if (i >= 0 && image[i].held) image[i].held--; }

// A session's images: the tokens [at, end) of each, w a row of its grid; the RoPE position of its first, and of the token
// after it, which follows the longer side (Qwen's M-RoPE). upto: the tokens looked through, whole images; len: those
// the session had then.
typedef struct { int at, end, w, first, next; } Span;
static struct { Span *v; int n, upto, len; } seen[GSES];
static int any; // a session has had one
void images_clear(int s) { seen[s].n = seen[s].upto = seen[s].len = 0; }
// The tower's weights and extents went with the GPU's buffers; the pictures and the spans are freed
void vision_reset(void) {
    for (int i = 0; i < images; i++) free(image[i].pic.rgb);
    free(image); image = NULL; images = 0;
    for (int s = 0; s < GSES; s++) free(seen[s].v);
    memset(seen, 0, sizeof seen); any = 0;
    memset(&V, 0, sizeof V); memset(&tw, 0, sizeof tw);
    weights_at = weights_end = 0; weights_host = NULL; loaded = 0;
    tower_at = 0; tower_host = NULL; tower_patches = 0;
    uses = pass = ring_at = 0; ring_next = 0; ring_rows = 4 * LISA_IMAGE_ROWS;
}
void images_scan(int s, int end) {
    const int *tok = sess_tokens(s);
    seen[s].len = end;
    for (int at = seen[s].upto; at < end; at++) {
        if (tok[at] >= 0) continue;
        const int i = image_find(tok + at, end - at), sides = i < 0 ? end - at > 2 ? tok[at + 2] : 1 << 12 | 1 : image[i].mark[2];
        const int h = sides >> 12 & 4095, w = sides & 4095;
        uint32_t p[3]; position(s, at, p);
        seen[s].v = realloc(seen[s].v, sizeof(Span) * (size_t)(seen[s].n + 1));
        seen[s].v[seen[s].n++] = (Span){at, at + h * w, w, (int)p[0], (int)p[0] + (h > w ? h : w)};
        at += h * w - 1; any = 1;
        end = end > at ? end : at + 1;
    }
    if (end > seen[s].upto) seen[s].upto = end;
}
void position(int s, int p, uint32_t to[3]) { // Splash's ropePosition
    int at = p;
    for (int i = seen[s].n; i--;) {
        const Span *v = &seen[s].v[i];
        if (p < v->at) continue;
        if (p >= v->end) { at = p - v->end + v->next; break; }
        to[0] = (uint32_t)v->first; to[1] = to[0] + (uint32_t)((p - v->at) / v->w); to[2] = to[0] + (uint32_t)((p - v->at) % v->w);
        return;
    }
    to[0] = to[1] = to[2] = (uint32_t)at;
}
int q4_images_known(int s, int len, const int *tok, int n) {
    int at = 0;
    if (any && len && seen[s].n) { // the session may end inside one
        const Span *v = &seen[s].v[seen[s].n - 1];
        if (v->end > len && image_find(sess_tokens(s) + v->at, len - v->at) < 0) return 0;
        if (v->end > len) at = v->end - len;
    }
    for (; at < n; at++) {
        if (tok[at] >= 0) continue;
        const int i = image_find(tok + at, n - at);
        if (i < 0) return 0;
        at += (int)(picture_bytes(&image[i].pic) / (3 * PICTURE_UNIT * PICTURE_UNIT)) - 1;
    }
    return 1;
}
#define EACH_IMAGE(s, from, to, v) for (const Span *v = seen[s].v; v < seen[s].v + seen[s].n; v++) if (v->at < (to) && v->end > (from))
static Image *image_of(int s, const Span *v) {
    const int i = image_find(sess_tokens(s) + v->at, seen[s].len - v->at);
    if (i < 0) fatal("an image of session %d is gone", s);
    return &image[i];
}
int q4_images_encode(int s, int from, int to, int first) {
    static int last = -1; // the last encode's ticket
    if (first) pass = uses;
    EACH_IMAGE(s, from, to, v) {
        Image *m = image_of(s, v);
        m->used = ++uses;
        if (m->row >= 0) continue;
        const int gh = m->pic.h / 16, gw = m->pic.w / 16, rows = gh * gw / 4;
        void *unused;
        if (!ring_at && !(ring_at = gpu_extent((size_t)ring_rows * D * 2, &unused, 0))) fatal("no GPU memory for the images' rows");
        tower((size_t)gh * gw);
        if (ring_next + rows > ring_rows) ring_next = 0;
        for (int i = 0; i < images; i++) {
            const int r = image[i].row, n = (int)(picture_bytes(&image[i].pic) / (3 * PICTURE_UNIT * PICTURE_UNIT));
            if (r < 0 || r >= ring_next + rows || r + n <= ring_next) continue;
            if (image[i].used > pass) { // this forward reads it too: a ring of twice the rows, and its images again
                gpu_idle(); gpu_drop(ring_at); ring_at = 0; ring_rows *= 2; ring_next = 0;
                for (int k = 0; k < images; k++) image[k].row = -1;
                return 0;
            }
            image[i].row = -1;
        }
        if (last >= 0) gpu_wait(last); // it read the pixels these replace
        memcpy(tower_host + (tw.pixels - tower_at), m->pic.rgb, picture_bytes(&m->pic));
        gpu_begin(); gpu_reach(weights_at); gpu_reach(tower_at); gpu_reach(ring_at);
        encode(gh, gw, ring_at + (uint64_t)ring_next * D * 2);
        last = gpu_submit();
        m->row = ring_next; ring_next += rows;
    }
    return 1;
}
// Whether the current forward's T rows hold images'; with `to`, theirs replace the embeddings there, in every stream. A
// verify's rows are drafts, which are never an image's, and may be known to the GPU alone.
int image_rows(int T, uint64_t to) {
    int held = 0;
    if (!any || ver.n) return 0;
    const int *r = host(row_table);
    for (int t = 0, n; t < T; t += n) {
        const int s = r[2 * t], p = r[2 * t + 1];
        for (n = 1; t + n < T && r[2 * (t + n)] == s && r[2 * (t + n) + 1] == p + n; n++) {}
        EACH_IMAGE(s, p, p + n, v) {
            const int from = v->at > p ? v->at : p, end = v->end < p + n ? v->end : p + n;
            if (!held++ && to) gpu_reach(ring_at);
            if (to) RUN("image_rows", end - from, 1, 128, .p = {ring_at + (uint64_t)(image_of(s, v)->row + from - v->at) * D * 2, to}, .i = {t + from - p});
        }
    }
    return held;
}
