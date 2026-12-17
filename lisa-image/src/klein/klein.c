// lisa-image: FLUX.2 klein 4B's image (diffusers' Flux2KleinPipeline): its files, the prompt's template, the steps'
// schedule, the stages in turn and the memory they share.
#include "klein.h"
#include "../../../lisa-core/src/tokenizer/tokenizer.h"
#include <glob.h>
#include <strings.h>
#include <sys/stat.h>

// The quantized files beside a Hugging Face checkpoint: the transformer's, and the text encoder's, which is Qwen3 4B as it is
#define DIT_GGUF "unsloth/FLUX.2-klein-4B-GGUF"
#define TEXT_GGUF "unsloth/Qwen3-4B-GGUF"
#define QUANT "Q4_K_M"

int klein_named(const char *model) {
    char path[1100]; glob_t g = {0}; struct stat st;
    if (strcasestr(model, "klein")) return 1;
    if (stat(model, &st) || !S_ISDIR(st.st_mode)) return 0;
    snprintf(path, sizeof path, "%s/*.gguf", model);
    const int found = !glob(path, 0, NULL, &g) && g.gl_pathc;
    globfree(&g);
    return found;
}

// A directory's GGUF file whose name starts with `prefix` (and ends with -QUANT.gguf when a quant is given), as path
static void beside(const char *dir, const char *prefix, const char *quant, char *path, size_t n) {
    glob_t g = {0};
    snprintf(path, n, "%s/%s*%s%s.gguf", dir, prefix, *quant ? "-" : "", quant);
    if (glob(path, 0, NULL, &g) || !g.gl_pathc) fatal("%s has no %s*.gguf%s%s", dir, prefix, *quant ? " of " : "", quant);
    if (g.gl_pathc > 1) { globfree(&g); fatal("%s has several %s*.gguf: say which by its type, as %s:Q4_K_M", dir, prefix, dir); }
    snprintf(path, n, "%s", g.gl_pathv[0]);
    globfree(&g);
}
// black-forest-labs/FLUX.2-klein-4B[:QUANT] in the Hugging Face cache, its GGUF files from DIT_GGUF and TEXT_GGUF; or a
// directory[:QUANT] that holds the GGUF files (flux-2-klein-4b-*.gguf, Qwen3-4B-*.gguf), vae/ and tokenizer/.
static void open_model(const char *name) {
    char model[1024], quant[64] = "", dit[1200], text[1200]; struct stat st;
    snprintf(model, sizeof model, "%s", name);
    char *colon = strrchr(model, ':');
    if (colon && !strchr(colon, '/')) { snprintf(quant, sizeof quant, "%s", colon + 1); *colon = 0; }
    weights_root(model);
    if (!stat(model, &st) && S_ISDIR(st.st_mode)) {
        beside(model, "flux-2-klein", quant, dit, sizeof dit);
        beside(model, "Qwen3-4B", quant, text, sizeof text);
    } else {
        snprintf(dit, sizeof dit, "%s:%s", DIT_GGUF, *quant ? quant : QUANT);
        snprintf(text, sizeof text, "%s:%s", TEXT_GGUF, *quant ? quant : QUANT);
    }
    if (gguf_file(K_TEXT, text, QUANT) != 1) fatal("%s: the text encoder must be one file", text);
    if (gguf_file(K_DIT, dit, QUANT) != 1) fatal("%s: the transformer must be one file", dit);
    weights_file(K_VAE, "vae/diffusion_pytorch_model.safetensors", "FLUX.2 klein 4B's checkpoint (hf download black-forest-labs/FLUX.2-klein-4B)");
    tokens_open("tokenizer/tokenizer.json");
    // FLUX.2 klein 4B and Qwen3 4B, not a larger klein or another Qwen3
    const Ten *a = klein_weight("double_blocks.4.img_attn.qkv.weight"), *b = klein_weight("single_blocks.19.linear1.weight"), *c = klein_weight("blk.26.attn_q.weight");
    if (a->ne[0] != KD || b->ne[1] != 3 * KD + 2 * KMLP || tn("double_blocks.5.img_attn.qkv.weight") || tn("single_blocks.20.linear1.weight"))
        fatal("%s is not FLUX.2 klein 4B's transformer", dit);
    if (c->ne[0] != 2560 || c->ne[1] != 4096 || !tn("blk.35.attn_q.weight") || tn("blk.36.attn_q.weight")) fatal("%s is not Qwen3 4B", text);
}
static void open_gpu(void) {
    void *maps[K_FILES] = {[K_VAE] = weights_map[K_VAE]}; // the GGUF files come for their stage alone
    size_t sizes[K_FILES] = {fsz[K_TEXT], fsz[K_DIT], weights_size[K_VAE]};
    gpu_init(maps, sizes, K_FILES, 16384);
}

Ten *klein_weight(const char *fmt, ...) {
    char name[64]; va_list v; va_start(v, fmt); vsnprintf(name, sizeof name, fmt, v); va_end(v);
    Ten *t = tn("%s", name);
    if (!t) fatal("the model has no tensor %s", name);
    return t;
}
Gpu klein_vector(const Ten *t, Gpu to) {
    uint16_t *o = host(to);
    for (int64_t i = 0; i < t->ne[0]; i++)
        if (t->ty == 0) o[i] = bf16(((const float *)data(t))[i]);
        else if (t->ty == 30) o[i] = ((const uint16_t *)data(t))[i];
        else fatal("%s is neither F32 nor BF16", t->name);
    return to;
}

// The repacked images of a file's matrices: kept from one image to the next when they fit in memory beside the
// largest stage's (draw_keeps: an iOS device's, not an 8 GB iPhone's; never on macOS), each file's in a buffer of its
// own (an iPhone's buffers hold 4 GB at most), where they spare each image the files' reading and repacking (6 s on an
// iPhone 15 Pro); they go with the scratch (draw.c), and so do the next image's if it is too large to keep them. Else
// in the scratch, the text encoder's then the transformer's at the same place, which the decoder takes once they are
// done with: Metal gives a dropped buffer's memory back only later, so buffers of their own, made for each image,
// would hold them together. The file is lent to the GPU a window at a time, so that its pages and its images are
// never wired together.
enum { WINDOW = 256 << 20 };
static Gpu images;                           // the place of the images that are not kept, in the scratch
static Gpu kept[K_FILES]; static int made[K_FILES]; // the kept images' buffers, 0 when none; made: they hold the images
// Whether a matrix of file f is one the GPU reads: the transformer's all; the text encoder's in its first
// KLAYERS layers alone (the reference stops after them), not its token table, which the host reads.
static int imaged(const Ten *t, int f) {
    if (t->f != f || t->ty <= 1 || !img_bytes(t)) return 0;
    return f != K_TEXT || (!strncmp(t->name, "blk.", 4) && atoi(t->name + 4) < KLAYERS);
}
static size_t image_bytes(int f) {
    size_t bytes = 0;
    for (int i = 0; tn_at(i); i++) { const Ten *t = tn_at(i); if (imaged(t, f)) bytes += (img_bytes(t) + 255) & ~(size_t)255; }
    return bytes;
}
void klein_images(int f, Gpu at) {
    for (int i = 0; tn_at(i); i++) { Ten *t = tn_at(i); if (imaged(t, f)) t->img = at, at += (img_bytes(t) + 255) & ~(size_t)255; }
    const char *end = (const char *)fmap[f] + fsz[f];
    for (const char *from = (const char *)fmap[f] + fdat[f]; from < end; from += WINDOW) {
        const char *to = from + WINDOW < end ? from + WINDOW : end; // the matrices that begin in the window, whole
        const char *last = to;
        for (int i = 0; tn_at(i); i++) {
            const Ten *t = tn_at(i); const char *d = data(t);
            if (t->img && t->f == f && d >= from && d < to && d + (size_t)rowb(t) * t->ne[1] * t->ne[2] > last) last = d + (size_t)rowb(t) * t->ne[1] * t->ne[2];
        }
        const Gpu window = gpu_mapped(from, (size_t)(last - from));
        if (!window) fatal("no GPU memory for a window of the %s's weights", f == K_TEXT ? "text encoder" : "transformer");
        gpu_begin();
        for (int i = 0; tn_at(i); i++) {
            Ten *t = tn_at(i); const char *d = data(t);
            if (!t->img || t->f != f || d < from || d >= to) continue;
            const int file = t->f; const uint64_t off = t->off; // img_make reads the matrix at ga(t): here, in the window
            t->f = -1; t->off = window + (Gpu)(d - from);
            img_make(t);
            t->f = file; t->off = off;
        }
        gpu_submit(); gpu_idle();
        gpu_drop(window);
    }
}
static void close_model(void) { images = 0; memset(kept, 0, sizeof kept); memset(made, 0, sizeof made); klein_decoder_close(); }
static void kept_drop(void) { // the GPU idle
    for (int f = K_TEXT; f <= K_DIT; f++) if (kept[f]) { klein_images_drop(f); gpu_drop(kept[f]); kept[f] = 0; made[f] = 0; }
}
void klein_images_drop(int f) { // the images stay where they are, for the next file's to take their place
    for (int i = 0; tn_at(i); i++) if (tn_at(i)->f == f) tn_at(i)->img = 0;
}

// The prompt in Qwen3's chat template, thinking off, padded with <|endoftext|> to KTEXT tokens and cut there; the
// tokens before the padding
static int prompt_tokens(const char *prompt, int *tok) {
    static const char head[] = "<|im_start|>", tail[] = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", pad[] = "<|endoftext|>";
    char *given = tokens_nfc(prompt), *text = malloc(strlen(given) + 8);
    if (!text) fatal("out of memory");
    strcpy(text, "user\n"); strcat(text, given); free(given);
    const int len = (int)strlen(text);
    int *t = malloc(sizeof *t * ((size_t)len + 64)), padding;
    if (!t) fatal("out of memory");
    int n = tokenize(head, sizeof head - 1, 1, t);
    n += tokenize(text, len, 0, t + n); // control tokens written in a prompt are ordinary text
    n += tokenize(tail, sizeof tail - 1, 1, t + n);
    if (tokenize(pad, sizeof pad - 1, 1, &padding) != 1) fatal("the tokenizer has no %s", pad);
    if (n > KTEXT) n = KTEXT; // the reference cuts the template's end too
    memcpy(tok, t, sizeof *t * (size_t)n);
    for (int i = n; i < KTEXT; i++) tok[i] = padding;
    free(text); free(t);
    return n;
}

// The schedule (Flux2KleinPipeline, FlowMatchEulerDiscreteScheduler): KSTEPS evenly from 1, shifted by an exponential
// time shift whose mu grows with the image's latent pixels, in fp32 as numpy computes them; then 0.
static void schedule(int pixels, float *sigmas) {
    const double a1 = 8.73809524e-05, b1 = 1.89833333, a2 = 0.00016927, b2 = 0.45666666, m200 = a2 * pixels + b2, m10 = a1 * pixels + b1;
    const double a = (m200 - m10) / 190.0, mu = pixels > 4300 ? m200 : a * KSTEPS + (m200 - 200.0 * a);
    const float e = (float)exp(mu);
    for (int i = 0; i < KSTEPS; i++) {
        const float s = (float)(1.0 - (1.0 - 1.0 / KSTEPS) * i / (KSTEPS - 1)); // np.linspace(1, 1 / steps, steps)
        sigmas[i] = e / (e + (1.0f / s - 1.0f));
    }
    sigmas[KSTEPS] = 0;
}

// A stage's place in the scratch (i: 0 the encoder, 1 the transformer, 2 the decoder), with the images of its file
// unless they are kept
static void lay(int keep, int i, int h, int w, size_t text, size_t dit, Gpu *context, Gpu *stage, Gpu *work) {
    zeros = alloc(IM_ZEROS * 2); *context = alloc((size_t)KTEXT * KCTX * 2); *stage = alloc(0);
    if (i < 2) { if (!keep) images = alloc(text > dit ? text : dit); *work = alloc(0); }
    if (i == 0) klein_encoder_alloc();
    else if (i == 1) klein_transformer_alloc(h, w);
    else klein_decoder_alloc(2 * h, 2 * w);
}

static struct { uint16_t *latent, *velocity; float *latent32, *pixels; } b; // an image's, here so that a failure's jump finds them
static int draw(const lisa_draw_request *r, const lisa_draw_image *images_, int count, int width, int height, uint8_t *rgba) {
    (void)images_; (void)count;
    int tok[KTEXT]; float sigmas[KSTEPS + 1];
    const int n = prompt_tokens(r->prompt, tok), h = height / 16, w = width / 16, N = h * w;
    const size_t values = (size_t)N * KZ, colours = (size_t)height * width * 3;
    // the scratch: what outlives a stage (the context), then the largest stage's: the encoder's and the transformer's
    // after the images of their file when those are not kept
    Gpu context = 0, stage = 0, work = 0, base = 0; size_t most[2] = {0, 0}; const size_t text = image_bytes(K_TEXT), dit = image_bytes(K_DIT);
    for (int keep = 0; keep < 2; keep++)
        for (int i = 0; i < 3; i++) { alloc_base(0); lay(keep, i, h, w, text, dit, &context, &stage, &work); if (alloc_used() > most[keep]) most[keep] = alloc_used(); }
    const int held = kept[K_TEXT] != 0;
    int keep = text <= gpu_max_buffer() && dit <= gpu_max_buffer() && draw_keeps(most[1], held ? text + dit : 0, held ? 0 : text + dit);
    if (!keep) kept_drop();
    else if (!held) {
        void *at_host;
        kept[K_TEXT] = gpu_extent(text, &at_host, 1); kept[K_DIT] = kept[K_TEXT] ? gpu_extent(dit, &at_host, 1) : 0;
        if (!kept[K_DIT]) kept_drop(), keep = 0;
    }
    if (!(base = draw_scratch(most[keep]))) return draw_fail("no GPU memory for an image of %d x %d: it takes %.1f GB", width, height, most[0] / 1e9);
    for (int i = 0; i < 3; i++) { alloc_base(base); lay(keep, i, h, w, text, dit, &context, &stage, &work); }
    const size_t bytes = most[keep];
    memset(host(base), 0, stage - base); // the zeros and the context: a kept scratch holds the last image's
    b.latent = malloc(values * 2); b.velocity = malloc(values * 2); b.latent32 = malloc(values * 4); b.pixels = malloc(colours * 4);
    if (!b.latent || !b.velocity || !b.latent32 || !b.pixels) return draw_fail("out of memory");
    dump_host("tokens", tok, sizeof tok);

    draw_busy();
    if (!keep) klein_images(K_TEXT, images);
    else if (!made[K_TEXT]) klein_images(K_TEXT, kept[K_TEXT]), made[K_TEXT] = 1;
    poison(work, base + bytes);
    klein_encoder_run(tok, n, context);
    if (!keep) klein_images_drop(K_TEXT);
    dump("text", context, (size_t)KTEXT * KCTX * 2);
    feed("text", host(context), (size_t)KTEXT * KCTX * 2);
    if (r->progress && r->progress(r->ctx, 0, KSTEPS)) return 1;

    float *drawn = b.latent32; // drawn a channel at a time, in bf16
    noise(r->seed, drawn, values);
    for (int z = 0; z < KZ; z++) for (int i = 0; i < N; i++) b.latent[(size_t)i * KZ + z] = bf16(drawn[(size_t)z * N + i]);
    dump_host("noise", b.latent, values * 2);
    feed("noise", b.latent, values * 2);
    schedule(N, sigmas);
    if (!keep) klein_images(K_DIT, images);
    else if (!made[K_DIT]) klein_images(K_DIT, kept[K_DIT]), made[K_DIT] = 1;
    poison(work, base + bytes);
    klein_transformer_open(sigmas, context);
    for (int i = 0; i < KSTEPS; i++) {
        klein_transformer_step(i, b.latent, b.velocity);
        dump_host(key("velocity%d", i), b.velocity, values * 2);
        const float dt = sigmas[i + 1] - sigmas[i]; // the latents stay bf16, as the reference's
        for (size_t k = 0; k < values; k++) b.latent[k] = bf16(f32(b.latent[k]) + dt * f32(b.velocity[k]));
        if (r->progress && r->progress(r->ctx, i + 1, KSTEPS)) return 1;
    }
    if (!keep) klein_images_drop(K_DIT);
    dump_host("latent", b.latent, values * 2);
    feed("latent", b.latent, values * 2);

    // Out of the batch norm's statistics, in bf16 as the reference, and from 2 x 2 patches of 32 channels to pixels of them
    const uint16_t *mean = weight_host(weight("bn.running_mean")), *variance = weight_host(weight("bn.running_var"));
    for (int z = 0; z < KZ; z++) {
        const float deviation = f32(bf16(sqrtf(f32(bf16(f32(variance[z]) + 1e-4f)))));
        for (int i = 0; i < N; i++) {
            const float v = f32(bf16(f32(bf16(f32(b.latent[(size_t)i * KZ + z]) * deviation)) + f32(mean[z])));
            const int y = i / w * 2 + z % 4 / 2, x = i % w * 2 + z % 2; // channel z: 32 channels of 2 x 2
            b.latent32[((size_t)y * 2 * w + x) * 32 + z / 4] = v;
        }
    }
    poison(stage, base + bytes);
    klein_decoder_open();
    klein_decoder_run(b.latent32, b.pixels);
    dump_host("pixels", b.pixels, colours * 4);
    for (size_t i = 0; i < (size_t)height * width; i++) {
        for (int c = 0; c < 3; c++) rgba[i * 4 + c] = (uint8_t)rintf((b.pixels[i * 3 + c] * 0.5f + 0.5f) * 255);
        rgba[i * 4 + 3] = 255;
    }
    if (checks.prof) gpu_report(1);
    return 0;
}
static void end(int broken) {
    free(b.latent); free(b.velocity); free(b.latent32); free(b.pixels);
    memset(&b, 0, sizeof b);
    if (broken) return;
    for (int f = K_TEXT; f <= K_DIT; f++) { if (!kept[f]) klein_images_drop(f); gpu_file_drop(f); }
}
const Model klein_model = {open_model, open_gpu, draw, end, 0, kept_drop, close_model};

void klein_modulate(Gpu x, Gpu mod, int shift, int scale, Gpu y, int rows) {
    const struct { uint32_t width; float epsilon; } p = {KD, 1e-6f};
    SP("kl_modulate", GRID(rows, 1, 1, 256), p, x, mod + (size_t)shift * KD * 2, mod + (size_t)scale * KD * 2, y);
}
void klein_gate_add(Gpu hidden, Gpu x, Gpu gate, int rows) { const uint32_t width = KD; SP("kl_gate_add", GRID(rows, 1, 1, 256), width, hidden, x, gate); }
void klein_swiglu(Gpu x, int x_row, Gpu y, int y_row, int width, int rows) {
    const uint32_t p[3] = {(uint32_t)width, (uint32_t)x_row, (uint32_t)y_row};
    SP("kl_swiglu", GRID(rows, 1, 1, 256), p, x, y);
}
void klein_to_bf16(Gpu x, int width, Gpu y, int y_row, int rows) {
    const uint32_t p[2] = {(uint32_t)width, (uint32_t)y_row};
    SP("kl_to_bf16", GRID(rows, 1, 1, 256), p, x, y);
}
