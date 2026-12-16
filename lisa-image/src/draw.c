// lisa-image: the interface of include/lisa-image.h: the three stages of an image, and the memory they share.
#include "image.h"

// Objective-C's autorelease pool, from C: without one the temporary references Metal hands out keep every image's
// buffers until the thread ends.
extern void *objc_autoreleasePoolPush(void);
extern void objc_autoreleasePoolPop(void *);

#define MODEL "Qwen/Qwen-Image-2.1-Turbo"
// The distilled schedule (model_index.json's sample_sigmas), then 0
static const float sigmas[] = {1.0f, 0.978453f, 0.95418f, 0.926626f, 0.89508f, 0.845148f, 0.704534f, 0.414568f, 0};
enum { STEPS = sizeof sigmas / sizeof *sigmas - 1 };
// The latents' statistics (vae/config.json)
static const float mean[IM_Z] = {
    0.5126f, 0.7721f, -0.0631f, 1.3506f, -0.7855f, -2.1025f, -0.3458f, 1.3722f, 1.8873f, -1.7177f, -0.651f, 0.2732f, 0.7562f, -0.6163f, -1.0277f, 3.8363f,
    2.021f, 0.0472f, 0.932f, 2.0087f, 2.4954f, -0.1391f, -1.4249f, 1.8464f, -0.5236f, 1.2826f, 3.7046f, -1.3035f, 2.7286f, -1.4518f, -1.9036f, -1.9955f,
    -0.0342f, -1.0265f, -0.7636f, 3.0555f, 0.0746f, -3.0751f, -0.1076f, 1.7376f, -1.0914f, -1.9435f, -0.2784f, -1.368f, 0.4809f, -0.4433f, 0.3764f, 0.5729f,
    -2.0595f, 1.096f, -1.326f, -2.0211f, -5.0179f, 0.5275f, 4.0162f, 1.8505f, 0.3026f, 1.9373f, 1.4937f, 0.2632f, 0.5547f, -1.7121f, -0.1562f, 0.0304f};
static const float deviation[IM_Z] = {
    3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.791f, 3.0785f, 3.65f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.732f, 5.0756f,
    3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f, 3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.283f, 3.5694f, 4.2467f,
    3.9037f, 3.2947f, 5.077f, 3.5075f, 3.27f, 3.4767f, 2.8063f, 5.1125f, 3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
    3.9624f, 4.0168f, 3.5643f, 4.055f, 5.5614f, 4.2963f, 4.408f, 3.4959f, 3.8747f, 3.7608f, 3.5735f, 3.149f, 3.7662f, 3.6746f, 3.4563f, 3.8161f};

static int load(const char *name, void *v, size_t bytes) { // a check's values in place of a stage's own: LISA_IMAGE_FEED=DIR
#ifdef LISA_CHECKS
    const char *dir = getenv("LISA_IMAGE_FEED"); char path[1100]; FILE *f;
    if (!dir) return 0;
    snprintf(path, sizeof path, "%s/%s", dir, name);
    if (!(f = fopen(path, "rb"))) return 0;
    if (fread(v, 1, bytes, f) != bytes) fatal("%s is too short", path);
    fclose(f);
    return 1;
#else
    (void)name; (void)v; (void)bytes;
    return 0;
#endif
}

#ifdef LISA_CHECKS // LISA_IMAGE_POISON: a stage starts from scratch full of NaNs, which shows what it reads before writing
static void poison(Gpu from, Gpu to) { if (getenv("LISA_IMAGE_POISON")) memset(host(from), 0xff, to - from); }
#else
static void poison(Gpu from, Gpu to) { (void)from; (void)to; }
#endif

static char error[256];
static int loaded, working, broken; // working: the GPU may hold work; broken: a failure left a command half encoded; nothing can follow it
static struct { float *latent, *velocity, *pixels, *reference; int *tok; Picture picture[LISA_DRAW_IMAGES_MAX]; } b; // an image's, here so that a failure's jump finds them
static int fail(const char *f, ...) { va_list v; va_start(v, f); vsnprintf(error, sizeof error, f, v); va_end(v); return -1; }
const char *lisa_draw_error(void) { return error; }

int lisa_draw_load(const char *model) {
    static int begun; jmp_buf jb;
    if (loaded) return fail("a model is already loaded");
    if (begun) return fail("the GPU could not be set up: %s", fatal_msg);
    checks_read();
    if (setjmp(jb)) { fatal_jmp = NULL; return fail("%s", fatal_msg); }
    fatal_jmp = &jb;
    weights_open(model ? model : MODEL); tokens_open();
    begun = 1;
    gpu_init((void *[FILES]){[FILE_VAE] = weights_map[FILE_VAE]}, weights_size, FILES, 16384); // the others come for their stage alone
    fatal_jmp = NULL;
    return loaded = 1, 0;
}

static void back(int f) { gpu_file_back(f, weights_map[f], weights_size[f]); }
static int draw(const lisa_draw_request *r, const lisa_draw_image *images, int count, int width, int height, uint8_t *rgba) {
    static Part part[2 * LISA_DRAW_IMAGES_MAX + 1]; int skip, parts = 0;
    size_t reference = 0; // the pictures' latent values
    for (int i = 0; i < count; i++) {
        const char *why = source_open(images[i].bytes, images[i].size, 1024, &b.picture[i]);
        if (why) return fail("image %d: %s", i + 1, why);
        dump_host(key("picture%d", i), b.picture[i].rgba, (size_t)b.picture[i].h * b.picture[i].w * 4);
        reference += (size_t)picture_rows(&b.picture[i]) * 4 * IM_Z;
    }
    if (count && !(b.reference = malloc(reference * 4))) return fail("out of memory");
    const int n = tokens_prompt(r->prompt, b.picture, count, &b.tok, &skip), rows = n - skip, h = height / 16, w = width / 16;
    const size_t values = (size_t)h * w * IM_Z, colours = (size_t)height * width * 4;
    // the transformer's context: the text between the pictures, and their latents
    const int slot = count ? picture_token() : -1;
    for (int at = skip, seen = 0, from = skip; at <= n;) {
        if (at < n && (b.tok[at] != slot || seen == count)) { at++; continue; }
        part[parts++] = (Part){.rows = at - from, .at = from - skip};
        if (at == n) break;
        const Picture *p = &b.picture[seen++]; const Part *was = parts > 1 ? &part[parts - 2] : NULL;
        part[parts++] = (Part){picture_rows(p) * 4, 0, p->h / 16, was ? was->latent + (size_t)was->rows * IM_Z : b.reference};
        from = at += picture_rows(p);
    }
    // the scratch: what outlives a stage, then the largest stage's
    Gpu text = 0, stage = 0, kept = 0; size_t most = 0;
    for (int pass = 0; pass < 2; pass++) {
        if (pass && !(kept = gpu_scratch(most))) return fail("no GPU memory for an image of %d x %d: it takes %.1f GB", width, height, most / 1e9);
        for (int i = 0; i < 4; i++) {
            alloc_base(kept);
            zeros = alloc(4 * IM_MLP * 2); text = alloc((size_t)rows * IM_D * 4); stage = alloc(0);
            if (i == 0) encoder_alloc(n, b.picture, count);
            else if (i == 1) transformer_alloc(part, parts, h, w, STEPS);
            else if (i == 2) decoder_alloc(h, w);
            else if (count) picture_encoder_alloc(b.picture, count);
            if (alloc_used() > most) most = alloc_used();
        }
    }
    b.latent = malloc(values * 4); b.velocity = malloc(values * 4); b.pixels = malloc(colours * 4);
    if (!b.latent || !b.velocity || !b.pixels) return fail("out of memory");
    dump_host("tokens", b.tok, (size_t)n * 4);

    working = 1;
    float *to = b.reference;
    for (int i = 0; i < count; i++) {
        const size_t many = (size_t)picture_rows(&b.picture[i]) * 4 * IM_Z;
        poison(stage, kept + most);
        picture_encode(&b.picture[i], to);
        for (size_t k = 0; k < many; k++) to[k] = (to[k] - mean[k % IM_Z]) / deviation[k % IM_Z];
        to += many;
    }
    if (count) { dump_host("reference", b.reference, reference * 4); load("reference", b.reference, reference * 4); }
    back(FILE_TEXT);
    poison(stage, kept + most);
    encoder_run(b.tok, n, skip, b.picture, count, text);
    gpu_file_drop(FILE_TEXT);
    dump("text", text, (size_t)rows * IM_D * 4);
    load("text", host(text), (size_t)rows * IM_D * 4);
    if (r->progress && r->progress(r->ctx, 0, STEPS)) return 1;

    noise(r->seed, b.velocity, values); // drawn a channel at a time
    for (int z = 0; z < IM_Z; z++) for (int i = 0; i < h * w; i++) b.latent[i * IM_Z + z] = b.velocity[(size_t)z * h * w + i];
    dump_host("noise", b.latent, values * 4);
    back(FILE_DIT); back(FILE_DIT2);
    poison(stage, kept + most);
    transformer_open(sigmas, STEPS);
    transformer_context(text);
    for (int i = 0; i < STEPS; i++) {
        char name[24];
        transformer_step(i, b.latent, b.velocity);
        snprintf(name, sizeof name, "velocity%d", i); dump_host(name, b.velocity, values * 4);
        for (size_t k = 0; k < values; k++) b.latent[k] += (sigmas[i + 1] - sigmas[i]) * b.velocity[k];
        if (r->progress && r->progress(r->ctx, i + 1, STEPS)) return 1;
    }
    gpu_file_drop(FILE_DIT); gpu_file_drop(FILE_DIT2);
    dump_host("latent", b.latent, values * 4);
    load("latent", b.latent, values * 4);

    for (size_t i = 0; i < values; i++) b.latent[i] = b.latent[i] * deviation[i % IM_Z] + mean[i % IM_Z];
    poison(stage, kept + most);
    decoder_open();
    decoder_run(b.latent, b.pixels);
    dump_host("pixels", b.pixels, colours * 4);
    int opaque = 1;
    for (size_t i = 0; i < colours; i++) rgba[i] = (uint8_t)rintf((b.pixels[i] * 0.5f + 0.5f) * 255);
    for (size_t i = 3; i < colours && opaque; i += 4) opaque = rgba[i] >= 250; // an opaque image has a few levels of noise there
    if (opaque) for (size_t i = 3; i < colours; i += 4) rgba[i] = 255;
    if (checks.prof) gpu_report(1);
    return 0;
}
static int draw_or_fail(const lisa_draw_request *r, const lisa_draw_image *images, int count, uint8_t *rgba) {
    const int width = r->width ? r->width : 1024, height = r->height ? r->height : 1024; jmp_buf jb;
    if (!loaded) return fail("no model is loaded");
    if (broken) return fail("an earlier failure left the GPU unusable: start the program again");
    if (!r->prompt || !rgba) return fail("no prompt, or no memory for the pixels");
    if (width < LISA_DRAW_SIDE_MIN || height < LISA_DRAW_SIDE_MIN || width > LISA_DRAW_SIDE_MAX || height > LISA_DRAW_SIDE_MAX ||
        width % LISA_DRAW_MULTIPLE || height % LISA_DRAW_MULTIPLE || (int64_t)width * height > LISA_DRAW_AREA_MAX) return fail("%d x %d is not a size it can draw", width, height);
    int code; void *const pool = objc_autoreleasePoolPush();
    if (setjmp(jb)) { code = fail("%s", fatal_msg); broken = working; }
    else { fatal_jmp = &jb; code = draw(r, images, count, width, height, rgba); }
    fatal_jmp = NULL; working = 0;
    free(b.latent); free(b.velocity); free(b.pixels); free(b.reference); free(b.tok);
    for (int i = 0; i < LISA_DRAW_IMAGES_MAX; i++) free(b.picture[i].rgba);
    memset(&b, 0, sizeof b);
    if (!broken) {
        for (int f = 0; f < FILES; f++) if (f != FILE_VAE) gpu_file_drop(f);
        gpu_scratch(0);
    }
    objc_autoreleasePoolPop(pool);
    return code;
}
int lisa_draw(const lisa_draw_request *r, uint8_t *rgba) { return draw_or_fail(r, NULL, 0, rgba); }
int lisa_draw_edit(const lisa_draw_edit_request *r, uint8_t *rgba) {
    if (r->count < 1 || r->count > LISA_DRAW_IMAGES_MAX) return fail("an edit starts from 1 to %d images, not %d", LISA_DRAW_IMAGES_MAX, r->count);
    for (int i = 0; i < r->count; i++) if (!r->images || !r->images[i].bytes || !r->images[i].size) return fail("image %d: it is empty", i + 1);
    return draw_or_fail(&r->draw, r->images, r->count, rgba);
}
int lisa_draw_fit(const lisa_draw_image *image, int side, int *width, int *height) {
    int w, h;
    if (side < LISA_DRAW_SIDE_MIN || side > 2048) return fail("a side of %d: it goes from %d to 2048", side, LISA_DRAW_SIDE_MIN);
    const char *why = image && image->bytes && image->size ? source_sides(image->bytes, image->size, &w, &h) : "it is empty";
    if (why) return fail("the image: %s", why);
    source_fit(w, h, side, width, height);
    return 0;
}
int lisa_draw_png(const char *path, const uint8_t *rgba, int width, int height) {
    return png_write(path, rgba, height, width) ? 0 : fail("cannot write %s", path);
}
