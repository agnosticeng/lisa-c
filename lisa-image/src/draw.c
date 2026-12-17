// lisa-image: the interface of include/lisa-image.h, over either model (image.h): which one a load opens, and how a
// failure inside a draw comes back as its error.
#include "image.h"
#include <dispatch/dispatch.h>
#include <pthread.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#include <sys/sysctl.h>
#endif

// Objective-C's autorelease pool, from C: without one the temporary references Metal hands out keep every image's
// buffers until the thread ends.
extern void *objc_autoreleasePoolPush(void);
extern void objc_autoreleasePoolPop(void *);

#include <TargetConditionals.h>
#if TARGET_OS_IPHONE // only FLUX.2 klein fits an iPhone or iPad
#define DEFAULT "black-forest-labs/FLUX.2-klein-4B"
#else
#define DEFAULT "Qwen/Qwen-Image-2.1-Turbo"
#endif

static char error[256];
static const Model *model;
static int working, broken; // working: the GPU may hold work; broken: a failure left a command half encoded; nothing can follow it
int draw_fail(const char *f, ...) { va_list v; va_start(v, f); vsnprintf(error, sizeof error, f, v); va_end(v); return -1; }
void draw_busy(void) { working = 1; }

// The scratch the stages share, kept from one image to the next while it is large enough: Metal gives a dropped buffer's
// memory back only later, so a new one each image would briefly hold two. RELEASE seconds after the last image it goes,
// with what the model kept besides (Model.idle).
enum { RELEASE = 2 };
static pthread_mutex_t drawing = PTHREAD_MUTEX_INITIALIZER;
static Gpu scratch; static size_t scratch_bytes; static unsigned generation;
Gpu draw_scratch(size_t bytes) {
    if (scratch && scratch_bytes >= bytes) return scratch;
    scratch = 0; scratch_bytes = 0;
    if (!(scratch = gpu_scratch(bytes))) return 0;
    scratch_bytes = bytes;
    return scratch;
}
// Whether a model may keep `held` bytes, and `more` it would take, beside a scratch of `bytes`: on iOS, where reading
// the files again costs seconds, when the memory free holds what is not held yet and half a GB more (the host's
// buffers of a 1024 x 1024 image and Metal's own; a dropped buffer's memory comes back only later), and all of it is at
// most 55% of the RAM: an iPhone 15 Pro (7.7 GB) let the app take 6.1 GB and the GPU 5.5, yet ran out of pages for the
// system with 4.9 GB of buffers, and took them away. Never on macOS: FLUX.2 klein's files are read again in 0.3 s, and
// keeping them saved nothing measurable (M5 Max, images in a row).
int draw_keeps(size_t bytes, size_t held, size_t more) {
#if TARGET_OS_IPHONE
    const size_t spare = (size_t)512 << 20, scratch_more = scratch && scratch_bytes >= bytes ? 0 : bytes;
    uint64_t ram = 0; size_t n = sizeof ram;
    if (sysctlbyname("hw.memsize", &ram, &n, NULL, 0)) return 0;
    return os_proc_available_memory() > scratch_more + more + spare && bytes + held + more <= ram / 100 * 55;
#else
    (void)bytes; (void)held; (void)more;
    return 0;
#endif
}
static void release(void *at) {
    if ((unsigned)(uintptr_t)at != generation || pthread_mutex_trylock(&drawing)) return; // another image since, or one now
    if ((unsigned)(uintptr_t)at == generation && scratch && !broken) {
        gpu_scratch(0); scratch = 0; scratch_bytes = 0;
        if (model->idle) model->idle();
    }
    pthread_mutex_unlock(&drawing);
}
const char *lisa_draw_error(void) { return error; }

static int begun;
int lisa_draw_load(const char *name) {
    jmp_buf jb;
    if (model) return draw_fail("a model is already loaded: lisa_draw_unload it first");
    if (begun) return draw_fail("the GPU could not be set up: %s", fatal_msg);
    checks_read();
    if (setjmp(jb)) { fatal_jmp = NULL; return draw_fail("%s", fatal_msg); }
    fatal_jmp = &jb;
    if (!name) name = DEFAULT;
    const Model *m = klein_named(name) ? &klein_model : &qwen_model;
    m->open(name); // a failure here lets another model be tried; once the GPU is set up, none can
    begun = 1;
    m->gpu();
    fatal_jmp = NULL;
    model = m;
    return 0;
}

// Everything a load and the draws took, given back; the kernels compiled stay. Waits for a draw that runs.
void lisa_draw_unload(void) {
    pthread_mutex_lock(&drawing);
    generation++; // a release that waits finds another image since, and does nothing
    gpu_reset();
    if (model && model->close) model->close();
    weights_close(); tokens_close(); gguf_close();
    scratch = 0; scratch_bytes = 0;
    model = NULL; begun = working = broken = 0; *error = 0;
    pthread_mutex_unlock(&drawing);
}

static int draw_or_fail(const lisa_draw_request *r, const lisa_draw_image *images, int count, uint8_t *rgba) {
    const int width = r->width ? r->width : 1024, height = r->height ? r->height : 1024; jmp_buf jb;
    if (!model) return draw_fail("no model is loaded");
    if (broken) return draw_fail("an earlier failure left the GPU unusable: start the program again");
    if (!r->prompt || !rgba) return draw_fail("no prompt, or no memory for the pixels");
    if (count && !model->edits) return draw_fail("this model does not edit pictures: it draws from a prompt alone");
    if (width < LISA_DRAW_SIDE_MIN || height < LISA_DRAW_SIDE_MIN || width > LISA_DRAW_SIDE_MAX || height > LISA_DRAW_SIDE_MAX ||
        width % LISA_DRAW_MULTIPLE || height % LISA_DRAW_MULTIPLE || (int64_t)width * height > LISA_DRAW_AREA_MAX) return draw_fail("%d x %d is not a size it can draw", width, height);
#if TARGET_OS_IPHONE
    if ((int64_t)width * height > LISA_DRAW_AREA_MAX_IOS) return draw_fail("%d x %d is more than an iPhone or iPad draws: 1024 x 1024 pixels at most", width, height);
#endif
    pthread_mutex_lock(&drawing); generation++;
    int code; void *const pool = objc_autoreleasePoolPush();
    if (setjmp(jb)) { code = draw_fail("%s", fatal_msg); broken = working; }
    else { fatal_jmp = &jb; code = model->draw(r, images, count, width, height, rgba); }
    fatal_jmp = NULL; working = 0;
    model->end(broken);
    if (broken || code) {
        if (!broken) { gpu_scratch(0); if (model->idle) model->idle(); }
        scratch = 0; scratch_bytes = 0;
    }
    else dispatch_after_f(dispatch_time(DISPATCH_TIME_NOW, RELEASE * NSEC_PER_SEC), dispatch_get_global_queue(QOS_CLASS_UTILITY, 0),
                          (void *)(uintptr_t)generation, release);
    objc_autoreleasePoolPop(pool);
    pthread_mutex_unlock(&drawing);
    return code;
}
int lisa_draw(const lisa_draw_request *r, uint8_t *rgba) { return draw_or_fail(r, NULL, 0, rgba); }
int lisa_draw_edit(const lisa_draw_edit_request *r, uint8_t *rgba) {
    if (r->count < 1 || r->count > LISA_DRAW_IMAGES_MAX) return draw_fail("an edit starts from 1 to %d images, not %d", LISA_DRAW_IMAGES_MAX, r->count);
    for (int i = 0; i < r->count; i++) if (!r->images || !r->images[i].bytes || !r->images[i].size) return draw_fail("image %d: it is empty", i + 1);
    return draw_or_fail(&r->draw, r->images, r->count, rgba);
}
int lisa_draw_fit(const lisa_draw_image *image, int side, int *width, int *height) {
    int w, h;
    if (side < LISA_DRAW_SIDE_MIN || side > 2048) return draw_fail("a side of %d: it goes from %d to 2048", side, LISA_DRAW_SIDE_MIN);
    const char *why = image && image->bytes && image->size ? source_sides(image->bytes, image->size, &w, &h) : "it is empty";
    if (why) return draw_fail("the image: %s", why);
    source_fit(w, h, side, width, height);
    return 0;
}
int lisa_draw_png(const char *path, const uint8_t *rgba, int width, int height) {
    return png_write(path, rgba, height, width) ? 0 : draw_fail("cannot write %s", path);
}
