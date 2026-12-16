// The dynamic library as an app uses it, through dlopen and include/lisa-image.h alone. `library DYLIB`: what it answers
// without a model. `library DYLIB MODEL [DIR]`: images of several sizes in one process, one stopped, refusals, the same
// image again at the end, which must come out the same; the images as PNG files in DIR.
#include "../include/lisa-image.h"
#include <dlfcn.h>
#include <mach/mach.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int (*load)(const char *), (*draw)(const lisa_draw_request *, uint8_t *), (*png)(const char *, const uint8_t *, int, int);
static const char *(*error)(void);
#define CHECK(what, ...) do { if (!(what)) { printf("FAIL: " __VA_ARGS__); printf(" (%s)\n", error ? error() : ""); exit(1); } } while (0)
static double seconds(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }
static double footprint(void) {
    task_vm_info_data_t i; mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    return task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&i, &n) ? 0 : (double)i.phys_footprint / 1e9;
}
static double most;
static int watch(void *stop, int step, int steps) {
    (void)steps;
    if (footprint() > most) most = footprint();
    return stop && step == *(const int *)stop;
}

int main(int argc, char **argv) {
    void *l = argc > 1 ? dlopen(argv[1], RTLD_NOW | RTLD_LOCAL) : NULL;
    CHECK(l, "dlopen: %s", argc > 1 ? dlerror() : "no library given");
    *(void **)&load = dlsym(l, "lisa_draw_load"); *(void **)&draw = dlsym(l, "lisa_draw"); *(void **)&png = dlsym(l, "lisa_draw_png"); *(void **)&error = dlsym(l, "lisa_draw_error");
    CHECK(load && draw && png && error, "a function is missing");
    CHECK(!dlsym(l, "gpu_init") && !dlsym(l, "fatal"), "the library exports its insides");
    uint8_t dot[4];
    lisa_draw_request r = {.prompt = "A blue teapot on a wooden table, soft window light"};
    CHECK(draw(&r, dot) == -1 && strstr(error(), "no model"), "drawing without a model");
    for (int i = 0; i < 2; i++) CHECK(load("no/such-model") == -1 && strstr(error(), "not in the Hugging Face cache"), "a missing model");
    if (argc < 3) { printf("PASS library\n"); return 0; }

    CHECK(!load(argv[2]), "load");
    CHECK(load(argv[2]) == -1, "a second load");
    static const int sizes[][2] = {{512, 512}, {1280, 736}, {256, 800}, {1024, 1024}, {512, 512}};
    uint8_t *first = NULL;
    for (int i = 0; i < 5; i++) {
        r.width = sizes[i][0]; r.height = sizes[i][1]; r.seed = 3; r.progress = watch; most = 0;
        const size_t bytes = (size_t)r.width * (size_t)r.height * 4;
        uint8_t *p = malloc(bytes); const double t = seconds();
        CHECK(!draw(&r, p), "%d x %d", r.width, r.height);
        const double took = seconds() - t, then = footprint();
        usleep(1500000); // Metal lets go of the memory a moment later
        printf("%4d x %-4d %5.1f s, %4.1f GB at most between steps, %.1f GB after, %.1f GB a moment later\n", r.width, r.height, took, most, then, footprint());
        char path[1024];
        if (argc > 3) { snprintf(path, sizeof path, "%s/library%d.png", argv[3], i); CHECK(!png(path, p, r.width, r.height), "png"); }
        if (i == 4) CHECK(!memcmp(first, p, bytes), "the same request gave another image");
        if (i == 0) first = p; else free(p);
        if (i == 1) { // between images: stopped at once and in the middle, and refusals
            uint8_t *q = malloc(512 * 512 * 4);
            r.width = r.height = 512;
            for (int stop = 0; stop < 5; stop += 3) { r.ctx = &stop; CHECK(draw(&r, q) == 1, "stopped at step %d", stop); }
            r.ctx = NULL; r.width = 500; CHECK(draw(&r, q) == -1, "a side of 500"); r.width = 512;
            char *lengthy = malloc(60001); for (int k = 0; k < 60000; k++) lengthy[k] = k % 2 ? ' ' : 'a'; lengthy[60000] = 0;
            const char *was = r.prompt; r.prompt = lengthy; CHECK(draw(&r, q) == -1 && strstr(error(), "tokens long"), "a prompt too long"); r.prompt = was;
            free(lengthy); free(q);
        }
    }
    free(first);
    printf("PASS library, with the model\n");
    return 0;
}
