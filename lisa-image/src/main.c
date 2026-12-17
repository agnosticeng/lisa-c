// lisa image: the command line over include/lisa-image.h.
#include "../include/lisa-image.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define MODEL "Qwen/Qwen-Image-2.1-Turbo"
static const char usage[] =
    "usage: lisa image -p prompt [-i picture]... [options]\n"
    "\n"
    "  -p, --prompt TEXT   what to draw, or to change; a detailed description works best\n"
    "  -i, --image FILE    a picture to start from: the prompt says what to change, or what to make of it. Up to 4, which\n"
    "                      the prompt calls <image1>, <image2> and so on\n"
    "  -o, --output FILE   the PNG to write (image.png, or image-2.png and so on when there is one)\n"
    "  --size WxH, or N    its size, or a square's side: multiples of 32 (1024x1024). 2048 has the most detail\n"
    "                      and takes about six times as long; below 768, text in the image suffers.\n"
    "                      With pictures, N keeps the proportions of the last one, at about N x N pixels (1024)\n"
    "  --seed N            the noise it starts from (random, and printed)\n"
    "  -m MODEL            a directory or a Hugging Face cache id (" MODEL "), or\n"
    "                      black-forest-labs/FLUX.2-klein-4B[:QUANT]: 4 steps, in 4 bits (Q4_K_M) unless QUANT says\n"
    "                      otherwise, from a prompt alone\n";
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }
static double last; // when the last line was printed
static int progress(void *ctx, int step, int steps) {
    const double t = now();
    if (step) fprintf(stderr, "step %d of %d: %.2f s\n", step, steps, t - last);
    else fprintf(stderr, "%s read in %.2f s\n", ctx ? "prompt and pictures" : "prompt", t - last);
    last = t;
    return 0;
}

static void *content(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb"); void *b = NULL; long size;
    if (!f) return NULL;
    if (!fseek(f, 0, SEEK_END) && (size = ftell(f)) >= 0 && (b = malloc((size_t)size + 1))) {
        rewind(f); *n = (size_t)size;
        if (fread(b, 1, *n, f) != *n) { free(b); b = NULL; }
    }
    fclose(f);
    return b;
}

#ifndef MAIN
#define MAIN main
#endif
int MAIN(int argc, char **argv) {
    const char *prompt = NULL, *out = NULL, *model = MODEL;
    int width = 1024, height = 1024, side = 1024, count = 0, seeded = 0; uint32_t seed = 0;
    lisa_draw_image images[LISA_DRAW_IMAGES_MAX]; const char *names[LISA_DRAW_IMAGES_MAX];
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) { fputs(usage, stdout); return 0; }
        if (!v) { fprintf(stderr, "lisa image: %s\n\n%s", a[0] == '-' ? "an option lacks its value, or is unknown" : "unexpected argument", usage); return 2; }
        i++;
        if (!strcmp(a, "-p") || !strcmp(a, "--prompt")) prompt = v;
        else if (!strcmp(a, "-o") || !strcmp(a, "--output")) out = v;
        else if (!strcmp(a, "-m")) model = v;
        else if (!strcmp(a, "-i") || !strcmp(a, "--image")) {
            if (count == LISA_DRAW_IMAGES_MAX) { fprintf(stderr, "lisa image: at most %d pictures\n", LISA_DRAW_IMAGES_MAX); return 2; }
            names[count++] = v;
        }
        else if (!strcmp(a, "--seed")) {
            char *e; errno = 0; const unsigned long long n = strtoull(v, &e, 10);
            if (*v < '0' || *v > '9' || *e || errno || n > UINT32_MAX) { fprintf(stderr, "lisa image: --seed takes a number from 0 to 4294967295\n"); return 2; }
            seed = (uint32_t)n; seeded = 1;
        } else if (!strcmp(a, "--size")) {
            side = 0;
            char end; const int given = sscanf(v, "%dx%d%c", &width, &height, &end);
            if (given == 1 && v[strspn(v, "0123456789")] == 0) side = height = width; // a square
            else if (given != 2) width = 0;
            if (width < 256 || height < 256 || width > LISA_DRAW_SIDE_MAX || height > LISA_DRAW_SIDE_MAX || (long)width * height > LISA_DRAW_AREA_MAX) {
                fprintf(stderr, "lisa image: --size takes WIDTHxHEIGHT, or one number for a square: multiples of 32 from 256 to %d, %.1f megapixels at most\n", LISA_DRAW_SIDE_MAX, LISA_DRAW_AREA_MAX / 1e6); return 2; }
            if (width % 32 || height % 32) {
                fprintf(stderr, "lisa image: --size takes multiples of 32; the nearest is %dx%d\n", (width + 16) / 32 * 32, (height + 16) / 32 * 32); return 2; }
        } else { fprintf(stderr, "lisa image: unknown option %s\n\n%s", a, usage); return 2; }
    }
    if (!prompt) { fputs(usage, stderr); return 2; }
    for (int i = 0; i < count; i++) if (!(images[i].bytes = content(names[i], &images[i].size))) { fprintf(stderr, "lisa image: cannot read %s: %s\n", names[i], strerror(errno)); return 1; }
    if (count && side) {
        if (side > 2048) { fprintf(stderr, "lisa image: with pictures, --size takes a side up to 2048, or WIDTHxHEIGHT\n"); return 2; }
        for (int i = 0; i < count; i++) if (lisa_draw_fit(&images[i], side, &width, &height)) { fprintf(stderr, "lisa image: %s: %s\n", names[i], lisa_draw_error()); return 1; }
    }
    if (!seeded) seed = arc4random();
    char path[32] = "image.png";
    for (int i = 2; !out && !access(path, F_OK); i++) snprintf(path, sizeof path, "image-%d.png", i);
    if (!out) out = path;
    // a path that cannot be written is told now, not after the work
    FILE *probe = fopen(out, "ab");
    if (!probe) { fprintf(stderr, "lisa image: cannot write %s: %s\n", out, strerror(errno)); return 1; }
    const long had = (fseek(probe, 0, SEEK_END), ftell(probe)); fclose(probe);
    if (!had) unlink(out);

    const double start = last = now();
    if (lisa_draw_load(model)) { fprintf(stderr, "lisa image: %s\n", lisa_draw_error()); return 1; }
    uint8_t *rgba = malloc((size_t)width * (size_t)height * 4);
    fprintf(stderr, "%dx%d, seed %u\n", width, height, seed);
    const lisa_draw_edit_request r = {{prompt, width, height, seed, progress, count ? images : NULL}, images, count};
    if (!rgba || (count ? lisa_draw_edit(&r, rgba) : lisa_draw(&r.draw, rgba)) || lisa_draw_png(out, rgba, width, height)) { fprintf(stderr, "lisa image: %s\n", rgba ? lisa_draw_error() : "out of memory"); return 1; }
    fprintf(stderr, "pixels in %.2f s\n%s: %.1f s in all\n", now() - last, out, now() - start);
    free(rgba);
    return 0;
}
