// lisa-image.h: images from prompts as a library (liblisa-image.dylib, or the sources linked in): Qwen-Image-2.1-Turbo on
// the GPU of an Apple Silicon Mac. One model per process, one call at a time, from any thread; calls block.
// Every function that fails says why in lisa_draw_error.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { LISA_DRAW_MULTIPLE = 32, LISA_DRAW_SIDE_MIN = 256, LISA_DRAW_SIDE_MAX = 4096, LISA_DRAW_AREA_MAX = 4600000, LISA_DRAW_STEPS = 8 };

typedef struct {
    const char *prompt;  // UTF-8, up to 4,000 tokens or so
    int width, height;   // multiples of 32 from 256 to 4096, 4.6 megapixels in all; 0: 1024
    uint32_t seed;       // the same seed, size and prompt give the same image
    // Called from lisa_draw when the prompt has been read (step 0), then after each of the `steps` steps; the pixels
    // follow the last. Nonzero stops the image there. NULL: none.
    int (*progress)(void *ctx, int step, int steps);
    void *ctx;
} lisa_draw_request;

// Open the model: its directory or its id in the Hugging Face cache; NULL: Qwen/Qwen-Image-2.1-Turbo. Nothing is
// downloaded. 0 on success; after a failure it may be called again with another.
int lisa_draw_load(const char *model);

// Draw into rgba, which holds width * height * 4 bytes: rows from the top; red, green, blue, alpha (not premultiplied),
// sRGB. 0 on success, 1 when progress stopped it, -1 on failure. It takes about 19 GB of memory at 1024 x 1024 and 30 GB at
// 2048 x 2048, and 17 GB more for the first second or two, as the text encoder gives way to the transformer. About a second
// after it returns all but 1 GB is free again.
int lisa_draw(const lisa_draw_request *request, uint8_t *rgba);

// Write such pixels as a PNG file, without alpha when every pixel is opaque. 0 on success.
int lisa_draw_png(const char *path, const uint8_t *rgba, int width, int height);

const char *lisa_draw_error(void); // the last failure's message

#ifdef __cplusplus
}
#endif
