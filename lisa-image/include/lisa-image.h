// lisa-image.h: images from prompts as a library (liblisa-image.dylib, or the sources linked in): Qwen-Image-2.1-Turbo on
// the GPU of an Apple Silicon Mac, or FLUX.2 klein 4B in 4 bits on a Mac, an iPhone or an iPad. One model per process,
// one call at a time, from any thread; calls block.
// Every function that fails says why in lisa_draw_error.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { LISA_DRAW_MULTIPLE = 32, LISA_DRAW_SIDE_MIN = 256, LISA_DRAW_SIDE_MAX = 4096, LISA_DRAW_AREA_MAX = 4600000, LISA_DRAW_STEPS = 8 }; // Qwen-Image's steps; FLUX.2 klein's are 4
// On an iPhone or iPad, at most 1024 x 1024 pixels in all: beyond it the image decoder alone takes more memory than they have
enum { LISA_DRAW_AREA_MAX_IOS = 1024 * 1024 };

typedef struct {
    const char *prompt;  // UTF-8, up to 4,000 tokens or so
    int width, height;   // multiples of 32 from 256 to 4096, 4.6 megapixels in all; 0: 1024
    uint32_t seed;       // the same seed, size and prompt give the same image
    // Called from lisa_draw when the prompt has been read (step 0), then after each of the `steps` steps; the pixels
    // follow the last. Nonzero stops the image there. NULL: none.
    int (*progress)(void *ctx, int step, int steps);
    void *ctx;
} lisa_draw_request;

// Open the model: its directory or its id in the Hugging Face cache; NULL: Qwen/Qwen-Image-2.1-Turbo, on iOS
// black-forest-labs/FLUX.2-klein-4B. Nothing is downloaded. 0 on success; after a failure it may be called again with
// another. FLUX.2 klein reads unsloth's GGUF files beside the reference's VAE and tokenizer (README.md).
int lisa_draw_load(const char *model);
// The model gone and its memory given back (GPU buffers, mapped files); then lisa_draw_load may open another, or the
// same. It waits for a draw that runs; after a failure that left the GPU unusable, it lets a load be tried again.
void lisa_draw_unload(void);

// Draw into rgba, which holds width * height * 4 bytes: rows from the top; red, green, blue, alpha (not premultiplied),
// sRGB. 0 on success, 1 when progress stopped it, -1 on failure. Qwen-Image takes about 19 GB of memory at 1024 x 1024 and
// 30 GB at 2048 x 2048, and 17 GB more for the first second or two, as the text encoder gives way to the transformer;
// FLUX.2 klein 3.3 GB at 512 x 512 and 3.8 GB at 1024 x 1024. Images drawn one after another keep
// that memory; two seconds after the last returns, all but 1 GB is free again. On an iOS device whose memory holds them
// besides (not an 8 GB iPhone's: at most 55% of the RAM), FLUX.2 klein keeps its weights too, 4 GB, from one image to
// the next, for the files' reading and repacking they spare (6 s on an iPhone 15 Pro).
int lisa_draw(const lisa_draw_request *request, uint8_t *rgba);

// Editing (Qwen-Image alone): an image made from a prompt and one to four pictures, such as "Make it night", or "Put the teapot of <image2> on
// the table of <image1>": <image1> is the first picture. An edit is `draw` as for lisa_draw, its progress, seed and size
// (0: 1024) included; the size is the result's alone, and lisa_draw_fit finds one in a picture's proportions.
enum { LISA_DRAW_IMAGES_MAX = 4 };
typedef struct {
    // An image file's content, in any format macOS reads (PNG, JPEG, HEIC, WebP...): its first frame, upright, transparency
    // kept, up to 64 million pixels, neither side more than 16 times the other. The model reads it resized to about one
    // megapixel, whatever the result's size. Used during the call only.
    const void *bytes;
    size_t size;
} lisa_draw_image;
typedef struct {
    lisa_draw_request draw;
    const lisa_draw_image *images; // in the order the prompt numbers them
    int count;                     // 1 to LISA_DRAW_IMAGES_MAX
} lisa_draw_edit_request;
// 0, 1 and -1 as lisa_draw, into the same pixels. It takes 20 GB of memory with one picture and 26 GB with four at 1024 x
// 1024, up to 34 GB at 2048 x 2048, and about 17 GB more for the first seconds (48 GB at most).
int lisa_draw_edit(const lisa_draw_edit_request *request, uint8_t *rgba);

// The size to ask for to keep a picture's proportions, as closely as multiples of 32 do, at about side x side pixels (1024,
// 2048...; 256 to 2048). Needs no model. 0 on success.
int lisa_draw_fit(const lisa_draw_image *image, int side, int *width, int *height);

// Write such pixels as a PNG file, without alpha when every pixel is opaque. 0 on success.
int lisa_draw_png(const char *path, const uint8_t *rgba, int width, int height);

const char *lisa_draw_error(void); // the last failure's message

#ifdef __cplusplus
}
#endif
