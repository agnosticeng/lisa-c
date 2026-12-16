// lisa-image: Qwen-Image-2.1 on lisa-core's GPU backend: a prompt and a seed to an image, in three stages, each in its
// own file: the text encoder (encoder.c), the diffusion transformer (transformer.c), the image decoder (vae.c). An edit
// also starts from pictures (picture.c), which the text encoder sees (vision.c) and the transformer reads as latents (vae.c).
#pragma once
#include "../include/lisa-image.h"
#include "../../lisa-core/src/core/checks.h"
#include "../../lisa-core/src/core/gpu.h"
#include "../../lisa-core/src/core/ops.h"

enum { IM_D = 4096, IM_MLP = 12288, IM_HEADS = 32, IM_HD = 128, IM_Z = 64, IM_ROWS = 4096, IM_STEPS = 16 }; // IM_ROWS: a prompt's most tokens
typedef uint64_t Gpu; // a device address

// weights.c: the checkpoint's safetensors files, mapped in place
enum { FILE_TEXT, FILE_DIT, FILE_DIT2, FILE_VAE, FILES };
typedef struct { const char *name; int file, type; int64_t shape[5]; uint64_t at; } Weight; // type: 30 bf16, 0 fp32, as GGUF numbers them
void weights_open(const char *model);          // a directory, or a Hugging Face cache id org/name
const char *weights_path(const char *file);    // a file of the checkpoint
extern void *weights_map[FILES]; extern size_t weights_size[FILES];
const Weight *weight(const char *fmt, ...);     // by name; fatal when missing
Gpu weight_gpu(const Weight *w);
const uint16_t *weight_host(const Weight *w);   // of a bf16 tensor
Gpu weight_of(int64_t values, const char *fmt, ...); // the address of a bf16 tensor of that many values
char *file_text(const char *path, size_t *n);

// picture.c: the pictures an edit starts from. Each function that gives a text says why it failed; NULL: it did not.
typedef struct { uint8_t *rgba; int h, w; } Picture; // malloc'd; the colours not multiplied by the alpha
void source_fit(int w, int h, int side, int *ow, int *oh);      // about side x side pixels in the proportions of w x h
const char *source_sides(const void *bytes, size_t size, int *w, int *h); // of an image file, upright
const char *source_open(const void *bytes, size_t size, int side, Picture *out); // resized by source_fit
void source_over_white(const Picture *p, uint8_t *rgb);
static inline int picture_rows(const Picture *p) { return p->h / 32 * (p->w / 32); } // in the prompt; four latent pixels each

// tokens.c: the checkpoint's tokenizer.json
void tokens_open(void);
int tokens_prompt(const char *prompt, const Picture *pictures, int count, int **tok, int *system); // the template around it, malloc'd; system: its first tokens, which the transformer does not read
int picture_token(void); // the token of a picture's rows

// layers.c: the projections and rows both transformers share. Rows are in whole tiles of 64.
extern Gpu zeros;                               // IM_MLP bf16 zeros: no bias, no scale
static inline int whole(int n, int tile) { return (n + tile - 1) / tile * tile; }
void affine(Gpu weight, Gpu bias, int out, int in, Gpu x, Gpu y, int rows, const char *then);
void dense(Gpu weight, int out, int in, Gpu x, Gpu y, int rows, const char *then); // y = then(weight x), bf16 rows; in, out multiples of 128 and 64
enum { RMS, RMS_PLUS, LAYER_PLUS };
void norm(int kind, Gpu weight, Gpu x, Gpu y, int rows, int width);
enum { HEADS_PLAIN, HEADS_PAIRS, HEADS_HALVES };
void heads(int kind, Gpu x, Gpu weight, Gpu turn, Gpu y, int rows, int n, int first, int stride);
void to_f32(int add, Gpu x, Gpu y, int rows); // bf16 rows of IM_D to fp32, or added to them
typedef struct { int rows, keys, causal, share; Gpu q, k, v; int q_stride, k_stride; Gpu out, state; } Attention; // causal: row r reads the first causal + r keys; strides: rows from a head to the next; state: attend_bytes, or 0 for one pass
static inline size_t attend_bytes(int rows) { return (size_t)rows * IM_HEADS * (IM_HD + 2) * 4; } // rows: in whole tiles
void attend(const Attention *a);
void swiglu(Gpu gate, Gpu up, int rows);
// Rows `from` to `to` of every head zeroed, the GPU idle: the last tile of 128 keys reads them with a probability of 0,
// which what another stage left there (a NaN) would survive.
void clear_rows(Gpu at, int heads, int stride, int from, int to);
void dump(const char *name, Gpu at, size_t bytes); // a checks build with LISA_IMAGE_DUMP=DIR: DIR/name, the GPU idle
void dump_host(const char *name, const void *v, size_t bytes);

// The three stages. Each takes its scratch from lisa-core's alloc, so that a first pass (alloc_base(0)) counts it.
void encoder_alloc(int tokens, const Picture *pictures, int count);
void encoder_run(const int *tok, int n, int skip, const Picture *pictures, int count, Gpu out); // the last layer's fp32 rows from `skip` on
enum { VISION_OUT = 4 };                                        // what the language model reads, then what it adds after its first three blocks
void vision_alloc(int patches);
void vision_open(void);
void vision_run(const Picture *p, const Gpu out[VISION_OUT]);  // bf16 rows of IM_D, picture_rows of them
typedef struct { int rows, at, h; const float *latent; } Part; // of the context: text, the encoder's rows from `at` on; or a picture's latents, h rows of them
void transformer_alloc(const Part *list, int count, int h, int w, int steps); // h x w latents; the list stays in use
void transformer_open(const float *sigmas, int steps);
void transformer_context(Gpu text);                             // fp32 rows: the keys and values every step reads
void transformer_step(int step, const float *latent, float *velocity); // [h * w][IM_Z]
void picture_encoder_alloc(const Picture *pictures, int count);
void picture_encode(const Picture *p, float *latent);          // [h / 16][w / 16][IM_Z], not normalized
void decoder_alloc(int h, int w);
void decoder_open(void);
void decoder_run(const float *latent, float *pixels);           // [16 h][16 w][4], -1 to 1

void noise(uint64_t seed, float *out, size_t n);                // noise.c: PyTorch's CPU generator in bf16
int png_write(const char *path, const uint8_t *rgba, int h, int w); // png.c: 0 when it cannot
