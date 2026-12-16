// lisa-image: Qwen-Image-2.1 on lisa-core's GPU backend: a prompt and a seed to an image, in three stages, each in its
// own file: the text encoder (encoder.c), the diffusion transformer (transformer.c), the image decoder (decoder.c).
#pragma once
#include "../include/lisa-image.h"
#include "../../lisa-core/src/core/checks.h"
#include "../../lisa-core/src/core/gpu.h"
#include "../../lisa-core/src/core/ops.h"

enum { IM_D = 4096, IM_MLP = 12288, IM_HEADS = 32, IM_HD = 128, IM_Z = 64, IM_ROWS = 4096, IM_STEPS = 16 }; // IM_ROWS: a prompt's most tokens
typedef uint64_t Gpu; // a device address

// weights.c: the checkpoint's safetensors files, mapped in place
enum { FILE_TEXT, FILE_DIT, FILE_DIT2, FILE_VAE, FILES };
typedef struct { const char *name; int file, type; int64_t shape[4]; uint64_t at; } Weight; // type: 30 bf16, 0 fp32, as GGUF numbers them
void weights_open(const char *model);          // a directory, or a Hugging Face cache id org/name
const char *weights_path(const char *file);    // a file of the checkpoint
extern void *weights_map[FILES]; extern size_t weights_size[FILES];
const Weight *weight(const char *fmt, ...);     // by name; fatal when missing
Gpu weight_gpu(const Weight *w);
const uint16_t *weight_host(const Weight *w);   // of a bf16 tensor
Gpu weight_of(int64_t values, const char *fmt, ...); // the address of a bf16 tensor of that many values
char *file_text(const char *path, size_t *n);

// tokens.c: the checkpoint's tokenizer.json
void tokens_open(void);
int tokens_prompt(const char *prompt, int *tok, int cap, int *system); // the template around it; system: its first tokens, which the transformer does not read

// layers.c: the projections and rows both transformers share. Rows are in whole tiles of 64.
extern Gpu zeros;                               // IM_MLP bf16 zeros: no bias, no scale
static inline int whole(int n, int tile) { return (n + tile - 1) / tile * tile; }
void dense(Gpu weight, int out, int in, Gpu x, Gpu y, int rows, const char *then); // y = then(weight x), bf16 rows; in, out multiples of 128 and 64
enum { RMS, RMS_PLUS, LAYER_PLUS };
void norm(int kind, Gpu weight, Gpu x, Gpu y, int rows, int width);
enum { HEADS_PLAIN, HEADS_PAIRS, HEADS_HALVES };
void heads(int kind, Gpu x, Gpu weight, Gpu turn, Gpu y, int rows, int n, int first, int stride);
typedef struct { int rows, keys, causal, share; Gpu q, k, v; int q_stride, k_stride; Gpu out, state; } Attention; // strides: rows from a head to the next; state: attend_bytes, or 0 for one pass
static inline size_t attend_bytes(int rows) { return (size_t)rows * IM_HEADS * (IM_HD + 2) * 4; } // rows: in whole tiles
void attend(const Attention *a);
void swiglu(Gpu gate, Gpu up, int rows);
// Rows `from` to `to` of every head zeroed, the GPU idle: the last tile of 128 keys reads them with a probability of 0,
// which what another stage left there (a NaN) would survive.
void clear_rows(Gpu at, int heads, int stride, int from, int to);
void dump(const char *name, Gpu at, size_t bytes); // a checks build with LISA_IMAGE_DUMP=DIR: DIR/name, the GPU idle
void dump_host(const char *name, const void *v, size_t bytes);

// The three stages. Each takes its scratch from lisa-core's alloc, so that a first pass (alloc_base(0)) counts it.
void encoder_alloc(int tokens);
void encoder_run(const int *tok, int n, int skip, Gpu out);    // the last layer's fp32 rows from `skip` on
void transformer_alloc(int rows, int h, int w, int steps);      // rows: the prompt's; h x w latents
void transformer_open(const float *sigmas, int steps);
void transformer_prompt(Gpu text, int rows);                    // fp32 rows: the keys and values every step reads
void transformer_step(int step, const float *latent, float *velocity); // [h * w][IM_Z]
void decoder_alloc(int h, int w);
void decoder_open(void);
void decoder_run(const float *latent, float *pixels);           // [16 h][16 w][4], -1 to 1

void noise(uint64_t seed, float *out, size_t n);                // noise.c: PyTorch's CPU generator in bf16
int png_write(const char *path, const uint8_t *rgba, int h, int w); // png.c: 0 when it cannot
