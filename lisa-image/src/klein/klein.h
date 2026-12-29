// lisa-image: FLUX.2 klein 4B in three stages, each in its own file: the text encoder, Qwen3 4B (encoder.c), the
// diffusion transformer (transformer.c), the image decoder (vae.c). klein.c runs them for an image. The encoder and the
// transformer are GGUF files, of any type lisa-core's projections read (4 bits on an iPhone); the decoder is the
// checkpoint's own bf16.
#pragma once
#include "../image.h"

enum { KD = 3072, KHEADS = 24, KMLP = 9216, KZ = 128, KTEXT = 512, KCTX = 3 * 2560, KSTEPS = 4, KLAYERS = 27 }; // KTEXT: the prompt's rows, padded; KCTX: a row of the context; KLAYERS: the text encoder's layers that run, of 36
enum { K_TEXT, K_DIT, K_VAE, K_FILES };                         // the weight files: the two GGUFs, the decoder's safetensors

// klein.c: the GGUF files' tensors
Ten *klein_weight(const char *fmt, ...);                        // by name; fatal when missing
Gpu klein_vector(const Ten *t, Gpu to);                         // a vector of F32 or bf16 values into the scratch at `to`, as bf16; its address
// The images lisa-core's projections read (img_make), of every tensor of a file that has one, in memory of their own
void klein_images(int file, Gpu at);
void klein_images_drop(int file);
// y = w x, bf16 rows; T: x's rows; y's rows hold `stride` values, from column `off`
static inline void klein_proj(const Ten *w, int T, Gpu x, Gpu y, int stride, int off) { proj('a', w, T, x, y, 0, stride, off); }

// The three stages. Each takes its scratch from lisa-core's alloc, so that a first pass (alloc_base(0)) counts it.
void klein_encoder_alloc(void);
void klein_encoder_run(const int *tok, int n, Gpu context);    // the context's bf16 rows [KTEXT][KCTX]; n: the prompt's tokens before the padding
void klein_transformer_alloc(int h, int w);                     // h x w latent pixels
void klein_transformer_open(const float *sigmas, Gpu context); // the steps' modulations; the context's first projection
void klein_transformer_step(int step, const uint16_t *latent, uint16_t *velocity); // bf16 [h * w][KZ]
void klein_decoder_alloc(int h, int w);                         // h x w latents of 32 channels: 8 h x 8 w pixels
void klein_decoder_open(void);
void klein_decoder_close(void); // its weights and places forgotten (their buffer already gone)
void klein_decoder_run(const float *latent, float *pixels);    // [h][w][32] to [8 h][8 w][3], -1 to 1

// The kernels of src/kernels/metal/image/klein.metal
void klein_modulate(Gpu x, Gpu mod, int shift, int scale, Gpu y, int rows); // LayerNorm, then (1 + scale) x + shift: mod's rows `shift`, `scale` of KD
void klein_gate_add(Gpu hidden, Gpu x, Gpu gate, int rows);    // hidden += gate x, rows of KD
void klein_swiglu(Gpu x, int x_row, Gpu y, int y_row, int width, int rows); // y = silu(x) x[width + ...]
void klein_to_bf16(Gpu x, int width, Gpu y, int y_row, int rows);
