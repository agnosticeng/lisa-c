// lisa-image: Qwen-Image-2.1 in three stages, each in its own file: the text encoder (encoder.c), the diffusion
// transformer (transformer.c), the image decoder (vae.c). An edit also starts from pictures (../picture.c), which the text
// encoder sees (vision.c) and the transformer reads as latents (vae.c). qwen.c runs them for an image.
#pragma once
#include "../image.h"

enum { IM_D = 4096, IM_MLP = 12288, IM_HEADS = 32, IM_Z = 64, IM_ROWS = 4096, IM_STEPS = 16 }; // IM_ROWS: a prompt's most tokens
enum { FILE_TEXT, FILE_DIT, FILE_DIT2, FILE_VAE, FILES };       // the checkpoint's weight files
static inline int picture_rows(const Picture *p) { return p->h / 32 * (p->w / 32); } // in the prompt; four latent pixels each

// prompt.c: the template around the prompt
int tokens_prompt(const char *prompt, const Picture *pictures, int count, int **tok, int *system); // malloc'd; system: its first tokens, which the transformer does not read
int picture_token(void); // the token of a picture's rows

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
void vae_close(void); // both nets' weights and places forgotten (their buffer already gone)
void decoder_run(const float *latent, float *pixels);           // [16 h][16 w][4], -1 to 1
