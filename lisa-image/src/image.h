// lisa-image: a prompt and a seed to an image on lisa-core's GPU backend, with one of two models, each in its own
// directory: Qwen-Image-2.1-Turbo (qwen/), which also edits pictures, and FLUX.2 klein 4B (klein/), small enough for an
// iPhone. Each has the same three stages: a text encoder, a diffusion transformer and an image decoder. This header is
// what they share: the weight files, the tokenizer, the pictures, the noise, the PNG, and the dispatches of layers.c.
#pragma once
#include "../include/lisa-image.h"
#include "../../lisa-core/src/core/checks.h"
#include "../../lisa-core/src/core/gpu.h"
#include "../../lisa-core/src/core/ops.h"

enum { IM_HD = 128, IM_ZEROS = 4 * 12288 }; // a head's width in both models; the values `zeros` holds
typedef uint64_t Gpu; // a device address

// weights.c: a checkpoint's safetensors files, mapped in place, each in its slot of the GPU's weight files
enum { WEIGHT_FILES = 4 };
typedef struct { const char *name; int file, type; int64_t shape[5]; uint64_t at; } Weight; // type: 30 bf16, 0 fp32, as GGUF numbers them
void weights_root(const char *model);           // the checkpoint's directory: a directory, or a Hugging Face cache id org/name
const char *weights_path(const char *file);     // a file of it
void weights_file(int f, const char *file, const char *model_name); // file (of the directory) into slot f; model_name says what the checkpoint should be when it is missing
extern void *weights_map[WEIGHT_FILES]; extern size_t weights_size[WEIGHT_FILES];
const Weight *weight(const char *fmt, ...);     // by name; fatal when missing
Gpu weight_gpu(const Weight *w);
const uint16_t *weight_host(const Weight *w);   // of a bf16 tensor
Gpu weight_of(int64_t values, const char *fmt, ...); // the address of a bf16 tensor of that many values
char *file_text(const char *path, size_t *n);
void weights_close(void);                       // every file unmapped and every tensor forgotten (the GPU's buffers of them gone first)

// picture.c: the pictures an edit starts from. Each function that gives a text says why it failed; NULL: it did not.
typedef struct { uint8_t *rgba; int h, w; } Picture; // malloc'd; the colours not multiplied by the alpha
void source_fit(int w, int h, int side, int *ow, int *oh);      // about side x side pixels in the proportions of w x h
const char *source_sides(const void *bytes, size_t size, int *w, int *h); // of an image file, upright
const char *source_open(const void *bytes, size_t size, int side, Picture *out); // resized by source_fit
void source_over_white(const Picture *p, uint8_t *rgb);

// tokens.c: the checkpoint's tokenizer.json, given by its path in the checkpoint
void tokens_open(const char *file);
void tokens_close(void);                        // the tokenizer and the text it was read from, freed
char *tokens_nfc(const char *prompt);           // the prompt in Unicode's composed form, malloc'd: what the tokenizer expects; an empty prompt is a blank

// layers.c: the dispatches both models' transformers share. Rows are in whole tiles of 64.
extern Gpu zeros;                               // IM_ZEROS bf16 zeros: no bias, no scale
static inline int whole(int n, int tile) { return (n + tile - 1) / tile * tile; }
void affine(Gpu weight, Gpu bias, int out, int in, Gpu x, Gpu y, int rows, const char *then);
void dense(Gpu weight, int out, int in, Gpu x, Gpu y, int rows, const char *then); // y = then(weight x), bf16 rows; in, out multiples of 128 and 64
enum { RMS, RMS_PLUS, LAYER_PLUS };
void norm(int kind, Gpu weight, Gpu x, Gpu y, int rows, int width);
enum { HEADS_PLAIN, HEADS_PAIRS, HEADS_HALVES };
// x's rows into heads [head][first + row][128]: row is x's values a row (0: n * 128), stride the rows from a head to the next
void heads(int kind, Gpu x, Gpu weight, Gpu turn, Gpu y, int rows, int n, int first, int stride, int row);
void to_f32(int add, Gpu x, Gpu y, int rows, int width); // bf16 rows to fp32, or added to them
// causal: row r reads the first causal + r keys; strides: rows from a head to the next; state: attend_bytes, or 0 for one
// pass; heads: the queries' heads; out_row: the output's values a row (0: heads * 128)
typedef struct { int rows, keys, causal, share; Gpu q, k, v; int q_stride, k_stride; Gpu out, state; int heads, out_row; } Attention;
static inline size_t attend_bytes(int rows, int heads) { return (size_t)rows * heads * (IM_HD + 2) * 4; } // rows: in whole tiles
void attend(const Attention *a);
void swiglu(Gpu gate, Gpu up, int rows, int width);
// Rows `from` to `to` of every head zeroed, the GPU idle: the last tile of 128 keys reads them with a probability of 0,
// which what another stage left there (a NaN) would survive.
void clear_rows(Gpu at, int heads, int stride, int from, int to);
void dump(const char *name, Gpu at, size_t bytes); // a checks build with LISA_IMAGE_DUMP=DIR: DIR/name, the GPU idle
void dump_host(const char *name, const void *v, size_t bytes);
int feed(const char *name, void *v, size_t bytes); // a checks build with LISA_IMAGE_FEED=DIR: DIR/name in place of a stage's values; 1 when it was
void poison(Gpu from, Gpu to);                    // a checks build with LISA_IMAGE_POISON: NaNs where a stage starts
uint16_t bf16(float v);                           // rounded to the nearest even
float f32(uint16_t v);

// The models, behind include/lisa-image.h (draw.c): each opens its files and the GPU, then draws; a failure jumps out of
// either (fatal), after which end() frees what the draw held.
typedef struct {
    void (*open)(const char *model); // its files
    void (*gpu)(void);               // then lisa-core's GPU backend, once
    int (*draw)(const lisa_draw_request *r, const lisa_draw_image *images, int count, int width, int height, uint8_t *rgba);
    void (*end)(int broken);
    int edits;           // whether it takes pictures
    void (*idle)(void);  // when the scratch goes (the GPU idle): what the model kept besides goes too; NULL: nothing
    void (*close)(void); // what open and the draws kept, back as before open (the GPU's buffers already gone)
} Model;
extern const Model qwen_model, klein_model;
Gpu draw_scratch(size_t bytes); // the scratch of at least bytes, zeroed only when new; 0 if refused
int draw_keeps(size_t scratch, size_t held, size_t more); // whether a model may keep `held` bytes and `more` beside the scratch
int draw_fail(const char *fmt, ...);            // the failure of a draw, said by lisa_draw_error; -1
void draw_busy(void);                           // the draw has begun to give the GPU work: a failure from now on leaves it unusable
int klein_named(const char *model);              // whether a model's name or directory is FLUX.2 klein's

void noise(uint64_t seed, float *out, size_t n);                // noise.c: PyTorch's CPU generator in bf16
int png_write(const char *path, const uint8_t *rgba, int h, int w); // png.c: 0 when it cannot
