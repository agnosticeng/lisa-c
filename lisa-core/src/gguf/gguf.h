// lisa-core: GGUF files, mapped in place (one or two shards), and a safetensors draft.
#pragma once
#include "../core/util.h"

typedef struct { char name[64]; int ty, f; int64_t ne[4]; uint64_t off, q8, img, inj; int q8ok, q8mix, irp; } Ten; // a tensor: type, file, shape, data offset;
// f -1: off is a scratch address (a weight converted at load). q8: a Q8_0 weight's planes for the prompt path (ops.c), q8ok once filled; q8mix: a hyper-connection up projection,
// its four streams' columns interleaved in the planes so that its tile's store mixes them (mm_mix)
// img: the weight in Splash's GGUF image (planes of 64-row tiles in lane chunk order) for the decode matrix tile (mx), or 0;
// irp its rows (every expert's), rounded up to 64
extern uint8_t *fmap[3];                // mapped files: the GGUF shards, then a draft
extern size_t fsz[3], fdat[3];          // mapped sizes, data section offsets
void gguf_open(const char *model);      // a .gguf path, or a Hugging Face cache id org/name:QUANT
const uint8_t *kv(const char *k, int *ty);
int64_t kvi(const char *k);             // integer metadata
float kvf(const char *k);               // float metadata
const uint8_t *kva(const char *k, uint64_t *n); // array metadata: its elements and count
Ten *tn(const char *fmt, ...);          // tensor by name, or 0
// A safetensors checkpoint (a .safetensors path, a directory holding model.safetensors, or a Hugging Face cache id) as
// weight file f, its BF16 and F32 tensors named prefix + name; its config.json (if any) into cfg. Returns the tensors.
int st_open(int f, const char *id, const char *prefix, char *cfg, size_t ncfg);
long json_num(const char *s, const char *key); // the first number after key in s, or -1
