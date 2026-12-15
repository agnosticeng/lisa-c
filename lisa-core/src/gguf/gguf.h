// lisa-core: GGUF files, mapped in place (one or two shards), and a safetensors draft.
#pragma once
#include "../core/util.h"

typedef struct { char name[64]; int ty, f; int64_t ne[4]; uint64_t off, src, img, inj; int irp, perm, ir0; } Ten; // a tensor: type, file, shape, data offset;
// f -1: off is a scratch address (a weight converted at load, src its place in its file meanwhile). img: the weight in
// Splash's GGUF image (planes of 64-row tiles in lane chunk order), which its decode and prompt tiles read, or 0;
// irp its rows (every expert's), rounded up to 64; ir0 a view's first row in its image (a multiple of 64: whole plane
// tiles), which Splash's decode tiles read from
extern uint8_t *fmap[3];                // mapped files: the GGUF shards, then a draft
extern size_t fsz[3], fdat[3];          // mapped sizes, data section offsets
void gguf_open(const char *model);      // a .gguf path, or a Hugging Face cache id org/name:QUANT
const uint8_t *kv(const char *k, int *ty);
int64_t kvi(const char *k);             // integer metadata
float kvf(const char *k);               // float metadata
const uint8_t *kva(const char *k, uint64_t *n); // array metadata: its elements and count
Ten *tn(const char *fmt, ...);          // tensor by name, or 0
Ten *tn_at(int i);                      // tensor i of the files' tables, or 0 past the last
// A safetensors checkpoint (a .safetensors path, a directory holding model.safetensors, or a Hugging Face cache id) as
// weight file f, its BF16 and F32 tensors named prefix + name; its config.json (if any) into cfg. Returns the tensors.
int st_open(int f, const char *id, const char *prefix, char *cfg, size_t ncfg);
