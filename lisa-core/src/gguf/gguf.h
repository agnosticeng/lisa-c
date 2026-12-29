// lisa-core: GGUF files, mapped in place (one or two shards), and a safetensors draft.
#pragma once
#include "../core/util.h"

// A tensor: its name, type, file (-1: off is a scratch address), shape and data offset. to: its place in the scratch, or
// 0 (load.c). img: its place in Splash's GGUF image (planes of 64-row tiles in lane chunk order, which its tiles read),
// or 0: of irp rows (every expert's, rounded up to 64), perm its rows' order (the kernel repack's i3), ir0 a view's first
// row (a multiple of 64: whole plane tiles). inj: a hyper mix's injection weights.
typedef struct { char name[64]; int ty, f; int64_t ne[4]; uint64_t off, to, img, inj; int irp, perm, ir0; } Ten;
extern uint8_t *fmap[4];                // mapped files: the GGUF shards, then a draft; the vision file the last
extern size_t fsz[4], fdat[4];          // mapped sizes, data section offsets
int gguf_open(const char *model);       // a .gguf path, or a Hugging Face cache id org/name:QUANT; returns the files mapped
int gguf_file(int f, const char *model, const char *quant); // the same as file f (its keys: file 0's alone), QUANT by default `quant`
int gguf_vision(void);                  // the model's vision tower: mmproj*.gguf beside its file or in the directory above; its file number
int gguf_sees(void);                    // whether there is one
void gguf_close(void);                  // every file unmapped and every table emptied, for another gguf_open (the GPU's buffers of them gone first)
const void *kv(const char *k);          // a key's value, after its type
const void *kva(const char *k, uint64_t *n); // an array's elements and count
int64_t kvi(const char *k);             // integer metadata
float kvf(const char *k);               // float metadata
Ten *tn(const char *fmt, ...);          // tensor by name, or 0
Ten *tn_at(int i);                      // tensor i of the files' tables, or 0 past the last
// A safetensors checkpoint (a .safetensors path, a directory holding model.safetensors, or a Hugging Face cache id) as
// weight file f, its BF16 and F32 tensors named "df." + name; returns its config.json's text.
const char *st_open(int f, const char *id);
