// lisa-text: what the engine asks of a model, and what the models share (pages.c, head.c). The engine (src/engine) runs
// sessions, prompts and decode steps through `model`; a draft of Qwen 4's is the engine's and Qwen 4's own affair
// (qwen4/qwen4.h), behind `mtp` and q4_dflash.
#pragma once
#include "../../../lisa-core/src/core/ops.h"
#include "../../include/lisa.h"

// The most rows of a forward, a prompt's; of a decode forward (more rows run the prompt path); the sessions at most
enum { PROWS = LISA_PROMPT_ROWS, DROWS = 16, GSES = 64 };
typedef struct {
    const char *arch;      // general.architecture
    const char *id;        // the checkpoint lisa_load takes by default, for messages
    const lisa_chat *chat; // how it writes a conversation
    int eos, eot;          // the tokens that end a turn
    int mtp;               // it has an MTP block, which drafts
    // The weights of the open GGUF (`files` files) and nsess sessions of ctx tokens (0: the model's choice, or fewer if
    // the RAM budget allows less), which sets sess_ctx; draft: a DFlash2 draft's checkpoint, or NULL.
    // least: the sessions it may come down to, and then to a shorter context, where nsess of ctx do not fit. Returns the
    // sessions.
    int (*load)(int files, int nsess, int least, int ctx, const char *draft);
    void (*unload)(void);              // everything the load set back as it was before it (the GPU's buffers and the files already gone)
    void (*clear)(int s);              // empty session s's state
    void (*copy)(int d, int s, int n); // session s's state for its first n tokens into session d (the GPU must be idle)
    // Encodes into the open submission, on the rows of the current row table (rows, rows_seq). out: 0 no logits, 1 the
    // last row's pick after it in its session, 2 every row's pick after it in its session, 3 every row's into head_picks.
    void (*forward)(int T, int out);
    // A step encoded ahead and held (gpu_hold): hold before encoding it, unhold if it is dropped (the host's side of the
    // states goes back). NULL: nothing to keep.
    void (*hold)(void), (*unhold)(void);
    // Session s's state for its first n tokens to f as a cached state, its pages and recurrent states by reference, or the
    // one captured in slot cap - 1 (cap 0: none); and from f, such a state (ref) or a file's, their bytes in place of the
    // references. -1 on a short read or write. The GPU must be idle.
    int (*stash)(int s, int cap, int n, FILE *f), (*unstash)(int s, int n, FILE *f, int ref);
    // What a cached state's last word refers to (its recurrent states in a GPU slot): release, bytes, its bytes into a file
    void (*state_free)(int i);
    size_t (*state_bytes)(void);
    int (*state_save)(int i, FILE *f);
    const char *(*identity)(void); // the model, its file sizes and the cache format: a snapshot restores only into the same
    // Images. image: lisa_image, -1 with *err set when the picture cannot be read (NULL: the model reads none). Before a
    // prompt of n tokens after session s's len: whether every image it reaches is known; then, its tokens in place, its
    // images found (scan) and, before a forward of the rows [from, to), those encoded, its first session's with `first`
    // (encode; 0: what it encoded for the forward is gone, begin again).
    int (*image)(const void *data, size_t bytes, int *tok, const char **err);
    void (*image_free)(const int *tok);
    int (*images_known)(int s, int len, const int *tok, int n);
    void (*images_scan)(int s, int end);
    int (*images_encode)(int s, int from, int to, int first);
} Model;
extern const Model qwen4, lfm3, *model; // model: the loaded one
extern int sess_ctx; // tokens per session
extern int sight; // the load was asked for images (lisa_config.vision)
extern int prompt_rows; // rows of a prompt forward at most: PROWS, or fewer where the load had to save memory
// Splash's capture of a state inside a prompt forward: cap_at[k] > 0 makes the next prompt forward (more than DROWS rows)
// keep, in slot k, its k-th session's recurrent states after that session's row cap_at[k] - 1.
extern int cap_at[8];
static inline uint64_t at_session(uint64_t buffer, int s) { return buffer + (uint64_t)s * sess_stride; }
// The bytes a load may take: the RAM less 8 GiB for the system and the programs, within what the GPU may hold, less the
// `mapped` bytes of weights that stay in memory beside them; iOS: what it allows the app
size_t ram_room(size_t mapped);
extern size_t ram_left; // what the load left of it

// head.c: a target head's logits and picks. The model sets H at its load: session 0's tokens, the sessions' samplers (8
// words each, GSES), the logits rows, the picks of out 3 and the greedy pick's partials (32 words a row); vocabulary.
extern struct Head { uint64_t tok, smp, lg, picks, part; int nv; void *copy; } H; // copy: lg's rows as the processor reads them (HSA)
// The picks of T rows of H.lg, row t the row table's t + row0, each by its session's sampler; out as Model.forward's (1 as
// 2). children: a verify's rejection tests (sampling.metal, pick's p3), or 0.
void head_pick_rows(int T, int out, int row0, uint64_t children);
int *sess_tokens(int s);      // host view of session s's tokens
int *head_picks(void);
float *head_logits(int row);  // host view of a row of the last head's logits (DROWS rows)
void head_pick(int s, int p, int row); // session s's pick at position p again, from row `row` of the last head's logits
// Session s's sampler, which the target head's picks follow (temperature 0: greedy); no turn end before position until.
void head_sampler(int s, float temp, int top_k, float top_p, float min_p, uint64_t seed, int until);

// pages.c: Splash's paged KV cache (engine/KvPool, KvCache), host side: pages of pool.tokens tokens in extents of
// pool.extent pages. A session holds a list of pages. Full pages may be shared; a session writes only from its position
// on, and a shared page it would write is copied first. The model gives a page's layout: its parts in host memory, and
// put, which writes page g as the i-th of session s where the kernels look it up.
typedef struct { uint8_t *at; size_t n; } Part;
extern struct Pool {
    uint32_t tokens, extent, parts, table; // tokens a page; pages an extent; parts a page; a session's pages at most
    size_t extent_bytes;
    Part (*part)(uint32_t g, int i);
    void (*put)(int s, int i, uint32_t g);
} pool;
extern struct Extent { uint64_t at; uint8_t *host; } extent[257]; // page g: extent[g / pool.extent], its place g % pool.extent
// The pool's start (pool set): the extents that fit the n bytes at `at` (0: none), then more as pages are needed, to
// `most` pages (0: those)
void pages_init(int nsess, uint64_t at, size_t n, uint32_t most);
void pages_need(int s, int first, int end); // session s writes positions from `first` and holds `end` tokens: its pages from first's on its own, end's covered
void pages_drop(int s);
void pages_copy(int d, int s, int n);       // session d holds the pages of s's first n tokens
// A snapshot's pages for session s's first n tokens, written to f or read from it: their bytes, or references (ref)
int pages_io(int s, int n, FILE *f, int write, int ref);
// A cached state's pages: their count for n tokens, their release, their bytes as a snapshot file holds them; the pool's
// budget past the sessions and the cache's reclaim
int pages_of(int n);
void pages_free(const uint32_t *ids, int np);
int pages_save(const uint32_t *ids, int np, FILE *f);
void pages_cache(size_t bytes, int (*reclaim)(void));
void pages_reset(void); // the pool as before pages_init: no extent, no page, no session's list
int part_io(void *p, size_t n, FILE *f, int write); // n bytes at p written to f or read from it; -1 when short
