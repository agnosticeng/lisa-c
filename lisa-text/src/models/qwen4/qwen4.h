// lisa-text: Qwen 4 (GGUF qwen4exp): 40 blocks of gated delta rule and gated attention over four hyper-connection
// streams, 256 routed experts plus a shared one, PLE n-gram embeddings, an MTP block (blk.40) and QSA sparse attention.
#pragma once
#include "../../../../lisa-core/src/core/ops.h"
#include "../../../include/lisa.h"

enum { Q4_EOS = 248044, Q4_EOT = 248046, Q4_IMAGE = 248056, Q4_ROWS = LISA_PROMPT_ROWS }; // turn ends; what the PLE reads at an image's rows; most rows in one forward
extern int q4_ctx;       // tokens per session
extern int q4_dflash;    // a DFlash2 draft is loaded: every target forward captures the hidden rows it reads
enum { Q4_DBLOCK = 8, Q4_DRING = 2048 }; // a DFlash2 block's rows (the anchor and 7 proposals), the context positions it reads
// The rows of a decode forward at most, a verify tree's (more rows run the prompt path); of a DFlash2 cycle's verify
// step, 8 lanes' (Splash's stepRows)
enum { Q4_VROWS = 16, Q4_SROWS = 128 };
// The tokens the draft proposes from (Splash's subsets): those below Q4_DNARROW (every Latin-script and code token) or,
// wide, below Q4_DWIDE (CJK too), and the special ones from Q4_DSPECIAL on.
enum { Q4_DNARROW = 95744, Q4_DWIDE = 148288, Q4_DSPECIAL = 248000 };
// Map the model and allocate nsess sessions of ctx tokens (0: 131072, or fewer if the RAM budget allows less). draft:
// a DFlash2 draft checkpoint (a .safetensors path, its directory or a Hugging Face cache id org/name), or NULL.
void q4_load(const char *model, int nsess, int ctx, const char *draft);
int *q4_tokens(int s);   // host view of session s's tokens
void q4_clear(int s);    // empty session s's recurrent state
// Session s's state for its first n tokens to f as a cached state, its pages and recurrent states by reference, or the one
// captured in slot cap - 1 (cap 0: none); and from f, such a state (ref) or a file's, their bytes in place of the
// references. -1 on a short read or write. The GPU must be idle.
int q4_stash(int s, int cap, int n, FILE *f);
int q4_unstash(int s, int n, FILE *f, int ref);
// Splash's capture of a state inside a prompt forward: q4_cap[k] > 0 makes the next prompt forward (more than Q4_VROWS
// rows) keep, in slot k, its k-th session's recurrent, conv and PLE states after that session's row q4_cap[k] - 1;
// q4_cap_ring keeps the draft ring between the commits of the rows before and after it.
extern int q4_cap[8];
// A step encoded ahead and held (gpu_hold): q4_hold before encoding it, q4_unhold if it is dropped (the GDN cells,
// tape slots and pending paths its encoding moved to go back).
void q4_hold(void);
void q4_unhold(void);
void q4_cap_ring(int s, int k);
// A cached state's pages: their count for n tokens, their release, their bytes as a snapshot file holds them; the pool's budget past the
// sessions and the cache's reclaim
int q4_kv_pages(int n);
void q4_pages_free(const uint32_t *ids, int np);
int q4_pages_save(const uint32_t *ids, int np, FILE *f);
void q4_cache_pages(size_t bytes, int (*reclaim)(void));
// A cached state's recurrent states in a GPU slot (its last word): release, bytes, their bytes as a file holds them
void q4_state_free(int i);
size_t q4_state_bytes(void);
int q4_state_save(int i, FILE *f);
void q4_copy(int d, int s, int n); // session s's state for its first n tokens into session d (the GPU must be idle)
const char *q4_identity(void); // the model, its file sizes and the cache format: a snapshot restores only into the same
// These encode into the open submission, on the rows of the current row table (see rows, rows_seq in ops.h).
// out: 0 no logits, 1 the last row's pick after it in its session, 2 every row's pick after it in its session,
// 3 every row's pick into q4_picks.
void q4_forward(int T, int out);
void q4_verify(int T); // a forward that keeps its per-row recurrent states, for q4_restore; every row's pick into q4_picks
// Images (vision.c). q4_image: lisa_image, -1 with *err set when the picture cannot be read. Before a prompt of n tokens
// after session s's len: whether every image it reaches is known (q4_images_known); then, its tokens in place, its images
// found (images_scan) and, before a forward of the rows [from, to), those encoded, its first session's
// with `first` (q4_images_encode; 0: what it encoded for the forward is gone, begin again).
int q4_image(const void *data, size_t bytes, int *tok, const char **err);
void q4_image_free(const int *tok);
int q4_images_known(int s, int len, const int *tok, int n);
void images_scan(int s, int end);
int q4_images_encode(int s, int from, int to, int first);
// MTP block: row j pairs its token with h row j, the residual of the position before (q4_h). out as above (0 to 2).
void q4_mtp(int T, uint64_t h, int out);
void q4_mtp_head(int T, uint64_t res); // the MTP head on T residual rows: each row's pick after it in its session
// DFlash2 (with a draft loaded). q4_commit: rows r0 .. T - 1 of the current row table, which the last q4_forward ran,
// into their sessions' draft context (a session keeps its last Q4_DRING positions). q4_drafts: for each lane the block of
// its session at position p, whose anchor is tokens[p] and whose context holds every position before p (the last
// Q4_DRING), proposing from the narrow or the wide tokens; it sets the row table.
void q4_commit(int T, int r0);
void q4_drafts(int n, const int *s, const int *p, int wide, int ahead); // n sessions' blocks as one batch, for a cycle's lanes; ahead: their layers ran in the last cycle's tail
void q4_dahead(void); // after q4_dfinish, in a submission of its own: the next cycle's draft layers for the same lanes
// A verify tree (q4_tree set around its q4_forward, on dtree's row table; see q4_dverify).
extern int q4_tree;
// A DFlash2 cycle on the GPU (see qwen4.c), of up to 8 lanes and Q4_VROWS rows in all: q4_dbegin, then for each
// session its block (q4_drafts) and its lane (q4_dlane: its tree of n rows from its pending pick tokens[p]), then
// q4_dverify (every lane's tree in one target forward) and q4_dfinish, which keeps each lane's outcome.
// q4_dcycle_out(lane) once q4_dfinish completes: [0] the tokens kept (k + 1), [1 ..] the kept tokens and the new
// pending pick.
void q4_dbegin(void);
// left: the tokens the request still takes (the tree's most rows); cal: Q4_DCAL floats, the acceptance model's slope and
// 7 intercepts, then the lookup rates [6 match lengths][6 depths][4 agreements] (Splash's VerifyBudget and LookupAcceptance)
// rates, then a sampled session's temperature (0: greedy) and its cycle's 64 noise bits (two uint32 as float bits)
enum { Q4_DCAL = 8 + 6 * 6 * 4 + 3 };
void q4_dlane(int s, int p, int n, int left, const float *cal);
// Several lanes' rows by their trees' current estimates: q4_dgrow sets lane l's whole tree (after q4_drafts, before any
// q4_dlane) and q4_dgrown grows the n lanes' trees.
void q4_dgrow(int l, int s, int p, int left, const float *cal);
void q4_dgrown(int n);
void q4_dlaid(void); // after the lanes' q4_dlane: their trees, in a submission before q4_dverify's
void q4_dlay(int n, const int *s, const int *p, int T, int cap); // or, after q4_dgrown: T rows over the lanes by their trees' estimates, on the GPU
int q4_drows(int *rows); // each lane's rows then, once that submission completes and before q4_dfinish
void q4_dverify(int laid); // laid: the ticket of q4_dlaid's submission, or -1 to wait for the last one
void q4_dkeep_rows(int n, const int *ids); // rows of the last forward, kept, into the draft's context (see qwen4.c)
void q4_dfinish(void);
const int *q4_dcycle_out(int lane);
const int *q4_dcycle_rows(int lane); // the kept path's rows in its lane's rows of the forward, once q4_dfinish completes
// The cycle's labels once q4_dfinish completes: [0] the tree's label count, from [1] 4 words each (position, the draft
// probability's logit as a float, accepted, the cap as a float); [64] the lookup match's length, [65] the chain tokens
// the verify held on the kept path, [66] those the target took, from [67] their agreements with the draft; [83] the
// tree's draft rows, from [84] their estimates (floats), from [100] whether each lies on the chain's path.
const int *q4_dcycle_labels(int lane);
// A check (LISA_FORCE): the walks take ids[p] as the pick at every position p < n, in place of the target's.
void q4_dforce(const int *ids, int n);
// Copy T residual rows (q4_hcopy modes: 0 y[t] = x[ids[t]], 1 into each row's session (x[ids[t]] to its q4_hm row),
// 2 from each row's session). Sessions come from the current row table.
void q4_hcopy(int T, int mode, uint64_t x, uint64_t y, const int *ids);
uint64_t q4_rowbuf(int k); // two scratch buffers of 8 residual rows
uint64_t q4_hm(void);      // session 0's saved MTP residual row (session s: + s * sess_stride)
uint64_t q4_h(int mtp, int row); // residual row of the last target forward (mtp 0) or MTP pass (mtp 1)
int *q4_picks(void);
void q4_pick(int s, int p, int row); // session s's pick at position p again, from row `row` of the last head's logits
// Session s's sampler, which the target head's picks follow (temperature 0: greedy); no turn end before position until.
void q4_sampler(int s, float temp, int top_k, float top_p, float min_p, uint64_t seed, int until);
float *q4_logits(int row); // host view of a row of the last head's logits (Q4_VROWS rows)
int q4_vocab(void);
void q4_restore(int s, int row); // session s's recurrent state back to the one after verify row `row`
// Splash's commit of the last verify forward's kept paths (each lane's rows to the one q4_restore kept, else all)
// into its sessions' KV pages and indexer keys; a forward of final rows commits by itself.
void q4_kv_commit(void);
extern int q4_spec; // set around MTP forwards of draft rows, which no commit keeps
extern const lisa_chat q4_chat;  // how Qwen 4 writes a conversation
