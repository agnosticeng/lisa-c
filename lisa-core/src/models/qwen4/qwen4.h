// lisa-core: Qwen 4 (GGUF qwen4exp): 40 blocks of gated delta rule and gated attention over four hyper-connection
// streams, 256 routed experts plus a shared one, PLE n-gram embeddings, an MTP block (blk.40) and QSA sparse attention.
#pragma once
#include "../../core/ops.h"
#include "../../../include/lisa.h"

enum { Q4_EOS = 248044, Q4_EOT = 248046, Q4_ROWS = LISA_PROMPT_ROWS }; // turn ends; most rows in one forward
extern int q4_ctx;       // tokens per session
extern int q4_verifying; // keep per-row recurrent states, for q4_restore
extern int q4_kv;        // key/value cache format: 16 (F16), 8 (int8, default) or 4 (int4) bits; set before q4_load
extern int q4_dflash;    // a DFlash2 draft is loaded: every target forward captures the hidden rows it reads
enum { Q4_DBLOCK = 8, Q4_DRING = 2048 };
enum { Q4_VROWS = 16 }; // rows of a decode forward at most: a DFlash2 verify tree's (more rows run the prompt path) // DFlash2 block rows (the anchor and 7 proposals), context positions it reads
// The tokens the draft proposes from (Splash's subsets): those below Q4_DNARROW (every Latin-script and code token) or,
// wide, below Q4_DWIDE (CJK too), and the special ones from Q4_DSPECIAL on.
enum { Q4_DNARROW = 95744, Q4_DWIDE = 148288, Q4_DSPECIAL = 248000 };
// Map the model and allocate nsess sessions of ctx tokens (0: 131072, or fewer if the RAM budget allows less). draft:
// a DFlash2 draft checkpoint (a .safetensors path, its directory or a Hugging Face cache id org/name), or NULL.
void q4_load(const char *model, int nsess, int ctx, const char *draft);
int *q4_tokens(int s);   // host view of session s's tokens
void q4_clear(int s);    // empty session s's recurrent state
// Session s's state for its first n tokens to f (write 1) or from f; -1 on a short read or write. The GPU must be idle.
int q4_snapshot(int s, int n, FILE *f, int write);
void q4_copy(int d, int s, int n); // session s's state for its first n tokens into session d (the GPU must be idle)
const char *q4_identity(void); // the model, its file sizes and the cache format: a snapshot restores only into the same
// These encode into the open submission, on the rows of the current row table (see rows, rows_seq in ops.h).
// out: 0 no logits, 1 the last row's pick after it in its session, 2 every row's pick after it in its session,
// 3 every row's pick into q4_picks.
void q4_forward(int T, int out);
// MTP block: row j pairs its token with h row j, the residual of the position before (q4_h). out as above (0 to 2).
void q4_mtp(int T, uint64_t h, int out);
void q4_mtp_head(int T, uint64_t res); // the MTP head on T residual rows: each row's pick after it in its session
// DFlash2 (with a draft loaded). q4_commit: rows r0 .. T - 1 of the current row table, which the last q4_forward ran,
// into their sessions' draft context (a session keeps its last Q4_DRING positions). q4_draft: the block of session s
// at position p, whose anchor is tokens[p] and whose context holds every position before p (the last Q4_DRING): its
// greedy chain of Q4_DBLOCK - 1 proposals into tokens[p + 1 ..], from the narrow or the wide tokens; it sets the row
// table.
void q4_commit(int T, int r0);
void q4_draft(int s, int p, int wide);
const float *q4_dprob(void); // the last block's proposals' draft probabilities (Q4_DBLOCK - 1), once it has run
// A verify tree (q4_tree set around its q4_forward, on dtree's row table; see q4_dverify).
extern int q4_tree;
// A DFlash2 cycle on the GPU in two parts (see qwen4.c): q4_dverify may run ahead and be dropped, q4_dfinish keeps
// its outcome. q4_dcycle_out once q4_dfinish completes: [0] the tokens kept (k + 1), [1 ..] the kept tokens and the
// new pending pick; q4_dcycle_gain: the tokens the tree of each size 1 to 16 was expected to give ([1 .. 16]).
void q4_dbase(int p); // the pending pick's position before a session's first cycle (the GPU idle)
void q4_dverify(int s, int p, int n);
void q4_dfinish(int s, int p, int n, int wide, int chain); // chain: the next cycle may take the greedy chain
const int *q4_dcycle_out(void);
const float *q4_dcycle_gain(void);
// Copy T residual rows (q4_hcopy modes: 0 y[t] = x[ids[t]], 1 into each row's session (x[ids[t]] to its q4_hm row),
// 2 from each row's session). Sessions come from the current row table.
void q4_hcopy(int T, int mode, uint64_t x, uint64_t y, const int *ids);
uint64_t q4_rowbuf(int k); // two scratch buffers of 8 residual rows
uint64_t q4_hm(void);      // session 0's saved MTP residual row (session s: + s * sess_stride)
uint64_t q4_h(int mtp, int row); // residual row of the last target forward (mtp 0) or MTP pass (mtp 1)
int *q4_picks(void);
// Session s's sampler, which the target head's picks follow (temperature 0: greedy); no turn end before position until.
void q4_sampler(int s, float temp, int top_k, float top_p, float min_p, uint64_t seed, int until);
float *q4_logits(int row); // host view of a row of the last head's logits (Q4_VROWS rows)
int q4_vocab(void);
void q4_restore(int s, int row); // session s's recurrent state back to the one after verify row `row`
extern const lisa_chat q4_chat;  // how Qwen 4 writes a conversation
