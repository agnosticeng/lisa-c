// lisa-text: Qwen 4 (GGUF qwen4exp): 40 blocks of gated delta rule and gated attention over four hyper-connection
// streams, 256 routed experts plus a shared one, PLE n-gram embeddings, an MTP block (blk.40) and QSA sparse attention.
#pragma once
#include "../models.h"

enum { Q4_EOS = 248044, Q4_EOT = 248046, Q4_IMAGE = 248056, Q4_ROWS = PROWS }; // turn ends; what the PLE reads at an image's rows; most rows in one forward
// The MTP block: 0 not in memory, 1 in memory; before the load also 2, in memory where there is room (the load settles it)
extern int q4_block;
extern int q4_dflash;    // a DFlash2 draft is loaded: every target forward captures the hidden rows it reads
enum { Q4_DBLOCK = 8, Q4_DRING = 2048 }; // a DFlash2 block's rows (the anchor and 7 proposals), the context positions it reads
// The rows of a decode forward at most, a verify tree's (more rows run the prompt path); of a DFlash2 cycle's verify
// step, 8 lanes' (Splash's stepRows)
enum { Q4_VROWS = DROWS, Q4_SROWS = 128 };
// The tokens the draft proposes from (Splash's subsets): those below Q4_DNARROW (every Latin-script and code token) or,
// wide, below Q4_DWIDE (CJK too), and the special ones from Q4_DSPECIAL on.
enum { Q4_DNARROW = 95744, Q4_DWIDE = 148288, Q4_DSPECIAL = 248000 };
// The model's functions (models.h) are qwen4.c's, load.c's, snapshot.c's and vision.c's. Besides a session's recurrent,
// conv and PLE states, a capture (cap_at) keeps the draft ring, between the commits of the rows before and after its row:
void q4_cap_ring(int s, int k);
void q4_verify(int T); // a forward that keeps its per-row recurrent states, for q4_restore; every row's pick into head_picks
// MTP block: row j pairs its token with h row j, the residual of the position before (q4_h). out as Model.forward's (0 to 2).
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
void q4_restore(int s, int row); // session s's recurrent state back to the one after verify row `row`
// Splash's commit of the last verify forward's kept paths (each lane's rows to the one q4_restore kept, else all)
// into its sessions' KV pages and indexer keys; a forward of final rows commits by itself.
void q4_kv_commit(void);
extern int q4_spec; // set around MTP forwards of draft rows, which no commit keeps
