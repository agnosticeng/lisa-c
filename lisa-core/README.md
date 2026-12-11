# lisa-core

Qwen 4 inference on Apple Silicon in plain C and Metal. No dependencies beyond the system Metal and Foundation
frameworks.

It runs the `qwen4exp` GGUF architecture of `unsloth/Qwen4-35B-A3B-GGUF` (tested with `UD-Q4_K_M`):
- 40 blocks: 30 gated delta rule (recurrent) and 10 gated attention, over four hyper-connection streams.
- 256 routed experts (top 8) plus a shared expert.
- PLE n-gram embeddings.
- The MTP block (`blk.40`) for speculative decoding, or a DFlash2 draft (`incoai/Qwen4-35B-A3B-DFlash2`) in its place.
- QSA sparse attention up to the model's 1,048,576-token context.

Text only (the vision projector is not run yet). Greedy or sampled decoding, both with MTP or DFlash2 drafts.

## Layout

| Path | Role |
| --- | --- |
| `src/main.c` | Command line: sessions, prompt processing, serial / MTP / multi-session decoding |
| `src/core/` | `gpu.h` backend interface, `ops` dispatch helpers (scratch, row tables, projections), `util.h` |
| `src/gguf/` | GGUF parsing and mapping (one or two shards, Hugging Face cache ids); a safetensors draft |
| `src/tokenizer/` | Byte-level BPE with the Qwen pre-tokenizer |
| `src/metal/` | Metal backend (`metal.m`, the only Objective-C) and shared kernels (`common.metal`, `linear.metal`) |
| `src/models/qwen4/` | The Qwen 4 graph, loading, sessions (`qwen4.c`), its kernels (`qwen4.metal`) and the DFlash2 draft's (`dflash.metal`) |
| `src/lisa.c`, `include/lisa.h` | The library API: sessions, prefill, single and multi-session MTP decode, chat templates |
| `src/chat.c` | The turn format as text (`lisa_visible`, `lisa_calls`, `lisa_reply`); it reads only `lisa_info()` |
| `tests/stub.c` | A scripted stand-in for the engine, linked with `src/chat.c` by the lisa-code and lisa-serve tests |
| `tools/decode_check.c` | Each session decoded alone against it decoded with others (near ties allowed); aggregate decode speed per group size |

Another GPU API is another backend folder with its kernels; the core and the model graph do not change.

## Build and run

```sh
make                       # build/lisa
./build/lisa -p "The capital of France is" -n 128
./build/lisa -c -p "Explain the gated delta rule in two sentences."   # chat template
./build/lisa -p "First prompt" -p "Second prompt" -n 64              # two sessions decoded together
```

| Option | Meaning |
| --- | --- |
| `-m` | GGUF path or Hugging Face cache id `org/name:QUANT` (default `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`) |
| `-p` | Prompt; repeat for several sessions |
| `-n` | Tokens to generate (default 128) |
| `-c` | Chat template |
| `--ctx` | Tokens per session (default: as many as the RAM budget allows, up to the model's 1M) |
| `--depth` | MTP drafts per verify, 0 to 3 (default 3; one session only) |
| `--draft` | A DFlash2 draft in place of MTP: a Hugging Face cache id (`incoai/Qwen4-35B-A3B-DFlash2`), a directory or a `.safetensors` path |
| `--kv` | Key/value cache format: `q8` (default), `f16`, `q4` |
| `--debug` | Per-stage checksums |
| `--prof` | GPU time per kernel |

The RAM budget is physical RAM minus 8 GiB, less the mapped weights. Each session owns its recurrent states, its
key/value cache and its QSA keys.

## Design

- **Weights:** stored as in the file. Both GGUF shards are mapped and wrapped as no-copy Metal buffers, kept resident by a
  residency set. There is no conversion and one copy.
- **Dispatch:** kernels take raw GPU addresses in one small argument block. Every dispatch also carries a row table: the
  session and position of each row. One forward can therefore mix sessions. Dispatches go to one serial encoder per
  submission, as Splash encodes: each sees what the ones before it wrote, with no explicit barrier. (A concurrent
  encoder with a barrier before each dependent dispatch measured 0.1 to 0.2 ms slower a 16-row verify.)
- **Decode:** the GPU picks each token (`pick`: greedy, or the session's sampler: temperature, top-k, min-p, top-p and
  an inverse CDF from a uniform hashed from the seed and the position) and writes it where the next forward reads it,
  so the CPU encodes step *n + 1* while the GPU runs step *n*, sampled or not. Top-k selects by radix select and sorts
  its candidates; min-p and top-p without top-k look at the best 2048 tokens. When every session is greedy, a target
  head's rows pick over the whole GPU as Splash's greedy lanes: 16 shards a row (`pickg`), then a simdgroup a row
  (`pickr`).
- **Matrix-vector kernel:** one kernel serves every projection of up to 8 rows. It is specialized by function constants
  (weight type, epilogue, rows per group, rows, K split). Each lane walks its 32-value chunks 8 values at a time: it
  reads a chunk's block scales once, each 8-value piece of the quants with one wide load, and each row's piece of x once
  for all the lane's rows. Every (row, token) sum takes its products in the same order whatever the number of rows.
  Its epilogues fuse:
  - the hyper-connection RMS norm of the four streams (the down projection norms them itself; the up projection rebuilds
    the normed values from the raw streams and the norms), SiLU and injection split,
  - the stream mix,
  - the residual combine,
  - the expert SwiGLU.
- **Decode projections** (up to 16 rows: plain steps, verify rows, the DFlash2 draft) read Splash's GGUF image of
  each quantized weight, built at load (`repack`): codes and block metadata re-tiled per 64 rows so that a lane's loads
  are contiguous. BF16 weights (the PLE and QSA indexer projections) take the same image, as Splash's float16 form:
  each chunk's 16-bit values in a lane's order, decoded to half. As in Splash, a dense step of 1 or 2 rows runs the column tile (a lane a column, each row's sums in
  registers) and a step of 3 or more the matrix tile (`matmul2d` 16x32x16 on half inputs), K split by Splash's law
  (the weight bytes in flight under 600 ns of memory latency). Projections that read the same input run as one
  dispatch of their column tiles in order (`mxf`, as Splash's fused segments): a recurrent layer's `qkvz|ba` and an
  attention layer's `q|k|v` (`LISA_NOFUSE=1` runs them apart). A hyper-connection mix runs as Splash's: a norm of
  1024 threads a row (`hcnormq`, Splash's `hyper_connection_norm_quarters`) writes the normed streams in half and the
  four injection weights, dots in F32 over the F32 copy of the down weight's last 4 rows made at load; the low
  projection (`mx` MD 1) then runs its 256 columns alone (8 column tiles by 8 K parts, as `gguf_matrix_l_m16`). The
  up projection's mix (MD 2) rebuilds the normed streams in F32 from the raw ones: read in half, as Splash reads its
  bf16 ones, it ran 0.07 ms faster a 16-row verify, but moved lisa further from Splash's logits (KL 0.016 to 0.018)
  and parted decode_check's alone and together paths by 1.1 nats. The draft's MLP runs gate,
  then up with SiLU of the gate as its epilogue (MD 5, Splash's `gguf_matrix_a` then `_g`), and the PLE key and value
  read their rows in half. The routed experts (`mxe`, gate and up fused) run
  Splash's staged tile at every row count: a lane dequantizes its column's group of 32 into threadgroup memory while
  the next group loads, and one `matmul2d` 16x32x32 multiplies the expert's rows by it. On this machine it streams
  experts at 430 to 540 GB/s against 360 to 510 for the column tile, even at one row. The expert passes' grids come
  from the GPU's own tile count (an indirect dispatch, as Splash's), so absent tiles launch nothing. At up to 16 rows the
  routing takes two passes, as Splash's: each row's top 8 in a threadgroup of its own (`topk`, its route select), then
  the routes grouped by expert in one threadgroup with atomic counts and cursors (`rgroup`, its group routes); the
  gate and up pass reads the step's rows in place, with no gather. The shared expert runs in the same
  passes, as Splash's shared slices: each row gets a ninth route, expert 256, weighted by the sigmoid of its shared
  gate, whose tiles follow the routed experts' and read the shared expert's own images in its own format (Q8_0 here);
  the combine then adds the nine routes in route order. This holds wherever the expert passes run on images
  (`mxe` and `mxe32`) and the shared expert's shapes match a routed expert's; `LISA_SHOLD=1` runs it apart. The router reads its exact F32
  weights narrowed to BF16 (lossless for these weights, as Splash's narrowing), on 8x8 MMAs with exact fp32 operands
  (`routerm`, as Splash's float projection: a threadgroup 8 columns of 32 rows, so each weight is read once for all
  the rows; within 8e-6 of the dot-product router, which `LISA_ROUTEOLD=1` runs). A row's dense sums depend on
  how many rows its step holds: as in Splash, verified and batched outputs equal serial output to the precision of
  the tiles, not bit for bit. The images hold a second copy of the quantized weights.
- **Prompt chunks:** a prompt runs in forwards of up to 2048 rows (`LISA_PROMPT_ROWS`): nearly every expert serves each
  chunk, so its weights (37 GB in all) are read once per chunk, and a larger chunk reads them less often. Chunks of more
  than 16 rows take the prompt kernels on the matrix units (Metal 4 tensor operations). As in Splash:
  - A short prompt (17 to 64 rows) runs its dense projections on the decode matrix tile, in 2 to 4 fragments of 16
    rows (Splash's `_m32` to `_m64` variants of its matrix tile): each decoded weight group feeds every fragment, so
    the weights are read once, at up to twice the rate of the int8 tiles at so few rows. The input goes to half
    precision once (`tohalf`, shared by the projections that read it), the router and shared gate take the decode
    step's `router` kernel, and the int8 path stands aside. The projections of the hyper-connection mix take the
    decode step's form, as Splash's decode tiles take a prompt chunk of up to 64 rows: `hcnormq`, the low projection
    (`mx` MD 1) in fragments, the up projection with its mix (MD 2) a threadgroup row per 16 rows (Splash's
    `gguf_matrix_u_m16`), and the mix's half copy read by the fused `qkvz|ba` and `q|k|v` (`mxf`); the BF16 indexer key
    takes `routerm` (Splash's float projection). `LISA_NOSHORT=1` sends these prompts down the long path.
  - Q8_0 projections (attention, GDN, shared expert, hyper-connection mixes) run on the int8 units (`mmq8`): each
    input row is quantized once per 32 values (`q8act`, scale max/127, shared by the projections that read the same
    input), the weights' codes are repacked at first use into planes of 64 columns per 32-value group (`q8pack`), each
    group's int32 sums fold into fp32 with the two scales, and threadgroups walk 16 row tiles down each column tile.
    It moves the next-token distribution after a prompt about as far from the exact decode kernels' again as half
    precision does (mean KL 0.09 against 0.04 over 16 prefixes), as Splash's int8 prefill does. `LISA_NOQ8=1` runs
    these projections in half precision instead.
  - Other formats (the routed experts' K-quants) are dequantized to half precision tile by tile, into two stages (one
    barrier a step), each simdgroup running its own matmul over its rows of the tile; each thread loads the next
    step's weight bytes into registers while the step's matmul runs.
  - The routed experts run on the decode step's staged expert tile in tiles of 32 rows (`mxe32`, as Splash's m32
    expert passes), where their weights have images and gate and up share a format: a threadgroup runs a gate and an
    up simdgroup on the same 32 columns over all of K, on rows gathered in half precision, and stores silu(gate) up
    in half precision; the down pass runs two simdgroups on 64 columns, each storing its own in half precision (a
    full tile straight from its accumulator). An expert's last tile of at most 16 rows runs the 16-row matmul.
    Elsewhere, or with `LISA_PMM64=1`, 64-row tiles: gate and up in one (`mm64gu`), then the down projection
    (`mm64h`), in float. `LISA_NOGU=1` keeps gate and up apart, in float.
  - Hyper-connection mixes run in the projections' stores: the up projection's weights are repacked with the four
    streams' columns side by side, so its tile writes the mixed stream; the output projection adds itself into the
    four streams; the norm before the down projection writes that projection's int8 input too and, the normed streams
    then being read by no one, keeps each row's inverse norm instead of writing them: the up projection's mix norms
    the streams itself.
  Routed experts are grouped by expert in tiles of 32 rows (64 for the `mm64` passes; route: threadgroup atomics; the order of an expert's rows
  changes nothing, each row's sums being its own). Attention (`attnq`) takes 8 rows times the 8 query heads of a
  key/value head, 64 fused rows, on the matrix units, 32 positions a step with an online softmax in fp32; past 2,048
  positions each tile walks the union of its rows' QSA blocks (`attlist`), each block masked to the rows that chose
  it. With the `q8` cache (`attnq8`, and `attns8` for verify steps) the tile stages the raw int8 codes, scales the
  scores by the keys' per-position scales and stores the probabilities in bf16 times the values', as Splash's tile
  does; the other formats stage half precision. Both tiles run in Splash's grid order: x the kv head (and split, kv
  head first), y the tile, so a tile's two kv heads, whose cells share cache lines, run side by side. The gated delta rule
  runs in three passes as Splash's prompt does: conv, norms and gates for every row at once (`gdnprep`, a threadgroup
  per key head of a row, its q and k and both its value heads; each tap's row chosen once, the packed rows past a
  run's first 3, the input type fixed per kernel: `gdnprep16` / `gdnpost16` read bf16 rows), the state recurrence row by row with no barriers
  (`gdnseq`: a threadgroup carries 16 state rows and stages the bf16 inputs of 16 rows at a time as they are, the next
  16 loaded meanwhile), then the gated norm (`gdnpost`). The passes hand on q, k, v and the raw outputs in bf16, and
  where the packed projection takes the int8 path it writes its rows in bf16 too (`LISA_GDN32=1` keeps them in fp32).
  `gdnprep` and `gdnpost` compile in relaxed math, as Splash's do; no verify row runs them.
- **MTP:** the MTP block drafts `--depth` tokens, and one target forward verifies them all. The rows' recurrent states are
  kept, and the states of rejected rows are rolled back. Verify rows take the decode tiles of their row count, so MTP
  output can drift from serial output late in long outputs, as Splash's does. Drafts pick among the first 131,072 tokens
  only, half the output head's weights: the byte-level BPE ids are in merge order, so these are the common ones (99.97%
  of English and code tokens, all common CJK). The drafts are submitted on their own, so the GPU runs them while the
  CPU encodes the verify forward.
- **MTP over several sessions** (library, `lisa_decode`): each session keeps its pending draft and the MTP residual row
  that made it. One step drafts for every session in the same MTP passes and verifies all their rows in one target
  forward; each session keeps its accepted rows and rolls back the rest. Verify rows stay within the 8 exact matvec rows,
  so the deepest depth drops as sessions grow: 3 drafts for 1 or 2 sessions, 1 for 3 or 4, none beyond. `tools/decode_check.c`
  compares each session's tokens with its tokens decoded alone. As Splash's, decode rows are not batch-invariant (the
  column tile at up to 2 rows, the matrix tile from 3; a DFlash2 tree's order of sums against a plain step's), so a
  session may part from its tokens alone where two tokens are a near tie: the check accepts a parting whose two tokens
  lie within 1 nat (`--tie`) by an exact session's logits from the common prefix.
- **DFlash2** (`--draft`, `lisa_config.draft`): a block-diffusion draft of 5 layers (`incoai/Qwen4-35B-A3B-DFlash2`,
  as Splash runs it) drafts 7 tokens in one pass over a block of 8 rows, the pending pick and 7 mask rows, at the
  positions the target verifies them at. It reads the target: every target forward copies the mixer input of the
  layers after 19, 23, 27, 31 and 35 (`dcap`); the rows the session keeps go through the draft's context projection and
  norm into each draft layer's keys and values, a ring of the session's last 2048 positions (`q4_commit`: the prompt's
  last 2048 rows, then each step's kept rows). A draft layer is two-tap dynamic convolutions around a causal attention
  over the ring and the block, and an MLP (`q4_draft`, `dflash.metal`). The target's own head scores the 7 proposal rows
  over Splash's token subsets: the tokens below 95,744 (every Latin-script and code token) or, while one of the last 64
  tokens lies past them, below 148,288 (CJK too), and the special tokens from 248,000 on. Each row keeps its 16 best
  tokens (`dtop16`, sharded over 32 threadgroups a row and merged, as Splash's), and the candidate selector traces the
  greedy chain (`dchain`): from the pending pick, each position takes the candidate of the highest logit plus the edge
  from the token before it (a product of the two tokens' codes and the position's selector row). At load, as Splash
  does, every projection is quantized to af4g64 (MLX's affine 4-bit format: a half scale and bias per 64 values, image
  type 40), the context projection and k, v included, and its other tensors copied; its file is then unmapped
  (`LISA_DRAFTQ8=1`: Q8_0 throughout). Every projection runs on the matrix tile from rows in half: the block's, its
  head included, and the context commit's, up to 64 rows at a time (a prompt's in 64-row parts), each layer's k and v
  in one fused pass.

  A step verifies a tree of the block's candidates in one target forward, as Splash's selector grows one
  (`draft_select_tree`): `dedge` scores each position's 16 candidates after each candidate of the position before,
  and `dtree` grows the tree from the pending pick best first by a row's estimate, the product of its path's steps (a
  candidate's score softmaxed over the 16 after its parent, times the 16's share of the draft's distribution), never
  through a turn end. Rows go in preorder, children likeliest first. Each row lives in its own cell after the pending
  pick's, at the position of its depth: a header beside the row table (`TON` in common.metal) gives each row its
  ancestors, which its attention, PLE n-grams and convolution follow. As in Splash, a verify keeps no state per row:
  each recurrent layer keeps its rows' inputs and their k, v and gates (a tape, two that alternate), and `gdnt`
  (Splash's verify_gdn_fused) runs the tree's rows from the session's state without replaying any path: a simdgroup a
  row transforms its query up its path into the coefficients of its path's values, then one pass over the state (a
  thread a half state row, in registers) gives every row's output (fp32, within 3e-6 of the replay, which
  `LISA_GDNOLD=1` runs). The kept path the walk leaves folds into the states at the start of the next verify's `gdnt`,
  in the same registers before its scan (Splash's pending tape), so a step reads and writes each state once; anything
  else that reads the states first folds it alone (`gdnfold`, every layer in one pass). The
  target's picks walk down the tree (`dwalk`) while a child holds the pick; the kept path's cells move into
  consecutive cells (K and V, then its QSA keys pooled in order, which a tree defers: every layer's in one `ixkey`
  pass, as Splash's block indexer commit), its rows go to the draft's
  context, and the next block is drafted: 1 to 16 tokens a step. As in Splash the whole cycle runs on the GPU, its
  size (2 to 16 rows, `Q4_VROWS`) chosen beforehand: the one with the most tokens per second, from the last tree's
  expected gains and the measured wall of a cycle of each size, and no more rows than the session's client still takes
  (`lisa_max_len`, its max_tokens: Splash sizes a lane's tree by its request's tokens left). A verify leaves the session
  as it was, so the next cycle's verify is submitted before the host reads this one's tokens (`q4_dverify`, then
  `q4_dfinish`), except past the session's last token: a request that ends leaves the GPU idle for the next one's
  prompt, as Splash's (a verify past the end cost the next request ~13 ms before its first token). Verify rows
  take the matrix tile, so the output matches serial output to its precision, not bit for bit; with
  `LISA_MXONLY=1` (the matrix tile at every row count, for tests) it equals serial output, trees included. Past
  2,052 positions a tree row's QSA selection always takes the blocks the tree reaches, as their pooled keys wait for
  the kept path. Beside the draft's candidates the tree takes a prompt-lookup chain, as Splash's (`LookupIndex`):
  the tokens that followed the latest earlier occurrence of the last three tokens (searched 16,384 positions back),
  each step estimated by the match's length (0.45 for three tokens to 0.9 from twelve); a chain token that is one of
  its parent's draft candidates joins that row, and chain rows may run past the draft's 7 positions, to depth 15.
  `LISA_NOLOOKUP=1` turns the chain off. `LISA_NOTREE=1`
  verifies the greedy chain (`dchain`) instead. A lone session decodes this way; several decoded together run plain steps whose rows also feed
  the draft. Prompts skip the MTP block, so they process faster than with MTP.
- **Auto depth** (`lisa_config.mtp` 0, the default): each step runs the depth with the most expected tokens per second.
  Expected tokens sum, over the sessions, 1 + c0 + c0 c1 + ..., where c_i is the session's decayed acceptance of draft
  index i given the earlier ones were accepted. The cost is the smoothed wall of a step of that many sessions at that
  depth, measured between steps; a depth measured fewer than 3 times is tried first. Depth never changes the tokens.
- **Sessions:** a fork copies what its source's length uses, not its whole context. `lisa_save` writes a session to a
  file (the fixed states, then each layer's cells up to its length) and `lisa_restore` reads it back, in this process
  or a later one with the same model and cache format.
- **QSA:** blocks of 4 positions get a pooled indexer key. A row with more than 512 earlier blocks attends to its 512
  best-scoring blocks plus its own block; up to that point, attention is dense and exact. A prompt scores its blocks
  as Splash's indexer does (`ixscore8`): tiles of 8 rows by 32 blocks, queries and pooled keys in bf16, every head's
  dot products one matmul; a decode or verify row scores in fp32 (`ixscore`). `ixtop` selects with Splash's radix
  pass, 11 bits at a time with a prefix sum threshold. The chosen blocks are listed
  in block order, so the attention sums them in the same order on every run. A decode row's attention splits its
  positions (up to 2,053) in chunks of 256 over threadgroups, whose partials `attnc` combines in chunk order: a row
  alone at 9,000 positions no longer walks its positions in one threadgroup.
  A verify step of 2 to 16 rows at 1,024 positions or more splits its attention as Splash's does. `attlist` lists the
  history blocks (before the tree's anchor) that any row of an 8-row tile selects, with a bit for each row. `attns`
  runs the tile's 64 fused query rows on the matrix units over 32 splits of that list, each of at least 48 blocks
  unless that leaves fewer splits. `attnr` adds each row's own positions from the anchor (the tail of its selection,
  through the tree's cells), combines the splits in order and applies the gate. `LISA_ATTROW=1` restores the
  per-row chunks.
- **Key/value cache formats:**

  | `--kv` | Storage |
  | --- | --- |
  | `f16` | F16 |
  | `q8` | int8, one FP32 scale per key/value head and position (Splash's INT8 pages) |
  | `q4` | int4, F16 scale per 32 values |

  `q8` decodes as fast as `f16` with the same answers in half the memory; `q4` halves it again for many or very long
  sessions. FP4 brings no speed on Apple GPUs (no FP4 hardware) and 2-bit caches lose quality, so neither is offered.

Activations and recurrent states are F32.

## Limits

- No images yet: the model ships a vision projector (`mmproj`), which lisa-core does not run.
- A step of more than 8 sessions without drafts keeps the logits of its last 8 only: the others decode greedily, and may end
  a turn that `lisa_min_len` holds open.
- `lisa run` drafts with MTP for one session only; the library drafts for up to 4 sessions decoded together.
- With a DFlash2 draft, only a session decoded alone drafts. Snapshots then also hold the draft's context ring (its
  keys and values of the last 2,048 positions), so a restored session drafts as well as the one saved. Its trees keep about as many tokens a
  step as Splash's (code: 4.3 to 5.5), but a step costs more: a verify of 8 rows takes 16.1 ms of GPU time against
  12.4 ms for Splash, and rows past 8 add about 0.8 ms each (16 rows: 22.5 ms, against 15.6 ms), mostly the experts
  they route (about 32 distinct experts a layer at 8 rows, 53 at 16, at 130 to 160 us a layer for 32) and the
  per-row recurrent states, so trees stay at about 8 rows. A cycle adds about 2.3 ms of draft and bookkeeping. Splash also proposes prompt-lookup chains beside the draft's
  tree.
- The pre-tokenizer approximates Unicode letter and number classes outside ASCII.
