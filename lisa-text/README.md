# lisa-text

Qwen 4 and LFM3 inference on Apple Silicon in plain C and Metal. No dependencies beyond the system's frameworks: Metal,
Foundation, and CoreGraphics and ImageIO to decode pictures. The GPU backend, the weight files, the tokenizer and the few
kernels that lisa-image dispatches too are in [lisa-core](../lisa-core).

It runs the `qwen4exp` GGUF architecture of `unsloth/Qwen4-35B-A3B-GGUF` (tested with `UD-Q4_K_M`; on Linux with `UD-IQ4_XS`
and with `IQ3_XXS` of `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, whose experts are in the IQ1 to IQ3 formats):
- 40 blocks: 30 gated delta rule (recurrent) and 10 gated attention, over four hyper-connection streams.
- 256 routed experts (top 8) plus a shared expert.
- PLE n-gram embeddings.
- The MTP block (`blk.40`) for speculative decoding, or a DFlash2 draft (`incoai/Qwen4-35B-A3B-DFlash2`) in its place.
- QSA sparse attention up to the model's 1,048,576-token context.

- Images in prompts, through the checkpoint's vision tower.

And the `lfm3` one of `LiquidAI/LFM3-1.7B-GGUF` (tested with `Q4_K_M`): 24 blocks, 13 short convolutions, 5 attentions over
the last 256 tokens and 6 over the whole context. No drafts and no images; 32,768 tokens per session unless `--ctx` asks
for more (up to 262,144). Its weights have their own licence, with conditions on commercial use.

Text out only. Greedy or sampled decoding, for Qwen 4 both with MTP or DFlash2 drafts.

## In an app

For Linux and AMD's RDNA4 cards a release has `liblisa-text.so` and `liblisa-text.a`, with their kernels; link the
second with `-lhsa-runtime64 -lm -lpthread`. `make lib` at the repository's root builds both.

A release of lisa-text holds the engine for macOS as `liblisa-text.dylib` (to load at run time) and `liblisa-text.a` (to
link), and for macOS and iOS as `LisaText.xcframework`, a static framework: `import LisaText` gives the interface of
`include/lisa.h`. `make lib release` builds them all. A process holds one model at a time: `lisa_unload` gives its memory
back (in about three seconds, as Metal frees it) and another may load. In a Swift package:

```swift
.binaryTarget(name: "LisaText",
              url: "https://github.com/agnosticeng/lisa-c/releases/download/lisa-text-v<version>/lisa-text-v<version>.xcframework.zip",
              checksum: "<its line in SHA256SUMS>")
```

On iOS:

- iOS 26 and an A17 Pro, A18 or M3 chip or later (GPU family Apple9). The simulator has no Metal 4: an app builds and
  starts there, and `lisa_load` fails with a message.
- `lisa_config.model` is the path of a `.gguf` file, which the app downloads itself. LFM3 1.7B is the model for phones;
  Qwen 4 does not fit one.
- The context is what the memory iOS allows the app holds (`os_proc_available_memory`), at most 32,768 tokens by default.
- iOS refuses the GPU to an app in the background. Run the model in the foreground only, and give long prompts to
  `lisa_append` in pieces. After a GPU error every call fails with the error, and the app must be started again.
- Calls block: make them from one thread, not the main one.

LFM3 1.7B on an iPhone 15 Pro Max (A17 Pro, 8 GB, iOS 27.2): about 500 tokens/s of prompt and 38 generated at first,
240 to 300 and 36 after a minute of continuous work; 1.5 GB of memory, 6 to 11 s to load. Its next-token distributions are as close to the full-precision model's as on a Mac (mean KL
0.001). Other iPhones have not been measured.

## Images

Off by default: `lisa run --image photo.jpg -p "What is this?"`, `image_url` parts in `lisa serve --vision`, `lisa_image` in the
library after a load with `lisa_config.vision`. PNG, JPEG, WebP, GIF (its first frame), HEIC and whatever else macOS decodes; on
Linux PNG, JPEG and GIF.

- The vision tower's weights are the checkpoint's `mmproj-*.gguf`. lisa looks for it beside the model file and in the
  directory above, reads it at the first image (about 0.1 s once the file is in the page cache, 1 GB of memory) and never
  downloads it. A load that asks for images fails without it; text alone never loads it.
- An image is resized to sides that are multiples of 32 pixels, 65,536 to 4,194,304 pixels in all (1,048,576 on Linux), and gives one token
  per 32 x 32 pixels: 1024 x 1024 is 1,024 tokens. The preparation matches Splash's to the byte, except for JPEG (macOS's
  decoder is not libjpeg) and pictures in colour spaces other than RGB and grey.
- The tower runs once per image, when a prompt first reaches it: 26 ms for 512 x 512, 155 ms for 1024 x 1024, 1.6 s for
  2048 x 2048 on an M5 Max. Its attention is over the whole image, so the time grows faster than the pixels. On an
  RX 9070 XT, prompt included: 0.12 s for 512 x 512, 1.1 s for 1024 x 1024. There its scratch (150 MB) is taken from the
  card at the load, and its weights lie in the machine's memory when the experts fill the card's.
  Its rows are bit-identical to Splash's on Splash's five reference inputs.
- An image's tokens are ids below 0 made of the file's digest, so cached prefixes, forks and saved states tell images
  apart with no format of their own.
- Next-token distributions after image prompts (2,000 and 6,500 tokens, 65 positions each) are as close to Splash's
  (mean KL 0.018 and 0.044) as Splash's int8 and bf16 caches are to each other (0.018 and 0.033).

## Layout

| Path | Role |
| --- | --- |
| `src/main.c` | Command line: sessions, prompt processing, serial / MTP / multi-session decoding |
| `src/lisa.c`, `include/lisa.h` | The library API: the model's load, sessions, their settings |
| `src/engine/` | What runs the sessions: prompts (`prompt.c`), decode steps (`decode.c`), DFlash2 cycles (`cycle.c`), a cycle's rows (`steps.c` their costs, `accept.c` their chances), `snapshot.c` |
| `src/models/` | What a model gives the engine (`models.h`), and what the models share: key/value pages and the prefix cache (`pages.c`), logits and picks (`head.c`) |
| `src/models/lfm3/` | The LFM3 graph, weights and states (`lfm3.c`) |
| `src/models/qwen4/` | The Qwen 4 graph: forwards (`qwen4.c`), weights and buffers (`load.c`), attention and its pages (`kv.c`), recurrent layers (`gdn.c`), PLE (`ple.c`), images and their tower (`vision.c`), mixes and experts (`blocks.c`), the draft (`dflash.c`), `snapshot.c` |
| `src/kernels/metal/`, `src/kernels/amd/` | Its kernels for Apple Silicon and for AMD cards ([lisa-core](../lisa-core#the-kernels)), by subject; Splash's but for the files named as lisa's here (see NOTICE): |
| `abi/`, `common/` | The kernels' parameters, the tiles' code |
| `linear/` | The projections of quantized weights |
| `attention/` | Attention, its block indexer, RoPE, the key/value pages' commits |
| `recurrent/` | The gated delta rule, prompt and decode, and its cached states' codec |
| `experts/` | Routing, grouping and the expert passes |
| `model/` | Hyper-connections, the n-gram embedding; lisa's `qwen4.metal` (embedding, PLE, norms, copies), `lfm3.metal` (all of LFM3 but its projections) and `sampling.metal` |
| In `amd/` alone | `model/hyper_mix`, `experts/route`, `experts/expert_passes`: fused kernels of a decode step; `experts/expert_trades`: the experts' trades between the card and the RAM; `common/column_dot.h`: the column tile's sums on the cards' bf16 dot product |
| In `metal/` alone | `linear/linear_gguf_matrix`: the projections on Metal's matrix tensors |
| `draft/` | lisa's DFlash2 draft: its layers (`dflash.metal`), its verify tree (`tree.metal`) |
| `src/chat.c` | The turn format as text (`lisa_visible`, `lisa_calls`, `lisa_reply`); it reads only `lisa_info()` |
| `tests/stub.c` | A scripted stand-in for the engine, linked with `src/chat.c` by the lisa-code and lisa-serve tests |
| `tools/decode_check.c` | Each session decoded alone against it decoded with others, from prompts run apart, joined or restored from captures (near ties allowed); aggregate decode speed per group size |

## Build and run

```sh
make                       # build/lisa
make lib                   # build/liblisa-text.a and build/liblisa-text.dylib, with include/lisa.h
make release               # build/release/liblisa-text.a and build/LisaText.xcframework (macOS, iOS)
./build/lisa -p "The capital of France is" -n 128
./build/lisa -c -p "Explain the gated delta rule in two sentences."   # chat template
./build/lisa -p "First prompt" -p "Second prompt" -n 64              # two sessions decoded together
```

| Option | Meaning |
| --- | --- |
| `-m` | GGUF path or Hugging Face cache id `org/name:QUANT` (default `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`; on Linux `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS`) |
| `-p` | Prompt; repeat for several sessions |
| `-n` | Tokens to generate (default 128) |
| `-c` | Chat template |
| `--ctx` | Tokens per session (default: as many as the RAM budget allows, up to the model's 1M; 32,768 for LFM3) |
| `--depth` | MTP drafts per verify: `auto` (default) or 0 to 3 |
| `--image` | A picture before the prompt; repeat for several. Turns images on, as `--vision` does |
| `--draft` | A DFlash2 draft in place of MTP: a Hugging Face cache id (`incoai/Qwen4-35B-A3B-DFlash2`), a directory or a `.safetensors` path |

The RAM budget is physical RAM minus 8 GiB, and at most what macOS lets the GPU hold (`recommendedMaxWorkingSetSize`;
`sudo sysctl iogpu.wired_limit_mb=<MiB>` raises it until the next start). Each session owns its recurrent states, its
key/value pages and its QSA keys (about 12 KB a token). Where Qwen 4 does not fit as asked, the load (`plan`, `load.c`) runs prompts 1024 or
512 rows a forward in place of 2048, and then leaves out the MTP block; each time it first lowers what the caller left
open, the sessions (`lisa_config.sessions` below 0) and the context. What the defaults give with `UD-Q4_K_M` and MTP,
computed on a 128 GB Mac with the budget of a smaller one (`LISA_RAM=<GiB>` in a checks build, which takes the GPU's limit
as three quarters of the RAM), not measured on such Macs:

| RAM | `lisa run` | `lisa code` | `lisa serve` | Rows a prompt forward |
|---|---|---|---|---|
| 32 GB | 87,808 tokens | 2 sessions of 35,584 | 2 of 35,584 | 1024 |
| 36 GB | 131,072 | 4 of 50,688 | 4 of 50,688 | 2048 |
| 48 GB | 131,072 | 12 of 65,536 | 6 of 131,072 | 2048 |
| 64 GB | 131,072 | 18 of 65,536 | 8 of 131,072 | 2048 |

Narrower forwards cost prompt speed: on an M5 Max a prompt of 7,229 tokens runs at about 5,000 tokens/s with 2048 rows,
3,000 with 1024 and 2,200 with 512. The output is the same. The vision file's memory (about 1 GB, at the first image) is
not in the budget.

## Design

The kernels of the forward are Splash's, vendored here and in lisa-core (see NOTICE) and dispatched as Splash plans them. Where lisa and Splash could differ, lisa does
what Splash does. lisa's own kernels are the glue around them: embeddings and PLE, token picks, the DFlash2 draft and
its tree, weight repacking.
They are trimmed copies, so a newer Splash revision has to be compared with them kernel by kernel: the
hyper-connection norm and the sparse attention split had both changed since the first copy. Not ported: Splash's
sharded block selection for long contexts (`block_indexer_select_hist` and the kernels after it).

- **Joined prompts:** `lisa_append_joined` runs the prompts of up to 8 sessions in one forward of at most
  `LISA_PROMPT_ROWS` rows, as Splash's scheduler does. Each session's rows are one run of the batch, with its own
  recurrent state, pages and, where asked, a state captured inside the forward. `lisa_joins` says which prompts can: they
  need the DFlash2 draft, more than 16 tokens and a context of at most 2048.

- **Weights:** both GGUF shards are mapped. At load every quantized projection is re-tiled into Splash's GGUF image
  (`repack`: codes and block metadata per 64 rows, so a lane's loads are contiguous), which is what every tile reads.
  The first shard's remaining tensors (about 1 GB: the token embedding, norms, routers, float projections) are copied
  to scratch. The images are made from windows of about 512 MB of the shard, mapped for the GPU one at a time (`images`),
  so the weights are never in its memory twice, and lie in buffers of at most 4 GB: one for all would be past the largest
  buffer Metal gives a 32 GB Mac. With a DFlash2 draft, or `--depth 0`, the MTP block's weights (0.6 GB) are not loaded.
  The PLE table (11.5 GB, the second shard) is not wired either: a forward reads 16 of its rows per token, which the host gathers from the mapped file into scratch when the forward's submission is queued
  (`ple_gather`, a `gpu_precommit` job: every earlier submission has completed by then, so the tokens the GPU picked
  or a tree laid are there). Resident memory is the images and the sessions: 39 GB wired for one session of the
  default context on a 128 GB machine, against 73 GB with both files resident. The files' pages stay in the page cache, which the system may reclaim; the table's
  are read ahead at load, where the budget leaves room for them.
- **Dispatch:** kernels take raw GPU addresses. Every dispatch of a forward carries a row table: the session and
  position of each row, so one forward can mix sessions (up to 8 lanes of 16 rows each, Splash's ABI).
  Dispatches go to one serial encoder per submission: each sees what the ones before it wrote. A residency heartbeat
  keeps the weights resident between requests.
- **Decode forward** (plain steps and MTP verify rows up to 16 rows; DFlash2 trees up to 16 rows a lane, 128 a step):
  - Dense projections: the column tile at 1 or 2 rows (`gguf_column_*`), the matrix tile from 3 (`gguf_matrix_*_m16`),
    K split by Splash's laws; projections that read the same input run fused (`*_fused`: a recurrent layer's
    `qkvz|ba`, an attention layer's `q|k|v`). A step of 65 to 128 rows runs the matrix tile in two row groups, its
    segments apart.
  - Hyper-connections: `hyper_connection_norm_quarters` / `combine_norm_quarters` norm the four streams and write the
    injection weights; the low and up projections (`_l`, `_u`) mix the streams.
  - Experts: `moe_route_select_f32` (each row's top 8), `moe_group_routes_verified` (routes grouped by expert into
    tiles of 8 rows up to 8 rows, 16 up to 16; a wider step's rows are gathered by route, `moe_gather_rows`, onto
    8-row tiles up to 32 rows and 32-row tiles past them), then both expert passes in one dispatch up to 64 rows
    (`moe_expert_gguf_m*_chained`: the down threadgroups start beside the gate/up pass's last ones; past 64 rows
    `_gate_up` then `_down`) on a grid the GPU counts itself (indirect dispatch), the shared expert as a ninth route,
    and `moe_combine`.
  - Recurrent layers: `verify_gdn_fused` runs every row from the session's state and its tape without replaying a
    path; the kept path folds into the state at the start of the next forward. Its threadgroups hold sixteen
    simdgroups (`_sg16`) where each of the 32 value heads of every lane has a GPU core of its own, else eight.
  - Attention: int8 key/value pages (`attention_q8_*`), a per-position scale per head; QSA selects blocks through
    pooled indexer keys (`block_indexer_*`) past 512 blocks.
  - Picks: the GPU picks each row's token (`pick`, or `pickg` / `pickr` when every session is greedy) and writes it
    where the next forward reads it, so the CPU encodes step *n + 1* while the GPU runs step *n*.
  As in Splash, a row's sums depend on how many rows its step holds (column tile, matrix tile, tree order): batched
  and verified outputs equal serial output to the precision of the tiles, not bit for bit.
- **Prompt forward** (more than 16 rows, one session): chunks of up to 2048 rows (`LISA_PROMPT_ROWS`), activations in
  bf16 as Splash's Qwen 4 prefill. Dense projections take the prefill tiles (`gguf_prefill_*`; the decode matrix tile
  in fragments for short chunks), experts the 32-row expert tiles on rows gathered by route (`moe_gather_rows`), the
  recurrent layers three passes (`prefill_gdn_prepare`, `_scan`, `_gate`). Key/value pages are content-addressed:
  a prompt that starts like a cached one shares its pages (the prefix cache).
- **MTP:** the MTP block (`blk.40`) drafts up to 3 tokens and one target forward verifies them; rejected rows' states
  roll back (`q4_restore`). Over several sessions (`lisa_decode`) one step drafts for every session and verifies all
  their rows in one forward of at most 16 rows and 8 lanes, so the depth drops as sessions grow: 3 drafts up to 4
  sessions, 2 for 5, 1 up to 8, none beyond.
- **Auto depth** (`lisa_config.mtp` 0, the default): each step runs the depth with the most expected tokens per
  second, from each session's decayed acceptance and the measured wall of a step of that shape. Depth never changes
  the tokens.
- **DFlash2** (`--draft`, `lisa_config.draft`): a block-diffusion draft of 5 layers (`incoai/Qwen4-35B-A3B-DFlash2`,
  as Splash runs it, its projections quantized to af4g64 at load) proposes 7 tokens in one pass from the target's own
  hidden rows, which every target forward captures (`dcap`) and the kept rows commit to the draft's context, a ring
  of the session's last 2048 positions (`q4_commit`). A cycle runs wholly on the GPU:
  - `q4_draft` runs the block; `dtop16`, `dedge` and `dtree` grow a tree of its candidates (and a prompt-lookup
    chain, `dlook`) best first by estimated acceptance, 2 to 16 rows, the size chosen beforehand from the last tree's
    expected gains and the measured cost of a cycle of each size.
  - one target forward verifies the tree: a header beside the row table gives each row its ancestors, which its
    attention, PLE n-grams and convolution follow.
  - `dwalk` follows the target's picks down the tree; the kept path's K/V and indexer keys are committed, its rows go
    to the draft's context, and the next block is drafted: 1 to 16 tokens a cycle.

  **The draft runs ahead:** a cycle's last submission is its tail, the next cycle's draft layers for the same lanes
  (`q4_dahead`, Splash's `encodeDraftAhead`), from the pending pick and the position each lane's walk leaves on the
  GPU, which runs them while the host takes the cycle's results and plans the next. The next cycle continues the
  tail where the same sessions sit in the same lanes as the cycle left them and nothing was submitted since: its
  draft step is then the head and the proposals alone.

  **The verify is cut at its host step:** the per-layer embeddings' rows are gathered by the host from the tokens
  the trees chose, so the host must see the trees' submission done. The verify's first block is a submission of its
  own, which the GPU runs while the host gathers (`gpu_pre_after`; Splash runs the same dispatches beside its host
  step); the rest follows it. It removes 0.2 ms of idle GPU a cycle.

  **What teaches the row choice:** measured and warmup cycles do not (Splash's `forcedStep`), and the context cost
  learns from a cycle's whole call, as the tables are timed, less the wait for a prompt before it. Rows past a
  lane's tree are in no lane and route through no expert (`moe_group_routes_verified`'s lane rows, which `dtree`
  writes).

  **Comparing with Splash:** `LISA_DLIST=FILE` writes every dispatch in order (with `LISA_PROF=1`, its GPU time), as
  `decode-profile --dispatch-list` does; `LISA_DSTEP=1` prints each cycle's rows, expected and kept tokens, time and
  context cost, as its `--step-log on` does; `LISA_DSPAN=1` prints where the GPU idles between a cycle's commands. See Checks.

  **Several sessions draft together:** a cycle takes up to 8 lanes, a session's tree each, verified in one forward
  (`q4_dbegin`, `q4_drafts`, `q4_dlane` per session, `q4_dverify`, `q4_dfinish`). The lanes' draft blocks run as one
  batch of 8 rows a lane, as Splash's draft step does, from one vocabulary subset (the widest a lane needs). The
  cycle's rows come from the lanes' pooled chances, as Splash's `StepCosts::choose`: every lane its anchor,
  then the pool's best chances a row each, whichever lane holds them, up to the step with the most expected
  tokens per millisecond, a lane 16 rows at most and the step 128. The price is a table for each lane count, measured
  at start as Splash's (`sc_measure`: forced steps at the first and last rows of each class of kernels, from prompts of
  one token that each lane repeats, so every start times the same text and the same experts; the median of three
  replays; a draft's block a lane is measured at both lane caps, 8 and 16 rows, and the difference is what a step
  with a lane past 8 rows costs more; a server of 8 sessions spends about 12 s on its eight tables). The tables are kept in
  `~/.cache/lisa/steps-<hash>.txt` for later starts of the same model, draft, key/value format and context, as
  Splash keeps its own: a start that recalls them times the one-lane table's largest step, and measures them all
  again where the table is more than a fifth above it. That choice, made from the last cycle's chances, fixes only the step's rows: the
  lanes take them by the estimates of the trees this cycle drew, the largest first (Splash's `draft_verify_rows`).
  One submission grows the lanes' trees whole (`q4_dgrow`, a threadgroup a lane), allots the rows in a kernel and
  lays the trees at their rows (`q4_dlay`). The forward needs only the step's rows and the most a lane may take (8, or
  16 where the choice gives a lane more than a draft's block); the host reads each lane's rows (`q4_drows`) while the
  verify's first block runs. The trees are laid in a submission before the verify's, whose host work at its
  submission reads what they wrote. `lisa_decode` runs 2 to 8 sessions this way;
  with more, the step is MTP's verify, whose kept rows still feed each session's draft context, so a session drafts
  well again as soon as it has room.
  A session with `lisa_exact` runs plain steps, or MTP's where its caller picks inside them (`lisa_choose`).
- **Sessions:** a fork copies what its source's length uses, not its whole context. `lisa_save` writes a session to a
  file and `lisa_restore` reads it back, in this process or a later one with the same model; with a draft loaded the
  snapshot holds the draft's context ring too.
- **QSA:** blocks of 4 positions get a pooled indexer key. A row with more than 512 earlier blocks attends to its 512
  best-scoring blocks plus its own; up to that point attention is dense and exact.

## Checks

- `make test` (from the repository root): lisa-cli, lisa-code and lisa-serve against the stub engine, no model needed.
- `make check`, then `./build/decode_check [-n tokens] [--draft id]`: each session decoded alone against the same
  session decoded in groups of 2, 3, 4 and 8, and the aggregate speed of each group. A session may part from its
  tokens alone where two tokens are a near tie (`--tie`, 1 nat, 2 with `--draft`, by the logits of an exact session that decodes the
  common prefix a row at a time). A few positions are unstable: the tiles alone move their two tokens by more than
  a nat. The check passes a parting there when a second referee, which takes the prefix in a prompt forward, calls
  it a tie or prefers the other token.
- `make -C ../lisa-core kernels`: every Metal source compiled offline.

Switches for measuring and comparing, read once at load (`../lisa-core/src/core/checks.h`). Only a checks build has them (`make
CHECKS=1` at the top of the repository: `build/lisa-checks`); but for `LISA_SSTAT`, the release build ignores them:

| Variable | Effect |
| --- | --- |
| `LISA_PROF=1` | Every dispatch timed on its own: the GPU time per kernel |
| `LISA_DSTAT=1` | A run's draft statistics at exit, by a cycle's lanes: rows, tokens kept and expected, time, its phases |
| `LISA_DSTEP=1` | A line a cycle: rows, expected and kept tokens, times (Splash's `--step-log on`) |
| `LISA_DSPAN=1` | Where the GPU idles between a cycle's commands |
| `LISA_DLIST=FILE` | Every dispatch in order, with `LISA_PROF` its GPU time (Splash's `--dispatch-list`) |
| `LISA_VLOG=FILE` | Every kept verify row's logits (position, row, depth, the cycle's rows), to compare with another engine's on the same ids |
| `LISA_FORCE=FILE` | Token ids that verify walks follow in place of the target's picks |
| `LISA_TREEN=N` | N rows a lane every cycle, so runs are comparable |
| `LISA_NOTABLE=1` | No step cost tables: a cycle takes a draft's block a lane |
| `LISA_NOSTEPCACHE=1` | The tables are measured at every start and not kept |
| `LISA_SSTAT=1` | `lisa serve`: where each pass of its loop spends its time |

## Precision

Verify rows, batched rows and serial rows take different tiles, so their logits differ slightly, as Splash's do.
Measured on one 160-token output (teacher-forced on the same ids):

| Compared | Mean KL | Worst |
| --- | --- | --- |
| lisa row by row vs Splash's 8-row verify | 0.006 | 0.10 |
| lisa row by row vs lisa in kept chunks of 2 to 16 rows | 0.006 to 0.013 | 0.10 to 0.24 |
| lisa row by row vs lisa's draft trees | 0.001 to 0.015 by prompt | 1.2 |
| Splash vs itself, its prefill ending 8, 32 or 56 tokens later | 0.012 to 0.028 | 0.33 to 1.5 |
| Splash vs itself, int8 against bf16 key/value pages | 0.015 | 0.99 |

The worst cases are the same two positions in every row of the table (tokens 113 and 151 of that output): the
model's next-token distribution there turns on differences the size of the tiles' rounding, in Splash as in lisa.
They are not errors of a path; no path is the reference at such a position.

The gap between a position's two best tokens, which decides a parting, moves more than the KL suggests. On three
160-token outputs, between Splash's own prefill ends and key/value formats it moves by 0.5 nats on average and by
more than 1 nat at 19 to 23 positions of 153 (2.3 to 3.8 at most); between lisa's draft trees and its rows one at a
time, by 0.25 to 0.38 on average and by more than 1 nat at 4 to 10 positions (1.4 to 2.2 at most). Hence
`decode_check`'s 2 nats with a draft.

## What was tried and not kept

- **Dense Q8_0 projections at 4 bits** (af4g64 images, as the draft's): 9% less GPU time a cycle (14.7 against
  16.2 ms at 8 rows), but mean KL 0.077 against the stored weights, top-1 agreement 88%, next-token NLL 1.329
  against 1.263 over 256 positions. Splash reads the weights as stored; so does lisa.
- **16-row expert tiles below 9 rows:** the same GPU time as 8-row tiles (15.7 ms either way at 8 rows).
- **A disk cache of the weight images:** a warm load takes 2.0 s, of which re-tiling the images is 0.7 s and the
  move out of the first shard 0.3 s (the rest: step cost measurement 0.4 s, warmup 0.5 s). A cache would save at
  most 1 s a load for 22 GB of disk, and a cold load reads 22 GB either way.
- **Fusing the small per-layer kernels** (route select, group routes, combine, the stream norms): together 1.3 ms of
  a 16.7 ms cycle at 6 to 8 us a dispatch; merging two of the five per layer would save about 0.2 ms (1%), within
  run-to-run noise, and fork the vendored kernels.

## Limits

- Sustained decoding throttles: a lone session's 215 tok/s falls to 160 to 180 tok/s after five minutes of
  continuous decoding on an M5 Max, and stays there.
- Images are still ones: no video and no PDF. An image is encoded in one piece, so the other sessions wait for a large
  one (1.6 s at 2048 x 2048).
- A step of more than 8 sessions without drafts keeps the logits of its last 8 only: the others decode greedily, and
  may end a turn that `lisa_min_len` holds open.
- Decode reads about 5 GB of weights a cycle and is bound by memory bandwidth: a cycle of 8 rows takes about 15 ms,
  one of 16 rows about 18 ms.
- Splash's stream norm kernels (`hyper_connection_norm_streams*`, about 0.08 ms a cycle less than the quarters
  kernel) are not ported: a first port gave wrong output on a 14-row forward.
- Benchmark on a cool machine: after minutes of back-to-back runs the same binary prefills at half its speed.
- The pre-tokenizer approximates Unicode letter and number classes outside ASCII.
