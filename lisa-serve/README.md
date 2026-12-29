# lisa-serve

An OpenAI-compatible HTTP server on the [lisa-text](../lisa-text) engine, run as `lisa serve`.

```sh
lisa serve --port 8080                      # http://127.0.0.1:8080/v1
curl localhost:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"Hi"}]}'
```

- `POST /v1/chat/completions`: streamed (server-sent events) or not; `tools` and `tool_calls`, typed by the tool
  schema; `tool_choice` (`none`, `auto`, `required`, a named function) and `parallel_tool_calls`; the reasoning as
  `reasoning_content`; `reasoning_effort` (the model's own efforts, or `none`) or
  `chat_template_kwargs.enable_thinking`; `response_format` `json_object` and `json_schema` (constrained decoding);
  `logprobs` and `top_logprobs`; `temperature`, `top_p`, `top_k`, `min_p`, `seed`; `presence_penalty`,
  `frequency_penalty`, `repetition_penalty`, `logit_bias`; `max_tokens` (or `max_completion_tokens`), `min_tokens`,
  `ignore_eos`, `stop`; `stream_options.include_usage`. A trailing assistant message is continued (a prefill that
  ends inside a word lets the model choose how the word goes on).
- Images, with `--vision` (off by default, and then refused with a 400): `image_url` parts in any message, as `data:` URLs in base64 (32 MB each at most), read by the model's own
  vision tower (see lisa-text's README for the file it needs). The prompt cache covers them.
- What the server cannot honour is refused with a 400, never ignored: `n` above 1, images by web address, content parts that are neither text nor images, `audio`, `functions`,
  `prediction`, `web_search_options`, an effort the model does not have.
- `GET /v1/models`, `GET /health`.

One thread serves every client. Each loop runs one chunk of the waiting prompt with the fewest tokens left (512 tokens beside running
completions, 2048 when none runs), then one engine step for every running completion, so a long prompt does not stall the others. With a DFlash2 draft, waiting prompts that fit whole in one chunk together run in one pass. A prompt of 256 tokens or more is kept as a cached session, so the
next turn of the same conversation prefills only its new tokens (`usage.prompt_tokens_details.cached_tokens`). A prompt of 1024 tokens or
more also keeps a checkpoint at a 512-token boundary at least 256 tokens before its end, so another question under the same document
prefills only its tail: the recurrent layers' state cannot be cut back, so only a kept position can be resumed.
`--sessions` bounds running requests plus cached prompts (default 8, or as many as the memory holds; a request past them gets a 503).
Where the defaults take all the memory for contexts, `--cache-memory` defaults to what is left, which may be nothing: a shorter `--ctx`
with fewer `--sessions` leaves room for it. Every kept prompt of 1024 tokens or more is also written to disk as a session
snapshot (`--disk-cache-dir`, default `~/.lisa/cache`; about 64 MiB plus 13 KiB a token), so it outlives its session and the server: a
later prompt that starts with it restores it instead of prefilling. The oldest snapshots go past `--disk-cache` GiB (default 32; 0 turns
the disk tier off).

Sampling runs in the engine, on the GPU, with MTP drafts. Constraints, logprobs, penalties and `logit_bias` read the logits and pick
each token in the server, inside the step (`lisa_exact`, `lisa_choose`): MTP's drafts still run, and one is kept where the server
picks it, so the output does not depend on them. With a DFlash2 draft such a request alone decodes without drafts. `--draft incoai/Qwen4-35B-A3B-DFlash2` (a Hugging Face cache id or a
directory) drafts with that DFlash2 draft in place of MTP: a request gains up to 16 tokens a step, alone or with up to 7 others (more requests at once decode without drafts), and prompts process
faster (no MTP pass). The output is the same either way.

A stream sends its first token as soon as its prompt is in (`lisa_next`, the pending pick), before the first step drafts past it.
Text is held back only while its tail may still begin the reasoning's end, a tool call, a stop string or a UTF-8 character. The
server's log gives each completion's tokens per step.

`make` builds against `../lisa-text/tests/stub.c` (scripted replies) and `make test` checks plain, streamed,
tool-call and cached completions, constraints, logprobs, the request options and what is refused;
`make LISA_TEXT=../lisa-text` builds against the engine.
