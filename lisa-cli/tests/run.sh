#!/bin/sh
# End-to-end checks of the `lisa` command against the stub engine: the help, command dispatch, `lisa models` on a
# fake Hugging Face cache and the launcher (lisa alone, in a pseudo-terminal).
set -e
dir=$(cd "$(dirname "$0")/.." && pwd)
lisa=$dir/build/stub/lisa
tmp=$dir/build/test
rm -rf "$tmp" && mkdir -p "$tmp"
trap '[ -n "$KEEP" ] || rm -rf "$tmp"' EXIT
fail() { echo "FAIL: $1"; exit 1; }

"$lisa" help | grep -q '^usage: lisa' || fail "help"
"$lisa" nope 2>&1 | grep -q 'unknown command nope' || fail "unknown command"
"$lisa" run -p hi | grep -qx 'run: -p hi' || fail "run dispatch"
"$lisa" image -p hi | grep -qx 'image: -p hi' || fail "image dispatch"
"$lisa" code -m "$dir/../lisa-code/tests/script.txt" --help 2>&1 | grep -qi 'usage' || fail "code dispatch"

# a Hugging Face cache with two Qwen 4 quants (one split in two parts) and a model the engine does not run
hub=$tmp/home/.cache/huggingface/hub
mk() { # repo-dir quant file arch
    mkdir -p "$hub/$1/refs" "$hub/$1/snapshots/abc/$2"
    echo abc > "$hub/$1/refs/main"
    python3 "$dir/tests/gguf.py" "$hub/$1/snapshots/abc/$2/$3" "$4"
}
mk models--unsloth--Qwen4-35B-A3B-GGUF UD-Q4_K_M a-00001-of-00002.gguf qwen4exp
mk models--unsloth--Qwen4-35B-A3B-GGUF UD-Q4_K_M a-00002-of-00002.gguf qwen4exp
mk models--unsloth--Qwen4-35B-A3B-GGUF Q8_0 b.gguf qwen4exp
mk models--someone--Llama-GGUF Q4_0 c.gguf llama
HOME=$tmp/home "$lisa" models > "$tmp/models.txt"
[ "$(wc -l < "$tmp/models.txt")" -eq 2 ] || { cat "$tmp/models.txt"; fail "models: one line per supported quant"; }
head -1 "$tmp/models.txt" | grep -q '^unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M' || fail "models: the default first"
grep -q 'Llama' "$tmp/models.txt" && fail "models: an unsupported model is listed"
HOME=$tmp "$lisa" models 2>&1 | grep -q 'no supported model' || fail "models: empty cache"

# the launcher: run (third command), the second model listed (Q8_0): `lisa run -m <model> -c`
python3 "$dir/tests/launcher.py" "$lisa" "$tmp/home" down down enter down enter > "$tmp/launch.txt"
grep -q 'What do you want to run' "$tmp/launch.txt" || { cat "$tmp/launch.txt"; fail "launcher: no command picker"; }
grep -q 'Llama' "$tmp/launch.txt" && fail "launcher: an unsupported model is listed"
grep -q 'run: -m unsloth/Qwen4-35B-A3B-GGUF:Q8_0 -c' "$tmp/launch.txt" || { cat "$tmp/launch.txt"; fail "launcher: run"; }
# image (fourth): without its model, how to get it; with it, the size (768, the second), then the prompt
python3 "$dir/tests/launcher.py" "$lisa" "$tmp/home" down down down enter > "$tmp/image.txt"
grep -q 'hf download Qwen/Qwen-Image-2.1-Turbo' "$tmp/image.txt" || { cat "$tmp/image.txt"; fail "launcher: image without its model"; }
repo=$hub/models--Qwen--Qwen-Image-2.1-Turbo
mkdir -p "$repo/refs" "$repo/snapshots/abc/text_encoder" "$repo/snapshots/abc/transformer" "$repo/snapshots/abc/vae"
echo abc > "$repo/refs/main"
touch "$repo/snapshots/abc/text_encoder/model.safetensors" "$repo/snapshots/abc/vae/diffusion_pytorch_model.safetensors" \
    "$repo/snapshots/abc/transformer/diffusion_pytorch_model-00001-of-00002.safetensors"
HOME=$tmp/home "$lisa" models | grep -q 'Qwen-Image' && fail "models: half an image model is listed"
echo x > "$repo/snapshots/abc/transformer/diffusion_pytorch_model-00002-of-00002.safetensors"
HOME=$tmp/home "$lisa" models | grep -q '^Qwen/Qwen-Image-2.1-Turbo.*for lisa image' || fail "models: the image model"
python3 "$dir/tests/launcher.py" "$lisa" "$tmp/home" down down down enter down enter 'a red fox' enter > "$tmp/image.txt"
grep -q 'image: --size 768 -p a red fox' "$tmp/image.txt" || { cat "$tmp/image.txt"; fail "launcher: image"; }
# Esc leaves without running anything
python3 "$dir/tests/launcher.py" "$lisa" "$tmp/home" esc > "$tmp/esc.txt"
grep -q 'run:' "$tmp/esc.txt" && fail "launcher: esc ran a command"
echo "PASS cli"
