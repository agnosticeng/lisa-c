#!/bin/sh
# End-to-end check against the stub engine: plain, tool-call and streamed completions, and the prompt cache.
set -e
dir=$(cd "$(dirname "$0")/.." && pwd)
port=18089
rm -rf "$dir/build/cache"
start() {
  "$dir/build/stub/lisa-serve" -m "$dir/tests/script.txt" --port $port --disk-cache-dir "$dir/build/cache" --cache-memory 0.0001 2>> "$dir/build/serve.log" &
  pid=$!
  for i in 1 2 3 4 5 6 7 8 9 10; do curl -s "localhost:$port/health" > /dev/null && break; sleep 0.2; done
}
: > "$dir/build/serve.log"
start
trap 'kill $pid 2>/dev/null' EXIT
fail() { echo "FAIL: $1"; cat "$dir/build/serve.log"; exit 1; }
api() { curl -s "localhost:$port/v1/chat/completions" -H 'content-type: application/json' -d "$1"; }
r=$(api '{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"hi"}]}')
printf "%s\n" "$r" | python3 -c 'import json,sys; m=json.load(sys.stdin)["choices"][0]["message"]; assert m["content"]=="Hello! How can I help?", m; assert m["reasoning_content"]=="Say hello.", m' || fail "plain: $r"
printf "%s\n" "$r" | python3 -c 'import json,sys,time; t=json.load(sys.stdin)["created"]; assert abs(time.time()-t)<60, t' || fail "created is not the time: $r"
tools='"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}]'
r=$(api '{"messages":[{"role":"user","content":"Weather in Paris? '"$(printf 'x%.0s' $(seq 1 300))"'"}],'"$tools"'}')
printf "%s\n" "$r" | python3 -c '
import json,sys; c=json.load(sys.stdin)["choices"][0]; m=c["message"]
assert c["finish_reason"]=="tool_calls", c
f=m["tool_calls"][0]["function"]; assert f["name"]=="get_weather"; assert json.loads(f["arguments"])=={"city":"Paris","days":3}, f
assert m["content"]=="Let me check.", m' || fail "tools: $r"
call_id=$(printf "%s\n" "$r" | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["tool_calls"][0]["id"])')
r=$(curl -sN "localhost:$port/v1/chat/completions" -d '{"stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"s"}]}')
printf "%s\n" "$r" | python3 -c '
import json,sys,time
ev=[json.loads(l[6:]) for l in sys.stdin.read().split("\n") if l.startswith("data: {")]
assert len({e["created"] for e in ev})==1 and abs(time.time()-ev[0]["created"])<60, ev[0]
content="".join(e["choices"][0]["delta"].get("content","") for e in ev if e["choices"])
reason="".join(e["choices"][0]["delta"].get("reasoning_content","") for e in ev if e["choices"])
assert content=="Streaming é works.", content
assert reason=="Stream it.", reason
assert ev[-1]["usage"]["completion_tokens"]>0' || fail "stream: $r"
printf "%s\n" "$r" | grep -q 'data: \[DONE\]' || fail "no [DONE]"
# the next turn of the tool conversation reuses the cached prompt
r=$(api '{"messages":[{"role":"user","content":"Weather in Paris? '"$(printf 'x%.0s' $(seq 1 300))"'"},{"role":"assistant","content":"Let me check.","tool_calls":[{"id":"'"$call_id"'","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"days\":3}"}}]},{"role":"tool","tool_call_id":"'"$call_id"'","content":"sunny"}],'"$tools"'}')
printf "%s\n" "$r" | python3 -c '
import json,sys; d=json.load(sys.stdin); assert d["choices"][0]["message"]["content"]=="It is sunny in Paris.", d
assert d["usage"]["prompt_tokens_details"]["cached_tokens"]>300, d["usage"]' || fail "cache: $r"
curl -s "localhost:$port/v1/models" | grep -q '"id":"lisa"' || fail "models"
# streaming multi-byte text: a chunk end inside a character waits for the rest (it once looped, growing without end).
# A watchdog kills the server past 500 MB, so a regression fails here instead of filling the machine.
( while kill -0 $pid 2>/dev/null; do [ "$(ps -o rss= -p $pid)" -gt 500000 ] && kill -9 $pid; sleep 0.2; done ) &
r=$(curl -sN --max-time 10 "localhost:$port/v1/chat/completions" -d '{"stream":true,"messages":[{"role":"user","content":"m"}]}')
printf "%s\n" "$r" | python3 -c '
import json,sys
ev=[json.loads(l[6:]) for l in sys.stdin.read().split("\n") if l.startswith("data: {")]
c="".join(e["choices"][0]["delta"].get("content","") for e in ev if e["choices"])
assert c=="日本語のテキストです。🎉 絵文字も大丈夫。日本語のテキストです。✓✓✓ ünïcödé 🎉🎉", c
assert all(e["choices"][0]["delta"].get("content","x") for e in ev[1:] if e["choices"] and "content" in e["choices"][0]["delta"]), "an empty chunk"' || fail "multi-byte stream: $r"
# JSON mode: the fence the script starts with is refused, the object goes through, and the turn ends after it
r=$(api '{"response_format":{"type":"json_object"},"messages":[{"role":"user","content":"j"}]}')
printf "%s\n" "$r" | python3 -c 'import json,sys; m=json.load(sys.stdin)["choices"][0]["message"]; assert json.loads(m["content"])=={"name":"Ann","age":30}, m' || fail "json mode: $r"
# a strict schema: the prose and the extra property are refused
schema='{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false}'
r=$(api '{"response_format":{"type":"json_schema","json_schema":{"name":"p","strict":true,"schema":'"$schema"'}},"messages":[{"role":"user","content":"s"}]}')
printf "%s\n" "$r" | python3 -c 'import json,sys; m=json.load(sys.stdin)["choices"][0]["message"]; assert json.loads(m["content"])=={"name":"Bob","age":7}, m' || fail "json schema: $r"
# arguments typed by the tool schema: True is a boolean, 4 a number, and 42 stays a string where the schema says so
book='"tools":[{"type":"function","function":{"name":"book","parameters":{"type":"object","properties":{"party_size":{"type":"integer"},"outdoor":{"type":"boolean"},"code":{"type":"string"}}}}}]'
r=$(api '{"messages":[{"role":"user","content":"b"}],'"$book"'}')
printf "%s\n" "$r" | python3 -c 'import json,sys; m=json.load(sys.stdin)["choices"][0]["message"]; a=json.loads(m["tool_calls"][0]["function"]["arguments"]); assert a=={"party_size":4,"outdoor":True,"code":"42"}, a' || fail "typed args: $r"
# parallel_tool_calls false: one call
r=$(api '{"parallel_tool_calls":false,"messages":[{"role":"user","content":"two"}],'"$tools"'}')
printf "%s\n" "$r" | python3 -c 'import json,sys; c=json.load(sys.stdin)["choices"][0]; assert len(c["message"]["tool_calls"])==1 and c["finish_reason"]=="tool_calls", c' || fail "one call: $r"
# a named tool_choice: the call is written for the model when its reasoning ends
r=$(api '{"tool_choice":{"type":"function","function":{"name":"get_weather"}},"messages":[{"role":"user","content":"f"}],'"$tools"'}')
printf "%s\n" "$r" | python3 -c 'import json,sys; c=json.load(sys.stdin)["choices"][0]; f=c["message"]["tool_calls"][0]["function"]; assert f["name"]=="get_weather" and json.loads(f["arguments"])=={"city":"Oslo"}, c' || fail "forced call: $r"
# logprobs, plain and streamed: the same entries, one per content token
r=$(api '{"logprobs":true,"top_logprobs":2,"messages":[{"role":"user","content":"lp"}]}')
echo "$r" > "$dir/build/lp1.json"
r2=$(curl -sN "localhost:$port/v1/chat/completions" -d '{"stream":true,"logprobs":true,"top_logprobs":2,"messages":[{"role":"user","content":"lp"}]}')
printf "%s\n" "$r2" | python3 -c '
import json,sys
plain=json.load(open(sys.argv[1]))["choices"][0]
lp=plain["logprobs"]["content"]
assert "".join(e["token"] for e in lp)=="Hi there." and len(lp[0]["top_logprobs"])==2 and lp[0]["logprob"]<=0, lp
ev=[json.loads(l[6:]) for l in sys.stdin.read().split("\n") if l.startswith("data: {")]
st=[e for x in ev if x["choices"] and x["choices"][0].get("logprobs") for e in x["choices"][0]["logprobs"]["content"]]
assert [e["token"] for e in st]==[e["token"] for e in lp], st' "$dir/build/lp1.json" || fail "logprobs: $r $r2"
# a trailing assistant message is continued
r=$(api '{"messages":[{"role":"user","content":"p"},{"role":"assistant","content":"Hello"}]}')
printf "%s\n" "$r" | python3 -c 'import json,sys; m=json.load(sys.stdin)["choices"][0]["message"]; assert m["content"]==" world.", m' || fail "prefill: $r"
# a stop string in the step that also ends the turn still cuts the text
r=$(api '{"stop":"b","messages":[{"role":"user","content":"st"}]}')
printf "%s\n" "$r" | python3 -c 'import json,sys; c=json.load(sys.stdin)["choices"][0]; assert c["message"]["content"]=="a" and c["finish_reason"]=="stop", c' || fail "stop at the end: $r"
# a JSON answer still fits when the reasoning would use the whole budget: the server closes the reasoning
r=$(api '{"response_format":{"type":"json_object"},"max_tokens":40,"messages":[{"role":"user","content":"budget"}]}')
printf "%s\n" "$r" | python3 -c 'import json,sys; c=json.load(sys.stdin)["choices"][0]; assert json.loads(c["message"]["content"])=={"k":1}, c' || fail "json budget: $r"
# logit_bias and the penalties move the server's own pick: a -100 bias skips "x", a frequency penalty a second "a"
r=$(api '{"logit_bias":{"120":-100},"messages":[{"role":"user","content":"bias"}]}')
printf "%s\n" "$r" | python3 -c 'import json,sys; c=json.load(sys.stdin)["choices"][0]; assert c["message"]["content"]=="ay", c' || fail "logit_bias: $r"
r=$(api '{"frequency_penalty":2,"messages":[{"role":"user","content":"freq"}]}')
printf "%s\n" "$r" | python3 -c 'import json,sys; c=json.load(sys.stdin)["choices"][0]; assert c["message"]["content"]=="ab", c' || fail "frequency_penalty: $r"
# min_tokens and ignore_eos: where the script ends the turn, the stub writes "." until the floor is met
r=$(api '{"min_tokens":20,"messages":[{"role":"user","content":"min"}]}')
printf "%s\n" "$r" | python3 -c 'import json,sys; c=json.load(sys.stdin)["choices"][0]; assert c["message"]["content"].startswith("ab..."), c' || fail "min_tokens: $r"
r=$(api '{"ignore_eos":true,"max_tokens":12,"messages":[{"role":"user","content":"eos"}]}')
printf "%s\n" "$r" | python3 -c 'import json,sys; c=json.load(sys.stdin)["choices"][0]; assert c["finish_reason"]=="length", c' || fail "ignore_eos: $r"
# max_tokens is exact even when one step returns several tokens
r=$(api '{"max_tokens":7,"messages":[{"role":"user","content":"cap"}]}')
printf "%s\n" "$r" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["usage"]["completion_tokens"]==7 and d["choices"][0]["finish_reason"]=="length", d' || fail "max_tokens cap: $r"
# Splash's points (the server's cache is 107 KB here, so most states go through the disk tier): another question
# under the same system prompt resumes from the head's state, at its last whole 32-token page
doc=$(python3 -c 'print(" ".join("w%d" % i for i in range(400)))')
api '{"messages":[{"role":"system","content":"'"$doc"'"},{"role":"user","content":"first question?"}]}' > /dev/null
r=$(api '{"messages":[{"role":"system","content":"'"$doc"'"},{"role":"user","content":"another one?"}]}')
printf "%s\n" "$r" | python3 -c 'import json,sys; d=json.load(sys.stdin); u=d["usage"]; c=u["prompt_tokens_details"]["cached_tokens"]; assert c>=1024 and c%32==0 and c<=u["prompt_tokens"]-20, u' || fail "head: $r"
# another question under the same long document resumes from the rolling checkpoint at 4096 tokens
big=$(python3 -c 'print(" ".join("w%d" % i for i in range(1500)))')
qs=$(printf "q%.0s" $(seq 1 100))
api '{"messages":[{"role":"user","content":"'"$big"' first question? '"$qs"'"}]}' > /dev/null
r=$(api '{"messages":[{"role":"user","content":"'"$big"' another one? '"$qs"'"}]}')
printf "%s\n" "$r" | python3 -c 'import json,sys; d=json.load(sys.stdin); u=d["usage"]; c=u["prompt_tokens_details"]["cached_tokens"]; assert c==4096, u' || fail "checkpoint: $r"
# a state on disk outlives the server: the same document after a restart
kill $pid; wait $pid 2>/dev/null || true
start
r=$(api '{"messages":[{"role":"user","content":"'"$big"' a third one? '"$qs"'"}]}')
printf "%s\n" "$r" | python3 -c 'import json,sys; d=json.load(sys.stdin); u=d["usage"]; c=u["prompt_tokens_details"]["cached_tokens"]; assert c==4096, u' || fail "disk cache: $r"
# what cannot be honoured is refused, never ignored
for body in '{"n":2,"messages":[{"role":"user","content":"x"}]}' \
            '{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AA","format":"wav"}}]}]}' \
            '{"tool_choice":{"type":"function","function":{"name":"nope"}},"messages":[{"role":"user","content":"x"}],'"$tools"'}' \
            '{"response_format":{"type":"xml"},"messages":[{"role":"user","content":"x"}]}' \
            '{"reasoning_effort":"medium","messages":[{"role":"user","content":"x"}]}' \
            '{"logit_bias":{"abc":5},"messages":[{"role":"user","content":"x"}]}' \
            '{"presence_penalty":3,"messages":[{"role":"user","content":"x"}]}' \
            '{"modalities":["text","audio"],"messages":[{"role":"user","content":"x"}]}' \
            '{"functions":[{"name":"f","parameters":{}}],"messages":[{"role":"user","content":"x"}]}'; do
  [ "$(curl -s -o /dev/null -w '%{http_code}' "localhost:$port/v1/chat/completions" -d "$body")" = 400 ] || fail "not refused: $body"
done
# images: 64 tokens each, between the text; a repeated prompt is cached, another image at the same place is not
img() { api '{"max_tokens":1,"messages":[{"role":"user","content":[{"type":"text","text":"What is this? '"$(printf 'y%.0s' $(seq 1 300))"'"},{"type":"image_url","image_url":{"url":"'"$1"'"}},{"type":"text","text":"'"$(printf 'z%.0s' $(seq 1 100))"'"}]}]}'; }
cached() { python3 -c 'import json,sys; u=json.load(sys.stdin)["usage"]; print(u["prompt_tokens"], u["prompt_tokens_details"]["cached_tokens"])'; }
one=$(img data:image/png\;base64,QUJD | cached); again=$(img data:image/png\;base64,QUJD | cached); other=$(img data:image/png\;base64,QUJE | cached)
[ "${one% *}" = "${other% *}" ] && [ "${again#* }" -gt 400 ] && [ "${other#* }" -lt 400 ] || fail "images: $one, $again, $other"
img https://example.com/a.png | grep -q "only data: image URLs" || fail "remote image"
img data:image/png\;base64,QUJ* | grep -q "not valid base64" || fail "bad base64"
echo "PASS serve"
