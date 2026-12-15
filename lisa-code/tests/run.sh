#!/bin/sh
# End-to-end check against the stub engine: a scripted session in a throwaway repository.
set -e
bin=$(cd "$(dirname "$0")/.." && pwd)/build/stub/lisa-code
script=$(cd "$(dirname "$0")" && pwd)/script.txt
# not under a temporary directory: those stay writable inside the sandbox
tmp=$(cd "$(dirname "$0")/.." && pwd)/build/test
rm -rf "$tmp" "${tmp%/test}/escape.txt" "${tmp%/test}/escape2.txt" && mkdir -p "$tmp"
trap '[ -n "$KEEP" ] || rm -rf "$tmp"' EXIT
cd "$tmp"
git init -q repo && cd repo
echo "hello world" > hello.txt
git add hello.txt && git -c user.name=t -c user.email=t@t commit -q -m init
GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t \
  "$bin" -m "$script" -p "Change the greeting to hello lisa." > ../out.txt 2>&1 || { cat ../out.txt; exit 1; }
cat ../out.txt
fail() { echo "FAIL: $1"; exit 1; }
[ -z "$(git for-each-ref refs/heads/lisa)" ] && [ ! -e .lisa ] || fail "a worktree or branch was created"
[ "$(cat hello.txt)" = "hello lisa" ] || fail "the edit is not in the checkout"
[ "$(git rev-list --count HEAD)" = 1 ] || fail "lisa committed"
# sub-agent 2 runs and finishes while sub-agent 1's command is still running
grep -n 'task\|quick\|sleep' ../out.txt | tr -d '\033' > ../order.txt
[ "$(grep -n 'task 2. bash echo quick' ../order.txt | cut -d: -f1)" -lt "$(grep -n 'task 2 done' ../order.txt | cut -d: -f1)" ] || fail "order"
[ "$(grep -n 'task 2. bash echo quick' ../order.txt | cut -d: -f1)" -lt "$(grep -n 'task 1. bash sleep' ../order.txt | cut -d: -f1)" ] || fail "sub-agents ran one after the other"
# lisa-code's own sandbox cannot be applied inside another one (lisa-code testing lisa-code): only the outer one holds
if grep -q 'inside an outer sandbox' ../out.txt; then echo "skip: the escape check needs lisa-code's own sandbox"
else [ ! -e ../../escape.txt ] && [ ! -e ../../escape2.txt ] || fail "a write escaped the project"; fi
echo "PASS loop"

# guards: an empty turn gets a nudge, a repeated call with the same result is flagged then refused, and the step limit
# leaves one turn for a report whose calls do not run
"$bin" -m "$(dirname "$script")/guard.txt" --steps 6 --stats ../guard.json -p "Loop." > ../guard.txt 2>&1 || { cat ../guard.txt; exit 1; }
cat ../guard.txt
grep -q 'no reply: asked the model' ../guard.txt || fail "an empty turn was taken as the answer"
grep -q 'call refused: repeated' ../guard.txt || fail "a repeated call was not refused"
grep -q 'step limit reached: asked for the final report' ../guard.txt || fail "no report turn at the step limit"
grep -q 'Report: stuck on echo.' ../guard.txt || fail "the report is not the answer"
[ ! -e never.txt ] || fail "a call of the report turn ran"
grep -q '"repeats":1,' ../guard.json || fail "repeats not counted: $(cat ../guard.json)"
"$bin" -m "$(dirname "$script")/stuck.txt" -p "Loop." > ../stuck.txt 2>&1 || { cat ../stuck.txt; exit 1; }
grep -q 'stuck repeating a call: asked for the final report' ../stuck.txt || fail "refused repeats did not end the loop"
grep -q 'Report: the echo never changed.' ../stuck.txt || fail "no report after the refused repeats"
[ "$(grep -c 'call refused: repeated' ../stuck.txt)" = 3 ] || fail "not three refusals before the report"
echo "PASS guards"

# compaction: a nearly full session goes on in a fresh one with the requests word for word, the summary and the last
# turns; a result that does not fit is cut, and so is a turn
dir=$(dirname "$script")
printf 'RULE: the sky is "always" blue.\nDo the long work now.\n' |
  "$bin" -m "$dir/compact.txt" --ctx 40000 --trace ../compact.trace --stats ../compact.json > ../compact.txt 2>&1 || { cat ../compact.txt; exit 1; }
cat ../compact.txt
part() { awk -v n="$1" -v w="$2" '/^=== main /{on = 0} $0 ~ "^=== main " w " "{k++; on = k == n} on' ../compact.trace; } # the nth w of the trace
grep -q '"compactions":2,' ../compact.json || fail "not two compactions: $(cat ../compact.json)"
for n in 1 2; do
  part $n compacted | grep -qx 'RULE: the sky is "always" blue.' || fail "compaction $n: the first request is not there word for word"
  part $n compacted | grep -qx 'Do the long work now.' || fail "compaction $n: the request in progress is not there"
done
part 1 compacted | grep -q 'SUMMARY-ONE' || fail "the summary is not in the fresh session"
part 1 turns | grep -q 'last-marker' && ! part 1 turns | grep -q aaaa || fail "the last turns, and they alone, are not kept"
part 1 turns | grep -q '<think>' || fail "the kept turns lost their markup"
part 2 compacted | grep -q 'SUMMARY-TWO' || fail "no second summary"
grep -q 'cut: the context is nearly full' ../compact.trace || fail "a result that does not fit was not cut"
[ "$(cat after.txt)" = after ] && grep -q 'Finished the work.' ../compact.txt || fail "the work did not go on after the compaction"
"$bin" -m "$dir/cut.txt" --ctx 40000 -p "Write a long file." > ../cut.txt 2>&1 || { cat ../cut.txt; exit 1; }
grep -q 'turn cut: the context was full' ../cut.txt && grep -q 'Wrote it in parts.' ../cut.txt && [ "$(cat long.txt)" = short ] || { tail -20 ../cut.txt | cut -c1-200; fail "a turn that fills the context did not go on"; }
echo "PASS compact"
