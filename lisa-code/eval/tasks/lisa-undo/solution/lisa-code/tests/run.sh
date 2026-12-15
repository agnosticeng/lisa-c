#!/bin/sh
# End-to-end check against the stub engine: a scripted session in a throwaway repository.
set -e
bin=$(cd "$(dirname "$0")/.." && pwd)/build/stub/lisa-code
script=$(cd "$(dirname "$0")" && pwd)/script.txt
# not under a temporary directory: those stay writable inside the sandbox
tmp=$(cd "$(dirname "$0")/.." && pwd)/build/test
rm -rf "$tmp" && mkdir -p "$tmp"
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
[ "$(git rev-list --count HEAD)" = 1 ] || fail "classic mode committed"
# sub-agent 2 runs and finishes while sub-agent 1's command is still running
grep -n 'task\|quick\|sleep' ../out.txt | tr -d '\033' > ../order.txt
[ "$(grep -n 'task 2. bash echo quick' ../order.txt | cut -d: -f1)" -lt "$(grep -n 'task 2 done' ../order.txt | cut -d: -f1)" ] || fail "order"
[ "$(grep -n 'task 2. bash echo quick' ../order.txt | cut -d: -f1)" -lt "$(grep -n 'task 1. bash sleep' ../order.txt | cut -d: -f1)" ] || fail "sub-agents ran one after the other"
# lisa-code's own sandbox cannot be applied inside another one (lisa-code testing lisa-code): only the outer one holds
if grep -q 'inside an outer sandbox' ../out.txt; then echo "skip: the escape check needs lisa-code's own sandbox"
else [ ! -e ../../escape.txt ] && [ ! -e ../../escape2.txt ] || fail "a write escaped the project"; fi
echo "PASS classic"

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

# /undo: an interactive session restores the last request's files to their state before it, without git
# (a copy of the repository: the undo runs in it, so the classic edit stays for the smart checks below)
cd .. && rm -rf undorepo && cp -R repo undorepo && cd undorepo
echo "hello world" > hello.txt # the copy carries the classic edit; the undo script expects the original greeting
printf '/undo\n/exit\n' | GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t \
  "$bin" -m "$(dirname "$script")/undo.txt" > ../undo.txt 2>&1 || { cat ../undo.txt; exit 1; }
cat ../undo.txt
grep -q 'nothing to undo' ../undo.txt || fail "/undo before any request did not say so"
[ "$(cat hello.txt)" = "hello world" ] || fail "the first request changed the file"
printf 'Change the greeting.\n/undo\n/exit\n' | GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t \
  "$bin" -m "$(dirname "$script")/undo.txt" > ../undo2.txt 2>&1 || { cat ../undo2.txt; exit 1; }
cat ../undo2.txt
grep -q 'undid the last request: hello.txt,note.txt restored' ../undo2.txt || fail "/undo did not report the files"
[ "$(cat hello.txt)" = "hello world" ] || fail "/undo did not restore the edited file"
[ ! -e note.txt ] || fail "/undo did not remove the file the request made"
echo "PASS undo"
cd ../repo

# smart mode: intent, plan, builder, verifier; a verified commit with its trailer; memory kept for the next run
git -c user.name=t -c user.email=t@t commit -qam "classic edit" -m "Greeting reworded for the zebra demo."
echo "mine" > notes.txt # an uncommitted change of the user's: never committed by lisa
GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t \
  "$bin" -m "$(dirname "$script")/smart1.txt" --context smart -p "Change hello world." > ../smart1.txt 2>&1 || { cat ../smart1.txt; exit 1; }
cat ../smart1.txt
git log -1 --format=%B | grep -q '^Lisa-Intent: 1$' || fail "no Lisa-Intent trailer"
git show --stat HEAD | grep -q notes.txt && fail "lisa committed the user's own change"
[ "$(cat notes.txt)" = mine ] || fail "the user's change was lost"
grep -q 'edit hello.txt refused' ../smart1.txt && fail "a file in the compiled context did not count as read"
grep -q 'task verified' ../smart1.txt || fail "the task was not verified"
# the read-only check needs lisa-code's own sandbox, which cannot be applied inside another one
if grep -q 'inside an outer sandbox' ../smart1.txt; then echo "skip: the read-only check needs lisa-code's own sandbox"
else [ ! -e should_fail_ro.txt ] || fail "the verifier wrote to the project"; fi
db=$(git rev-parse --path-format=absolute --git-common-dir)/lisa/store.db
[ "$(sqlite3 "$db" "select count(*) from fact where invalid_by is null and kind in ('decision', 'convention')")" = 2 ] || fail "facts not stored"
[ "$(sqlite3 "$db" "select count(*) from action")" = 1 ] || fail "the verified action was not stored"
# a commit made without lisa: its message is indexed in place of an intent, and searchable
[ "$(sqlite3 "$db" "select body from commit_ where subject = 'classic edit' and intent is null")" = "Greeting reworded for the zebra demo." ] || fail "the message of a commit without intent was not indexed"
[ "$(sqlite3 "$db" "select count(*) from search where kind = 'commit' and search match 'zebra'")" = 1 ] || fail "commit messages are not searchable"
[ "$(sqlite3 "$db" "select count(*) from commit_ where intent = 1 and body is null")" = 1 ] || fail "a lisa commit was not linked to its intent"
GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t \
  "$bin" -m "$(dirname "$script")/smart2.txt" --context smart -p "Why is the greeting so?" > ../smart2.txt 2>&1 || { cat ../smart2.txt; exit 1; }
cat ../smart2.txt
grep -q 'edit hello.txt refused' ../smart2.txt || fail "the write guard did not refuse an unread edit"
# a small change: the intent loop gives the one task (no planner) and its check commands prove every criterion (no verifier)
GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t \
  "$bin" -m "$(dirname "$script")/smart3.txt" --context smart --stats ../smart3.json -p "Make it fast." > ../smart3.txt 2>&1 || { cat ../smart3.txt; exit 1; }
cat ../smart3.txt
grep -q 'task verified' ../smart3.txt || fail "the fast path did not verify the task"
[ "$(cat hello.txt)" = "hello fast" ] || fail "the fast path did not change the file"
git show --stat HEAD | grep -q made.txt || fail "a file made by a command was not committed"
git show --stat HEAD | grep -q 'target/' && fail "build output was committed"
git show --stat HEAD | grep -q notes.txt && fail "lisa committed the user's own change"
grep -q '"turns":5,' ../smart3.json || fail "the fast path ran a planner or a verifier: $(cat ../smart3.json)"
echo "PASS smart"
