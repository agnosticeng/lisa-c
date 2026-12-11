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
[ ! -e ../../escape.txt ] && [ ! -e ../../escape2.txt ] || fail "a write escaped the project"
echo "PASS classic"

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
[ ! -e should_fail_ro.txt ] || fail "the verifier wrote to the project"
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
