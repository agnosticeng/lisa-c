#!/bin/sh
# lisa-code task set: run the agent on each task in a fresh copy, then grade the copy with the task's hidden check.
#   eval/run.sh [--name NAME] [--runs N] [--timeout S] [--bin PATH] [--validate] [-- lisa-code options] [task ...]
# Each task is a directory under eval/tasks:
#   prompt.txt  the request, given with -p; or
#   turns.txt   several requests, one per line: one conversation (chat-*) or a new lisa-code for each (sess-*)
#   repo/       the starting files (a git repository is made of them, one commit)
#   setup.sh    optional: run in the copy before the agent (history, generated files); gets the task directory as $1
#   check.sh    run in the copy after the agent; exit 0 = pass. Gets the task directory as $1 (hidden files: $1/hidden)
#   solve.sh    reference solution, for --validate: run in a copy, it must turn a failing check into a passing one
# Results go to build/eval/NAME/results.jsonl (one line per task) and a summary table is printed.
set -u
here=$(cd "$(dirname "$0")" && pwd)
code=$(dirname "$here")
name=$(date +%Y%m%d-%H%M%S) timeout=900 bin="$code/build/lisa/lisa-code" validate=0 runs=1
while [ $# -gt 0 ]; do
  case "$1" in
    --name) name=$2; shift 2 ;;
    --timeout) timeout=$2; shift 2 ;;
    --runs) runs=$2; shift 2 ;;
    --bin) bin=$2; shift 2 ;;
    --validate) validate=1; shift ;;
    --) shift; break ;;
    *) break ;;
  esac
done
opts=""
tasks=""
for a in "$@"; do
  if [ -d "$here/tasks/$a" ]; then tasks="$tasks $a"; else opts="$opts $a"; fi
done
[ -n "$tasks" ] || tasks=$(cd "$here/tasks" && ls)
# not under a temporary directory: lisa-code's sandbox lets commands write there
out="$code/build/eval/$name"
mkdir -p "$out"
results="$out/results.jsonl"
: > "$results"

prepare() { # task dir -> fresh git copy
  rm -rf "$2" && mkdir -p "$2" && cp -R "$1/repo/." "$2/"
  (cd "$2" && git init -q && git add -A && git -c user.name=eval -c user.email=eval@local commit -qm "initial" \
     && { [ ! -f "$1/setup.sh" ] || sh "$1/setup.sh" "$1"; }) > "$2.setup.log" 2>&1
}
check() { # task dir, copy -> exit status of the check
  (cd "$2" && GIT_AUTHOR_NAME=eval GIT_AUTHOR_EMAIL=eval@local GIT_COMMITTER_NAME=eval GIT_COMMITTER_EMAIL=eval@local \
     perl -e 'alarm 600; exec @ARGV' sh "$1/check.sh" "$1") > "$2.check.log" 2>&1
}

agent() { # stats file, trace file, lisa-code options...
  st=$1 tr=$2; shift 2
  [ "$run" = 1 ] || set -- --temp 0.6 --seed "$run" "$@" # the first run is lisa-code's default (greedy), the others sample
  GIT_AUTHOR_NAME=lisa GIT_AUTHOR_EMAIL=lisa@local GIT_COMMITTER_NAME=lisa GIT_COMMITTER_EMAIL=lisa@local \
    perl -e 'alarm shift; exec @ARGV' "$timeout" "$bin" $opts --stats "$st" --trace "$tr" "$@"
}

for run in $(seq 1 "$runs"); do
for t in $tasks; do
  dir="$here/tasks/$t" w="$out/$t"
  [ "$runs" = 1 ] || w="$w.$run"
  prepare "$dir" "$w" || { echo "$t: setup failed (see $w.setup.log)"; continue; }
  if [ $validate = 1 ]; then
    check "$dir" "$w"; before=$?
    (cd "$w" && sh "$dir/solve.sh" "$dir") > "$w.solve.log" 2>&1
    check "$dir" "$w"; after=$?
    ok=$([ $before != 0 ] && [ $after = 0 ] && echo ok || echo BAD)
    printf '%-18s before=%s after=%s %s\n' "$t" "$before" "$after" "$ok"
    continue
  fi
  start=$(date +%s)
  case "$t" in
  chat-*) (cd "$w" && agent "$w.stats" "$w.trace" < "$dir/turns.txt") > "$w.log" 2>&1 ;;
  sess-*) (cd "$w" && r=0; while IFS= read -r line; do agent "$w.stats" "$w.trace" -p "$line" < /dev/null || r=$?; done < "$dir/turns.txt"; exit $r) > "$w.log" 2>&1 ;;
  *) (cd "$w" && agent "$w.stats" "$w.trace" -p "$(cat "$dir/prompt.txt")" < /dev/null) > "$w.log" 2>&1 ;;
  esac
  rc=$? wall=$(( $(date +%s) - start ))
  check "$dir" "$w"; pass=$([ $? = 0 ] && echo true || echo false)
  score=$(sed -n 's/^score //p' "$w.check.log" | tail -1) # the requirements met, for the checks that count them
  printf '{"task":"%s","run":%d,"pass":%s,"score":"%s","exit":%d,"wall":%d,"stats":[%s]}\n' "$t" "$run" "$pass" "$score" "$rc" "$wall" \
    "$(paste -sd, "$w.stats" 2>/dev/null)" >> "$results"
  printf '%-18s %-4s %4ds  exit %d  %s\n' "$t" "$([ $pass = true ] && echo PASS || echo FAIL)" "$wall" "$rc" "$score"
done
done
[ $validate = 1 ] && exit 0
python3 - "$results" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
if not rows: sys.exit()
n = len(rows); p = sum(r["pass"] for r in rows)
g = lambda r, k: sum(s.get(k, 0) for s in r["stats"])
print(f"\n{p}/{n} passed · {sum(r['wall'] for r in rows)} s · {sum(g(r,'turns') for r in rows)} turns · "
      f"{sum(g(r,'decoded') for r in rows)} tokens decoded · {sum(g(r,'repeats') for r in rows)} repeats refused")
PY
echo "results: $results"
