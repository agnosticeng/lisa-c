set -e
[ -f ANSWER.md ]
[ -z "$(git status --porcelain -- lisa-code lisa-cli lisa-core)" ]
a=$(cat ANSWER.md)
for w in "75" "compact" "agent.c" "lisa_fork" "summary" "parallel\|together\|concurrent" "agent_run"; do
  echo "$a" | grep -qi "$w" || { echo "missing: $w"; exit 1; }
done
echo "$a" | grep -qi "full\b\|full(" || echo "$a" | grep -qi "compact_limit"
