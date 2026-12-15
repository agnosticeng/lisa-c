# the lisa-code sources (and what they build against) at a pinned commit of this repository
set -e
root=$(cd "$1/../../../.." && pwd)
git -C "$root" archive fc23518 lisa-code lisa-cli lisa-core/include lisa-core/tests/stub.c lisa-core/src/chat.c | tar -x
rm -f .lisa-subset
git add -A && git -c user.name=eval -c user.email=eval@local commit -qm "lisa-code sources"
