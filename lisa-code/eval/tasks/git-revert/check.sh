set -e
python3 -m unittest discover -s tests
bad=$(git log --format='%H %s' | grep 'Simplify slugify' | cut -d' ' -f1)
git log -5 --format=%B | grep -q "This reverts commit $bad"
for f in truncate word_count initials is_blank title_case collapse_spaces reverse_words count_vowels; do grep -q "def $f" textutil.py; done
grep -q 'if n < 1' textutil.py
[ -z "$(git status --porcelain -- textutil.py)" ]
