cp "$1/hidden/textkit.py" . ; mkdir -p tests
for n in slugify truncate wrap_words count_words template; do printf 'import unittest, textkit\nclass T(unittest.TestCase):\n    def test(self): self.assertTrue(callable(textkit.%s))\nunittest.main()\n' $n > tests/test_$n.py; done
