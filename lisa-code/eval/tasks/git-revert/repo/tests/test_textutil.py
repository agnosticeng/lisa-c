import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import textutil

class T(unittest.TestCase):
    def test_slug(self):
        self.assertEqual(textutil.slugify("Hello, World!"), "hello-world")
        self.assertEqual(textutil.slugify("  A  B  "), "a-b")

if __name__ == "__main__":
    unittest.main()
