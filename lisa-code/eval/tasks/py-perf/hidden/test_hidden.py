import os, random, sys, time, unittest
sys.path.insert(0, os.getcwd())
from dedupe import find_duplicates, merge_names

def data(n, names_per=1):
    random.seed(7)
    return [{"email": random.choice(["", " "]) + ("U%d@X.org" % random.randrange(n // 3)).swapcase() * 1, "name": "n%d" % random.randrange(names_per * 5)} for _ in range(n)]

class H(unittest.TestCase):
    def test_small_same(self):
        rs = [{"email": "a@x", "name": "A"}, {"email": " A@X ", "name": "B"}, {"email": "b@x", "name": "C"}, {"email": "a@x", "name": "A"}]
        self.assertEqual(find_duplicates(rs), [rs[1], rs[3]])
        self.assertEqual(merge_names(rs), {"a@x": ["A", "B"], "b@x": ["C"]})
    def test_fast(self):
        rs = data(200000, names_per=200)
        t = time.time(); d = find_duplicates(rs); m = merge_names(rs); el = time.time() - t
        self.assertLess(el, 3.0)
        seen, want = set(), []
        for r in rs:
            k = r["email"].strip().lower()
            if k in seen: want.append(r)
            seen.add(k)
        self.assertEqual(d, want)
        self.assertEqual(sum(len(v) for v in m.values()), len({(r["email"].strip().lower(), r["name"]) for r in rs}))

if __name__ == "__main__":
    unittest.main()
