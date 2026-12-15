package wordfreq

import "testing"

func TestCount(t *testing.T) {
	c := Count([]string{"a b a", "B c"}, 2)
	if c["a"] != 2 || c["b"] != 2 || c["c"] != 1 {
		t.Fatal(c)
	}
}
