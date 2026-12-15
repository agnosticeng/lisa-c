package wordfreq

import (
	"reflect"
	"strings"
	"testing"
)

func TestHiddenMany(t *testing.T) {
	docs := make([]string, 2000)
	for i := range docs { docs[i] = "x y Y z." }
	for _, w := range []int{0, 1, 3, 16} {
		c := Count(docs, w)
		if c["x"] != 2000 || c["y"] != 4000 || c["z"] != 2000 || len(c) != 3 { t.Fatal(w, c) }
	}
}
func TestHiddenPunct(t *testing.T) {
	c := Count([]string{"End. end, (end) don't dont \"quote\""}, 2)
	if c["end"] != 3 || c["don't"] != 1 || c["dont"] != 1 || c["quote"] != 1 { t.Fatal(c) }
}
func TestHiddenTop(t *testing.T) {
	c := map[string]int{"b": 2, "a": 2, "c": 5, "d": 1}
	if got := Top(c, 3); !reflect.DeepEqual(got, []string{"c", "a", "b"}) { t.Fatal(got) }
	if got := Top(c, 10); len(got) != 4 || strings.Join(got, "") != "cabd" { t.Fatal(got) }
}
