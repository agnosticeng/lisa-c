cat > freq.go <<'GO'
package wordfreq

import (
	"sort"
	"strings"
	"sync"
	"unicode"
)

func Count(docs []string, workers int) map[string]int {
	if workers < 1 { workers = 1 }
	counts := map[string]int{}
	var mu sync.Mutex
	jobs := make(chan string)
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			local := map[string]int{}
			for d := range jobs {
				for _, w := range strings.Fields(d) {
					w = strings.TrimFunc(strings.ToLower(w), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
					if w != "" { local[w]++ }
				}
			}
			mu.Lock()
			for k, v := range local { counts[k] += v }
			mu.Unlock()
		}()
	}
	for _, d := range docs { jobs <- d }
	close(jobs)
	wg.Wait()
	return counts
}

func Top(counts map[string]int, n int) []string {
	words := make([]string, 0, len(counts))
	for w := range counts { words = append(words, w) }
	sort.Slice(words, func(i, j int) bool {
		if counts[words[i]] != counts[words[j]] { return counts[words[i]] > counts[words[j]] }
		return words[i] < words[j]
	})
	if n > len(words) { n = len(words) }
	return words[:n]
}
GO
