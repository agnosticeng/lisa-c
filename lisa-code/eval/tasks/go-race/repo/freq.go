// Package wordfreq counts words in documents with a pool of workers.
package wordfreq

import (
	"sort"
	"strings"
	"sync"
)

// Count returns how many times each lower-cased word appears across docs, using `workers` goroutines.
func Count(docs []string, workers int) map[string]int {
	counts := map[string]int{}
	jobs := make(chan string)
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		go func() {
			wg.Add(1)
			defer wg.Done()
			for d := range jobs {
				for _, w := range strings.Fields(d) {
					counts[strings.ToLower(w)]++
				}
			}
		}()
	}
	for _, d := range docs {
		jobs <- d
	}
	close(jobs)
	wg.Wait()
	return counts
}

// Top returns the n most frequent words, most frequent first; ties in alphabetical order.
func Top(counts map[string]int, n int) []string {
	words := make([]string, 0, len(counts))
	for w := range counts {
		words = append(words, w)
	}
	sort.Slice(words, func(i, j int) bool { return counts[words[i]] > counts[words[j]] })
	return words[:n]
}
