// lisa-core: byte-level BPE tokenizer read from the GGUF metadata, with the Qwen or the LFM pre-tokenizer.
#pragma once
#include <stdint.h>
void tok_init(void);
void tok_free(void); // the tables tok_init or tok_set took, freed (their strings stay their source's)
// The tokenizer from tables of another source, which stay in use: n tokens (bytes as the vocabulary writes them, lengths,
// GGUF types: 3 a control token) and nm merges ("left right").
void tok_set(int n, const char **s, int *len, uint8_t *type, int nm, const char **merges, int *mlen);
// n bytes of s to tokens (at most n + 1 of them); returns the count. special: control tokens such as <|im_end|> are
// matched in the text (template text); 0: they are ordinary text (file contents, command output).
int tokenize(const char *s, int n, int special, int *out);
int tok_piece(int id, char *buf, int cap); // the bytes of a token (control tokens: their text); returns the length
int tok_control(int id);                   // 1 for control tokens
