// lisa-core: byte-level BPE tokenizer read from the GGUF metadata, with the Qwen pre-tokenizer.
#pragma once
void tok_init(void);
// n bytes of s to tokens (at most n + 1 of them); returns the count. special: control tokens such as <|im_end|> are
// matched in the text (template text); 0: they are ordinary text (file contents, command output).
int tokenize(const char *s, int n, int special, int *out);
int tok_piece(int id, char *buf, int cap); // the bytes of a token (control tokens: their text); returns the length
int tok_control(int id);                   // 1 for control tokens
