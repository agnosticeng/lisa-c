// lisa serve's token choice for exact sessions: CPU sampling (temperature, top_k, top_p, min_p, seed), logprobs, and
// JSON constrained to a schema. The constraint checks a candidate by validating the content written so far plus the
// candidate's bytes as a prefix of a schema-valid JSON value, so candidates are tried in the model's order and the
// first valid one wins (greedy) or the sample is redrawn without the invalid ones (sampled).
#pragma once
#include "json.h"
#include <stdint.h>

typedef struct Schema Schema;
// A JSON schema (OpenAI's strict subset and more: type, properties, required, additionalProperties, items, minItems,
// maxItems, enum, const, anyOf, oneOf, nullable, $ref to #/$defs or #/definitions). NULL schema: any JSON object
// (json_object mode). NULL with *err set when the schema cannot be compiled.
Schema *schema_compile(const J *schema, const char **err);
void schema_free(Schema *s);
// The status of text against the schema: -1 not a prefix of any valid value, 0 a valid prefix, 1 a complete value
// (whitespace around it included). final: the text ends here (a number at the end is then complete).
int schema_check(const Schema *s, const char *text, int n, int final);

typedef struct {
    float temperature, top_p, min_p;
    int top_k;
    uint64_t rng;   // xorshift state, from the seed
} Sampling;

// The vocabulary's bytes, read once from the engine.
void vocab_init(void);
const char *vocab_piece(int tok, int *len);

// The next token from logits: greedy or sampled, and when s is given, valid for the schema after content[0..n)
// (the end of turn only once the value is complete). -1 when no token is valid.
int choose(const float *lg, int nv, Sampling *sp, const Schema *s, const char *content, int n);

// Logprob entry of tok as JSON ({"token":...,"logprob":...,"bytes":[...],"top_logprobs":[...]}), top: alternatives.
void logprob_entry(Buf *b, const float *lg, int nv, int tok, int top);
