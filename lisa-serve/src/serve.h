// lisa serve: what its files share: the running completions, the cached states and the replies
// (each documented where it is defined).
#pragma once
#include <lisa.h>
#include "util.h"
#include "json.h"
#include "constrain.h"
#include <stdio.h>

enum { PT_STATE, PT_CHECK }; // an ordinary state (a replay point, a head, a reply) or a rolling prefill checkpoint

typedef struct {
    int fd, s, stream, usage, *ptok, np, gen, max, cached, think, done, steps; // steps: lisa_decode calls
    int early;                  // the first token, sent before the first step (first_token), which returns it again: -1 none
    int fill;                   // prompt tokens in the session; it decodes once fill == np
    int head, replay;           // where its prefill keeps its head's state and its replay point (next_point), 0: none
    long uid;                   // which request: the owner of its rolling checkpoints
    lisa_sampler smp;
    int **images, nimages;      // the prompt's images, as lisa_image gave each: held until the request ends
    J *req;                     // the request: its tools' schemas type the call arguments
    int exact;                  // the server picks every token (sampling, logprobs, a schema, a forced call), inside the steps (choose_next)
    const char *over; int write; // what the last step ended on: the completion's end (stop, length), or a text the server writes
    Sampling sp;
    Schema *schema;             // response_format: the content after the reasoning is this JSON (json_object: NULL)
    int json, nocalls, onecall; // json: constrained; nocalls: tool_choice none; onecall: parallel_tool_calls false
    char *force;                // written for the model when its reasoning ends: the start of a forced tool call
    char heal[64]; int nheal;   // a prefill's last word fragment, taken off the prompt: the first token must start with it
    float pres, freq, rep;      // OpenAI's presence and frequency penalties, and the multiplicative repetition penalty
    int *count;                 // how often each token was generated, when a penalty needs it
    unsigned char *seen;        // tokens of the prompt, for the repetition penalty
    int *bias_tok, nbias; float *bias; // logit_bias
    int min_gen, no_eos;        // min_tokens, ignore_eos: no turn end before
    int lp, top;                // logprobs, top_logprobs
    Buf lpe, pend;              // logprob entries of the tokens so far, comma-separated; the pending pick's entry
    int *lpbeg, *lpend, *lpoff, nlp; // per entry: its token's bytes in text, the end of the entry in lpe
    int lpsent;                 // entries streamed
    Buf text;                   // generated text (after the prompt's think_open)
    size_t sent;                // bytes of text already streamed
    int in_call;                // streaming: inside a tool call (held back until the end)
    char id[40], **stop;
    int nstop;
    double t0;    // when it arrived, on the monotonic clock: for durations
    long created; // the same in Unix time, as replies give it
} Slot;

typedef struct { int fd; Buf in; double t; } Client;

// render.c
extern const lisa_chat *chat;
extern const char *model_id;
extern char eog_text[64];
int *tokens(const char *text, int special, int *n);
int *render_prompt(Slot *x, int *n, int *think, int *prefill, int *head, int *gen, const char **err);

// cache.c
extern long mem_used, mem_max;
extern char disk_dir[1024];
extern long disk_max;
void disk_init(void);
extern Slot *slots[64];
extern int nslots;
int reclaim(void);
int start(const int *tok, int n, int exact, int *reused);
int known(const int *tok, int n, int kind);
void keep(int s, const int *tok, int n, int kind, long owner);
int next_point(const Slot *x, int *kind);
void publish(Slot *x, int kind, int at, void *d, size_t b);

// reply.c
int send_all(int fd, const char *p, size_t n);
void respond(int fd, int code, const char *type, const char *body);
void error(int fd, int code, const char *msg);
void usage(Buf *b, const Slot *x);
void chunk_head(Buf *b, const Slot *x);
long content_at(const Slot *x);
int stream_more(Slot *x, int final);
void finish(Slot *x, const char *why);

// request.c
void slot_free(Slot *x);
int request(Client *c);

// steps.c
int prompt_step(void);
void drop_gone(void);
extern double pass_decoded;
extern int pass_lanes;
void decode_step(void);
int choose_next(void *slot, int s, int tok, int pick);
void retire(void);
