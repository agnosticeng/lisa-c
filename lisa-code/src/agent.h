// lisa-code agent loop: prompt -> model -> tool calls -> results -> model, on lisa sessions. The chat format comes from
// the engine (lisa_info), so nothing here is specific to a model.
#pragma once
#include <lisa.h>
#include "tools.h"

typedef struct Agent Agent;

// effort: one of lisa_info()->efforts, or NULL for the model's default; about: system instructions; schema: the tools'
// JSON schemas, one per line; max_steps: model turns per user message.
void agent_init(const char *effort, const char *about, const char *schema, int max_steps, const lisa_sampler *smp);
// Roles, as flags: NOTASK cannot start sub-agents; RO only reads (no write or edit; commands cannot write to the
// project); KEEP repeats its first user message after a compaction (a compiled context).
enum { AGENT_NOTASK = 1, AGENT_RO = 2, AGENT_KEEP = 8 };
// A fork of the shared system prompt (sub 0: the main agent, which streams to the terminal); NULL if no session is free.
// label names it in the terminal (NULL: "task <sub>").
Agent *agent_new(int sub, int flags, const char *label);
int agent_id(const Agent *a);                   // stable id, the tools' "who"
void agent_extra_tools(int (*fn)(const Call *c, Buf *out, Buf *note)); // more tools (the store's): 1 when fn handled c
enum { AGENT_MAX_TASKS = 16 };                  // sub-agents one turn can start
void agent_free(Agent *a);
void agent_user(Agent *a, const char *message); // add a user message and open the assistant turn
void agent_run(Agent **v, int n);               // run the agents together until each one has answered
const char *agent_answer(const Agent *a);       // the final text of the agent's last turn
// Compaction: a session past limit tokens is summarized by the model and continues in a fresh session holding the
// shared prompt and the summary. 0 turns it off (the session then stops when it is full).
void agent_compact(int limit);

// Counters over the whole run.
typedef struct { long prefilled, decoded, turns, calls, agents, compactions; int longest; } AgentStats;
extern AgentStats agent_stats;
