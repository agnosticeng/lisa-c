// lisa-code agent loop: prompt -> model -> tool calls -> results -> model, on lisa sessions. The chat format comes from
// the engine (lisa_info), so nothing here is specific to a model.
#pragma once
#include <lisa.h>
#include "tools.h"

typedef struct Agent Agent;

// effort: one of lisa_info()->efforts, or NULL for the model's default; about: system instructions; schema: the tools'
// JSON schemas, one per line; max_steps: model turns per user message.
void agent_init(const char *effort, const char *about, const char *schema, int max_steps, const lisa_sampler *smp);
// A fork of the shared system prompt (sub 0: the main agent, which streams to the terminal; the others are its tasks);
// NULL if no session is free.
Agent *agent_new(int sub);
enum { AGENT_MAX_TASKS = 16 };                  // sub-agents one turn can start
void agent_free(Agent *a);
void agent_user(Agent *a, const char *message); // add a user message and open the assistant turn
void agent_run(Agent **v, int n);               // run the agents together until each one has answered
const char *agent_answer(const Agent *a);       // the final text of the agent's last turn
// Compaction: a session past limit tokens goes on in a fresh one that holds the shared prompt, the user's requests word for
// word, the model's summary of the work and the last turns as they were. limit < 0: as late as a long turn still fits;
// 0 turns it off (the session then stops when it is full).
void agent_compact(int limit);
int agent_trace(const char *path); // append every turn, message and tool result to path as raw text

// Counters over the whole run.
typedef struct { long prefilled, decoded, turns, calls, agents, compactions, repeats; int longest; } AgentStats;
extern AgentStats agent_stats;
