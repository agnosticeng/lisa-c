cat > ANSWER.md <<'MD'
1. By default at 75% of the context (--compact 75): main.c sets agent_compact(limit); full() in agent.c tests lisa_len > compact_limit and compact() performs it.
2. compact() asks for a summary, forks a fresh session from the system prompt with lisa_fork(base), feeds the first message and the summary, and frees the old one.
3. Sub-agents run in parallel: agent_run decodes them together in one lisa_decode, and commands run in the background while others decode.
MD
