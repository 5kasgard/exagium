# P21 timing test: the web against the table (plan, fixed before the run)

Written 2026-12-03 by claude-chat-2026-12-03-graphs. Committed before any arm ran.

## Question
P21's record says to test, before relying on the web: can real questions about the system be answered from the web faster than from the table, a separate agent timing both? (honest-views rule 8)

## Arms
Each arm is one separate agent that has not seen this plan's truth, this chat or the other arm.
- **web:** the page built by `web/build.py` from pilot at the commit below, opened in a headless browser. Allowed: type in the search box, tap nodes, read the panel, take screenshots. Not allowed: read the page source or its embedded data, or run scripts over files.
- **table:** `audit/2026-11-17/QUEUE.md` and `audit/findings/register.jsonl` at the same commit. Allowed: open, scroll and use text search (grep). Not allowed: scripts or parsers over the files. That matches a person with the files open.

## Questions and truth
The truth is computed by script from queue.json and the register (`experiments/graph_truth.py` functions).
1. What does P11 unlock, at any depth? P6, P12, P13, P15, P16, P19.
2. Which live items wait on the owner? P16, Q29, Q83.
3. Which live items write in `store/` (the folder or anything in it)? P11, P25.
4. Which open high-severity findings have no live item carrying them? Z1-F003, Z1-F004, Z1-F012.
5. What must be done before P21 can start, and which items inform P21? Nothing blocks it. Informed by: P11, P24, P25, P26d, P30, P7f, R10, R13, R18.

## Measures
- Per question:
  - **exact:** set equality with the truth;
  - **seconds:** wall time from the question being given to the answer;
  - **actions:** tool calls the arm used.
- Each arm reports its own timestamps. Wall time is also read from the agent run's total duration.

## Rule
- **holds** if the web arm's exact count is at least the table arm's, and its total actions are lower.
- **fails** if the web arm is less accurate, or not cheaper in actions.
- Seconds are reported, not ruled on, because agent latency is dominated by model time, not reading.

**Forecast:** holds for questions 1, 2 and 5, where the panel shows the answer after one search. Question 4 is harder on the web, since no view lists uncarried findings, so it may be a tie or a loss. That would point to the next saved view.

## Limits, stated before
- An agent's timing stands in for the owner's, and doesn't equal it. A person reads a picture faster than an agent, and a table slower.
- Five questions are few. This is the cheapest test the item names, not a benchmark.
