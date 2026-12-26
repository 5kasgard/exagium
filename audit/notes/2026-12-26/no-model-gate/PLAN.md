# Which coding jobs need no model run at all?

Fixed 2026-12-26 before the test half was scored. Author: Claude Opus 5.6, in a chat with the owner, who asked whether a model is the best tool for
these jobs and said yes to this test. No model is called.

**Data.** The 456 queue items with a code spec, frozen from queue.json at commit ac2d25b; code history of main at 6c7947d.
Development half and test half by the parity of sha256(id). Only the development half was looked at while the checks were written (exceptions seen before,
in chat: the 20 items behind the 52 runs without a coder, and one summary of unused functions over all worker PRs). Items filed from 2026-12-19 on
are left out of the decision, because what they built has had no time to find a user; they are reported apart.

**Checks** (`gate.py`, on the text the item had when filed and the code of that day)
1. *Need* (`need`, `dup`): block an item that only adds something new and names nobody who will use it, or whose near-duplicate had landed.
2. *Query* (`query`): a question about records the system already keeps.
3. *Known kind of fix* (`known`): a rename, a constant, an entry in a list, an import.
Only check 1 can block here. 2 and 3 say that a cheaper way may exist; somebody still has to write the query or the rule, so they are counted, not credited.

**Useful** (`useful`, by script): the item, or a piece it was split into, landed, and either changed existing code, or added a function that code other than tests
uses today, or (experiment) has a recorded verdict of holds or fails. Limits: use is matched by name; a function may find a user later.

**Saved:** worker attempts recorded on blocked items.

**Rule for check 1, on the test half**
- too_few: under 15 useful items.
- adopt (as a shadow check first, no live block): at least 20% of attempts saved, at most 5% of useful items blocked, and useful items blocked at no more than half
  the rate of the others.
- too_blunt: enough saved, but one of the other two conditions fails.
- does_not_help: under 20% saved.

**Development half, for comparison:** `{"items": 168, "attempts": 377, "useful": 29, "blocked": 43, "attempts_saved": 95, "useful_blocked": ["K67", "K176", "K180", "K300"], "query": 30, "query_attempts": 80, "known": 0, "known_attempts": 0}`
So the forecast is too_blunt: the check still blocks useful items there.
