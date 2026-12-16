<!-- recorded_by: author:claude-opus-5-5 (claude.ai chat, The Forge project) · when: 2026-12-16T07:55Z · kind: vision (hypothesis; every part is tested before it is relied on) -->
# Vision: the capability loop — how the Forge stays dynamic

**Status: hypothesis.** Nothing here is a fixed design. Each part has a test, and the data decides what stays (owner rule: taste and adjust as we go). It joins existing items rather than replacing them: P20 (worker-aware orchestration), P40 (capability register), P16 (consume outside work), P7 (check the world's evidence), the selector (#542/#544), `fabric/dash/models.py`, and the parked n8n question.

## The question it answers
For every need the system has, what should fill it right now: something it already has, something outside it can adopt, or something it builds? And when should that answer change?

"Which model codes" is one case. The others: which tool reads papers, which machine runs a GPU job, which library parses, whether n8n earns its upkeep, whether to distil a model into C or call it, whether to build a harness or adopt one (P45).

## The loop
1. **Needs are the fixed points; options come and go.** A need is a job type with a measurable bar: code a change (verified merge), read papers (claims surviving both checks), grade (known-answer controls), run a GPU job (time and cost per run), distil (agreement and instructions per item).
2. **Each need has options with spec cards.** Options are models, outside tools and services, libraries, hardware lanes, and the Forge's own built parts (its distilled C models are options too). A card says where the option does well and badly, its cost, its limits (each with a source), and its evidence: published priors and measured outcomes, with intervals.
3. **Discovery feeds the options.** Model catalogues and prices, published benchmarks (Artificial Analysis, Vals, papers via the research worker), tool registries, the owner's own repos (polymechania, gnomon, rabbithole, mycel; Axiom read-only), Kaggle and Hugging Face listings. A new option starts as **explore**, its prior taken from published evidence.
4. **Earn the place on real work.** A small share of live work goes to options in explore. The selector already does this for models (decayed Thompson sampling: it notices when an option gets better or worse). The same mechanism applies to any option with a measurable outcome.
5. **Decide by rule, per need:**
   - **use**: an option already in use clears the bar at acceptable cost per *verified result* (whole-run cost, not per call);
   - **adopt**: nothing in use clears it, something outside does, and the expected cost of adopting it (integration, upkeep, the complexity it adds, the owner's "jet engine on a horse and carriage" worry counted as a cost) is below building it;
   - **build**: nothing clears the bar after a real search; this becomes a queue item with its own pass rule;
   - **skip**: the need rarely matters; record it, with what would change that.
   Quality first, then price: an option only competes on price once it clears the need's floor, so the best for the job is never lost to cost alone. Spend follows the item's value: high-value or repeatedly failed items go to the strongest option above the floor, routine items to the cheapest (owner, 2026-12-16).
6. **Every decision records what would reverse it.** "Unavailable until api_ok >= 0.5 over 10 calls"; "prune unless its pass rate's upper bound rises above X". When a feed brings a new option or a price change, the system re-checks exactly the decisions it could reverse, not everything.
7. **The loop studies itself.** Needs whose decisions flip often, options that never leave explore, and builds that never beat the adopted alternative are signals the loop reports in the weekly audit. That's how it finds needs it didn't know it had.

## Where the Forge stands (2026-12-16, measured)
- The full work loop has **never completed once on its own** (queue history: 4 generated code items landed through worker PR plus tier merge with no person; the one experiment run crashed). The capability loop sits on top of the work loop, so the work loop comes first: K260/K261 is the first thin slice, traced by a scheduled check on 2026-12-18.
- Pieces already in place: the selector; spec-card ideas in P20; `fabric/dash/models.py` (models in use, published scores, free challengers); `facts/` (delisted free models); the research worker; the store's lineage links; experiment gates with rules fixed before running.
- Missing: one register of needs to options; decisions with reversal triggers; feeds beyond models; the use/adopt/build rule; upkeep counted as cost.

## Order (each step a test of whether the next is worth building)
1. **Work loop completes** (K260 → K261; scheduled trace 2026-12-18).
2. **Coding restored** (PR #547, Haiku coder; owner merge).
3. **Register for one need, the coder** (K262/K263): offline, with use/explore/prune decisions and reversal conditions. It holds only if it reproduces facts already measured.
4. **The router reads the register** (P40 slice 2): a failed pool stops being tried until its reversal condition is met (the 12-12 OpenRouter outage ran four days unnoticed).
5. **Feeds** (P40 slice 3): catalogues, prices, published scores and tool registries add options as explore.
6. **Use/adopt/build for a need with nothing above the bar** (P40 slice 4). The first real case is likely the agentic worker (P45): adopt a harness (R160 picks it from published results) or build one.
7. **Generalise** to tools, hardware lanes and the Forge's own built parts, then to the needs the loop discovers itself.

## Known weak points (separate-agent review, 2026-12-16), and how each is handled
- **Upkeep has no unit yet**, so adopt vs build can't be scored as written. Proposed proxy, to be tested before it is trusted: per option, the lines and workflow files it adds, the queue items and failed runs attributable to it per month, and the commits spent keeping it working (all countable from git and the queue). Until it is measured, adopt/build decisions are labelled hypotheses.
- **Feedback is slow**: 34 verified code passes in 258 runs over about 11 days. Per-option thresholds of 20 runs will settle slowly and flip on noise. Handled by: priors from published scores (so explore starts informed), pooling evidence across similar needs, intervals not point estimates, and hysteresis (a decision reverses only when its stated condition is met). Needs with fewer outcomes stay longer in explore, by design.
- **Too broad for a loop that has never completed**: only the coder has a measurable bar today. Each new need joins only when its bar and outcome measure exist. Until then it isn't in the register.
- K262/K264 were cut in two after the same review (the first version was not worker-sized), and their rule now ties out to exact measured counts rather than orderings, which a wrong register could also pass.

## Tests that would show this vision is wrong
- If the register (step 3) can't reproduce the facts we already know, the counting is wrong, and nothing built on it should be trusted.
- If, after step 4, cost per verified result doesn't fall, or verified results on high-value items fall, routing by register is not paying for itself.
- If use/adopt/build decisions flip back and forth without new evidence, the rule is unstable and the reversal conditions need hysteresis.

## Correction after measuring (2026-12-16 09:45Z): no hand-made executor classes
Owner, 2026-12-16: everything has to be dynamic, heterogeneous and recursive, for huge and tiny tasks, with no human labels on the backend: an option can be an AI, a tool, a script, a calculator, anything that is best. My earlier "executor ladder" (single-pass worker, agentic worker, chat) was another hand-made set, and the data says its axis (task size) was the wrong one:
- **Size doesn't separate success.** Changes landed on main by chats and shifts: median 43 changed lines (p75 120, p90 338; 66% at or under 80; 554 commits, data/doc files excluded). By free workers: median 35 (92% at or under 80; 95 commits). Most of what chats land is as small as what workers are allowed.
- **Spec features barely predict worker success.** Over 591 code attempts (provenance.py verification), verified rate is 10-15% whatever the spec length, files to change, context files, new file or not, or directories touched.
- **What the executor is predicts it.** 19% verified when a paid model answered vs 3% when only free models did (337 vs 254 attempts). Research attempts: 24% vs code 12%.

So the design rule is: options are anything with a measurable outcome (models, harnesses, scripts, tools, solvers, people's chats); tasks are described by measured features; which option fits which task is learned from outcomes, and a feature or option earns its place only when it changes predictions. Size, "agentic" or "chat" are not categories to build around; if they matter, the data will show it. The one structural piece still missing regardless is outcome -> goal: every result reports to the goal that asked for it, which re-plans.
