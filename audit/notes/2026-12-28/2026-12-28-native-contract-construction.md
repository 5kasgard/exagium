# Native contract-conditioned construction — handoff (2026-12-28)

Author: chatgpt-openai. Goal: transfer mechanism construction into Exagium, not a model doing individual tasks.

## Submitted
- #926 merged at f188a20b894a2a378f58a16000e5eda16f1190fa with exact owner approval (see earlier handoff).
- #929 native proposal-local prerequisites, exact head ed1e5e5ab1be3462fbe14e95f396cd539c5ec5fb: workflow-audit and unit green in 52294355513; separate review completed. Requested exact keyed-merge approval; do not merge without it.
- #930 draft, exact reviewed head c92cceb82ae0dacf123358a9f937862d6a8c872a, predeclared plan 67c06caa6cdadc9383b4acfdee22b5628881f789. Existing paid proposer path unchanged. New opt-in `runner/proposals/native_construct.py` obtains task contract from cards, refuses incompatible source/record identities, produces variants using one deterministic AST-located literal mutation operator, freezes code/comparators, calls native reproduce/evaluate (dev only), rechecks digests and binds outputs to reproduced weights/code and native task inputs. It does not select/promote candidates. `--source-root` accepts an earlier artifact as input, but no autonomous iterative selection is demonstrated. Test controls are registered within the existing test_proposals.py. CI run 52297941033 in progress at last check. Separate static review passed revised head; initial review noted output identity and symlink issues, now addressed. No additional paid calls.

## Independently checked historical identity (not new scores)
Both historical dev records match current card, checker, train and dev data digest identities; checked via exact source bytes and SHA256 by independent reviewer:
- `runner/results/2026-12-03-k144/dryrun-dev-drift.json`: current online-logreg train and infer match row code hashes, counter_exit [0,0], invalid false. This is an eligible historical source, not evidence of present utility.
- `runner/results/2026-11-19-p3-step1/ci/dev-sat.json`: sat-walksat train matches, but historical infer.c d3c6f9997daa8e0a4d4ea210ac5c49f60ffffc8ef7e66aa0422d09f7d0cbb062 differs from current b02282d10c0d4e56df82463c206ad5e0d21fb9f6ae579e49460c1755a5c2af9d. The baseline sat-zeros still matches but has no applicable module-level mutation; this historical SAT input should abstain. No claim SAT is intrinsically unsuitable: locate current compatible evidence or a different producer.

## Blocker and next step
Local executor disconnected (409 environment_offline). Before disconnection native runner J.check reported no jail: bwrap NETLINK_ROUTE refused and Landlock ABI -1; valgrind absent. No candidate was executed outside its guard and no paid Forge Box was resumed. Need actual native runs in an authorized keyless jail/meter host with built data, then task-specific predeclared utility assessment on independently varied splits/tasks. For longer recursive iteration, system-owned construction/dispatch/selection and retained provenance must be connected to the existing loop; no universal mutation operator or historical-dev optimization. Synthetic unit fixtures only test identities/dispatch, not task utility.
Native closeout could not run due executor outage. Wrote this handoff directly via repository connector; no queue moves or author-log edits by hand.

## Subsequent CI verification
Exact #930 head c92cceb82ae0dacf123358a9f937862d6a8c872a: GitHub workflow-audit and unit both completed success (run 52297941033, unit job 161737321221). Job-log retrieval was unavailable, so report the actual CI status rather than invent the historical replay console lines; independent source digest checks above are separately verified. The draft remains unmerged; no new native scored run.
