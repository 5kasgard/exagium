# Experiments: measurements with a rule fixed before they run (owner 2026-11-21: the queue's "test" items had no executor)

One file per experiment, `experiments/<name>.py`, defining:
- `PLAN`: a string. What is measured, on what, and the rule, in words.
- `run()`: does the measurement and returns a JSON-able dict. Reads the repository; writes nothing outside its own
  temporary folders; no secrets are available to it.
- `rule(result)`: returns `{"verdict": "holds" | "fails" | "invalid", "why": "..."}` by script, from the result alone.

The rule is fixed before the run because it is in the file the run executes, and its commit time predates the result
(the record lists the file's commit and the run). Change the rule after a result and the record shows it.

Run: `.github/workflows/experiment.yml` with `name` (and `item`, the queue item it answers). The run job has no secrets
and a read-only token; the record job runs no experiment code, saves the result to router-runs
`experiments/<name>/<run>/`, and moves the item: holds or fails -> done (a result either way), invalid -> escalated, no
result -> open (counted as a failure; twice escalates). An escalated run starts again if its file or `run_one.py` changes on
main; otherwise `worker/drain.py` closes it and the goal's next split is told why (2026-12-22). A rule whose data are still being
collected says `invalid` with a `why` that starts with `pending: `: its run starts again a week later, 12 times at most. That is
for runs a person files: an experiment whose run starts as soon as it lands must be able to decide on the data of that day.
Locally: `python3 -I experiments/run_one.py NAME OUT_DIR`.

Before a worker-written experiment lands, the no-secrets test job runs it once (`worker/code_job.py` `dry_run`, 240 s): a crash or
another verdict word is refused, and so is "invalid" when its run item starts as soon as it lands. Why: 8 of the 11
experiments cut by the splitter up to 2026-12-22 gave no verdict. By hand, to see whether a file not committed yet gives a
verdict: `python3 -I experiments/run_one.py NAME OUT_DIR --draft` (its output is marked as a draft and is never a result).
