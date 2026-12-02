"""Lean arm, second rule: does miniF2F's Lean elaborate on CI, with the gate fitted to the measured setup? (K127)"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lean_arm as L  # noqa: E402

NEED, COLD_MIN = L.NEED, L.COLD_MIN

PLAN = ("Why a second rule: lean_arm (rule fixed in a2bad028 before its run) failed on its cache gate, run 46842524263: "
        "cold setup 1.65 min (Mathlib cache 1.5 min, imports 0.14 min) but 9.5 GiB on disk against a 5 GiB gate. That "
        "gate assumed the setup would be stored in GitHub's Actions cache (10 GB per repository); a 1.65-minute cold "
        "start needs no cache, and the disk is a throwaway runner's (78 GiB free in that run), so the gate measured a "
        "cost the arm does not pay. The failed record stands; this file fixes the gate before its own run (AGENTS.md: "
        "rules must fit the measured system) and runs stage B, which lean_arm skipped. Same method as lean_arm.run() "
        "(google-deepmind/miniF2F f0a20e1, elan v4.5.0), stage B always run. Rule, fixed before the run: holds if cold "
        "setup is at most 30 minutes, disk use stays under the runner's free space, and at least 200 statements "
        "elaborate in each split (Valid.lean 256, Test.lean 244). Fails otherwise; invalid if a tool cannot be fetched.")


def run():
    L.CACHE_GIB = float("inf")   # no cache gate here: the setup is not cached (see PLAN)
    return L.run()


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    if result.get("stage") != "B":
        return {"verdict": "fails", "why": f"stage B did not run: cold setup {result.get('setup_cold_min')} min"}
    bad = [f"cold setup {result['setup_cold_min']} min > {COLD_MIN}"] if result["setup_cold_min"] > COLD_MIN else []
    if result.get("disk_free_gib", 0) <= 0:
        bad.append("disk full")
    bad += [f"{s}: {result[s]['elaborated']} elaborate < {NEED}" for s in L.SPLITS if result[s]["elaborated"] < NEED]
    if bad:
        return {"verdict": "fails", "why": "; ".join(bad)}
    return {"verdict": "holds", "why": f"cold setup {result['setup_cold_min']} min; valid {result['valid']['elaborated']} of "
                                       f"{result['valid']['total']}, test {result['test']['elaborated']} of "
                                       f"{result['test']['total']} elaborate; {result['valid']['sec_per_statement']} s/statement"}
