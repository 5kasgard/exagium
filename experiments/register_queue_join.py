"""Q103 step 1: skeleton for the read-only join of the findings register and the queue. The measure is not written yet."""

PLAN = ("Measure, read-only, over audit/findings/register.jsonl and audit/2026-11-17/queue.json at pilot commit "
        "aeb7af1049e80e0502136eda77f78de36c7c1782. "
        "Scope A: rows with status 'open' and dup_of null, each in exactly one class: unlinked and on Q92's id list; "
        "unlinked and not on it; linked with none done; linked with all done (a candidate fix, never a fix); mixed. "
        "Links to missing ids are counted as not done and listed. High is counted by own severity and by group highest. "
        "Scope B: links whose bracket note differs from the queue status; links with no note; duplicate groups whose kept "
        "row is below the group's highest ('?' is never below); fixed duplicates whose kept row is open. "
        "Exact holds counts: 238 rows, 141 open, 133 in scope A, 42/40/38/13 (6 high)/0 mixed/0 missing-id links, "
        "73 notes with 11 differing, 8 no-note links, 6 groups below highest, 1 fixed duplicate with open kept row, "
        "9 high by own severity, 10 by group highest. "
        "Rule, fixed before the run: invalid if the measure is missing; holds only if every count equals its stated value; "
        "otherwise fails, listing the counts that differ.")

META = {"experiment": "register_queue_join"}

PINNED = {"rows": 238, "open": 141, "scope_a": 133, "unlinked_on_list": 42, "unlinked_not_on_list": 40,
          "linked_none_done": 38, "linked_all_done": 13, "high_in_scope": 6, "mixed": 0, "links_to_missing_ids": 0,
          "notes": 73, "notes_differ": 11, "links_no_note": 8, "groups_below_highest": 6,
          "fixed_dup_open_kept": 1, "high_own_severity": 9, "high_group_highest": 10}


def run():
    # The measure is not written yet: the runner gets no counts to judge.
    return {"missing": True}


def rule(r):
    if r.get("missing") or not isinstance(r.get("counts"), dict):
        return {"verdict": "invalid", "why": "no counts to compare: measure not yet written (Q103 step 1 is a skeleton)"}
    counts = r["counts"]
    differ = [f"{k} {counts.get(k)} (pinned {v})" for k, v in PINNED.items() if counts.get(k) != v]
    if differ:
        return {"verdict": "fails", "why": "counts differ from the pinned values: " + "; ".join(differ)}
    return {"verdict": "holds", "why": f"all {len(PINNED)} counts equal their pinned values"}
