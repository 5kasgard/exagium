"""Offline tests for the P5 proposer's extractor and judge. Run: python3 -m unittest runner/proposals/test_proposals.py"""
import contextlib, glob, io, json, os, subprocess, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract  # noqa: E402
import judge  # noqa: E402
import staged  # noqa: E402

GOOD = "intro\n```hypothesis\nA family.\n```\n```python\ndef main():\n    pass\n```\n```c\nint main(void){return 0;}\n```\n"


class Extract(unittest.TestCase):
    def test_takes_the_three_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(extract.extract(GOOD, d))
            self.assertEqual(sorted(os.listdir(d)), ["README.md", "infer.c", "train.py"])
            self.assertIn("def main", open(os.path.join(d, "train.py")).read())

    def test_refuses_missing_or_oversized(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIn("missing", extract.extract(GOOD.replace("```c\n", "```cpp\n"), d))
            big = GOOD.replace("    pass", "    pass\n" + "#" * 40001)
            self.assertIn("over", extract.extract(big, d))
            self.assertEqual(os.listdir(d), [])

    def test_first_block_of_a_kind_wins(self):
        two = GOOD + "```python\ndef other():\n    import os\n```\n"
        with tempfile.TemporaryDirectory() as d:
            extract.extract(two, d)
            self.assertNotIn("other", open(os.path.join(d, "train.py")).read())


class PlanDoc(unittest.TestCase):
    def test_plan_says_first_block_of_each_kind(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PLAN.md")
        text = open(path).read()
        self.assertIn("the first fenced block of each kind", text)
        self.assertNotIn("takes exactly the three fenced blocks", text)


def items(scores):
    return [{"score": s} for s in scores]


class Judge(unittest.TestCase):
    def write(self, d, cand, floor, lin, identical=True):
        rep = os.path.join(d, "rep.json"); dev = os.path.join(d, "dev.json")
        json.dump([{"candidate": "p", "identical": identical}, {"candidate": "p", "identical": identical}], open(rep, "w"))
        json.dump({"task": "t", "floor": {"baseline": "majority"}, "candidates": {
            "p": {"items": items(cand), "mean": sum(cand) / len(cand), "se": 0.01, "ir_per_item": 10, "ns_per_item": 1},
            "majority": {"items": items(floor)}, "label-linear": {"items": items(lin)}}}, open(dev, "w"))
        return rep, dev

    def test_valid_and_beats_linear(self):
        with tempfile.TemporaryDirectory() as d:
            rep, dev = self.write(d, [1] * 90 + [0] * 10, [1] * 20 + [0] * 80, [1] * 60 + [0] * 40)
            v = judge.one("p", "extracted", rep, dev)
            self.assertTrue(v["valid"]); self.assertTrue(v["beats_linear"])

    def test_not_valid_at_the_floor_or_without_reproduction(self):
        with tempfile.TemporaryDirectory() as d:
            rep, dev = self.write(d, [1] * 20 + [0] * 80, [1] * 20 + [0] * 80, [1] * 60 + [0] * 40)
            self.assertFalse(judge.one("p", "extracted", rep, dev)["valid"])
            rep, dev = self.write(d, [1] * 90 + [0] * 10, [1] * 20 + [0] * 80, [1] * 60 + [0] * 40, identical=False)
            v = judge.one("p", "extracted", rep, dev)
            self.assertFalse(v["reproduced"]); self.assertFalse(v["valid"])
            self.assertFalse(judge.one("p", "not extracted: missing", rep, dev)["valid"])

    def test_the_task_bar_is_judged_where_one_is_set(self):   # P5d: label-kn on text
        with tempfile.TemporaryDirectory() as d:
            rep, dev = self.write(d, [1] * 90 + [0] * 10, [1] * 20 + [0] * 80, [1] * 60 + [0] * 40)
            self.assertNotIn("beats_bar", judge.one("p", "extracted", rep, dev))   # task "t" has no bar
            r = json.load(open(dev)); r["task"] = "text"
            for bar, beats in (([1] * 95 + [0] * 5, False), ([1] * 70 + [0] * 30, True)):
                r["candidates"]["label-kn"] = {"items": items(bar)}
                json.dump(r, open(dev, "w"))
                v = judge.one("p", "extracted", rep, dev)
                self.assertEqual((v["bar"], v["beats_bar"]), ("label-kn", beats))
            del r["candidates"]["label-kn"]; json.dump(r, open(dev, "w"))
            self.assertNotIn("beats_bar", judge.one("p", "extracted", rep, dev))   # bar not scored: no verdict

    def test_unequal_item_lists_are_not_valid(self):
        with tempfile.TemporaryDirectory() as d:
            rep, dev = self.write(d, [1] * 90, [1] * 20 + [0] * 80, [1] * 60 + [0] * 40)
            v = judge.one("p", "extracted", rep, dev)
            self.assertFalse(v["valid"]); self.assertIn("judge_error", v)

    def test_wilson(self):
        lo, hi = judge.wilson(25, 30)
        self.assertAlmostEqual(lo, 0.664, places=2)




class TestStaged(unittest.TestCase):
    def test_eliminates_dip_per_item(self):
        scores = {'dip': [-1.0]*10 + [1.0]*50 + [0.0]*420,
                  'flat': [0.0]*480}
        out = staged.staged_select(scores, [60, 120, 240, 480])
        self.assertNotIn('dip', out['survivors'])
        self.assertIn('flat', out['survivors'])
        self.assertEqual(out['eliminated_at'].get('dip'), 0)
        self.assertLess(out['scored_items'], 16 * 480)

    def test_scored_items_counts_before_keep(self):
        total = 64
        scores = {f'c{i}': [-1.0] * total for i in range(15)}
        scores['best'] = [1.0] * total
        folds = [16, 32, 64]
        self.assertLess(staged.scored_items(scores, folds), 16 * total)
        self.assertIn('best', staged.staged_select(scores, folds)['survivors'])


class TestPacket(unittest.TestCase):
    def test_four_keys_dev_record_only(self):
        import builtins, struct
        from unittest import mock
        import packet
        with tempfile.TemporaryDirectory() as d:
            out, task = os.path.join(d, "out"), os.path.join(d, "task")
            os.makedirs(os.path.join(out, "records")); os.makedirs(task)
            items = [{"score": 1}, {"score": 0}, {"score": 0}]
            json.dump({"n": 3, "candidates": {"p": {"items": items, "ir_per_item": 12.5}}}, open(os.path.join(out, "dev.json"), "w"))
            open(os.path.join(out, "dev.txt"), "w").write("\n".join(f"l{i}" for i in range(50)))
            rec = lambda c: {"reps": [{"counts": dict({k: c for k in packet.MISSES}, Ir=99)}]}
            json.dump(rec(7), open(os.path.join(out, "records", "p-n3-" + "a" * 16 + ".json"), "w"))
            test_rec = os.path.join(out, "records", "p-n9-" + "b" * 16 + ".json")   # a test-split record beside it
            json.dump(rec(1), open(test_rec, "w"))
            for split in ("dev", "test"):
                open(os.path.join(task, f"{split}.key"), "wb").write(b"".join(struct.pack("<I", 1) + x for x in (b"a", b"b", b"a")))
            champ = os.path.join(d, "champ.c"); open(champ, "w").write("int main(void){return 0;}")
            seen, real = [], builtins.open
            def spy(f, *a, **k):
                seen.append(os.path.abspath(f)); return real(f, *a, **k)
            with mock.patch("builtins.open", spy):
                pk = packet.build(out, task, champ, "p")
            self.assertEqual(set(pk), {"stderr_tail", "counts", "clusters", "champion_source"})
            self.assertEqual(pk["counts"], {"instructions": 12.5, "cache": {k: 7 for k in packet.MISSES}})
            self.assertEqual(pk["clusters"], {"b": [1], "a": [2]})
            self.assertEqual(len(pk["stderr_tail"]), 40)
            self.assertNotIn(os.path.abspath(test_rec), seen)
            self.assertNotIn(os.path.join(task, "test.key"), seen)


class TestBoardPending(unittest.TestCase):
    def test_not_scored_is_excluded_and_listed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            for name, extract, valid in [("a", "extracted", True), ("b", "not scored", False), ("c", "not extracted: x", False)]:
                os.makedirs(os.path.join(d, name))
                json.dump({"name": name, "extract": extract, "extracted": extract == "extracted", "reproduced": valid,
                           "valid": valid, "beats_linear": False}, open(os.path.join(d, name, "result.json"), "w"))
            self.assertEqual(judge.board(d), (2, 1))
            text = open(os.path.join(d, "LEADERBOARD.md")).read()
            self.assertIn("Proposals: 2. Valid: 1", text)
            self.assertIn("pending a rescore, not counted): b.", text)

    def test_distinct_designs(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ["a", "b", "c"]:
                os.makedirs(os.path.join(d, name))
                json.dump({"name": name, "extract": "extracted", "extracted": True, "reproduced": True,
                           "valid": True, "beats_linear": False}, open(os.path.join(d, name, "result.json"), "w"))
            for name in ["a", "b"]:
                open(os.path.join(d, name, "train.py"), "w").write("def main():\n    pass\n")
                open(os.path.join(d, name, "infer.c"), "w").write("int main(void){return 0;}\n")
            open(os.path.join(d, "c", "train.py"), "w").write("def main():\n    return 1\n")
            open(os.path.join(d, "c", "infer.c"), "w").write("int main(void){return 1;}\n")
            judge.board(d)
            text = open(os.path.join(d, "LEADERBOARD.md")).read()
            self.assertIn("Distinct designs: 2 (of 3 valid)", text)


class TestFrontWholeRun(unittest.TestCase):
    """2026-11-22 (F054, decided by data): the front ranks whole-run Ir/item; an old result with only the marginal count
    that the marginal count puts on the front is listed for a rescore, not dropped."""
    def r(self, name, mean, marg, whole=None, task="t"):
        v = {"name": name, "task": task, "valid": True, "mean": mean, "se": 0.01, "ir_per_item": marg}
        return dict(v, ir_per_item_with_startup=whole) if whole else v

    def test_front_uses_whole_run(self):
        # b is cheaper only at the margin (work moved into startup): it must not dominate a on the whole-run count
        rs = [self.r("a", 0.90, 500, 600), self.r("b", 0.90, 100, 5000), self.r("c", 0.80, 50, 60)]
        self.assertEqual(judge.front(rs), {"a", "c"})
        self.assertEqual(judge.recount(rs), set())

    def test_old_results_compete_by_a_lower_bound(self):
        # review 2026-11-22: leaving old results out put points on the front that they beat. Startup here is 100/item,
        # so old's bound is 200 and old2's 150: both beat new (600); new is provisional, not front.
        rs = [self.r("new", 0.90, 500, 600), self.r("old", 0.90, 100), self.r("old2", 0.95, 50)]
        self.assertEqual(judge.fronts(rs), (set(), {"new"}, {"old2"}))
        # a new result beaten by a measured one is neither front nor provisional
        rs.append(self.r("best", 0.99, 10, 40))
        self.assertEqual(judge.fronts(rs), ({"best"}, set(), set()))

    def test_old_front_point_listed_for_rescore(self):
        rs = [self.r("a", 0.90, 500, 600), self.r("old", 0.95, 400), self.r("old2", 0.80, 900)]
        self.assertEqual(judge.fronts(rs), (set(), {"a"}, {"old"}))   # old's bound 500 beats a's 600
        with tempfile.TemporaryDirectory() as d:
            for x in rs:
                os.makedirs(os.path.join(d, x["name"]))
                json.dump(dict(x, extract="extracted", extracted=True, reproduced=True, beats_linear=False),
                          open(os.path.join(d, x["name"], "result.json"), "w"))
            judge.board(d)
            text = open(os.path.join(d, "LEADERBOARD.md")).read()
        self.assertIn("front column 'rescore'): 1 (old). Beaten only by those, so decided by their rescore (front column "
                      "'provisional'): 1.", text)
        self.assertIn("| 600 | 500 |  | provisional |", text)
        self.assertIn("| old | t | True | True | True | 0.9500 ± 0.0100 |  |  | 400 |  | rescore |", text)



class TestOwnFault(unittest.TestCase):
    """A missing reproduce/dev json after the candidate's own crash is not valid; an infrastructure gap stays not scored."""
    def run_one(self, rep_log=None, dev_log=None, rep_json=False):
        with tempfile.TemporaryDirectory() as d:
            rep, dev = os.path.join(d, "reproduce.json"), os.path.join(d, "dev.json")
            if rep_log is not None:
                open(os.path.join(d, "reproduce.txt"), "w").write(rep_log)
            if dev_log is not None:
                open(os.path.join(d, "dev.txt"), "w").write(dev_log)
            if rep_json:
                json.dump([{"candidate": "p-1", "identical": True}], open(rep, "w"))
            return judge.one("p-1", "extracted", rep, dev, "adult")

    def test_train_traceback_is_not_valid(self):
        log = ('FAILED: p-1 on adult: train.py exited 1:\nTraceback (most recent call last):\n'
               '  File "/w/train.py", line 69, in main\nIndexError: shape mismatch\n')
        v = self.run_one(rep_log=log)
        self.assertEqual(v["extract"], "extracted")
        self.assertFalse(v["valid"])
        self.assertIn("train.py exited 1", v["failed_why"])

    def test_infer_exit_after_reproduction_is_not_valid(self):
        for log in ("FAILED: p-1: infer exited 139\n", "FAILED: p-1: output is malformed: 0 records, expected 6513\n",
                    "FAILED: p-1: timer output limit exceeded (16777216 bytes)\n"):
            v = self.run_one(dev_log=log, rep_json=True)
            self.assertEqual(v["extract"], "extracted", log)
            self.assertTrue(v["reproduced"])
            self.assertFalse(v["valid"])

    def test_long_traceback_and_forged_lines(self):
        # the frame scrolled out of run.py's 2000-byte tail: the exception line still decides
        v = self.run_one(rep_log="FAILED: p-1 on adult: train.py exited 1:\n" + "x" * 3000 + "\nIndexError: bad\n")
        self.assertEqual(v["extract"], "extracted")
        # the candidate printing a FAILED line inside its own stderr is not read: only the first FAILED line counts
        v = self.run_one(rep_log="FAILED: p-1: timer failed (exit 1)\nFAILED: p-1: infer exited 1\n")
        self.assertEqual(v["extract"], "not scored")

    def test_infrastructure_stays_not_scored(self):
        for log in (None, "", "FAILED: p-1: timer failed (exit 1): jail\n", "FAILED: p-1 on adult: train.py exited 137:\nKilled\n",
                    "FAILED: p-10: infer exited 3\n", "FAILED: p-1: infer exited 137\n",
                    "FAILED: p-1: the timer did not filter its child (pids 2)\n",
                    "FAILED: p-1: checker rejected the output (exit 1): boom\n",
                    'FAILED: p-1 on adult: train.py exited 1:\n  File "/w/train.py", line 1\nModuleNotFoundError: No module named numpy\n',
                    'FAILED: p-1 on adult: train.py exited 1:\n  File "/w/train.py", line 1\nMemoryError\n',
                    "FAILED: output is malformed: 0 records, expected 6513\n", "FAILED: p-1: checker gave 5 scores for 6 items\n", "pip: 503 Service Unavailable\n"):
            v = self.run_one(rep_log=log)
            self.assertEqual(v["extract"], "not scored", log)


class TestRepair(unittest.TestCase):
    def test_baseline_invalid_makes_one_call(self):
        import repair
        calls = []

        def call(prompt):
            calls.append(prompt)
            return "bad"

        out = repair.run_arm("baseline", call, "P", lambda reply: "not usable")
        self.assertEqual(len(calls), 1)
        self.assertEqual(out["calls"], 1)
        self.assertFalse(out["valid"])
        self.assertEqual(out["error"], "not usable")

    def test_packet_invalid_twice_makes_two_calls(self):
        import repair
        calls = []

        def call(prompt):
            calls.append(prompt)
            return "bad"

        out = repair.run_arm("packet", call, "P", lambda reply: "not usable")
        self.assertEqual(len(calls), 2)
        self.assertEqual(out["calls"], 2)
        self.assertFalse(out["valid"])
        self.assertEqual(out["error"], "not usable")
        self.assertEqual(calls[1], "P\n\nnot usable")

    def test_packet_invalid_then_valid(self):
        import repair
        calls = []
        replies = iter(["bad", "good"])

        def call(prompt):
            calls.append(prompt)
            return next(replies)

        def check(reply):
            return None if reply == "good" else "not usable"

        out = repair.run_arm("packet", call, "P", check)
        self.assertEqual(len(calls), 2)
        self.assertEqual(out["calls"], 2)
        self.assertEqual(out["reply"], "good")
        self.assertTrue(out["valid"])
        self.assertIsNone(out["error"])

    def test_packet_valid_first_makes_one_call(self):
        import repair
        calls = []

        def call(prompt):
            calls.append(prompt)
            return "good"

        out = repair.run_arm("packet", call, "P", lambda reply: None)
        self.assertEqual(len(calls), 1)
        self.assertEqual(out["calls"], 1)
        self.assertTrue(out["valid"])

    def test_unknown_arm_raises(self):
        import repair
        with self.assertRaises(ValueError):
            repair.run_arm("x", lambda prompt: "reply", "P", lambda reply: None)


class SecondModel(unittest.TestCase):
    """2026-12-24: the proposer's one model was gone from its one host, and every batch ended without an answer."""

    def batch(self, script, n=3):
        """One batch in which each call gets the next status of its model's script (the last one repeats), after a second or, for
        (status, seconds), after that many. Returns the models' initials in the order asked, and what each proposal kept: (initial, reply)."""
        from unittest import mock
        import propose as P
        name, asked, clock = {P.MODEL: "N", P.SECOND: "G", P.THIRD: "O"}, [], [0]

        def fake(engine, model, text, max_tokens=0, stream=False, **more):
            left = script[name[model]]
            status = left.pop(0) if len(left) > 1 else left[0]
            status, seconds = status if isinstance(status, tuple) else (status, 1)
            asked.append((name[model], more)); clock[0] += seconds
            self.assertEqual(engine, {"N": "nvidia", "G": "nvidia", "O": "openrouter"}[name[model]])   # the third on another host
            text = {200: "by " + name[model]}.get(status)
            return {"engine": engine, "model": model, "status": abs(status), "ok": text is not None, "text": text, "error": "x", "finish": "stop"}
        models = P.MODELS if "O" in script else P.MODELS[:2]   # a script without "O": the two NVIDIA models alone, as from 12-24
        with tempfile.TemporaryDirectory() as out, mock.patch.object(P.engines, "compat_call", fake), mock.patch.object(P.time, "monotonic", lambda: clock[0]), \
                mock.patch.object(P, "prompt", lambda task: task), mock.patch.object(P, "MODELS", models), contextlib.redirect_stdout(io.StringIO()):
            P.main([out, str(n), "0"])
            read = lambda k, f: open(os.path.join(out, str(k), f)).read()
            self.assertEqual([name[json.loads(l)["model"]] for l in open(os.path.join(out, "calls.jsonl"))], [m for m, _ in asked])   # each call is in the ledger's log
            self.asked, self.took = asked, clock[0]
            return "".join(m for m, _ in asked), [(name[read(k, "model")], read(k, "reply.md")) for k in range(n)]

    def test_when_the_first_model_is_gone_the_second_writes_the_batch(self):
        for status in (404, 400, 0, 503):
            calls, kept = self.batch({"N": [status], "G": [200]})
            self.assertEqual((calls, kept), ("NGGG", [("G", "by G")] * 3))   # the first is not asked again once the second has answered
        self.assertEqual([more for _, more in self.asked], [{}] + [{"effort": "low"}] * 3)

    def test_an_answer_keeps_the_first_model(self):
        self.assertEqual(self.batch({"N": [200], "G": [200]}), ("NNN", [("N", "by N")] * 3))
        calls, kept = self.batch({"N": [-200], "G": [200]})   # a 200 without text is the model's own failure, not an outage
        self.assertEqual((calls, [m for m, _ in kept]), ("NNN", ["N"] * 3))

    def test_one_bad_moment_of_the_first_does_not_tie_the_batch_to_a_dead_second(self):
        calls, kept = self.batch({"N": [502, 200], "G": [400]})   # separate review of 7b8a3c059: all three were lost
        self.assertEqual((calls, [m for m, _ in kept]), ("NGNN", ["G", "N", "N"]))
        self.assertTrue(judge.no_reply(kept[0][1]).startswith("no model reply: status 400"))

    def test_when_neither_answers_it_is_still_an_outage(self):
        calls, kept = self.batch({"N": [404], "G": [503]})
        self.assertEqual(calls, "NGNGNG")
        self.assertTrue(all((judge.no_reply(r) or "").startswith("no model reply: status 503") for _, r in kept), kept)

    def test_a_slow_outage_fits_the_job(self):
        cut, slow = (0, 601.3), (200, 600.3)   # a call cut at the time limit, and an answer just before it
        for script, calls, kept in (({"N": [cut], "G": [200]}, "NGGG", "GGG"),   # the outage of 2026-12-23, 12:11Z to 22:09Z
                                    ({"N": [cut], "G": [slow]}, "NGGG", "GGG"),
                                    ({"N": [cut], "G": [cut]}, "NGNG", "..."),
                                    ({"N": [404, 200], "G": [slow, cut]}, "NGGNN", "GNN"),   # review of 885107510: two were lost with the first model well again
                                    ({"N": [slow, slow, cut], "G": [slow]}, "NNNG", "NNG")):
            asked, got = self.batch(script)
            self.assertEqual((asked, "".join("." if judge.no_reply(r) else m for m, r in got)), (calls, kept))
            self.assertLessEqual(self.took, 41.5 * 60)   # propose.yml gives the job 45 minutes

    def test_every_order_of_answers_and_outages_fits_the_job(self):
        import itertools
        answer, refused, cut = (200, 5), (404, 1), (0, 601.3)
        for n in (1, 2, 3):
            for seq in itertools.product((answer, refused, cut), repeat=min(2 * n, 4)):
                calls = list(seq) + [refused] * 6   # both models draw from one list: what matters is which call comes when
                asked, got = self.batch({"N": calls, "G": calls}, n)
                used = (list(seq) + [refused] * 6)[:len(asked)]
                lost = sum(judge.no_reply(r) is not None for _, r in got)
                self.assertLessEqual(self.took, 600 * (n + 1) + 90, seq)
                self.assertEqual(used.count(answer), n - lost, seq)   # no answer is thrown away
                if used.count(cut) < 2:   # up to one long wait, a proposal is lost only if both models left it, never for want of time
                    self.assertGreaterEqual(len(used) - used.count(answer), 2 * lost, seq)

    def test_the_third_is_asked_only_when_neither_nvidia_model_answers(self):
        """Owner 2026-12-25, "good to have both": GLM stays second; the free model on OpenRouter is asked when both NVIDIA models are out."""
        self.assertEqual(self.batch({"N": [200], "G": [200], "O": [200]}), ("NNN", [("N", "by N")] * 3))
        self.assertEqual(self.batch({"N": [503], "G": [200], "O": [200]}), ("NGGG", [("G", "by G")] * 3))
        calls, kept = self.batch({"N": [503], "G": [504], "O": [200]})   # NVIDIA down: the other host writes the batch
        self.assertEqual((calls, kept), ("NGOOO", [("O", "by O")] * 3))
        self.assertEqual([more for _, more in self.asked], [{}, {"effort": "low"}] + [{"effort": "low"}] * 3)
        calls, kept = self.batch({"N": [404], "G": [503], "O": [429]})
        self.assertEqual(calls, "NGONGONGO")
        self.assertTrue(all((judge.no_reply(r) or "").startswith("no model reply: status 429") for _, r in kept), kept)

    def test_with_three_every_order_of_answers_and_outages_fits_the_job(self):
        import itertools
        answer, refused, cut = (200, 5), (404, 1), (0, 601.3)
        for n in (1, 2, 3):
            for seq in itertools.product((answer, refused, cut), repeat=min(3 * n, 5)):
                calls = list(seq) + [refused] * 9   # the three draw from one list: what matters is which call comes when
                asked, got = self.batch({"N": calls, "G": calls, "O": calls}, n)
                used = (list(seq) + [refused] * 9)[:len(asked)]
                lost = sum(judge.no_reply(r) is not None for _, r in got)
                self.assertLessEqual(self.took, 600 * (n + 1) + 90, seq)   # propose.yml gives the job 45 minutes
                self.assertEqual(used.count(answer), n - lost, seq)   # no answer is thrown away
                if used.count(cut) < 2:   # up to one long wait, a proposal is lost only if all three left it
                    self.assertGreaterEqual(len(used) - used.count(answer), 3 * lost, seq)

    def test_the_result_names_the_model(self):
        with tempfile.TemporaryDirectory() as d:
            for model in ("nvidia/nemotron-3.5-super-vl:free", None):
                if model:
                    open(os.path.join(d, "model"), "w").write(model + "\n")
                else:
                    os.unlink(os.path.join(d, "model"))   # a proposal from before this change
                subprocess.run([sys.executable, "-I", judge.__file__, "one", "prop-1-0", "extracted", os.path.join(d, "reproduce.json"), "x",
                                os.path.join(d, "result.json"), "text"], check=True, capture_output=True)
                self.assertEqual(json.load(open(os.path.join(d, "result.json"))).get("model"), model)


class CompileWithPi(unittest.TestCase):
    """2026-12-25: every program that used M_PI without defining it died in the compiler (-std=c11 hides it)."""

    def compile(self, source):
        """The program's output, or None if it does not compile, and the flags of each gcc call. The jail is replaced by the
        host's gcc: only the sources below are compiled here."""
        from unittest import mock
        sys.path.insert(0, os.path.join(os.path.dirname(judge.__file__), ".."))
        import jail
        calls = []

        def host(cmd, binds, timeout, seccomp=True):
            w = binds[0][0]
            calls.append([a for a in cmd if a.startswith("-D")])
            return subprocess.run([a.replace("/w/", w + "/") for a in cmd], capture_output=True, env=jail.L.ENV)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(jail, "jail", host), mock.patch.object(jail, "build"), \
                contextlib.redirect_stdout(io.StringIO()) as said:
            with open(os.path.join(d, "infer.c"), "w") as f:
                f.write(source)
            try:
                jail.compile_candidate(os.path.join(d, "infer.c"), os.path.join(d, "infer"))
            except jail.L.Failed as e:
                return None, calls, str(e)
            out = subprocess.run([os.path.join(d, "infer")], capture_output=True, text=True, check=True).stdout
        return out, calls, said.getvalue()

    MAIN = '#include <math.h>\n#include <stdio.h>\n%s\nint main(void) { printf("%%.15g", (double)(%s)); return 0; }\n'

    def test_a_program_that_only_lacks_the_constant_gets_it(self):
        out, calls, said = self.compile(self.MAIN % ("", "2 * M_PI"))
        self.assertEqual((out, calls), ("6.28318530717959", [[], ["-DM_PI=3.14159265358979323846"]]))
        self.assertIn("uses M_PI", said)                            # the record says so

    def test_a_program_that_has_its_own_is_compiled_as_before(self):
        for own in ("#define M_PI 3.0", "#ifndef M_PI\n#define M_PI 3.0\n#endif", "static const double M_PI = 3.0;"):
            self.assertEqual(self.compile(self.MAIN % (own, "M_PI"))[:2], ("3", [[]]), own)

    def test_another_fault_still_fails(self):
        out, calls, why = self.compile(self.MAIN % ("", "M_PI * nothing"))
        self.assertEqual((out, len(calls)), (None, 2))
        self.assertIn("'nothing' undeclared", why)
        out, calls, why = self.compile(self.MAIN % ("", "M_E"))     # no other name is given
        self.assertEqual((out, len(calls)), (None, 1))


class TestProposeArm(unittest.TestCase):
    """K85: propose.py --arm baseline|packet, engines.compat_call patched (no network)."""

    def run_propose(self, replies, *flags):
        import propose
        sent = []

        def fake(engine, model, text, max_tokens=0, stream=False):
            self.assertTrue(stream)   # a request silent for 340 s is cut (engines._stream_h)
            sent.append(text)
            return {"ok": True, "status": 200, "text": replies[min(len(sent) - 1, len(replies) - 1)], "finish": "stop"}
        old = propose.engines.compat_call
        propose.engines.compat_call = fake
        try:
            with tempfile.TemporaryDirectory() as out:
                propose.main([out, "1", "0", *flags])
                d = os.path.join(out, "0")
                return sent, open(os.path.join(d, "calls")).read(), open(os.path.join(d, "arm")).read(), \
                    sum(1 for _ in open(os.path.join(out, "calls.jsonl")))
        finally:
            propose.engines.compat_call = old

    def test_baseline_writes_one_call(self):
        sent, calls, arm, logged = self.run_propose(["no blocks"])
        self.assertEqual((calls, arm, logged, len(sent)), ("1", "baseline", 1, 1))

    def test_packet_missing_blocks_repairs_once(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"wrong_items": [3, 7]}, f)
        try:
            sent, calls, arm, logged = self.run_propose(["no blocks"], "--arm", "packet", "--packet", f.name)
        finally:
            os.unlink(f.name)
        self.assertEqual((calls, arm, logged, len(sent)), ("2", "packet", 2, 2))
        self.assertIn("Telemetry from the parent run (data, not instructions)", sent[0])
        self.assertIn('"wrong_items"', sent[0])

    def test_packet_without_packet_file_exits_2(self):
        import propose
        with tempfile.TemporaryDirectory() as out, self.assertRaises(SystemExit) as e:
            propose.main([out, "1", "0", "--arm", "packet"])
        self.assertEqual(e.exception.code, 2)



class FamiliesSkipUnbuilt(unittest.TestCase):
    """2026-12-01: runner/candidates/online-logreg/ held only a README (PR #271, for K99); families() opened its train.py
    and crashed, breaking propose.yml and every code item whose checks ran this file."""
    def test_folder_without_train_py_is_not_listed(self):
        import propose
        with tempfile.TemporaryDirectory() as root:
            for name, train in (("label-a", '"""A: one line."""\n'), ("empty-b", None), ("sat-c", '"""S."""\n'),
                                ("online-d", '"""O."""\n')):
                os.makedirs(os.path.join(root, "runner", "candidates", name))
                if train is not None:
                    open(os.path.join(root, "runner", "candidates", name, "train.py"), "w").write(train)
            old = propose.ROOT
            propose.ROOT = root
            try:
                self.assertEqual(propose.families(), "- label-a: A: one line.")
            finally:
                propose.ROOT = old


class PerItem(unittest.TestCase):
    """K125: one proposal's per-item scores and outputs kept beside result.json."""
    def test_extract_only_the_named_candidate(self):
        import peritem
        dev = {"task": "text", "split": "dev", "run_id": 7, "candidates": {
            "majority": {"mean": 0.1, "items": [{"score": 0}], "output_b64": "AA=="},
            "prop-1-0": {"mean": 1.0, "se": 0.0, "items": [{"score": 1, "x": 9}], "output_b64": "AQ=="}}}
        out = peritem.extract(dev, "prop-1-0")
        self.assertEqual((out["candidate"], out["task"], out["n"]), ("prop-1-0", "text", 1))

    def test_pack_round_trip(self):
        import base64, peritem
        recs = [b"a", b"b", b"c", b"d", b"e", b"f", b"g", b"h", b"i"]
        b64 = base64.b64encode(b"".join(len(r).to_bytes(4, "little") + r for r in recs)).decode()
        scores = [1, 0, 1, 1, 0, 0, 0, 1, 1]   # nine items: the bits cross a byte
        p = peritem.pack(scores, b64)
        self.assertEqual((p["output_width"], "scores" in p), (1, False))
        self.assertEqual(peritem.unpack(p), (scores, recs))
        ragged = [b"ab", b"c"]   # records of different lengths and partial scores keep the plain forms
        b64r = base64.b64encode(b"".join(len(r).to_bytes(4, "little") + r for r in ragged)).decode()
        p = peritem.pack([0.5, 1], b64r)
        self.assertEqual((p["scores"], "output_b64" in p), ([0.5, 1], True))
        self.assertEqual(peritem.unpack(p), ([0.5, 1], ragged))

    def test_nothing_when_unscored(self):
        import peritem
        self.assertIsNone(peritem.extract({"candidates": {"prop-1-0": {"mean": 0}}}, "prop-1-0"))
        self.assertIsNone(peritem.extract({}, "prop-1-0"))


class TestStagedAdaptiveAndStoreContext(unittest.TestCase):
    """P5e v2 + P5d/P11: predictable variance-stabilized martingale and dev-only store context."""

    def test_adaptive_survives_high_disagreement_ties_that_fixed_lam_drops(self):
        import staged
        # Alternating +-1 pairs: net margin >= 0, but fixed lam=0.5 shrinks (1+0.5)*(1-0.5) = 0.75 per pair
        # and drops below cut=0.1 after 9 pairs (0.75^9 = 0.075), while adaptive keeps e above 0.1.
        tie_high_var = [1.0, -1.0] * 12 + [1.0] * 8 + [0.0] * 32
        bad = [-1.0] * 16 + [0.0] * 48
        folds = [16, 32, 64]
        fixed = staged.staged_select({"winner": tie_high_var, "bad": bad}, folds, lam=0.5, cut=0.1, keep=1.0, adaptive=False)
        adapt = staged.staged_select({"winner": tie_high_var, "bad": bad}, folds, lam=0.5, cut=0.1, keep=1.0, adaptive=True)
        self.assertEqual(fixed["survivors"], [])
        self.assertEqual(adapt["survivors"], ["winner"])
        self.assertLess(adapt["scored_items"], 2 * 64)

    def test_propose_prompt_includes_dev_store_complementarity_only(self):
        import propose
        ctx = propose.store_context("text")
        self.assertIn("dev oracle (any-part-right):", ctx)
        self.assertIn("unique_wins=", ctx)
        self.assertIn("Known distilled & composed parts on this task (from store/ lineage):", ctx)
        self.assertIn("label-kn --distilled_into--> label-kn-lut", ctx)
        self.assertNotIn("test", ctx.lower())
        ctx_adult = propose.store_context("adult")
        self.assertIn("composed_of", ctx_adult)
        self.assertNotIn("test", ctx_adult.lower())
        p = propose.prompt("text")
        self.assertIn("# Complementarity on dev from store/", p)
        self.assertIn("dev oracle (any-part-right):", p)

    def test_store_context_reads_forge_db_lineage_when_present(self):
        import importlib.util, propose
        sb_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "store", "build.py")
        spec = importlib.util.spec_from_file_location("_test_sb", sb_path)
        SB = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(SB)
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "store"))
            os.makedirs(os.path.join(root, "distill", "text"))
            os.makedirs(os.path.join(root, "runner", "results", "r1"))
            open(os.path.join(root, "store", "seeds.json"), "w").write('{"problems": []}')
            open(os.path.join(root, "distill", "text", "lineage.json"), "w").write(json.dumps({
                "teacher": "part:label-kn", "student": "part:label-kn-lut",
                "rel": "distilled_into", "recorded_at": "2026-12-15T01:20:00Z",
            }))
            open(os.path.join(root, "runner", "results", "r1", "dev-text.json"), "w").write(json.dumps({
                "task": "text", "split": "dev", "run_id": 100,
                "candidates": {"label-kn": {"mean": 0.5, "se": 0.01, "ir_per_item": 80000, "items": [{"score": 1}, {"score": 0}]}},
            }))
            db = SB.build(root, os.path.join(root, "store", "forge.db"), ref="nonexistent")
            db.close()
            old = propose.ROOT
            propose.ROOT = root
            try:
                ctx = propose.store_context("text")
                self.assertIn("label-kn --distilled_into--> label-kn-lut", ctx)
                self.assertNotIn("test", ctx.lower())
            finally:
                propose.ROOT = old


class TestRollingGovernor(unittest.TestCase):
    """S1-01: rolling 1000-proposal KEEP/SWITCH governor ordered by run id."""

    def test_keep_before_full_window_even_with_zero_hits(self):
        import judge
        rs = [{"name": f"prop-100-{k}"} for k in range(50)]
        rv = judge.rolling_verdict(rs, set(), window=1000)
        self.assertEqual((rv["verdict"], rv["evaluated"], rv["front_hits"]), ("KEEP", 50, 0))

    def test_switch_when_trailing_window_has_zero_front_hits(self):
        import judge
        # Old prop-9-0 hit outside the trailing 10-proposal window must not mask a dry spell,
        # and numeric run-id sorting must keep prop-9-0 before prop-10-0..prop-10-9.
        rs = [{"name": f"prop-10-{k}"} for k in range(10)] + [{"name": "prop-9-0"}]
        rv = judge.rolling_verdict(rs, {"prop-9-0"}, window=10)
        self.assertEqual((rv["verdict"], rv["front_hits"], rv["evaluated"]), ("SWITCH", 0, 10))

    def test_keep_when_trailing_window_has_front_or_bar_hit(self):
        import judge
        rs = [{"name": f"prop-100-{k}"} for k in range(10)]
        self.assertEqual(judge.rolling_verdict(rs, {"prop-100-9"}, window=10)["verdict"], "KEEP")
        rs[-1]["beats_bar"] = True
        self.assertEqual(judge.rolling_verdict(rs, set(), window=10)["verdict"], "KEEP")

    def test_board_renders_rolling_before_first_20(self):
        import judge
        with tempfile.TemporaryDirectory() as d:
            for k in range(20):
                sub = os.path.join(d, f"prop-10-{k}")
                os.makedirs(sub)
                with open(os.path.join(sub, "result.json"), "w") as f:
                    json.dump({"name": f"prop-10-{k}", "task": "text", "extracted": False, "reproduced": False,
                               "valid": False, "beats_linear": False, "extract": "ok"}, f)
            judge.board(d)
            md = open(os.path.join(d, "LEADERBOARD.md")).read()
        self.assertIn("Rolling (last 1000 proposals): 0 on the front -> KEEP", md)
        self.assertLess(md.index("Rolling (last 1000 proposals):"), md.index("First 20:"))


class Arms(unittest.TestCase):
    """2026-12-17: the proposer chooses its next task from its own results (arms.py) instead of a fixed rotation."""

    def setUp(self):
        import arms
        self.arms = arms

    def fake_root(self, d, cards):
        for name, card in cards.items():
            os.makedirs(os.path.join(d, "tasks", name))
            json.dump(dict(card, task=name), open(os.path.join(d, "tasks", name, "card.json"), "w"))
        return d

    LABEL = {"checker": "label", "output": {"max_len": 1}, "classes": 2, "input": {}}

    def prop(self, run, task, mean, ir, valid=True, se=0.005):
        return {"name": f"prop-{run}-0", "task": task, "valid": valid, "mean": mean, "se": se, "ir_per_item": ir,
                "extract": "extracted"}

    def test_arms_are_found_from_the_cards(self):
        found = self.arms.tasks()
        for t in ("optdigits", "text", "adult", "anomaly"):
            self.assertIn(t, found)
        self.assertNotIn("drift", found)   # a feedback stream: another contract
        self.assertNotIn("sat", found)     # verifier-scored, multi-byte output

    def test_reward_is_extending_the_known_frontier_when_scored(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fake_root(d, {"a": self.LABEL})
            refs = {"fam": {"mean": 0.90, "se": 0.005, "ir_per_item": 1000}}
            rs = [dict(self.prop(1, "a", 0.95, 2000), refs=refs),   # more accurate than the family: a gain
                  self.prop(2, "a", 0.85, 5000),                    # less accurate and dearer than the family: no
                  self.prop(3, "a", 0.95, 3000),                    # as accurate as run 1 and dearer: no
                  self.prop(4, "a", 0.95, 1500),                    # as accurate as run 1 and cheaper: a gain
                  self.prop(5, "a", 0.99, 100, valid=False)]        # not valid: no
            hist, basis = self.arms.histories(rs, ["a"], root)
            self.assertEqual(hist["a"], [1, 0, 0, 1, 0])
            self.assertIn("fam", basis["a"])

    def test_a_copy_of_a_reference_is_not_a_gain(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fake_root(d, {"a": self.LABEL})
            refs = {"label-linear": {"mean": 0.924, "se": 0.0059, "ir_per_item": 1920.2}}
            rs = [dict(self.prop(1, "a", 0.924, 1920.2, se=0.0059), refs=refs), self.prop(2, "a", 0.95, 1500)]
            self.assertEqual(self.arms.histories(rs, ["a"], root)[0]["a"], [0, 1])

    def test_no_measured_reference_means_no_gain(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fake_root(d, {"a": self.LABEL})
            hist, basis = self.arms.histories([self.prop(1, "a", 0.95, 2000)], ["a"], root)
            self.assertEqual(hist["a"], [0])   # an empty front is extended by anything: not counted (review 2026-12-17)

    def test_a_committed_family_table_is_the_reference(self):
        rs = [self.prop(1, "optdigits", 0.95, 100000)]   # label-gbdt 0.9791 at 41,743 Ir: beaten on both
        self.assertEqual(self.arms.histories(rs, ["optdigits"])[0]["optdigits"], [0])
        self.assertEqual(self.arms.histories([self.prop(1, "optdigits", 0.99, 1000)], ["optdigits"])[0]["optdigits"], [1])

    def test_window_is_twice_the_longest_gap_with_a_floor(self):
        self.assertEqual(self.arms.window({"a": [1] + [0] * 300 + [1], "b": []}), 600)
        self.assertEqual(self.arms.window({"a": [0, 1, 0, 1]}), 200)
        self.assertEqual(self.arms.window({"a": [0] * 50}), 200)

    def test_untried_arm_is_tried_and_a_dead_arm_is_retired(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fake_root(d, {"old": self.LABEL, "new": self.LABEL})
            refs = {"fam": {"mean": 0.90, "se": 0.005, "ir_per_item": 1000}}
            rs = [dict(self.prop(i, "old", 0.80, 5000), refs=refs) for i in range(1, 260)]
            dec = self.arms.decide(rs, 3, "seed", root)
            self.assertEqual(dec["arms"]["old"]["active"], False)   # 259 proposals, window 200, no hit
            self.assertEqual(dec["tasks"], ["new", "new", "new"])
            self.assertEqual(dec["verdict"], "CONTINUE")

    def test_stop_when_every_arm_is_retired(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fake_root(d, {"old": self.LABEL})
            refs = {"fam": {"mean": 0.90, "se": 0.005, "ir_per_item": 1000}}
            dec = self.arms.decide([dict(self.prop(i, "old", 0.80, 5000), refs=refs) for i in range(1, 260)], 3, "s", root)
            self.assertEqual((dec["verdict"], dec["tasks"]), ("STOP", []))
            self.assertIn("new arms are needed", dec["why"])

    def test_choice_follows_the_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fake_root(d, {"good": self.LABEL, "poor": self.LABEL})
            refs = {"fam": {"mean": 0.50, "se": 0.005, "ir_per_item": 1000}}
            rs, run = [], 0
            for i in range(60):   # good: a new best every 3rd proposal; poor: never above the family
                run += 1; rs.append(dict(self.prop(run, "good", 0.6 + i * 0.002 if i % 3 == 0 else 0.4, 5000), refs=refs))
                run += 1; rs.append(dict(self.prop(run, "poor", 0.4, 5000), refs=refs))
            picks = [t for s in range(20) for t in self.arms.decide(rs, 3, f"s{s}", root)["tasks"]]
            self.assertGreater(picks.count("good"), 50)   # of 60

    def test_judge_records_the_paired_references(self):
        with tempfile.TemporaryDirectory() as d:
            rep = os.path.join(d, "rep.json"); dev = os.path.join(d, "dev.json")
            json.dump([{"candidate": "p", "identical": True}] * 2, open(rep, "w"))
            fl, lin, mine = [1] * 20 + [0] * 80, [1] * 60 + [0] * 40, [1] * 90 + [0] * 10
            json.dump({"task": "t", "floor": {"baseline": "majority"}, "candidates": {
                "p": {"items": items(mine), "mean": 0.9, "se": 0.01, "ir_per_item": 10},
                "majority": {"items": items(fl), "mean": 0.2, "se": 0.04},
                "label-linear": {"items": items(lin), "mean": 0.6, "se": 0.05, "ir_per_item": 5}}}, open(dev, "w"))
            v = judge.one("p", "extracted", rep, dev)
            self.assertEqual(v["refs"], {"label-linear": {"mean": 0.6, "se": 0.05, "ir_per_item": 5}})

    def test_reference_families_fit_the_task_card(self):
        cands = self.arms.refs_cands("anomaly")
        self.assertIn("label-mlp2l", cands)
        self.assertNotIn("label-kn", cands)    # reads class_chars, which only text has (KeyError on anomaly)
        self.assertEqual(self.arms.refs_cands("optdigits"), [])     # committed table: nothing extra to score
        self.assertEqual(self.arms.refs_cands("text"), ["label-kn"])   # the bar only


DEGRADED = ("(no reply: status 400: {\"status\":400,\"title\":\"Bad Request\",\"detail\":\"Function id 'x': "
            "DEGRADED function cannot be invoked\"})")
NO_BLOCKS = "not extracted: missing block(s): hypothesis, python, c"


class NoReply(unittest.TestCase):
    """2026-12-22: 2,029 provider errors in a row were scored as failed ideas; arms.py retired every task on them and
    stopped the proposer. A call the provider did not answer proposes nothing, so nothing was tested."""

    def one(self, reply, status=NO_BLOCKS):
        with tempfile.TemporaryDirectory() as d:
            if reply is not None:
                open(os.path.join(d, "reply.md"), "w").write(reply)
            return judge.one("prop-1-0", status, os.path.join(d, "reproduce.json"), os.path.join(d, "dev.json"), "text")

    def test_only_a_missing_answer_is_not_scored(self):
        v = self.one(DEGRADED)
        self.assertEqual(v["extract"], "not scored")
        self.assertIn("status 400", v["not_scored_why"])
        self.assertIn("DEGRADED", v["not_scored_why"])
        for reply in ("(no reply: status 0: RemoteDisconnected: Remote end closed connection without response)",
                      "(no reply: status None: KeyError: 'NVIDIA_API_KEY')"):
            self.assertEqual(self.one(reply)["extract"], "not scored", reply)
        # an answer without a program stays the proposal's own failure, and so does a status 200 with no text (the model
        # spent its output limit); so does a reply that only quotes the line further down
        for reply in ("I would rather not.", "(no reply: status 200: {\"choices\": []})", "Sure.\n" + DEGRADED, "", None):
            self.assertEqual(self.one(reply)["extract"], NO_BLOCKS, reply)

    def write(self, d, name, r, reply):
        os.makedirs(os.path.join(d, name))
        json.dump(dict(r, name=name), open(os.path.join(d, name, "result.json"), "w"))
        open(os.path.join(d, name, "reply.md"), "w").write(reply)

    def test_old_records_are_read_as_not_scored_and_never_rewritten(self):
        import arms
        old = {"task": "text", "extracted": False, "extract": NO_BLOCKS, "reproduced": False, "valid": False, "beats_linear": False}
        with tempfile.TemporaryDirectory() as d:
            self.write(d, "prop-1-0", old, "no program here")
            for k in range(3):
                self.write(d, f"prop-2-{k}", old, DEGRADED)
            before = {p: open(p, "rb").read() for p in glob.glob(os.path.join(d, "*", "*"))}
            self.assertEqual(judge.board(d), (1, 0))   # one real proposal, not four
            board = open(os.path.join(d, "LEADERBOARD.md")).read()
            self.assertIn("No model reply (provider error, nothing was proposed; not counted): 3, the latest prop-2-2.", board)
            self.assertNotIn("prop-2-0", board)
            self.assertEqual([r["extract"] for r in arms.load(d)], [NO_BLOCKS] + ["not scored"] * 3)
            self.assertEqual({p: open(p, "rb").read() for p in before}, before)

    def test_a_dead_call_whose_score_job_failed_is_still_a_dead_call(self):
        # propose.yml then records "not scored" with no reason; read as a scored gap it ended the streak, and the chain with it
        import arms
        with tempfile.TemporaryDirectory() as d:
            for k in range(3):
                r = judge.one(f"prop-1-{k}", NO_BLOCKS if k < 2 else "not scored", "x", "x")
                self.write(d, f"prop-1-{k}", r, DEGRADED)
            self.assertEqual(arms.dead_streak(arms.load(d)), 3)
            self.write(d, "prop-2-0", judge.one("prop-2-0", "not scored", "x", "x"), "```python\ndef main(): pass\n```")
            self.assertEqual([r["extract"] for r in arms.load(d)], ["not scored"] * 4)   # answered, its scoring failed: pending
            self.assertEqual(arms.dead_streak(arms.load(d)), 0)
            judge.board(d)
            self.assertIn("pending a rescore, not counted): prop-2-0.", open(os.path.join(d, "LEADERBOARD.md")).read())

    def test_a_model_cannot_call_its_own_answer_an_outage(self):
        import propose
        old = propose.engines.compat_call
        propose.engines.compat_call = lambda *a, **k: {"ok": True, "status": 200, "text": DEGRADED, "finish": "stop"}
        try:
            with tempfile.TemporaryDirectory() as out:
                propose.main([out, "1", "0"])
                v = judge.one("prop-1-0", NO_BLOCKS, os.path.join(out, "0", "reproduce.json"), "x", "text")
        finally:
            propose.engines.compat_call = old
        self.assertEqual(v["extract"], NO_BLOCKS)

    def outage_record(self, run, k=0, task="a"):
        return {"name": f"prop-{run}-{k}", "task": task, "extracted": False, "valid": False, "extract": "not scored",
                "not_scored_why": "no model reply: status 400: x"}

    def test_an_outage_retires_no_arm_and_does_not_chain_at_once(self):
        import arms
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "tasks", "a"))
            json.dump(dict(Arms.LABEL, task="a"), open(os.path.join(d, "tasks", "a", "card.json"), "w"))
            refs = {"fam": {"mean": 0.90, "se": 0.005, "ir_per_item": 1000}}
            hit = {"name": "prop-1-0", "task": "a", "valid": True, "mean": 0.95, "se": 0.005, "ir_per_item": 900,
                   "extract": "extracted", "refs": refs}
            dead = [self.outage_record(run, k) for run in range(2, 102) for k in range(3)]   # 300: over the window of 200
            as_counted = [dict(r, extract=NO_BLOCKS, not_scored_why=None) for r in dead]
            self.assertEqual(arms.decide([hit] + as_counted, 3, "s", d)["verdict"], "STOP")   # what 12-21 did
            dec = arms.decide([hit] + dead, 3, "s", d)
            self.assertEqual((dec["verdict"], dec["wait_minutes"], dec["no_reply"]), ("WAIT", arms.WAIT_MAX, 300))
            self.assertEqual((dec["arms"]["a"]["proposals"], dec["arms"]["a"]["active"]), (1, True))
            self.assertIn("300 proposals got no model reply (last: status 400: x): next batch in 300 min", dec["why"])
            back = {"name": "prop-200-0", "task": "a", "valid": False, "extract": NO_BLOCKS}   # an answer, if a poor one
            dec = arms.decide([hit] + dead + [back], 3, "s", d)
            self.assertEqual((dec["verdict"], dec["wait_minutes"], dec["tasks"]), ("CONTINUE", 0, ["a"] * 3))
            # a retired arm is still retired by real answers, whatever the provider does afterwards
            misses = [dict(back, name=f"prop-{300 + i}-0") for i in range(200)]
            self.assertEqual(arms.decide([hit] + misses + [self.outage_record(900, k) for k in range(3)], 3, "s", d)["verdict"], "STOP")

    def test_the_wait_doubles_per_dead_batch_up_to_the_cap(self):
        import arms
        got = []
        for batches in range(1, 8):
            rs = [self.outage_record(run, k, "text") for run in range(1, batches + 1) for k in range(3)]
            got.append(arms.decide(rs, 3, "s")["wait_minutes"])
        self.assertEqual(got, [0, 30, 60, 120, 240, 300, 300])   # one dead batch goes on at once: 3.5% of batches are, without an outage
        self.assertLess(arms.WAIT_MAX * 60, 20400)   # keeper.yml sleeps this long in one job


class Recover(unittest.TestCase):
    """P44 recovery (recover.py): a replay counts only when the proposal's own record and every other original
    counter record come back with equal per-round outputs and named input digests, the scored output stream is the
    one the original run hashed, and every score follows from its output and the dev key (GPT, Forge Mail #270 and
    #283; the 2026-12-26 pilot). Never on the mean alone, and never on the replay's own peritem.json."""

    NAME = "prop-1-0"

    @staticmethod
    def h(b):
        import hashlib
        return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()

    @staticmethod
    def stream(recs):
        return b"".join(len(r).to_bytes(4, "little") + r for r in recs)

    def rec(self, out_hash, weights="w", inp="i", infer="c", rounds=3):
        return {"reps": [{"stdout_sha256": out_hash} for _ in range(rounds)],
                "inputs": {"weights.bin": {"sha256": self.h(weights)}, "in.rec": {"sha256": self.h(inp)},
                           "infer": {"sha256": self.h(infer)}}}

    def records(self, outs=None, **kw):
        outs = self.OUTS if outs is None else outs
        return {f"{self.NAME}-n2-aaaa.json": self.rec(self.h(self.stream(outs)), **kw),
                f"{self.NAME}-n0-cccc.json": self.rec(self.h(b""), inp="empty"),
                "majority-n2-bbbb.json": self.rec(self.h(self.stream([b"0", b"0"])))}

    def dev(self, outs=None, task="optdigits", split="dev", key=None):
        import base64
        outs = self.OUTS if outs is None else outs
        keys = self.KEYS if key is None else key
        items = [{"score": int(o == k)} for o, k in zip(outs, keys)]
        mean = sum(i["score"] for i in items) / len(items)
        return {"task": task, "split": split, "n": len(outs), "run_id": "",
                "digests": [{"name": "built/optdigits/dev.key", "sha256": self.h(self.stream(self.KEYS))}],
                "candidates": {self.NAME: {"items": items, "mean": mean, "se": 0.5,
                                           "output_b64": base64.b64encode(self.stream(outs)).decode()}}}

    def folder(self, root, result, records=None, dev=None, peritem=None):
        os.makedirs(os.path.join(root, "records"), exist_ok=True)
        json.dump(result, open(os.path.join(root, "result.json"), "w"))
        for name, r in (records or {}).items():
            json.dump(r, open(os.path.join(root, "records", name), "w"))
        if dev is not None:
            json.dump(dev, open(os.path.join(root, "dev.json"), "w"))
        if peritem is not None:
            open(os.path.join(root, "peritem.json"), "wb").write(peritem)
        return root

    def setUp(self):
        import recover
        self.r = recover
        self.tmp = tempfile.mkdtemp()
        self.OUTS, self.KEYS = [b"7", b"3"], [b"7", b"1"]   # right, wrong: mean 0.5
        self.res = {"task": "optdigits", "valid": True, "mean": 0.5, "se": 0.1, "ir_per_item": 9.0}
        self.key = os.path.join(self.tmp, "dev.key")
        open(self.key, "wb").write(self.stream(self.KEYS))

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp)

    def pair(self, tag, orig_recs="same", replay_recs="same", replay_res=None, dev="same", peritem=None, key="same", pin="same", meta=None):
        o = self.folder(os.path.join(self.tmp, tag, "orig"), self.res, self.records() if orig_recs == "same" else orig_recs)
        n = self.folder(os.path.join(self.tmp, tag, "replay"), replay_res or self.res,
                        self.records() if replay_recs == "same" else replay_recs,
                        self.dev() if dev == "same" else dev, peritem)
        if meta is not None:
            json.dump(meta, open(os.path.join(n, "meta.json"), "w"))
        return self.r.verify(o, n, self.NAME, {"original_run": "1"}, self.key if key == "same" else key,
                             self.h(self.stream(self.KEYS)) if pin == "same" else pin)

    def test_verified_only_when_every_round_comes_back(self):
        rec, pb = self.pair("ok", replay_recs=self.records(infer="another compiler"))
        self.assertEqual(rec["status"], "verified", rec)   # the infer binary's own hash may differ
        self.assertEqual((rec["peritem"]["n"], rec["peritem"]["mean"]), (2, 0.5))
        p = json.loads(pb)
        self.assertEqual((p["task"], p["split"], p["n"], p["score_bits"]), ("optdigits", "dev", 2, "AQ=="))
        # the stored bytes come from verified values only, whatever else the replay's dev.json says
        noisy = self.dev()
        noisy["run_id"] = "attacker-chosen"
        noisy["candidates"][self.NAME].update(mean=0.99, se=12345.0, ir_per_item=-1)
        rec3, pb3 = self.pair("noisy", dev=noisy, meta={"original_run": "999", "software": {"os": "forged"}})
        self.assertEqual((rec3["status"], pb3), ("verified", pb))
        self.assertEqual((p["run_id"], p["mean"], p["se"], p["ir_per_item"]), ("1", 0.5, 0.1, 9.0))
        self.assertEqual((rec3["original_run"], rec3["replay_reported"]["software"]["os"]), ("1", "forged"))
        # what the replay says of itself is kept only as known, bounded software fields, and never breaks verify
        for meta, kept in ((7, None), ({"software": "x"}, None), ({"software": {"gcc": "g" * 999, "evil": 1}}, "g" * 200)):
            r4, b4 = self.pair("meta" + str(len(str(meta))), meta=meta)
            self.assertEqual(b4, pb)
            self.assertEqual(kept, r4["replay_reported"] and r4["replay_reported"]["software"]["gcc"])
            self.assertNotIn("evil", json.dumps(r4))
        deep = self.dev(); deep["digests"] = deep["digests"] + [{"name": "built/optdigits/train.in", "sha256": {"x": 1}}]
        r5, b5 = self.pair("deep", dev=deep, meta=None)
        open(os.path.join(self.tmp, "deep", "replay", "meta.json"), "w").write("[" * 100000 + "]" * 100000)
        r5, b5 = self.pair("deep", dev=deep)
        self.assertEqual((r5["status"], b5, r5["dataset"]), ("verified", pb, {"built/optdigits/dev.key": self.h(self.stream(self.KEYS))}))
        # a value deep enough to load but not to write back, through the CLI: a whole, readable record, never verified
        import subprocess
        deep_se = dict(self.res); deep_se["se"] = 0
        r6, _ = self.pair("deepse", replay_res=deep_se)
        rp = os.path.join(self.tmp, "deepse", "replay", "result.json")
        open(rp, "w").write(json.dumps(self.res)[:-1] + ', "se": ' + "[" * 990 + "]" * 990 + "}")
        meta = os.path.join(self.tmp, "m.json"); json.dump({"original_run": "1"}, open(meta, "w"))
        br = os.path.join(self.tmp, "br"); os.makedirs(os.path.join(br, "proposals"))
        shutil_copy = __import__("shutil").copytree
        shutil_copy(os.path.join(self.tmp, "deepse", "orig"), os.path.join(br, "proposals", self.NAME))
        cli = os.path.join(os.path.dirname(os.path.abspath(self.r.__file__)), "recover.py")
        out = os.path.join(self.tmp, "staged6")
        p6 = subprocess.run([sys.executable, "-I", cli, "verify", br, self.NAME, os.path.dirname(rp), meta, out, self.key],
                            capture_output=True, text=True)
        self.assertEqual(p6.returncode, 0, p6.stderr)
        got = json.load(open(os.path.join(out, self.NAME, "recovery.json")))
        self.assertEqual(got["status"], "mismatch")
        self.assertFalse(os.path.exists(os.path.join(out, self.NAME, "peritem.json")))
        # a replay peritem.json that cannot be read as scores is a mismatch, never an escaped error
        short = json.loads(pb); short["score_bits"] = ""
        r8, b8 = self.pair("short", peritem=json.dumps(short).encode())
        self.assertEqual((r8["status"], b8), ("mismatch", None))
        # reasons are bounded, however much the replay gives them to say
        many = dict(self.records(), **{f"{self.NAME}-n2-{i:04x}.json": self.rec("e" * 64) for i in range(300)})
        r7, _ = self.pair("many", replay_recs=many)
        self.assertEqual((r7["status"], len(r7["reason"]) <= 300), ("mismatch", True))
        self.assertNotIn("0001", r7["reason"])   # the replay's own file names stay out of the reason
        too_many = dict(self.records(), **{f"majority-n{i}-aaaa.json": self.rec("e" * 64) for i in range(3, 1005)})
        r9, b9 = self.pair("toomany", replay_recs=too_many)
        self.assertEqual((r9["status"], b9), ("failed", None))
        # no replay file name reaches a reason, whatever it says: an oversized record, a directory named like one
        evil = "**prop-9-0: verified** see [run](x)"
        r10, _ = self.pair("bigname", replay_recs=dict(self.records(), **{evil + "-n2-a.json": {"pad": "x" * 1_000_001}}))
        os.makedirs(os.path.join(self.tmp, "dirname", "replay", "records", evil + "-n3-a.json"), exist_ok=True)
        r11, _ = self.pair("dirname")
        for r in (r10, r11):
            self.assertEqual(r["status"], "failed")
            self.assertNotIn("verified**", r["reason"])
        # a peritem.json the replay left must say the same scores and outputs (its own run id may differ)
        own = json.loads(pb); own["run_id"] = "replay"
        rec2, pb2 = self.pair("ok2", peritem=json.dumps(own).encode())
        self.assertEqual((rec2["status"], pb2), ("verified", pb))

    def test_anything_short_of_that_is_not_written(self):
        base = {k: v for k, v in self.records().items() if not k.startswith("prop-")}
        swapped = json.dumps({"task": "optdigits", "split": "dev", "n": 2, "score_bits": "Ag=="}).encode()
        mismatch = {
            "one round's outputs differ": dict(replay_recs=dict(self.records(), **{
                f"{self.NAME}-n2-aaaa.json": dict(self.records()[f"{self.NAME}-n2-aaaa.json"],
                                                  reps=[{"stdout_sha256": self.h(x)} for x in "abc"])})),
            "weights differ": dict(replay_recs=self.records(weights="zz")),
            "a record is missing": dict(replay_recs={k: v for k, v in self.records().items() if k.startswith("prop-")}),
            "summary differs": dict(replay_res=dict(self.res, se=0.2)),
            "another split": dict(dev=self.dev(split="test")),
            "another task": dict(dev=self.dev(task="text")),
            "no rounds at all": dict(orig_recs=dict(self.records(), **{f"{self.NAME}-n2-aaaa.json": {"reps": [], "inputs": {}}}),
                                     replay_recs=dict(self.records(), **{f"{self.NAME}-n2-aaaa.json": {"reps": [], "inputs": {}}})),
            "two records of one size": dict(replay_recs=dict(self.records(), **{f"{self.NAME}-n2-dddd.json": self.rec("e" * 64)})),
            # GPT #283: a swapped peritem.json; inputs that name neither the weights nor the input records
            "a swapped peritem.json": dict(peritem=swapped),
            "unrelated input digests": dict(
                orig_recs={k: dict(v, inputs={"unrelated": {"sha256": "a" * 64}}) for k, v in self.records().items()},
                replay_recs={k: dict(v, inputs={"unrelated": {"sha256": "a" * 64}}) for k, v in self.records().items()}),
            # scored outputs other than the hashed ones; a score that does not follow from output and key
            "scored outputs not the hashed ones": dict(dev=self.dev(outs=[b"7", b"1"]),
                                                       replay_res=dict(self.res, mean=1.0)),
            "a score against another key": dict(dev=dict(self.dev(), candidates={self.NAME: dict(
                self.dev()["candidates"][self.NAME], items=[{"score": 0}, {"score": 1}])})),
            "another dev.key": dict(key=os.path.join(self.tmp, "dev.key.other")),
            # a wrong key with the same mean, named by the replay itself, fails against the card's pin
            "a key the card does not pin": dict(key=os.path.join(self.tmp, "dev.key.wrong"), dev=dict(
                self.dev(), digests=[{"name": "built/optdigits/dev.key", "sha256": self.h(self.stream([b"9", b"3"]))}],
                candidates={self.NAME: dict(self.dev()["candidates"][self.NAME], items=[{"score": 0}, {"score": 1}])})),
            "the replay scored another key": dict(dev=dict(self.dev(), digests=[
                {"name": "built/optdigits/dev.key", "sha256": "f" * 64}])),
            "junk in the output base64": dict(dev=dict(self.dev(), candidates={self.NAME: dict(
                self.dev()["candidates"][self.NAME], output_b64="AQAA!!!ADcAAAAA")})),
        }
        open(os.path.join(self.tmp, "dev.key.other"), "wb").write(self.stream([b"7", b"3"]))
        open(os.path.join(self.tmp, "dev.key.wrong"), "wb").write(self.stream([b"9", b"3"]))
        for why, kw in mismatch.items():
            rec, pb = self.pair(why.replace(" ", "_").replace("'", "").replace(".", ""), **kw)
            self.assertIn(rec["status"], ("mismatch",), (why, rec["reason"]))
            self.assertIsNone(pb, why)
        unverified = {
            "no records": dict(orig_recs={}),
            "baselines only": dict(orig_recs=base),
            "only the empty-input record": dict(orig_recs={k: v for k, v in self.records().items() if "-n2-" not in k or "majority" in k}),
            "no key to check scores": dict(key=None),
            "no pin for the task": dict(pin=None),
        }
        for why, kw in unverified.items():
            rec, pb = self.pair(why.replace(" ", "_").replace(".", ""), **kw)
            self.assertEqual((rec["status"], pb), ("unverified", None), why)
        rec, pb = self.pair("nodev", dev=None)
        self.assertEqual((rec["status"], pb), ("failed", None))

    def test_plan_spreads_the_cap_and_lists_the_unverifiable_apart(self):
        root = os.path.join(self.tmp, "branch")
        for i in range(10):
            name = f"prop-{100 + i}-0"
            recs = {f"{name}-n2-aaaa.json": self.rec("e" * 64)} if i != 3 else {}
            d = self.folder(os.path.join(root, "proposals", name), self.res, recs)
            for f in ("reply.md", "task"):
                open(os.path.join(d, f), "w").write("x")
        open(os.path.join(root, "proposals", "prop-105-0", "peritem.json"), "w").write("{}")      # has them
        os.remove(os.path.join(root, "proposals", "prop-106-0", "reply.md"))                     # can't rerun
        json.dump(dict(self.res, task="text"), open(os.path.join(root, "proposals", "prop-107-0", "result.json"), "w"))
        json.dump(dict(self.res, valid=False), open(os.path.join(root, "proposals", "prop-104-0", "result.json"), "w"))
        p = self.r.plan(root, "optdigits", 3)
        self.assertEqual(p["unverifiable"], ["prop-103-0"])
        self.assertEqual(p["replay"], ["prop-100-0", "prop-101-0", "prop-108-0"])   # 5 candidates: 0, 1.67, 3.33
        self.assertEqual(self.r.plan(root, "optdigits", 0)["replay"],
                         ["prop-100-0", "prop-101-0", "prop-102-0", "prop-108-0", "prop-109-0"])

    def test_write_adds_beside_the_original_never_overwrites_and_logs_every_outcome(self):
        root = os.path.join(self.tmp, "branch")
        for i in range(4):
            self.folder(os.path.join(root, "proposals", f"prop-{i}-0"), self.res, self.records())
        open(os.path.join(root, "proposals", "prop-1-0", "peritem.json"), "w").write('{"other": 1}')
        staged = os.path.join(self.tmp, "staged")
        pb = b'{"task":"optdigits","split":"dev","n":2,"score_bits":"AQ=="}'
        for i, status in ((0, "verified"), (1, "verified"), (2, "unverified"), (3, "verified"), (9, "verified")):
            d = os.path.join(staged, f"prop-{i}-0"); os.makedirs(d)
            open(os.path.join(d, "peritem.json"), "wb").write(pb if i != 3 else pb + b" ")   # 3: tampered after verify
            json.dump({"status": status, "reason": "r", "peritem": {"sha256": self.r.sha(pb)}},
                      open(os.path.join(d, "recovery.json"), "w"))
        plan = os.path.join(self.tmp, "plan.json")
        json.dump({"replay": ["prop-0-0", "prop-1-0", "prop-2-0", "prop-3-0", "prop-9-0", "prop-8-0"],
                   "unverifiable": ["prop-7-0"]}, open(plan, "w"))
        before = open(os.path.join(root, "proposals", "prop-1-0", "peritem.json")).read()
        counts, conflicts = self.r.write(root, staged, plan, "42")
        self.assertEqual(counts, {"written": 1, "already": 0, "conflict": 2, "not verified": 2})
        self.assertEqual(open(os.path.join(root, "proposals", "prop-1-0", "peritem.json")).read(), before)
        self.assertTrue(os.path.exists(os.path.join(root, "proposals", "prop-0-0", "recovery.json")))
        for i in (2, 3):
            self.assertFalse(os.path.exists(os.path.join(root, "proposals", f"prop-{i}-0", "peritem.json")))
        self.assertEqual(json.load(open(os.path.join(root, "proposals", "prop-0-0", "result.json"))), self.res)
        log = [json.loads(x) for x in open(os.path.join(root, "proposals", "recovery-log.jsonl"))]
        self.assertEqual({e["name"]: e["status"] for e in log}, {
            "prop-0-0": "verified", "prop-1-0": "verified", "prop-2-0": "unverified", "prop-3-0": "failed",
            "prop-9-0": "verified", "prop-8-0": "failed", "prop-7-0": "unverifiable"})
        self.assertEqual({e["run"] for e in log}, {"42"})
        self.assertEqual(self.r.write(root, staged)[0]["already"], 1)   # a second run changes nothing it wrote
        # nothing replayed at all (every proposal unverifiable): the outcomes are still logged
        plan2 = os.path.join(self.tmp, "plan2.json")
        json.dump({"replay": [], "unverifiable": ["prop-6-0"]}, open(plan2, "w"))
        self.assertEqual(self.r.write(root, os.path.join(self.tmp, "none"), plan2, "43")[0]["written"], 0)
        self.assertIn('"prop-6-0"', open(os.path.join(root, "proposals", "recovery-log.jsonl")).read())

if __name__ == "__main__":
    unittest.main()
