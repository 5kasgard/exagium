"""The fallback reviewer: when it stands in, what it asks, and how it reads the answer."""
import datetime
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fallback_prompt as F  # noqa: E402
import fallback_review as R  # noqa: E402


class Role(unittest.TestCase):
    def test_stands_in_for_one_silent_reviewer_only(self):
        self.assertEqual(R.choose_role({"review": None, "agent_check": "PASS"}), "review")
        self.assertEqual(R.choose_role({"review": "PASS", "agent_check": None}), "agent_check")
        self.assertIsNone(R.choose_role({"review": None, "agent_check": None}))              # both silent: nothing
        self.assertIsNone(R.choose_role({"review": "FIX-FIRST", "agent_check": None}))       # a real objection stands
        self.assertIsNone(R.choose_role({"review": None, "agent_check": "FIX-FIRST"}))
        self.assertIsNone(R.choose_role({"review": "PASS", "agent_check": "PASS"}))
        self.assertIsNone(R.choose_role({"review": None, "agent_check": "PASS", "fallback_review": "FIX-FIRST"}))   # once per head
        self.assertIsNone(R.choose_role({}))

    def test_waits(self):
        now = datetime.datetime(2027, 1, 1, 12, tzinfo=datetime.timezone.utc)
        self.assertTrue(R.waited("2027-01-01T10:00:00Z", now, 2))
        self.assertFalse(R.waited("2027-01-01T10:00:01Z", now, 2))
        self.assertFalse(R.waited(None, now, 2))
        self.assertFalse(R.waited("garbage", now, 2))


class Ask(unittest.TestCase):
    def call(self, engine, model, prompt, max_tokens):
        self.calls.append(engine)
        if engine == "down":
            raise RuntimeError("down")
        if engine == "chat":
            return {"ok": True, "text": "I think it is fine."}   # no verdict line: not an answer
        if engine == "none":
            return {"ok": False, "text": None}
        return {"ok": True, "text": f"VERDICT {model}\n1. x.py:3"}

    def setUp(self):
        self.calls = []

    def test_a_group_moves_on_only_when_a_model_gives_no_answer(self):
        self.assertEqual(R.ask_one(["down:PASS", "none:PASS", "v:FIX-FIRST", "v:PASS"], "p", self.call)[:2], ("v:FIX-FIRST", "FIX-FIRST"))
        self.assertEqual(self.calls, ["down", "none", "v"])
        # an answer without a verdict line counts as FIX-FIRST: a reply can never be skipped past to a kinder model
        self.assertEqual(R.ask_one(["chat:PASS", "v:PASS"], "p", self.call)[:2], ("chat:PASS", "FIX-FIRST"))
        self.assertIsNone(R.ask_one(["none:PASS", "down:PASS"], "p", self.call))

    def test_every_group_must_pass(self):
        self.assertEqual(R.ask([["v:PASS"], ["w:PASS"]], "p", self.call)[:2], ("v:PASS+w:PASS", "PASS"))
        self.assertEqual(R.ask([["v:PASS"], ["w:FIX-FIRST"]], "p", self.call)[1], "FIX-FIRST")
        self.assertEqual(R.ask([["v:FIX-FIRST"], ["w:PASS"]], "p", self.call)[1], "FIX-FIRST")
        self.assertIsNone(R.ask([["v:PASS"], ["none:PASS", "down:PASS"]], "p", self.call))   # a silent group: no stand-in
        self.assertIn("[v:PASS] VERDICT PASS", R.ask([["v:PASS"], ["w:PASS"]], "p", self.call)[2])


class Loop(unittest.TestCase):
    """main(): a fresh request goes first, the stand-in only after the second wait, once per run, and never off main's checks."""
    def run_main(self, status, tests_done, other_why=(), file_level="merge", dry="0"):
        import contextlib
        import io
        import evidence_merge as E
        doors, asked = [], []
        saved = {k: getattr(E, k) for k in ("gh_all", "git", "closure", "judge", "load_policy")}
        saved_r = {k: getattr(R, k) for k in ("door", "diff_of", "ask")}
        E.gh_all = lambda path, key=None: [{"number": 5, "draft": False, "head": {"repo": {"full_name": "o/r"}}, "base": {"ref": "main"}}]
        E.git, E.closure = (lambda *a: "b" * 40 + "\n"), (lambda *a, **k: set())
        E.load_policy = lambda: {"closure_skip": set()}
        def judge(repo, n, main_sha, run_by, policy, verdicts=None):
            verdicts(repo, n, "a" * 40)
            return {"title": "t"}, "refuse", list(other_why) + ["gpt's latest verdict on this head: none"], \
                {"head": "a" * 40, "file_level": file_level, "tests_done": tests_done}
        E.judge = judge
        def door(body):
            doors.append(body)
            return dict(status) if body["op"] == "status" else {"sent": True, "recorded": True}
        R.door, R.diff_of = door, (lambda *a: "diff --git a/x b/x")
        R.ask = lambda groups, prompt, call: asked.append(prompt) or ("m1+m2", "PASS", "ok")
        old = {k: os.environ.get(k) for k in ("REPO", "DRY_RUN")}
        os.environ.update({"REPO": "o/r", "DRY_RUN": dry})
        real_engines = sys.modules.get("engines")
        stub = type(sys)("engines")
        stub.call = lambda *a, **k: None
        sys.modules["engines"] = stub
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                R.main()
        finally:
            for k, v in saved.items():
                setattr(E, k, v)
            for k, v in saved_r.items():
                setattr(R, k, v)
            for k, v in old.items():
                os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
            if real_engines is None:
                sys.modules.pop("engines", None)
            else:
                sys.modules["engines"] = real_engines
        return [d["op"] for d in doors], asked, doors

    def ago(self, hours):
        t = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=hours)
        return t.strftime("%Y-%m-%dT%H:%M:%SZ")

    def test_waits_then_asks_again_then_stands_in(self):
        silent = {"review": None, "agent_check": "PASS", "fallback_review": None, "fallback_agent_check": None}
        none = {"count": 0}
        self.assertEqual(self.run_main(dict(silent, asked_review=none), self.ago(1))[0], ["status"])            # too soon
        ops, asked, doors = self.run_main(dict(silent, asked_review=none), self.ago(3))
        self.assertEqual((ops, asked), (["status", "nudge"], []))                                          # ask again first
        self.assertEqual(doors[1]["role"], "review")
        got = {"count": 1, "first": self.ago(0.5), "delivered": True}
        self.assertEqual(self.run_main(dict(silent, asked_review=got), self.ago(3))[:2], (["status"], []))     # then wait
        lost = {"count": 1, "first": self.ago(0.5), "delivered": False}
        self.assertEqual(self.run_main(dict(silent, asked_review=lost), self.ago(3))[0], ["status", "nudge"])   # not reached: ask again
        ops, asked, doors = self.run_main(dict(silent, asked_review=dict(got, first=self.ago(2.5))), self.ago(5))
        self.assertEqual((ops, len(asked)), (["status", "record"], 1))
        self.assertEqual((doors[1]["role"], doors[1]["verdict"], doors[1]["model"]), ("fallback-review", "PASS", "m1+m2"))
        tried = {"count": 3, "first": self.ago(2.5), "delivered": False}
        self.assertEqual(self.run_main(dict(silent, asked_review=tried), self.ago(5))[0], ["status", "record"])   # three tries, none reached

    def test_never_where_anything_else_blocks(self):
        silent = {"review": None, "agent_check": "PASS", "asked_review": {"count": 1, "first": self.ago(5), "delivered": True}}
        self.assertEqual(self.run_main(silent, self.ago(9), other_why=["x: not in policy"])[0], ["status"])
        self.assertEqual(self.run_main(silent, self.ago(9), file_level="report")[0], ["status"])
        self.assertEqual(self.run_main({"review": None, "agent_check": None}, self.ago(9))[0], ["status"])
        self.assertEqual(self.run_main(dict(silent, fallback_review="FIX-FIRST"), self.ago(9))[0], ["status"])

    def test_a_diff_over_the_limit_is_never_cut_and_reviewed(self):
        self.assertIsNone(R.whole(b"x" * (F.MAX_DIFF + 1)))
        self.assertIsNone(R.whole(("\u2014" + "x" * F.MAX_DIFF).encode()))   # fewer characters than bytes: still refused
        self.assertEqual(R.whole(b"abc"), "abc")

    def test_dry_run_sends_and_asks_nothing(self):
        silent = {"review": None, "agent_check": "PASS"}
        self.assertEqual(self.run_main(dict(silent, asked_review={"count": 0}), self.ago(3), dry="1")[:2], (["status"], []))
        got = {"count": 1, "first": self.ago(5), "delivered": True}
        self.assertEqual(self.run_main(dict(silent, asked_review=got), self.ago(9), dry="1")[:2], (["status"], []))


class Prompt(unittest.TestCase):
    def test_parse_reads_the_first_line_only(self):
        self.assertEqual(F.parse("VERDICT PASS\n1. none"), "PASS")
        self.assertEqual(F.parse("\n  **VERDICT: FIX-FIRST**\nfindings"), "FIX-FIRST")
        self.assertEqual(F.parse("VERDICT FIX FIRST"), "FIX-FIRST")
        self.assertIsNone(F.parse("Looks good.\nVERDICT PASS"))            # a verdict below other text is not read
        self.assertIsNone(F.parse("VERDICT PASS, with notes"))
        self.assertIsNone(F.parse(""))
        self.assertIsNone(F.parse(None))

    def test_build(self):
        p = F.build("o/r", 7, "t\nx", "a" * 40, "diff --git a/x b/x")
        import re
        m = re.search(r"BEGIN DIFF ([0-9a-f]{16})\nTitle: t x\ndiff --git a/x b/x\nEND DIFF ([0-9a-f]{16})", p)
        self.assertTrue(m and m.group(1) == m.group(2), p)   # the author's title is inside the untrusted block
        self.assertNotEqual(m.group(1), re.search(r"BEGIN DIFF ([0-9a-f]{16})", F.build("o/r", 7, "t", "a" * 40, "d")).group(1))
        self.assertIn("Pull request #7, head commit", p)
        self.assertIsNone(F.build("o/r", 7, "t", "a" * 40, "x" * (F.MAX_DIFF + 1)))


if __name__ == "__main__":
    unittest.main()
