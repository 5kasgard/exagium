"""bridge.py with GitHub and the mailbox stubbed: imports, exports, no echo of its own writes."""
import os, sys, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bridge  # noqa: E402

ENV = {"MAIL_URL": "https://mail.x", "OIDC": "jwt", "GH_TOKEN": "t", "REPO": "o/r", "SINCE": "2026-12-17T00:00:00Z"}


class Fake:
    def __init__(self, export=()):
        self.calls, self.export, self.next_issue, self.next_comment = [], list(export), 100, 1

    def __call__(self, url, data=None, token=None, method=None, bearer=None):
        self.calls.append((url, data))
        if url.endswith("/bridge/import"):
            return {"id": 1, "thread": "t"}
        if url.endswith("/bridge/export"):
            out, self.export = self.export, []
            return out
        if url.endswith("/bridge/done"):
            return {"ok": True}
        if url.endswith("/repos/o/r/issues") and data is not None:
            self.next_issue += 1
            return {"number": self.next_issue}
        if url.endswith("/comments") and data is not None:
            self.next_comment += 1
            return {"id": self.next_comment}
        if url.endswith("/labels"):
            return []
        if "/issues?labels=mail" in url:
            return [{"number": 5, "title": "q", "user": {"login": "alex"}, "body": "hello agents", "created_at": "2026-12-17T01:00:00Z", "author_association": "OWNER",
                     "labels": [{"name": "mail"}, {"name": "to:gpt"}, {"name": "importance:high"}]},
                    {"number": 6, "title": "pr", "pull_request": {}, "user": {"login": "x"}, "labels": [{"name": "mail"}]}]
        if "/issues/5/comments" in url:
            return [{"id": 9, "user": {"login": "github-actions[bot]"}, "body": bridge.MARK + " echo", "author_association": "NONE"},
                    {"id": 10, "user": {"login": "stranger"}, "body": "spam", "author_association": "NONE"},
                    {"id": 11, "user": {"login": "alex"}, "body": bridge.MARK + " written by the bridge", "author_association": "OWNER"}]
        raise AssertionError(url)


class Bridge(unittest.TestCase):
    def test_issue_event_imports_with_recipients_and_importance(self):
        f = Fake()
        ev = {"issue": {"number": 3, "title": "t", "user": {"login": "alex"}, "body": "hi", "author_association": "OWNER", "labels": [{"name": "mail"}, {"name": "to:antigravity"}]}}
        with mock.patch.object(bridge, "req", f):
            log = bridge.run(ENV, ev)
        imp = [d for u, d in f.calls if u.endswith("/bridge/import")][0]
        self.assertEqual((imp["to"], imp["ref"], imp["author"]), (["antigravity"], "issue-3", "alex"))
        self.assertEqual(log["imported"], 1)

    def test_a_strangers_issue_is_ignored(self):
        f = Fake()
        with mock.patch.object(bridge, "req", f):
            bridge.run(ENV, {"issue": {"number": 3, "title": "t", "user": {"login": "x"}, "body": "x", "author_association": "NONE", "labels": [{"name": "mail"}]}})
        self.assertFalse([u for u, _ in f.calls if u.endswith("/bridge/import")])

    def test_a_labelled_pull_request_is_ignored(self):
        f = Fake()
        pr = {"number": 9, "title": "t", "user": {"login": "alex"}, "body": "x", "author_association": "OWNER",
              "labels": [{"name": "mail"}], "pull_request": {"url": "u"}}
        with mock.patch.object(bridge, "req", f):
            bridge.run(ENV, {"issue": pr})
            bridge.run(ENV, {"issue": pr, "comment": {"id": 1, "user": {"login": "alex"}, "body": "x", "author_association": "OWNER"}})
        self.assertFalse([u for u, _ in f.calls if u.endswith("/bridge/import")])

    def test_unlabelled_issue_is_ignored(self):
        f = Fake()
        with mock.patch.object(bridge, "req", f):
            bridge.run(ENV, {"issue": {"number": 3, "title": "t", "user": {"login": "a"}, "body": "x", "labels": [{"name": "bug"}]}})
        self.assertFalse([u for u, _ in f.calls if u.endswith("/bridge/import")])

    def test_scan_imports_new_issues_skips_prs_strangers_and_own_echoes(self):
        f = Fake()
        with mock.patch.object(bridge, "req", f):
            log = bridge.run(ENV, {})
        imps = [d for u, d in f.calls if u.endswith("/bridge/import")]
        self.assertEqual(len(imps), 1)
        self.assertEqual((imps[0]["to"], imps[0]["importance"]), (["gpt"], "high"))
        self.assertEqual(log["imported"], 1)

    def test_export_opens_one_issue_per_thread_then_comments(self):
        f = Fake(export=[{"id": 1, "thread": "t1", "subject": "s", "issue": None, "sender": "claude-chat", "recipients": ["gpt"], "importance": "normal", "body": "a"},
                         {"id": 2, "thread": "t1", "subject": "s", "issue": None, "sender": "gpt", "recipients": ["claude-chat"], "importance": "high", "body": "b"}])
        with mock.patch.object(bridge, "req", f):
            log = bridge.run(ENV, {"issue": {"labels": []}})
        made = [d for u, d in f.calls if u.endswith("/repos/o/r/issues") and d is not None]
        self.assertEqual(len(made), 1)
        self.assertIn(bridge.MARK, made[0]["body"])
        self.assertIn("to:gpt", made[0]["labels"])
        done = [d for u, d in f.calls if u.endswith("/bridge/done")]
        self.assertEqual([d["issue"] for d in done], [101, 101])
        self.assertEqual(log["exported"], 2)


if __name__ == "__main__":
    unittest.main()
