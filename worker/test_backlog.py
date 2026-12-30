import datetime as dt, os, subprocess, sys, unittest
from unittest import mock
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aim as A  # noqa: E402
import backlog as B  # noqa: E402
import transitions as T  # noqa: E402


def item(i, status, **k):
    return dict({"id": i, "title": i, "status": status, "kind": "test", "needs": "free", "touches": ["x"],
                 "filed_at": "2026-11-20T00:00:00Z"}, **k)


class NativeResultFeedback(unittest.TestCase):
    """Independently vary identity, outcome and data; no provider or queue mutation."""
    def fixture(self, verdict="holds", data=None):
        import json
        import result_evidence as E
        actor = "experiment-run1234"
        folder = "experiments/probe/1234"
        row = {"worker": actor, "outcome": "invalid" if verdict == "invalid" else "verdict",
               "from": "scheduled", "to": "escalated" if verdict == "invalid" else "done",
               "result": f"experiment probe: {verdict}: a recorded verdict "
                         f"(https://github.com/5kasgard/exagium/actions/runs/1234; router-runs {folder})"}
        child = dict(id="K1", title="Experiment", status=row["to"], split_from="P1",
                     experiment={"name": "probe"}, runs=[row])
        q = {"items": [dict(id="P1", title="Parent", next="Investigate"), child]}
        record = dict(name="probe", file="experiments/probe.py", verdict=dict(verdict=verdict, why="a recorded verdict"))
        blobs = {folder + "/verdict.json": json.dumps(record).encode(),
                 folder + "/result.json": json.dumps({"new_observation": [2, 4]} if data is None else data).encode()}
        return E, q, child, E.latest(child), blobs

    def test_exact_event_and_arbitrary_json(self):
        for data in ({"records": [3, 4], "nested": {"a": True}}, [1, 2], "text", 7):
            with self.subTest(data=data):
                E, q, child, ref, blobs = self.fixture(data=data)
                obs = E.observe(q, ref, "a" * 40, lambda c, p: blobs.get(p))
                self.assertEqual(obs["status"], "recorded")
                self.assertEqual(obs["data"], data)
                self.assertEqual(obs["event"], ref)
                self.assertEqual(obs["result_sha256"], E.sha(blobs[obs["folder"] + "/result.json"]))
                self.assertEqual(obs["commit"], "a" * 40)
                child["runs"].append({"outcome": "note", "result": "Later note"})
                self.assertEqual(E.latest(child), ref)

    def test_malformed_or_ambiguous_event_never_reads_artifact(self):
        import copy
        for change in (lambda q, i: i["experiment"].update(name="../probe"),
                       lambda q, i: i["runs"][0].update(worker="experiment-run999"),
                       lambda q, i: i["runs"][0].update(to="open"),
                       lambda q, i: i["runs"][0].update(result="not a recorded link"),
                       lambda q, i: i["runs"].append(copy.deepcopy(i["runs"][0])),
                       lambda q, i: q["items"].append(copy.deepcopy(i))):
            E, q, child, ref, _ = self.fixture()
            change(q, child)
            ref = E.latest(child) or ref
            read = mock.Mock(side_effect=AssertionError("unsafe read"))
            self.assertEqual(E.observe(q, ref, "a" * 40, read)["status"], "unresolved")
            read.assert_not_called()
        E, q, child, ref, _ = self.fixture()
        child["runs"][0]["result"] += " changed"
        self.assertEqual(E.observe(q, ref, "a" * 40, mock.Mock())["status"], "unresolved")

    def test_missing_and_invalid_are_not_measured_success(self):
        E, q, child, ref, blobs = self.fixture()
        del blobs["experiments/probe/1234/result.json"]
        obs = E.observe(q, ref, "a" * 40, lambda c, p: blobs.get(p))
        self.assertEqual(obs["status"], "unavailable")
        self.assertNotIn("data", obs)
        E, q, child, ref, blobs = self.fixture("invalid")
        del blobs["experiments/probe/1234/result.json"]
        obs = E.observe(q, ref, "a" * 40, lambda c, p: blobs.get(p))
        self.assertEqual(obs["status"], "recorded_invalid")
        self.assertIn("invalid", E.projection(obs))
        self.assertNotIn("data", obs)

    def test_verdict_and_json_must_match(self):
        import json
        E, q, child, ref, blobs = self.fixture()
        for broken in ({"name": "other", "file": "experiments/probe.py", "verdict": {"verdict": "holds"}},
                       {"name": "probe", "file": "experiments/probe.py", "verdict": {"verdict": "fails"}},
                       {"name": "probe", "file": "experiments/probe.py", "verdict": {"verdict": "holds", "why": "different reason"}}):
            blobs["experiments/probe/1234/verdict.json"] = json.dumps(broken).encode()
            self.assertEqual(E.observe(q, ref, "a" * 40, lambda c, p: blobs.get(p))["status"], "incompatible")
        E, q, child, ref, blobs = self.fixture()
        for raw in (b"{not json", b'{"x":1,"x":2}', b'{"x":1e999}', b"x" * (E.MAX_ARTIFACT + 1)):
            blobs["experiments/probe/1234/result.json"] = raw
            self.assertEqual(E.observe(q, ref, "a" * 40, lambda c, p: blobs.get(p))["status"], "incompatible")

    def test_history_preserves_reason_and_later_note(self):
        import split as SP
        E, q, child, ref, blobs = self.fixture(data={"huge": "x" * 2000})
        obs = E.observe(q, ref, "a" * 40, lambda c, p: blobs.get(p))
        line = SP.outcome_line(child, obs)
        self.assertIn("a recorded verdict", line)
        self.assertIn("run 1234", line)
        child["runs"].append({"outcome": "note", "result": "newer diagnosis"})
        self.assertIn("newer diagnosis", SP.outcome_line(child, obs))
        self.assertNotIn("huge", SP.outcome_line(child, obs))

    def test_projection_budget_and_no_fetch_for_unrelated_parent(self):
        import json
        E, q, child, ref, blobs = self.fixture(data={"small": 2, "big": "x" * 2000})
        pin = mock.Mock(return_value="a" * 40)
        def reader(repo, commit, path):
            return blobs.get(path)
        self.assertEqual(E.for_parents(q, {"P2"}, "repo", True, pin=pin, reader=reader), {})
        pin.assert_not_called()
        obs = E.for_parents(q, {"P1"}, "repo", True, pin=pin, reader=reader)["K1"]
        pin.assert_called_once_with("repo", True)
        shown = E.projection(obs)
        self.assertLessEqual(len(shown), E.HISTORY_CHARS)
        self.assertEqual(json.loads(shown.split("index:", 1)[1]), {"keys": ["small", "big"], "count": 2})
        self.assertEqual(obs["data"]["big"], "x" * 2000)
        self.assertLessEqual(len(E.projection(obs, 12)), 12)

    def test_remote_reads_exact_ref_and_blob_no_whole_fetch(self):
        import base64, hashlib, json
        E, q, child, ref, blobs = self.fixture()
        commit = "a" * 40
        def gh(args, cwd=None, capture_output=None, timeout=None):
            self.assertGreater(timeout, 0)
            self.assertEqual(args[:4], ["gh", "api", "--method", "GET"])
            endpoint = args[4]
            if endpoint.endswith("git/ref/heads/router-runs"):
                value = {"object": {"sha": commit}}
            else:
                path, pinned = endpoint.split("/contents/")[1].split("?ref=")
                self.assertEqual(pinned, commit)
                raw = blobs[path]
                obj = b"blob " + str(len(raw)).encode() + b"\0" + raw
                value = {"type": "file", "path": path, "size": len(raw),
                         "sha": hashlib.sha1(obj).hexdigest(), "encoding": "base64",
                         "content": base64.b64encode(raw).decode()}
            return subprocess.CompletedProcess(args, 0, json.dumps(value).encode(), b"")
        with mock.patch.object(E.subprocess, "run", side_effect=gh) as call:
            obs = E.for_parents(q, {"P1"}, ".", refresh=True)["K1"]
            self.assertEqual(obs["status"], "recorded")
            self.assertEqual(call.call_count, 3)
        with mock.patch.object(E.subprocess, "run", side_effect=subprocess.TimeoutExpired("gh", 1)):
            obs = E.for_parents(q, {"P1"}, ".", refresh=True)["K1"]
            self.assertEqual(obs["status"], "unavailable")

    def test_native_git_snapshot_pinned_not_worktree(self):
        import pathlib, tempfile
        E, q, child, ref, blobs = self.fixture()
        with tempfile.TemporaryDirectory() as d:
            def git(*args):
                return subprocess.run(["git", "-C", d, *args], check=True, capture_output=True, text=True).stdout.strip()
            git("init", "-q")
            git("config", "user.name", "test")
            git("config", "user.email", "test@example.invalid")
            for path, raw in blobs.items():
                p = pathlib.Path(d, path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(raw)
            git("add", "."); git("commit", "-qm", "fixture")
            commit = git("rev-parse", "HEAD")
            git("update-ref", E.RESULT_REF, commit)
            pathlib.Path(d, "experiments/probe/1234/result.json").write_text('{"changed":true}')
            self.assertEqual(E.snapshot(d), commit)
            obs = E.observe(q, ref, commit, lambda c, p: E.git_read(d, c, p))
            self.assertEqual(obs["data"], {"new_observation": [2, 4]})

    def test_native_split_uses_observation_without_extra_model_call(self):
        import functools, tempfile, json
        import split as SP
        import repo_index as RI
        E, q, child, ref, blobs = self.fixture()
        ask = mock.Mock(return_value='{"subitems":[]}')
        actual = functools.partial(E.for_parents, pin=lambda repo, refresh: "a" * 40,
                                   reader=lambda repo, commit, path: blobs.get(path))
        with tempfile.TemporaryDirectory() as out, \
                mock.patch.object(SP, "regate", return_value=[]), \
                mock.patch.object(SP.Q, "sync"), mock.patch.object(SP.Q, "load", return_value=q), \
                mock.patch.object(SP, "repo_files", return_value=({}, [])), mock.patch.object(RI, "build", return_value=[]), \
                mock.patch.object(SP, "candidates", return_value=[q["items"][0]]), \
                mock.patch.object(SP, "mark_tried"), mock.patch.object(SP.E, "for_parents", side_effect=actual) as read:
            self.assertEqual(SP.run("wt", "repo", out, ask=ask, decide_fn=mock.Mock()), 0)
            ask.assert_called_once()
            self.assertIn('holds data:{"new_observation":[2,4]}', ask.call_args.args[0])
            read.assert_called_once()
            with open(os.path.join(out, "split.json")) as f:
                log = json.load(f)
            record = next(x["observation"] for x in log if "experiment_context" in x)
            self.assertEqual(record["event"], ref)
            self.assertNotIn("data", record)
        self.assertIn("a recorded verdict", SP.outcome_line(child))
        self.assertNotIn("new_observation", SP.outcome_line(child))


class OpenArtifactDiscovery(unittest.TestCase):
    def fixture(self):
        import pathlib, tempfile
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        root = pathlib.Path(d.name)
        def git(*args):
            return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()
        git("init", "-q"); git("config", "user.name", "test"); git("config", "user.email", "test@example.invalid")
        files = {
            "worker/example.py": b'"""Existing mechanism."""\ndef a(): return 1\n',
            "new_medium/dynamic.qform": b"\x00\xff",
            "new_medium/dynamic.qform.extra": b"not the exact path",
            ".github/workflows/control.yml": b"protected workflow",
        }
        for path, raw in files.items():
            p = root / path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        (root / "new_medium" / "pointer").symlink_to("/do/not/read")
        git("add", "."); git("commit", "-qm", "fixture")
        return root, git

    def test_all_tracked_artifacts_and_exact_identity(self):
        import repo_index as RI
        root, git = self.fixture()
        (root / "new_medium" / "untracked").write_text("not tracked")
        inv = RI.artifact_inventory(root)
        self.assertEqual(inv["commit"], git("rev-parse", "HEAD"))
        rows = {m["path"]: m for m in RI.observations(inv, RI.build(root))}
        self.assertEqual(rows["new_medium/dynamic.qform"]["view"], "metadata-only")
        self.assertEqual(rows["new_medium/dynamic.qform"]["artifact"]["bytes"], 2)
        self.assertEqual(rows["new_medium/pointer"]["artifact"]["mode"], "120000")
        self.assertNotIn("new_medium/untracked", rows)
        self.assertEqual(rows["worker/example.py"]["view"], "python-ast")
        self.assertEqual(rows["worker/example.py"]["blob"], git("rev-parse", "HEAD:worker/example.py"))
        # Never attach an uncommitted AST to pinned bytes.
        (root / "worker" / "example.py").write_text("def different(): return 2\n")
        rows = {m["path"]: m for m in RI.observations(inv, RI.build(root))}
        self.assertEqual(rows["worker/example.py"]["view"], "metadata-only")

    def test_pinned_test_import_identity_and_ambiguity(self):
        import repo_index as RI
        root, git = self.fixture()
        test = root / "worker/test_example.py"
        test.write_text("import example\n")
        git("add", "."); git("commit", "-qm", "test import")
        def row():
            inv = RI.artifact_inventory(root)
            rows = RI.observations(inv, RI.build(root))
            return next(r for r in rows if r["path"] == "worker/example.py")
        clean = row()
        self.assertEqual(clean["test_imports"], [{"path": "worker/test_example.py", "reference": "example", "kind": "bare"}])
        self.assertIn('"worker/test_example.py" (bare)', RI.show_context([clean]))
        self.assertIn("matched pinned AST subset", RI.show_context([clean]))
        test.write_text("import worker.example\n")
        changed = row()
        self.assertEqual(changed["tested_by"], [])
        self.assertEqual(changed["test_imports"], [])
        test.write_text("import example\n")
        (root / "worker/example").mkdir()
        (root / "worker/example/__init__.py").write_text("def b(): pass\n")
        # An untracked package with the same lexical identity does not alter pinned ambiguity.
        self.assertEqual(row()["test_imports"], clean["test_imports"])
        git("add", "."); git("commit", "-qm", "tracked ambiguity")
        self.assertEqual(row()["test_imports"][0]["kind"], "bare-ambiguous")

    def test_new_form_discovered_without_new_format_enum(self):
        import repo_index as RI
        root, git = self.fixture()
        p = root / "new_medium" / "future.unknown"
        p.write_bytes(b"\x99\x00")
        git("add", "."); git("commit", "-qm", "new form")
        inv = RI.artifact_inventory(root)
        mods = RI.build(root)
        selected = RI.context_rank(mods, inv, "investigate new_medium/future.unknown", k=1)
        self.assertEqual(selected[0]["path"], "new_medium/future.unknown")
        self.assertFalse(RI.exact_path("new_medium/dynamic.qform", "new_medium/dynamic.qform.extra"))
        self.assertIn("metadata only", RI.show_context(selected))
        # Caller-authorised observation can introduce a search vocabulary;
        # it is not required and must not change inventory membership.
        def projector(a):
            return "strange unique spectral transformation" if a["path"] == "new_medium/future.unknown" else None
        selected = RI.context_rank(mods, inv, "spectral transformation", k=1, projectors=(projector,))
        self.assertEqual(selected[0]["path"], "new_medium/future.unknown")
        self.assertIn("caller query terms", RI.show_context(selected))
        self.assertEqual(len(RI.observations(inv, mods)), len(inv["artifacts"]))

    def test_native_split_and_coder_can_observe_but_not_edit_guard(self):
        import json, tempfile
        import repo_index as RI
        import split as SP
        import code_job as CJ
        root, _ = self.fixture()
        title = "Investigate .github/workflows/control.yml and new_medium/dynamic.qform"
        parent = dict(id="P1", title=title, next="Determine existing capabilities")
        q = {"items": [parent]}
        ask = mock.Mock(return_value='{"subitems":[]}')
        with tempfile.TemporaryDirectory() as out, \
                mock.patch.object(SP, "regate", return_value=[]), \
                mock.patch.object(SP.Q, "sync"), mock.patch.object(SP.Q, "load", return_value=q), \
                mock.patch.object(SP, "candidates", return_value=[parent]), \
                mock.patch.object(SP, "mark_tried"):
            self.assertEqual(SP.run("wt", str(root), out, ask=ask, decide_fn=mock.Mock()), 0)
        ask.assert_called_once()
        prompt = ask.call_args.args[0]
        self.assertIn("new_medium/dynamic.qform", prompt)
        self.assertIn("read-only, not edit permission", prompt)
        self.assertIn(".github/workflows/control.yml", prompt)
        self.assertIn("metadata only", prompt)
        self.assertFalse(CJ.allowed(".github/workflows/control.yml"))
        self.assertNotIn(".github/workflows/control.yml", SP.repo_files(str(root))[0])
        self.assertIn("new_medium/dynamic.qform", CJ.related(str(root), parent, set()))
        # No new semantically loaded text from unknown artifacts.
        self.assertNotIn("protected workflow", CJ.related(str(root), parent, set()))

    def test_git_unavailable_legacy_view_and_no_untrusted_read(self):
        import repo_index as RI
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(RI.artifact_inventory(d))
        root, _ = self.fixture()
        mods = RI.build(root)
        self.assertEqual(RI.context_rank(mods, None, "existing mechanism", k=1), RI.rank(mods, "existing mechanism", 1))
        # The tracked symlink is observed only as an object, not dereferenced.
        inv = RI.artifact_inventory(root)
        row = RI.context_rank(mods, inv, "new_medium/pointer", k=1)[0]
        self.assertEqual(row["artifact"]["mode"], "120000")


    def test_explicit_paths_are_not_ambiguous_text(self):
        import repo_index as RI
        root, git = self.fixture()
        for name in ("foo", "foo bar"):
            (root / name).write_text(name)
        git("add", "."); git("commit", "-qm", "overlapping paths")
        inv = RI.artifact_inventory(root)
        query, explicit = RI.context_query({"title": "Observe", "touches": ["foo bar"]}, inv)
        self.assertEqual(RI.context_rank(RI.build(root), inv, query, k=1, explicit=explicit)[0]["path"], "foo bar")


    def test_pinned_import_proxy_ignores_untracked_and_dirty_tests(self):
        import repo_index as RI
        root, git = self.fixture()
        (root / "worker" / "test_untracked.py").write_text("import example\n")
        inv = RI.artifact_inventory(root)
        obs = next(m for m in RI.observations(inv, RI.build(root)) if m["path"] == "worker/example.py")
        self.assertEqual(obs["tested_by"], [])
        p = root / "worker" / "test_tracked.py"
        p.write_text("import example\n")
        git("add", "worker/test_tracked.py"); git("commit", "-qm", "tracked test")
        inv = RI.artifact_inventory(root)
        obs = next(m for m in RI.observations(inv, RI.build(root)) if m["path"] == "worker/example.py")
        self.assertEqual(obs["tested_by"], ["worker/test_tracked.py"])
        p.write_text("import example\n# dirty")
        obs = next(m for m in RI.observations(inv, RI.build(root)) if m["path"] == "worker/example.py")
        self.assertEqual(obs["tested_by"], [])

    def test_replaced_git_object_does_not_change_pinned_inventory(self):
        import repo_index as RI
        root, git = self.fixture()
        before = git("rev-parse", "HEAD")
        (root / "new_medium" / "extra.new").write_text("new")
        git("add", "."); git("commit", "-qm", "extra")
        head = git("rev-parse", "HEAD")
        git("replace", head, before)
        inv = RI.artifact_inventory(root)
        self.assertEqual(inv["commit"], head)
        self.assertIn("new_medium/extra.new", {x["path"] for x in inv["artifacts"]})

    def test_ambiguous_metadata_does_not_replace_legacy_ast(self):
        import repo_index as RI
        root, git = self.fixture()
        (root / "worker" / "example.py").write_text('"""synthesis validation experiments."""\ndef a(): return 1\n')
        (root / "worker" / "other.py").write_text('"""unrelated paint."""\ndef paint(): return 0\n')
        for i in range(12):
            d = root / "results" / str(i)
            d.mkdir(parents=True)
            (d / "result.json").write_text("{}")
        git("add", "."); git("commit", "-qm", "ambiguous metadata")
        inv, mods = RI.artifact_inventory(root), RI.build(root)
        query = "Measure synthesis validation experiments and report result.json"
        self.assertEqual(RI.context_rank(mods, inv, query, k=1)[0]["path"], "worker/example.py")
        # Mixed rank remains available as a caller choice; no claim it is universally better.
        mixed = RI.context_rank(mods, inv, query, k=8, ranker=RI.rank)
        self.assertTrue(all(m["path"].endswith("result.json") for m in mixed))
        self.assertFalse(RI.exact_path("a", "a@b"))
        self.assertEqual(RI.context_rank(mods, inv, query, k=1,
                                        ranker=lambda rows, q, k: [{"path": "invented"}]), [])
        def changing(rows, q, k):
            rows[0]["artifact"]["blob"] = "fabricated"
            return [rows[0]]
        chosen = RI.context_rank(mods, inv, query, k=1, ranker=changing)[0]
        self.assertNotEqual(chosen["artifact"]["blob"], "fabricated")


class FormulationInputs(unittest.TestCase):
    fixture = OpenArtifactDiscovery.fixture
    def test_refusal_source_is_original_event_not_cleanup(self):
        import split as SP
        failed = {"id": "K1", "title": "Repair interface", "status": "done",
                  "runs": [{"worker": "tier-x", "outcome": "resplit",
                            "result": "tier: did not merge", "why": ["wrong arity"]},
                           {"worker": "drain-script-run1", "outcome": "decide_done",
                            "result": "closed by rule: failed sub-item"}]}
        with mock.patch.object(SP.CJ, "refusal", side_effect=lambda r: "wrong arity" if r["outcome"] == "resplit" else None):
            line, ref = SP.outcome_observation(failed)
        self.assertIn("refused for: wrong arity", line)
        self.assertEqual(ref["ordinal"], 0)
        self.assertEqual(SP.G.resolve_event({"items": [failed]}, ref), failed["runs"][0])
        self.assertEqual(SP.outcome_observation({"id": "K2", "title": "Unknown", "status": "open"})[1], None)

    def test_completion_rechecks_goal_and_evidence_on_push_retry(self):
        import copy
        import split as SP
        goal = item("P1", "open", next="Measure transfer")
        child = item("K1", "done", split_from="P1", where="merged PR #1",
                     runs=[{"worker": "tier-x", "outcome": "confirm", "result": "merged PR #1"}])
        original = {"items": [goal, child]}
        evidence = SP.evidence(goal, original)
        self.assertEqual(evidence[0], ["K1"])
        for index, edit in [(0, {"next": "Measure cost"}), (0, {"needs": "the owner"}),
                            (0, {"code": {"files": ["x"]}}), (1, {"status": "parked"}), (0, {})]:
            retry = copy.deepcopy(original)
            retry["items"][index].update(edit)
            with mock.patch.object(SP.Q, "sync"), mock.patch.object(SP.Q, "save"), \
                    mock.patch.object(SP.Q, "load", side_effect=[copy.deepcopy(original), retry]), \
                    mock.patch.object(SP.Q, "commit_push", side_effect=[False, True]) as push:
                closed = SP.close_achieved("wt", [(goal, evidence, "complete")],
                                           lambda _: ([1., 0., 0., 1.], None))
            self.assertEqual(closed, [] if edit else ["P1"])
            self.assertEqual(push.call_count, 1 if edit else 2)
            self.assertEqual(retry["items"][0]["status"], "open" if edit else "done")

    def test_no_work_after_revision_does_not_start_cooldown(self):
        import split as SP
        goal = item("P1", "open", next="x" * 3000 + "A")
        current = dict(goal, next="x" * 3000 + "B")
        other = item("P2", "open")
        fresh = item("P3", "open")
        q = {"items": [current, other, fresh]}
        attempts = {p["id"]: (dict(p), SP.child_snapshot(q, p["id"])) for p in (goal, other, fresh)}
        q["items"].append(item("K1", "done", split_from="P3"))
        with mock.patch.object(SP.Q, "sync"), mock.patch.object(SP.Q, "load", return_value=q), \
                mock.patch.object(SP.Q, "save"), mock.patch.object(SP.Q, "commit_push", return_value=True):
            SP.mark_tried("wt", attempts)
        self.assertNotIn("split_tried", fresh)
        self.assertNotIn("split_tried", current)
        self.assertIn("split_tried", other)

    def test_revised_goal_cannot_receive_prior_proposal(self):
        self._proposal(revise=True)

    def test_native_proposal_records_actual_inputs_and_staleness(self):
        self._proposal(revise=False)

    def _proposal(self, revise):
        import hashlib, json, tempfile
        import split as SP
        root, git = self.fixture()
        (root / "worker" / "test_example.py").write_text("import example\n")
        git("add", "."); git("commit", "-qm", "test")
        parent = {"id": "P1", "title": "Observe new_medium/dynamic.qform", "next": "Original objective", "value": "high"}
        kid = {"id": "K1", "title": "Prior result", "status": "done", "split_from": "P1",
               "runs": [{"outcome": "done", "worker": "worker-1", "result": "observed prior"}]}
        unknown = {"id": "K2", "title": "No source event", "status": "parked", "split_from": "P1"}
        q = {"items": [parent, kid, unknown]}
        seen = []
        def ask(prompt):
            seen.append(prompt)
            if revise:
                parent["next"] = "Revised after ask"
            kid["runs"][0]["result"] = "changed after ask"
            sub = {"title": "Measure example mechanism", "files": ["worker/example.py"],
                   "test": "worker/test_example.py", "next": "Measure the existing mechanism without editing the guard."}
            return json.dumps({"subitems": [sub, dict(sub, title="Measure another property")]})
        with tempfile.TemporaryDirectory() as out, \
                mock.patch.object(SP, "regate", return_value=[]), \
                mock.patch.object(SP.Q, "sync"), mock.patch.object(SP.Q, "load", return_value=q), \
                mock.patch.object(SP, "candidates", return_value=[parent]), \
                mock.patch.object(SP, "mark_tried"), mock.patch.object(SP.Q, "save"), \
                mock.patch.object(SP.Q, "commit_push", return_value=True), \
                mock.patch.object(SP.G, "move_all", return_value=[]) as move, \
                mock.patch.object(SP.G, "move_derived", return_value=[]):
            self.assertEqual(SP.run("wt", str(root), out, ask=ask, decide_fn=lambda _: ([1.0, 0.0, 1.0, 1.0], None)), 0)
        self.assertEqual(len(seen), 1)
        self.assertIn("observed prior", seen[0])
        self.assertIn("Original objective", seen[0])
        if revise:
            self.assertEqual(len(q["items"]), 3)
            move.assert_not_called()
            return
        proposal = q["items"][-1]
        self.assertEqual(proposal["id"], "K4")
        self.assertNotIn("formulation_inputs", proposal)
        self.assertEqual(SP.resolve_formulation_inputs(proposal, q), q["items"][-2]["formulation_inputs"])
        move.assert_called_once()
        m = SP.resolve_formulation_inputs(proposal, q)
        self.assertEqual(m["prompt_sha256"], hashlib.sha256(seen[0].encode()).hexdigest())
        self.assertEqual(m["at_enqueue"], {"exposed_objective_matches": True, "history_without_event": [1], "unresolved_history": [0],
                                           "history_changed": [0], "new_history_items": [], "history_order_matches": True})
        self.assertEqual(m["history"][0]["event"]["ordinal"], 0)
        self.assertIsNone(m["history"][1]["event"])
        self.assertIn({"path": "new_medium/dynamic.qform", "commit": git("rev-parse", "HEAD"),
                       "blob": git("rev-parse", "HEAD:new_medium/dynamic.qform"), "view": "metadata-only"}, m["artifacts"])
        self.assertEqual(proposal["code"]["files"], ["worker/example.py"])
        q["items"][-2]["formulation_inputs"]["prompt_sha256"] = "tampered"
        self.assertIsNone(SP.resolve_formulation_inputs(proposal, q))

    def test_newer_outcomes_are_changes_even_if_old_event_resolves(self):
        import split as SP
        parent = {"id": "P1", "title": "Objective"}
        kid = {"id": "K1", "title": "Earlier outcome", "status": "open", "split_from": "P1",
               "runs": [{"result": "old"}]}
        m = SP.formulation_inputs(parent, [(kid["id"], *SP.outcome_observation(kid))], [], "prompt")
        kid["runs"].append({"result": "new"})
        new = {"id": "K2", "title": "New sibling", "status": "open", "split_from": "P1"}
        c = SP.formulation_snapshot_check(m, {"items": [parent, kid, new]})
        self.assertEqual(c["unresolved_history"], [])
        self.assertEqual(c["history_changed"], [0])
        self.assertEqual(c["new_history_items"], ["K2"])
        self.assertFalse(c["history_order_matches"])

    def test_non_utf8_path_is_losslessly_serializable(self):
        import json
        import split as SP
        parent = {"id": "P1", "title": "Objective"}
        path = os.fsdecode(b"raw-\xff.bin")
        m = SP.formulation_inputs(parent, [], [{"path": path, "artifact": {"commit": "c", "blob": "b"},
                                                   "view": "metadata-only"}], "prompt")
        restored = json.loads(json.dumps(m, ensure_ascii=False).encode("utf-8"))
        self.assertEqual(bytes.fromhex(restored["artifacts"][0]["path_bytes_hex"]), b"raw-\xff.bin")

    def test_unpinned_and_empty_observations(self):
        import split as SP
        parent = {"id": "P1", "title": "An objective"}
        m = SP.formulation_inputs(parent, [], [{"path": "worker/x.py"}], "prompt")
        self.assertEqual(m["artifacts"], [{"path": "worker/x.py", "commit": None, "blob": None, "view": "unpinned"}])
        self.assertEqual(SP.formulation_snapshot_check(m, {"items": [parent]}),
                         {"exposed_objective_matches": True, "history_without_event": [], "unresolved_history": [],
                          "history_changed": [], "new_history_items": [], "history_order_matches": True})


class NativeLoopIntegration(unittest.TestCase):
    """Compose all four draft mechanisms using exact Git objects, fixture decisions and queue transport."""
    def fixture(self, verdict="holds", missing=False, later_note=False):
        import json
        import split as SP
        root, git = OpenArtifactDiscovery.fixture(self)
        _, q, child, _, blobs = NativeResultFeedback.fixture(self, verdict=verdict)
        parent = q["items"][0]
        parent.update(title="Investigate new_medium/dynamic.qform", next="Investigate the recorded computation.", status="open",
                      kind="build", blocked_by=[], touches=["worker/example.py"], value="high")
        (root / "worker/test_example.py").write_text("import example\n")
        for path, raw in blobs.items():
            if missing and path.endswith("result.json"):
                continue
            p = root / path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        git("add", "."); git("commit", "-qm", "pinned evidence and source")
        git("update-ref", SP.E.RESULT_REF, git("rev-parse", "HEAD"))
        if later_note:
            child["runs"].append(dict(worker="audit", outcome="note", result="newer diagnosis"))
        return SP, q, parent, child, root, git, blobs

    def split_call(self, SP, q, parent, root, raw, after_ask=None, native_candidates=False):
        import contextlib
        import json
        import tempfile
        seen, gates = [], []
        def ask(prompt):
            seen.append(prompt)
            if after_ask:
                after_ask()
            return json.dumps({"subitems": raw})
        def decide(pairs):
            gates.append(pairs)
            return [.99, .01] + [.95] * (len(pairs) - 2), None
        with tempfile.TemporaryDirectory() as out, \
                (contextlib.nullcontext() if native_candidates else mock.patch.object(SP, "candidates", return_value=[parent])), \
                mock.patch.object(SP.Q, "sync"), mock.patch.object(SP.Q, "load", return_value=q), \
                mock.patch.object(SP.Q, "save"), mock.patch.object(SP.Q, "commit_push", return_value=True), \
                mock.patch("sys.stdout"):
            self.assertEqual(SP.run("fixture", str(root), out, ask=ask, decide_fn=decide), 0)
        self.assertEqual(len(seen), 1)
        return seen[0], gates

    def regate(self, SP, q, decide):
        with mock.patch.object(SP.Q, "sync"), mock.patch.object(SP.Q, "load", return_value=q), \
                mock.patch.object(SP.Q, "save"), mock.patch.object(SP.Q, "commit_push", return_value=True), \
                mock.patch("sys.stdout"):
            return SP.regate("fixture", decide, [])

    @staticmethod
    def linked():
        common = dict(test="worker/test_example.py", next="Implement the indicated operation with a concrete test.")
        return [dict(common, key="use", requires=["build"], title="Use the newly constructed mechanism",
                     files=["worker/example.py"], context=["worker/new_probe.py"]),
                dict(common, key="build", requires=[], title="Build the requested computation primitive",
                     files=["worker/new_probe.py"], new=["worker/new_probe.py"])]

    def test_observation_formulation_prerequisites_and_claim(self):
        import hashlib
        SP, q, parent, child, root, git, blobs = self.fixture()
        raw = self.linked()
        prompt, gates = self.split_call(SP, q, parent, root, raw)
        dep, producer = q["items"][-2:]
        self.assertEqual(len(gates), 1)
        self.assertEqual(len(gates[0]), 3)  # two controls and producer, not dependent
        self.assertEqual((dep["status"], producer["status"]), ("proposed", "open"))
        self.assertEqual(dep["requires_success"], [producer["id"]])
        self.assertEqual(dep["code"]["required_context"], ["worker/new_probe.py"])
        self.assertIn('holds data:{"new_observation":[2,4]}', prompt)
        self.assertIn("new_medium/dynamic.qform", prompt)
        m = SP.resolve_formulation_inputs(producer, q)
        self.assertEqual(m, SP.resolve_formulation_inputs(dep, q))
        self.assertTrue(m["at_enqueue"]["exposed_objective_matches"])
        self.assertEqual(m["at_enqueue"]["history_changed"], [])
        self.assertEqual(m["at_enqueue"]["unresolved_experiment_observations"], [])
        self.assertEqual(m["prompt_sha256"], SP.text_digest(prompt))
        h = m["history"][0]
        self.assertEqual(h["experiment"]["commit"], git("rev-parse", SP.E.RESULT_REF))
        self.assertEqual(h["experiment"]["result_sha256"],
                         hashlib.sha256(blobs["experiments/probe/1234/result.json"]).hexdigest())
        self.assertEqual(h["experiment"]["event"], h["event"])
        self.assertNotIn("data", h["experiment"])
        self.assertIn({"path": "new_medium/dynamic.qform", "commit": git("rev-parse", "HEAD"),
                       "blob": git("rev-parse", "HEAD:new_medium/dynamic.qform"), "view": "metadata-only"}, m["artifacts"])
        self.assertEqual(self.regate(SP, q, mock.Mock(side_effect=AssertionError("premature gate"))), [])
        SP.Q.event(producer, "worker-fixture", "claim", "open", "in progress", "claim")
        SP.Q.event(producer, "worker-fixture", "merged", "in progress", "done", "merged PR fixture")
        producer["status"] = "done"
        def stale_gate(_):
            producer["runs"][-1]["result"] = "changed after gate's read"
            return [.99, .01, .95], None
        self.assertEqual(self.regate(SP, q, stale_gate), [])
        self.assertEqual(dep["status"], "proposed")
        self.assertEqual(self.regate(SP, q, lambda _: ([.99, .01, .95], None)), [(dep["id"], "accept")])
        self.assertEqual([i["id"] for i in SP.Q.ready(q, SP.Q.now())], [dep["id"]])
        # review of #981 (2026-12-29): a later bookkeeping close of an already merged producer does not
        # undo the merge, so the accepted child stays ready; only an explicit rule failure revokes it
        SP.Q.event(producer, "drain-script-runfixture", "decide_done", "done", "done", "administrative closure")
        self.assertEqual([i["id"] for i in SP.Q.ready(q, SP.Q.now())], [dep["id"]])
        SP.Q.event(producer, "drain-script-runfixture", "decide_done", "done", "done", "closed by rule: not success")
        self.assertEqual(SP.Q.ready(q, SP.Q.now()), [])
        self.assertEqual(SP.resolve_formulation_inputs(producer, q), m)

    def test_next_native_formulation_consumes_new_paired_experiment_result(self):
        import json
        SP, q, parent, prior, root, git, blobs = self.fixture()
        (root / "experiments/existing.py").write_text("def run(): return {}\n")
        (root / "experiments/test_experiments.py").write_text("import unittest\n")
        git("add", "."); git("commit", "-qm", "experiment source context")
        raw = self.linked()
        raw[0].update(files=["experiments/next_probe.py"], new=["experiments/next_probe.py"],
                      test="experiments/test_experiments.py", experiment="next_probe")
        self.split_call(SP, q, parent, root, raw)
        dep, run, producer = q["items"][-3:]
        self.assertEqual([i["status"] for i in (dep, run, producer)], ["proposed", "proposed", "open"])
        def complete(item):
            SP.Q.event(item, "worker-fixture", "claim", "open", "in progress", "claim")
            SP.Q.event(item, "worker-fixture", "merged", "in progress", "done", "merged PR fixture")
            item["status"] = "done"
        complete(producer)
        self.assertEqual(self.regate(SP, q, lambda _: ([.99, .01, .95], None)), [(dep["id"], "accept")])
        self.assertEqual(self.regate(SP, q, mock.Mock(side_effect=AssertionError("no extra inference for paired gate"))),
                         [(run["id"], "accept")])
        self.assertEqual(run["blocked_by"], [dep["id"]])
        self.assertNotIn(parent, SP.candidates(q))
        complete(dep)
        # Simulate the existing experiment recorder, not execution of generated code.
        folder = "experiments/next_probe/5678"
        path = root / folder
        path.mkdir(parents=True)
        result = {"measured_feedback": 17}
        (path / "result.json").write_text(json.dumps(result))
        (path / "verdict.json").write_text(json.dumps({"name": "next_probe", "file": "experiments/next_probe.py",
                                                       "verdict": {"verdict": "holds", "why": "new fixture result"}}))
        git("add", "."); git("commit", "-qm", "fixture experiment observation")
        git("update-ref", SP.E.RESULT_REF, git("rev-parse", "HEAD"))
        SP.Q.event(run, "experiment-dispatch", "dispatch", "open", "scheduled", "dispatch fixture")
        SP.Q.event(run, "experiment-run5678", "verdict", "scheduled", "done",
                   f"experiment next_probe: holds: new fixture result (https://github.com/5kasgard/exagium/actions/runs/5678; router-runs {folder})")
        run["status"] = "done"
        self.assertIn(parent, SP.candidates(q))
        legacy = dict(title="Measure next property from the new result", files=["worker/example.py"],
                      test="worker/test_example.py", next="Investigate the next property using the recorded outcome.")
        second, gates = self.split_call(SP, q, parent, root, [legacy], native_candidates=True)
        self.assertIn('holds data:{"new_observation":[2,4]}', second)
        self.assertIn('holds data:{"measured_feedback":17}', second)
        self.assertEqual(len(gates), 1)
        self.assertEqual(q["items"][-1]["status"], "open")
        m = SP.resolve_formulation_inputs(q["items"][-1], q)
        shown = {h["item"]: h["experiment"]["run_id"] for h in m["history"] if "experiment" in h}
        self.assertEqual(shown, {prior["id"]: "1234", run["id"]: "5678"})
        self.assertEqual(m["at_enqueue"]["history_changed"], [])

    def test_older_experiment_identity_changes_while_latest_diagnostic_is_unchanged(self):
        SP, q, parent, child, root, git, _ = self.fixture(later_note=True)
        def mutate():
            child["runs"][0]["result"] = child["runs"][0]["result"].replace("a recorded verdict", "new verdict")
        prompt, _ = self.split_call(SP, q, parent, root, self.linked(), mutate)
        self.assertIn("newer diagnosis", prompt)
        self.assertNotIn("new_observation", prompt)
        m = SP.resolve_formulation_inputs(q["items"][-1], q)
        self.assertEqual(m["history"][0]["event"]["ordinal"], 1)
        self.assertEqual(m["history"][0]["experiment"]["event"]["ordinal"], 0)
        self.assertEqual(m["at_enqueue"]["unresolved_history"], [])
        self.assertEqual(m["at_enqueue"]["unresolved_experiment_observations"], [0])
        self.assertEqual(m["at_enqueue"]["history_changed"], [0])

    def test_observation_locator_scope_can_change_without_event_mutation(self):
        import copy
        for change in ("name", "duplicate owner"):
            with self.subTest(change=change):
                SP, q, parent, child, root, _, _ = self.fixture()
                def mutate():
                    if change == "name":
                        child["experiment"]["name"] = "other"
                    else:
                        duplicate = copy.deepcopy(child)
                        duplicate.update(id="K99", split_from="P99")
                        q["items"].append(duplicate)
                self.split_call(SP, q, parent, root, self.linked(), mutate)
                m = SP.resolve_formulation_inputs(q["items"][-1], q)
                h = m["history"][0]
                self.assertIsNotNone(SP.G.resolve_event(q, h["event"]))
                self.assertIsNone(SP.E.locator(q, h["experiment"]["event"]))
                self.assertEqual(m["at_enqueue"]["unresolved_history"], [])
                self.assertEqual(m["at_enqueue"]["unresolved_experiment_observations"], [0])
                self.assertEqual(m["at_enqueue"]["history_changed"], [0])

    def test_already_unresolved_locator_is_explicit_not_success(self):
        SP, q, parent, child, root, _, _ = self.fixture()
        child["experiment"]["name"] = "other"
        prompt, _ = self.split_call(SP, q, parent, root, self.linked())
        self.assertIn("unresolved", prompt)
        self.assertNotIn("data:{", prompt)
        m = SP.resolve_formulation_inputs(q["items"][-1], q)
        self.assertEqual(m["history"][0]["experiment"]["status"], "unresolved")
        self.assertEqual(m["at_enqueue"]["unresolved_experiment_observations"], [0])
        self.assertEqual(m["at_enqueue"]["history_changed"], [])
        child["experiment"]["name"] = "probe"
        restored = SP.formulation_snapshot_check(m, {"items": [parent, child]})
        self.assertEqual(restored["history_changed"], [0])
        self.assertEqual(restored["unresolved_experiment_observations"], [])

    def test_missing_and_invalid_experiment_context_is_not_success(self):
        for verdict, missing, expected in [("holds", True, "unavailable"), ("invalid", False, "recorded_invalid")]:
            with self.subTest(verdict=verdict, missing=missing):
                SP, q, parent, child, root, _, _ = self.fixture(verdict=verdict, missing=missing)
                prompt, gates = self.split_call(SP, q, parent, root, self.linked())
                self.assertIn(expected, prompt)
                self.assertNotIn("data:{", prompt)
                m = SP.resolve_formulation_inputs(q["items"][-1], q)
                self.assertEqual(m["history"][0]["experiment"]["status"], expected)
                self.assertEqual(m["at_enqueue"]["history_changed"], [])
                dep, producer = q["items"][-2:]
                self.assertEqual((dep["status"], producer["status"]), ("proposed", "open"))
                self.assertEqual(self.regate(SP, q, mock.Mock(side_effect=AssertionError("no success evidence"))), [])


class Lanes(unittest.TestCase):
    def test_every_state_has_a_lane(self):
        """No status may fall through to 'unknown': a new state must get a consumer before it can hold items."""
        for st in T.STATES:
            if st == "done":
                continue
            L = B.lanes({"items": [item("A", st, next="owner-only: repo-settings" if st == "waiting on the owner" else "x",
                                        runs=[{"at": "2026-11-24T00:00:00Z", "outcome": "park", "result": "superseded"}],
                                        **({"code": {"files": ["x"]}} if st == "escalated" else {}))]})
            self.assertNotIn("unknown", L["A"]["why"], st)
            if st != "review":   # review after 'park' cannot happen; EveryWaitingStateHasAnExit walks the outcomes that can
                self.assertNotEqual(L["A"]["lane"], "orphan", st)

    def test_a_goal_the_splitter_still_cuts_is_a_live_blocker(self):
        """K265 waits on K260, which is parked for a smaller split: the splitter can still achieve K260."""
        resplit = [{"at": "2026-12-16T00:00:00Z", "worker": "tier-x", "outcome": "resplit", "result": "parked for a smaller split"}]
        L = B.lanes({"items": [item("G", "parked", runs=resplit), item("A", "open", blocked_by=["G"]),
                               item("S", "parked", runs=resplit, split_from="G"), item("B", "open", blocked_by=["S"])]})
        self.assertEqual((L["A"]["lane"], L["B"]["lane"]), ("blocked", "orphan"))

    def test_orphans(self):
        q = {"items": [item("A", "waiting on the owner", next="unsure what to do"),
                       item("B", "parked", next=" "),
                       item("C", "open", blocked_by=["B"]),
                       item("D", "open", next="Owner, 2026-11-19: add to the queue only, no work yet.")]}
        L = B.lanes(q)
        self.assertEqual([L[k]["lane"] for k in "ABCD"], ["orphan", "orphan", "orphan", "owner-only"])
        text, _, orphans, _ = B.report(q)
        self.assertEqual(sorted(orphans), ["A", "B", "C"])
        self.assertTrue(text.splitlines()[3].lstrip().startswith("ORPHAN"))

    def test_open_without_a_job_is_claude_work_not_hidden(self):
        L = B.lanes({"items": [item("A", "open", kind="decision", split_tried="2026-11-24T00:00:00Z")]})
        self.assertEqual(L["A"]["lane"], "claude")

    def test_free_item_naming_files_without_a_spec_says_so(self):
        q = {"items": [item("A", "open", touches=["tasks/anomaly.py", "tasks/test_drift.py"]),
                       item("B", "open", touches=["tasks/"]),
                       item("C", "open", touches=["tasks/a.py"], needs="claude")]}
        L = B.lanes(q)
        self.assertEqual(L["A"]["why"], "no job spec, names only files: worker-sized with one?")
        self.assertNotIn("job spec", L["B"]["why"] + L["C"]["why"])
        self.assertTrue(B.report(q)[0].splitlines()[-1].endswith(": A"))

    def test_open_experiment_is_worker_work(self):
        L = B.lanes({"items": [item("A", "open", kind="test", experiment={"name": "queue_drift"}),
                               item("B", "open", kind="test", experiment={"name": "no_such_experiment"})]})
        self.assertEqual((L["A"]["lane"], L["A"]["why"]), ("worker", "experiment"))
        self.assertEqual(L["B"]["lane"], "claude")

    def test_stale_and_undated(self):
        import datetime as dt
        now = dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc)
        L = B.lanes({"items": [item("A", "open", kind="decision"), item("B", "open", kind="decision", filed_at=None)]}, now)
        self.assertTrue(L["A"]["stale"])            # 11 days in the claude lane, limit 7
        self.assertFalse(L["B"]["stale"])           # undated: counted apart in the report, not called fresh or stale
        self.assertIsNone(L["B"]["age_days"])


class EveryWaitingStateHasAnExit(unittest.TestCase):
    """2026-12-22: of 15 items in review or escalated, no automated part selected any, and the lanes called them all "review:
    the tier, then the Claude shift". This walks every outcome a machine can write that ends in one of those two states, for
    each kind of item, and asks the parts themselves who takes it."""
    KINDS = {"code": {"code": {"files": ["worker/x.py"]}}, "research": {"research": {"question": "Q?", "queries": ["a"]}},
             "doc": {"targets": [{"path": "README.md"}]}, "experiment": {"experiment": {"name": "x1"}, "split_from": "P"}}
    WRITES = {"code": ("pr", "pr_not_created", "guard_blocked", "failed", "lease_expired"),
              "research": ("pr", "pr_not_created", "unchanged", "no_claims", "failed", "lease_expired"),
              "doc": ("pr", "pr_not_created", "unchanged", "guard_blocked", "failed", "lease_expired"),
              "experiment": ("invalid", "lost")}
    # No way out yet, on purpose, and shown as orphans: none of these is on record up to 2026-12-22 (queue.json) except two doc
    # items refused on 2026-11-25, and no doc item has been filed since
    NONE_YET = {("code", "pr_not_created"), ("research", "pr_not_created"), ("research", "unchanged"), ("doc", "pr_not_created"),
                ("doc", "unchanged"), ("doc", "guard_blocked"), ("doc", "failed"), ("doc", "lease_expired")}

    def test_walk(self):
        now = dt.datetime(2026, 12, 22, tzinfo=dt.timezone.utc)
        known = set(T.WORKER) - {"merged", "budget", "retry", "outage"} | {o for f, o in T.TABLE if f == "scheduled" and T.TABLE[f, o] in ("escalated", "open")}
        self.assertLessEqual(known - {o for w in self.WRITES.values() for o in w}, {"decide_open"}, "a new outcome: say here which kind writes it")
        dead = set()
        for kind, outs in self.WRITES.items():
            for out in outs:
                st = T.next_status("scheduled" if kind == "experiment" else "in progress", out, T.MAX_FAILURES)
                self.assertIn(st, ("review", "escalated"), (kind, out))
                i = item("A", st, runs=[{"at": "2026-12-20T00:00:00Z", "worker": "experiment-run1" if kind == "experiment" else "worker-1",
                                         "outcome": out, "result": "x", "where": "https://github.com/o/r/pull/7"}], **self.KINDS[kind])
                L = B.lanes({"items": [item("P", "open"), i]}, now)["A"]
                if L["lane"] == "orphan":
                    dead.add((kind, out))
        self.assertEqual(dead, self.NONE_YET)


class Wake(unittest.TestCase):
    """Deferred items (owner 2026-12-03: parking must not become forgetting)."""
    import datetime as _dt
    NOW = _dt.datetime(2026, 12, 10, tzinfo=_dt.timezone.utc)
    PARK = [{"at": "2026-12-03T00:00:00Z", "outcome": "filed", "from": None, "to": "parked", "result": "deferred"}]

    def d(self, i, **k):
        return item(i, "parked", parked_reason="deferred-until: x", runs=self.PARK, **k)

    def test_unwatched_deferred_items_are_orphans(self):
        q = {"items": [self.d("A"), self.d("B", wake=[{"nope": 1}]), self.d("C", wake=[{"item": "ZZ", "status": ["done"]}]),
                       self.d("D", wake=[{"filed": "("}]), self.d("E", wake=[{"after": "soon"}]),
                       self.d("F", wake=[{"item": "G", "status": ["finished"]}]), item("G", "open")]}
        L = B.lanes(q, self.NOW)
        self.assertEqual([L[k]["lane"] for k in "ABCDEF"], ["orphan"] * 6)

    def test_plain_parked_items_are_unchanged(self):
        L = B.lanes({"items": [item("A", "parked", parked_reason="piece-superseded: by B",
                                    runs=[{"at": "2026-12-01T00:00:00Z", "outcome": "park", "result": "superseded"}])]}, self.NOW)
        self.assertEqual(L["A"]["lane"], "parked")

    def test_item_status_wakes(self):
        w = [{"item": "G", "status": ["open", "done"]}]
        L = B.lanes({"items": [self.d("A", wake=w), item("G", "blocked", blocked_by=["H"]), item("H", "open")]}, self.NOW)
        self.assertEqual((L["A"]["lane"], L["A"]["stale"]), ("parked", False))
        L = B.lanes({"items": [self.d("A", wake=w), item("G", "done")]}, self.NOW)
        self.assertEqual((L["A"]["lane"], L["A"]["stale"]), ("wake", True))
        self.assertIn("G is done", L["A"]["why"])

    def test_filed_wakes_only_on_items_filed_after_parking(self):
        w = [{"filed": "approval gate"}]
        old = item("O", "open", title="An approval gate for agents", filed_at="2026-12-01T00:00:00Z")
        L = B.lanes({"items": [self.d("A", wake=w), old]}, self.NOW)
        self.assertEqual(L["A"]["lane"], "parked")     # filed before A was parked: not news
        new = item("N", "open", title="Build an APPROVAL GATE in forge-agent", filed_at="2026-12-05T00:00:00Z")
        L = B.lanes({"items": [self.d("A", wake=w), old, new]}, self.NOW)
        self.assertEqual((L["A"]["lane"], L["A"]["why"]), ("wake", "N filed matching /approval gate/"))
        undated = item("U", "parked", parked_reason="deferred-until: x", filed_at=None, wake=w)
        self.assertEqual(B.lanes({"items": [undated, new]}, self.NOW)["U"]["lane"], "orphan")   # no park date: cannot judge

    def test_review_date_is_the_backstop(self):
        L = B.lanes({"items": [self.d("A", wake=[{"after": "2026-12-31"}])]}, self.NOW)
        self.assertEqual(L["A"]["lane"], "parked")
        L = B.lanes({"items": [self.d("A", wake=[{"after": "2026-12-09"}])]}, self.NOW)
        self.assertEqual(L["A"]["lane"], "wake")

    def test_report_flags_wake_and_main_exits_nonzero(self):
        import json, tempfile
        q = {"items": [self.d("A", wake=[{"after": "2026-12-09"}])]}
        text, L, orphans, stale = B.report(q, self.NOW)
        self.assertEqual(stale, ["A"])
        self.assertTrue(any(l.lstrip().startswith("WAKE") for l in text.splitlines()))
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:   # main() uses the real clock: a past date
            json.dump({"items": [self.d("A", wake=[{"after": "2026-01-01"}])]}, f)
        try:
            self.assertEqual(B.main([f.name]), 1)
        finally:
            os.unlink(f.name)

    def test_zoneless_times_do_not_crash(self):
        """Review 47094427367 (nemotron): an 'after' or filed time with no zone raised TypeError against aware times."""
        q = {"items": [self.d("A", wake=[{"after": "2026-12-09T00:00:00"}]),
                       self.d("B", wake=[{"filed": "gate"}]),
                       item("N", "open", title="gate", filed_at="2026-12-05T00:00:00")]}
        L = B.lanes(q, self.NOW)
        self.assertEqual((L["A"]["lane"], L["B"]["lane"]), ("wake", "wake"))


class LongSpecs(unittest.TestCase):
    def test_spec_past_the_reviewer_window_is_named(self):
        L = {"A": {"lane": "worker", "why": "code"}, "B": {"lane": "worker", "why": "code"},
             "C": {"lane": "claude", "why": "x"}, "D": {"lane": "worker", "why": "experiment"}}
        q = {"items": [{"id": "A", "next": "x" * 1501}, {"id": "B", "next": "x" * 1400 + " PREVIOUS ATTEMPT REJECTED: " + "y" * 900},
                       {"id": "C", "next": "x" * 3000}, {"id": "D", "next": "x" * 3000}]}
        self.assertEqual(B.long_specs(q, L), ["A"])


class RunItems(unittest.TestCase):
    def test_run_items_say_what_they_touch(self):
        """K71 was born with touches []; render.py refused opening it and the splitter crashed on every run (2026-11-25)."""
        import generate as G
        self.assertEqual(G.run_touches("packet_pilot"), "router-runs:experiments/packet_pilot/")
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "split.py")).read()
        self.assertNotIn('"touches": []', src)


class AimScore(unittest.TestCase):
    """P42 step 1a: a per-kind score that refuses to guess when a kind cannot be scored, and rewards headroom
    while penalising card cost."""

    def base(self, **k):
        return dict({"headroom": 0.5, "evaluable": 0.5, "clean": 0.5, "record": 1, "card_cost": 1.0}, **k)

    def test_no_headroom_scores_none(self):
        self.assertIsNone(A.score(self.base(headroom=None)))
        self.assertIsNone(A.score(self.base(evaluable=None)))    # evaluable None is unscored too, not guessed

    def test_higher_headroom_scores_higher(self):
        self.assertGreater(A.score(self.base(headroom=0.9)), A.score(self.base(headroom=0.3)))

    def test_higher_card_cost_scores_lower(self):
        self.assertLess(A.score(self.base(card_cost=4)), A.score(self.base(card_cost=1)))


from test_context_econ import TestShiftBrief, TestCloseout, TestSessionMetrics, CloseoutAddNote  # noqa: E402, F401


if __name__ == "__main__":
    unittest.main()


class Drain(unittest.TestCase):
    """S1-F014 (2026-12-12): machine-parked items settled by rule, no model; anything a person or Claude parked, owner
    rulings, wake conditions and blockers of live items stay parked (independent review 2026-12-12)."""
    def q(self):
        def it(id, st, runs=(), **k):
            return dict({"id": id, "status": st, "title": id, "next": "x", "runs": list(runs)}, **k)
        tier = lambda out, res: {"worker": "tier-claude-haiku-5-5", "outcome": out, "result": res}
        return {"items": [
            it("P1", "open"), it("P2", "done"),
            it("K1", "parked", [tier("resplit", "tier: failed after its retry, parked for a smaller split; last: too big")], split_from="P1"),
            it("K2", "parked", [tier("resplit", "parked for a smaller split")], split_from="P2"),
            it("K3", "parked", [{"worker": "generator", "outcome": "reject", "result": "decision model p=0.27"}], origin="generated"),
            it("Q1", "parked", [], next="Parked 2026-11-18 (owner: build order first)"),
            it("Q2", "parked", [tier("resplit", "x")], split_from="P1", parked_reason="owner-hold"),
            it("K4", "parked", [tier("resplit", "parked for a smaller split")], split_from="P1"),
            it("K5", "parked", [tier("park", "no live effect")]),
            it("K6", "parked", [tier("resplit", "x")], split_from="GONE"),
            it("K7", "open", [tier("resplit", "x")], split_from="P1"),
            it("K8", "parked", [{"worker": "claude-shift", "outcome": "resplit", "result": "Re-cut under Q75 if an arm64 runner exists"}], split_from="P1"),
            it("K9", "parked", [tier("resplit", "parked for a smaller split")], split_from="P1"),
            it("K10", "open", blocked_by=["K9"]),
            # 2026-12-26: a spec that names owner rulings as its subject is no ruling (K492); a ruling's head still is
            it("K11", "parked", [tier("resplit", "parked for a smaller split")], split_from="P1",
               next="decide from the record: a wake condition or owner ruling gives 'deferred'"),
            it("K12", "parked", [tier("resplit", "parked for a smaller split")], split_from="P1",
               next="Owner ruling (2026-12-20): keep until the arm64 runner exists")]}

    def test_rules(self):
        import drain as D
        closes = dict(D.plan(self.q(), wake=lambda i: i["id"] == "K4"))
        self.assertEqual(set(closes), {"K1", "K2", "K3", "K11"})   # failed children (live and done parent), a gate reject
        self.assertIn("parent live", closes["K1"])
        self.assertIn("too big", closes["K1"])                   # the failure stays on the closed item's own record
        self.assertIn("parent done", closes["K2"])
        # owner wording, owner parked_reason, a wake condition, no rule, no parent, not parked, a Claude-shift ruling,
        # and K9, which the live K10 is blocked by
        for kept in ("Q1", "Q2", "K4", "K5", "K6", "K7", "K8", "K9", "K12"):
            self.assertNotIn(kept, closes)

    def test_what_pr_sync_sends_to_a_smaller_split_closes_too(self):
        """A separate review (2026-12-24): drain did not know pr_sync as a machine, so an item that pr_sync parked for a smaller
        split was never closed, and its sibling waited on it for ever. Since GPT's review of #739 pr_sync no longer moves a closed
        PR in review at all; a resplit it wrote while it did (main, 12-23 20:44Z on) still closes with its sibling."""
        import drain as D
        import pr_sync as PS
        k = {"id": "K1", "status": "review", "title": "K1", "next": "x", "split_from": "P1", "code": {"files": ["worker/x.py"]}, "runs": [
            {"worker": "tier-claude-haiku-5-5-run1", "outcome": "redo"}, {"worker": "worker-run2", "outcome": "pr", "where": "https://github.com/o/r/pull/9"}]}
        for who in ("github-actions[bot]", "a-person", None):
            self.assertIsNone(PS.decide(k, {"number": 9, "state": "closed", "merged": False, "closed_by": who}), who)
        k["status"] = T.next_status("review", "resplit")
        k["runs"].append({"worker": "pr-sync-run7", "outcome": "resplit", "result": "PR #9 was closed by the tier after its retry"})
        q = {"items": [item("P1", "open"), k, item("K2", "open", split_from="P1", blocked_by=["K1"])]}
        self.assertEqual([i for i, _ in D.plan(q)], ["K1", "K2"])   # the parent's next split cuts a new pair

    def test_orphan_sibling_closes_with_its_failed_blocker(self):
        """2026-12-17: drain kept a failed sub-item while its unstarted sibling waited on it, so the sibling could never
        start and each re-split of the parent cut a new pair (orphans 6 -> 15 in a day). Both now close together; a
        waiter that is started, from another split, or also blocked by a live item still keeps the blocker parked."""
        import drain as D
        tier = {"worker": "tier-claude-haiku-5-5", "outcome": "resplit", "result": "tier: failed after its retry, parked for a smaller split"}
        def it(id, st, runs=(), **k):
            return dict({"id": id, "status": st, "title": id, "next": "x", "runs": list(runs)}, **k)
        q = {"items": [
            it("P1", "open"), it("L1", "in progress"),
            it("A", "parked", [tier], split_from="P1"), it("A2", "open", blocked_by=["A"], split_from="P1"),
            it("B", "parked", [tier], split_from="P1"), it("B2", "open", blocked_by=["B", "L1"], split_from="P1"),
            it("C", "parked", [tier], split_from="P1"), it("C2", "open", blocked_by=["C"], split_from="P9"),
            it("D", "parked", [tier], split_from="P1"), it("D2", "in progress", blocked_by=["D"], split_from="P1"),
            it("E", "parked", [tier], split_from="P1"), it("E2", "open", blocked_by=["E"], split_from="P1"),
            it("E3", "open", blocked_by=["E"], split_from="P1")]}
        closes = dict(D.plan(q))
        self.assertEqual(set(closes), {"A", "A2", "E", "E2", "E3"})
        self.assertIn("waited on A", closes["A2"])

    def test_orphan_chain_closes_with_its_failed_blocker(self):
        """2026-12-18: the pair rule kept the shape of P40's split (K264 failed; K266 waits on K264, K262 on K266,
        K263 on K262 and K264), because K263's blocker K262 was live, so four items sat orphaned for two days. The
        whole unstarted chain now closes with the failed item; a chain member blocked by a live item outside the
        chain, or a started member, keeps everything."""
        import drain as D
        tier = {"worker": "tier-claude-haiku-5-5", "outcome": "resplit", "result": "tier: failed after its retry, parked for a smaller split"}
        def it(id, st, runs=(), **k):
            return dict({"id": id, "status": st, "title": id, "next": "x", "runs": list(runs)}, **k)
        def chain(pre, live=None, started=False):
            return [it(pre + "64", "parked", [tier], split_from="P40"),
                    it(pre + "66", "open", blocked_by=[pre + "64"], split_from="P40"),
                    it(pre + "62", "in progress" if started else "open", blocked_by=[pre + "66"] + ([live] if live else []), split_from="P40"),
                    it(pre + "63", "open", blocked_by=[pre + "62", pre + "64"], split_from="P40")]
        q = {"items": [it("P40", "open"), it("L1", "in progress")] + chain("K") + chain("M", live="L1") + chain("S", started=True)}
        closes = dict(D.plan(q))
        self.assertEqual(set(closes), {"K64", "K66", "K62", "K63"})
        self.assertIn("waited on K64", closes["K63"])
        self.assertTrue(closes["K64"].startswith("closed by rule: failed sub-item of P40"))

    def test_closes_go_through_the_table(self):
        import transitions as T
        self.assertEqual(T.next_status("parked", "decide_done"), "done")

    NOW = dt.datetime(2026, 12, 22, 14, tzinfo=dt.timezone.utc)
    GOAL = {"id": "P1", "status": "open", "title": "goal", "next": "x", "runs": []}

    def run_item(self, id, st="escalated", out="invalid", who="experiment-run5", split_from="P1", at="2026-12-19T00:00:00Z",
                 text="experiment x1: invalid: not implemented", more=(), **k):
        return dict({"id": id, "status": st, "title": id, "next": "x", "experiment": {"name": "x1"}, "split_from": split_from,
                     "runs": [*more, {"at": at, "worker": who, "outcome": out, "result": text}]}, **k)

    def moves(self, items, state="same", now=None):
        import drain as D
        groups = D.plan_runs({"items": items}, state if callable(state) else (lambda i: state), now or self.NOW)
        for g in groups:
            for m in g:
                T.next_status(m[1], m[2])   # raises if the table does not have it
        return {m[0]: m[1:] for g in groups for m in g}

    def test_a_run_without_a_verdict_is_run_again_or_closed(self):
        """2026-12-22: 7 such runs had waited 3 to 12 days and kept five goals from being cut again."""
        R = self.run_item
        items = [self.GOAL, R("CHG"), R("SAME"), R("GONE"), R("UNK"), R("TOP", split_from=None), R("MAN", who="claude-shift"),
                 R("NOTED", more=()), R("HELD"), R("USER", st="in progress", blocked_by=["HELD"]), R("PAIR"), R("NEXT", st="open", blocked_by=["PAIR"])]
        items[7]["runs"].append({"at": "2026-12-20T00:00:00Z", "worker": "claude-chat", "outcome": "note", "result": "see P1"})   # a note moves nothing
        moves = self.moves(items, lambda i: {"CHG": "changed", "UNK": None, "GONE": "missing"}.get(i["id"], "same"))
        self.assertEqual(set(moves), {"CHG", "SAME", "GONE", "NOTED", "PAIR", "NEXT"})
        self.assertEqual(moves["CHG"][:2], ("escalated", "redo"))
        self.assertEqual(moves["SAME"][:2], ("escalated", "decide_done"))
        self.assertIn("failed sub-item of P1 (parent live); last: experiment x1: invalid: not implemented", moves["SAME"][2])
        self.assertEqual(moves["NEXT"][:2], ("open", "decide_done"))

    def test_a_lost_run_gets_one_more_try_a_day_later(self):
        """Review 2026-12-22: two failed starts escalate a run that never ran; that says nothing about the experiment."""
        lost = dict(out="lost", who="expiry", text="no experiment result within 8 h")
        self.assertEqual(self.moves([self.GOAL, self.run_item("L", at="2026-12-22T13:00:00Z", **lost)]), {})        # an hour ago: not yet
        self.assertEqual(self.moves([self.GOAL, self.run_item("L", **lost)])["L"][:2], ("escalated", "redo"))
        self.assertEqual(self.moves([self.run_item("L", split_from=None, **lost)])["L"][:2], ("escalated", "redo"))  # also with no goal
        again = lambda why: [{"at": "2026-12-17T00:00:00Z", "worker": "drain-script-run1", "outcome": "redo", "result": why}]
        self.assertEqual(self.moves([self.GOAL, self.run_item("L", more=again("run again once, a day later: x"), **lost)])["L"][:2], ("escalated", "decide_done"))   # lost again
        # review 2026-12-23: any earlier redo of the drain counted as that one try, so a run it had started again for its data or its code was closed when it got lost
        for why in ("run again, 7 days later: its data are still being collected; last: x", "run again: experiments/x1.py or run_one.py changed on main since; last: x"):
            self.assertEqual(self.moves([self.GOAL, self.run_item("L", more=again(why), **lost)])["L"][:2], ("escalated", "redo"), why)

    def test_a_late_verdict_settles_its_run(self):
        import drain as D, split
        late = lambda v: self.run_item("V", out="late_result", text=f"late, after the item left scheduled: experiment x1: {v}: 3 of 4 (u)")
        for v in ("holds", "fails"):
            self.assertIn("own verdict", self.moves([self.GOAL, late(v)], "changed")["V"][2])
        self.assertIn("failed sub-item", self.moves([self.GOAL, late("invalid")])["V"][2])
        q = {"items": [self.GOAL, late("holds")]}
        with mock.patch.object(D.Q, "sync"), mock.patch.object(D.Q, "load", return_value=q), mock.patch.object(D.Q, "save"), \
                mock.patch.object(D.Q, "commit_push", return_value=True):
            plan = lambda q: D.plan_runs(q, lambda i: "same", self.NOW)
            D.apply("wt", plan(q), plan)
        self.assertEqual((q["items"][1]["status"], split.evidence(self.GOAL, q)[0]), ("done", ["V"]))   # a verified result, not a clean-up

    def test_a_run_whose_goal_is_done_is_closed_not_started_again(self):
        """Review 2026-12-22: redo sent it to open, where the dispatcher refuses a closed goal's run: stuck for good."""
        done = dict(self.GOAL, status="done")
        self.assertIn("parent done", self.moves([done, self.run_item("A")], "changed")["A"][2])
        code = {"id": "C1", "status": "done", "title": "c", "next": "x", "split_from": "P1", "runs": [{"at": "2026-12-09T00:00:00Z", "result": "PR merged"}]}
        openrun = self.run_item("R1", st="open", out="accept", who="generator-gate", blocked_by=["C1"])
        self.assertIn("its goal P1 is done", self.moves([done, code, openrun], "same")["R1"][2])
        L = B.lanes({"items": [done, code, dict(openrun, experiment={"name": "queue_drift"})]}, self.NOW)
        self.assertEqual((L["R1"]["lane"], L["R1"]["why"]), ("review", "drain: its goal P1 is done"))
        L = B.lanes({"items": [dict(done, status="parked"), code, dict(openrun, experiment={"name": "queue_drift"})]}, self.NOW)
        self.assertEqual(L["R1"]["lane"], "orphan")   # a parked goal may be reopened: nothing closes its run
        # joint review 2026-12-22: a run that never waited for a code item cannot start either; the lanes called it settled, drain did not take it
        free = self.run_item("R2", st="open", out="accept", who="generator-gate", blocked_by=[], experiment={"name": "queue_drift"})
        self.assertIn("its goal P1 is done", self.moves([done, free], "same")["R2"][2])
        self.assertEqual(B.lanes({"items": [done, free]}, self.NOW)["R2"]["lane"], "review")
        self.assertEqual(self.moves([self.GOAL, free], "missing"), {})
        mine = self.run_item("R3", st="open", out="decide_open", who="owner", blocked_by=[], experiment={"name": "queue_drift"})
        self.assertEqual(self.moves([done, mine], "same"), {})   # a person reopened it: left alone, and shown
        self.assertEqual(B.lanes({"items": [done, mine]}, self.NOW)["R3"]["lane"], "orphan")

    def test_a_run_whose_goal_is_parked_is_not_reopened(self):
        """Joint review 2026-12-22: its code changed, so it went back to open, where the dispatcher refuses it: stuck for good."""
        parked = dict(self.GOAL, status="parked", runs=[{"at": "2026-12-18T00:00:00Z", "worker": "claude-shift", "outcome": "park", "result": "ruling"}])
        self.assertEqual(self.moves([parked, self.run_item("A")], "changed"), {})
        lost = self.run_item("L", out="lost", who="expiry", text="no experiment result within 8 h")
        self.assertEqual(self.moves([parked, lost])["L"][:2], ("escalated", "decide_done"))

    def test_a_run_whose_file_never_landed_is_closed_after_a_day(self):
        """K196: its code item was superseded by another PR on 2026-12-09, so its file never existed; it kept P34 busy."""
        def q(at, st="done", who="generator-gate", **k):
            return [self.GOAL, {"id": "C0", "status": "done", "title": "c", "next": "x", "split_from": "P1", "runs": [{"at": "2026-12-01T00:00:00Z", "result": "first"}]},
                    {"id": "C1", "status": st, "title": "c", "next": "x", "split_from": "P1", "runs": [{"at": at, "result": "Superseded by PR #438"}]},
                    self.run_item("R1", **{**dict(st="open", out="accept", who=who, blocked_by=["C0", "C1"]), **k})]
        old = "2026-12-09T00:00:00Z"
        got = self.moves(q(old), "missing")
        self.assertEqual({k: v[:2] for k, v in got.items()}, {"R1": ("open", "decide_done")})
        self.assertIn("Superseded by PR #438", got["R1"][2])
        self.assertEqual(self.moves(q("2026-12-22T13:00:00Z"), "missing"), {})   # one landed an hour ago: this checkout of main may not have it yet
        self.assertEqual(self.moves(q(old, "open"), "missing"), {})              # its code is still to be written
        self.assertEqual(self.moves(q(old, blocked_by=[]), "missing"), {})       # filed by hand before its file exists: nobody has closed anything
        self.assertEqual(self.moves(q(old, who="owner", out="decide_open"), "missing"), {})   # a person reopened it: theirs to settle
        for state in ("same", "changed", None):
            self.assertEqual(self.moves(q(old), state), {})   # the file is there: the dispatcher starts it

    def test_code_state_asks_github_for_both_files_since_the_start(self):
        import drain as D
        start = [{"at": "2026-12-18T23:00:00Z", "worker": "experiment-dispatch", "outcome": "dispatch", "result": "started"}]
        it, calls = self.run_item("R1", more=start), []
        def gh(answers, rc=0):
            def f(cmd, **k):
                calls.append(cmd)
                return subprocess.CompletedProcess(cmd, rc, stdout=answers.pop(0) if answers else "", stderr="")
            return f
        with mock.patch.object(D.os.path, "isfile", return_value=True):
            for answers, rc, want in ((["0", "0"], 0, "same"), (["1"], 0, "changed"), (["0", "1"], 0, "changed"), ([], 0, None), (["oops"], 0, None), (["0", "0"], 1, None)):
                with mock.patch.object(D.subprocess, "run", gh(answers, rc)):
                    self.assertEqual(D.code_state(it, "o/r"), want)
            for want in ("path=experiments/x1.py", "since=2026-12-18T23:00:00Z", "sha=main", "repos/o/r/commits"):   # a fix can land while the run is going
                self.assertIn(want, calls[0])
            self.assertIn("path=experiments/run_one.py", calls[1])
            self.assertIsNone(D.code_state(self.run_item("R1", experiment={"name": "../x"}), "o/r"))
        self.assertEqual(D.code_state(self.run_item("R1", experiment={"name": "no_such_experiment"}), "o/r"), "missing")

    def test_a_group_moves_whole_or_not_at_all(self):
        import drain as D
        q = {"items": [self.run_item("R1"), self.run_item("R2"), self.run_item("R3", st="scheduled"), self.run_item("W", st="open")]}
        groups = [[("R1", "escalated", "redo", "again")], [("R2", "escalated", "decide_done", "closed by rule: x")],
                  [("R3", "escalated", "decide_done", "closed by rule: x"), ("W", "open", "decide_done", "closed by rule: waited on R3")]]
        with mock.patch.object(D.Q, "sync"), mock.patch.object(D.Q, "load", return_value=q), mock.patch.object(D.Q, "save"), \
                mock.patch.object(D.Q, "commit_push", return_value=True):
            self.assertEqual(D.apply("wt", groups, lambda q: groups), 2)
        self.assertEqual([i["status"] for i in q["items"]], ["open", "done", "scheduled", "open"])
        self.assertTrue(q["items"][1]["runs"][-1]["worker"].startswith("drain-script"))   # split.outcome_line reads this as "failed, closed"

    def test_what_changed_since_the_plan_leaves_its_group_alone(self):
        """GPT's review of #696 (2026-12-23): K2 began to wait on K1 after the plan; K1's status was the same, so K1 was closed and K2 let
        loose. A status shows none of these changes; the plan made again on the fresh queue shows them all."""
        import contextlib, copy, io
        import drain as D
        tier = {"at": "2026-12-19T00:00:00Z", "worker": "tier-x", "outcome": "resplit", "result": "parked for a smaller split"}
        it = lambda id, st, runs=(), **k: dict({"id": id, "status": st, "title": id, "next": "x", "runs": list(runs)}, **k)
        base = {"items": [dict(self.GOAL), it("P2", "open"), self.run_item("K1"), it("K9", "parked", [tier], split_from="P1"), it("W9", "open", split_from="P1", blocked_by=["K9"])]}
        at = lambda q, id: next(i for i in q["items"] if i["id"] == id)
        def late(q): at(q, "K1")["runs"].append(dict(self.run_item("x", out="late_result", text="late, after the item left scheduled: experiment x1: holds: 3 of 4 (u)")["runs"][0]))
        def fixed(q): at(q, "K1")["runs"][-1]["result"] = "experiment x1: invalid: another reason"
        cases = {"nothing": (lambda q: None, ["done", "done", "done"]),
                 "another split's item waits on the run": (lambda q: q["items"].append(it("K2", "open", split_from="P2", blocked_by=["K1"])), ["escalated", "done", "done"]),
                 "its verdict came in late": (late, ["escalated", "done", "done"]), "its last word changed": (fixed, ["escalated", "done", "done"]),
                 "a person wrote to it": (lambda q: at(q, "K1")["runs"].append({"at": "2026-12-20T00:00:00Z", "worker": "owner", "outcome": "decide_open", "result": "mine"}), ["escalated", "done", "done"]),
                 "the owner keeps it": (lambda q: at(q, "K9").update(parked_reason="owner: keep"), ["done", "parked", "open"]),
                 "it got a wake date": (lambda q: at(q, "K9").update(wake=[{"after": "2027-06-01"}]), ["done", "parked", "open"]),
                 "its goal was closed": (lambda q: at(q, "P1").update(status="done"), ["escalated", "parked", "done"]),   # their reasons name the goal's state; W9 can start neither way
                 "an item was filed elsewhere": (lambda q: q["items"].append(it("N1", "open")), ["done", "done", "done"])}
        for name, (change, want) in cases.items():
            q1, q2, asked = copy.deepcopy(base), copy.deepcopy(base), []
            change(q2)
            with mock.patch.object(D.Q, "sync"), mock.patch.object(D.Q, "load", side_effect=[q1, q2]), mock.patch.object(D.Q, "save"), \
                    mock.patch.object(D.Q, "commit_push", return_value=True), mock.patch.object(D.Q, "now", return_value=self.NOW), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(D.main(["wt", "--apply"], state=lambda i: asked.append(i["id"]) or "same"), 0)
            self.assertEqual([at(q2, k)["status"] for k in ("K1", "K9", "W9")], want, name)
            if name in ("nothing", "an item was filed elsewhere"):
                self.assertEqual(asked, ["K1"], name)   # GitHub is not asked again between the fetch and the push

    def test_a_run_that_waits_for_data_runs_again_each_week(self):
        """GPT's review of #715 (2026-12-23): "not enough cases yet" is no failure, and nothing came back to look again. K411 is the same case."""
        import drain as D
        wait = lambda at="2026-12-10T00:00:00Z", n=1, **k: self.run_item("W", at=at, text="experiment x1: invalid: pending: 12 of 100 (u)", more=[
            {"at": f"2026-09-{d + 1:02}T00:00:00Z", "worker": "experiment-run1", "outcome": "invalid", "result": "experiment x1: invalid: pending: 1 of 100 (u)"} for d in range(n - 1)], **k)
        self.assertEqual(self.moves([self.GOAL, wait()])["W"][:2], ("escalated", "redo"))
        self.assertEqual(self.moves([wait(split_from=None)])["W"][:2], ("escalated", "redo"))   # also with no goal to cut again
        self.assertEqual(self.moves([self.GOAL, wait(at="2026-12-16T00:00:00Z")]), {})            # six days: not yet, and not closed
        for at in ("2026-12-22T00:00:00Z", "2026-12-16T00:00:00Z"):   # the report knows from the first day, and nothing is late on the sixth
            L = B.lanes({"items": [self.GOAL, wait(at=at)]}, self.NOW)["W"]
            self.assertEqual((L["lane"], L["stale"], L["why"]), ("blocked", False, "waits for data; worker/drain.py starts it again every 7 days"))
        # review 2026-12-23: it held its goal busy, for up to 12 weeks (P38 behind K398)
        import split as S
        goal = dict(self.GOAL, kind="build")
        self.assertEqual([[p["id"] for p in S.candidates({"items": [goal, k]})] for k in (wait(), wait(n=D.WAITS + 1), self.run_item("N"))], [["P1"], [], []])   # the others are the drain's to settle first
        self.assertEqual(self.moves([self.GOAL, wait(n=D.WAITS)])["W"][1], "redo")
        self.assertEqual(self.moves([self.GOAL, wait(n=D.WAITS + 1)])["W"][1], "decide_done")     # waited long enough: the reason goes to the goal's next split
        self.assertEqual(self.moves([dict(self.GOAL, status="done"), wait()])["W"][1], "decide_done")
        self.assertEqual(self.moves([self.GOAL, self.run_item("N", text="experiment x1: invalid: the cases are pending: no")])["N"][1], "decide_done")   # only the rule's first word counts

    def test_main_applies_both_plans(self):
        import contextlib, io
        import drain as D
        tier = {"at": "2026-12-19T00:00:00Z", "worker": "tier-x", "outcome": "resplit", "result": "parked for a smaller split"}
        def q():
            it = lambda id, st, runs=(), **k: dict({"id": id, "status": st, "title": id, "next": "x", "runs": list(runs)}, **k)
            return {"items": [dict(self.GOAL), it("K1", "parked", [tier], split_from="P1"), it("K2", "open", blocked_by=["K1"], split_from="P1"), self.run_item("R1")]}
        for args, start, want in (([], q(), ["open", "parked", "open", "escalated"]), (["--apply"], q(), ["open", "done", "done", "done"]),
                                  (["--apply"], {"items": [dict(self.GOAL), self.run_item("R1")]}, ["open", "done"])):
            with mock.patch.object(D.Q, "sync"), mock.patch.object(D.Q, "load", return_value=start), mock.patch.object(D.Q, "save"), \
                    mock.patch.object(D.Q, "commit_push", return_value=True), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(D.main(["wt", *args], state=lambda i: "same"), 0)
            self.assertEqual([i["status"] for i in start["items"]], want)

    def test_runs_isolated_with_nothing_to_close(self):
        """Run as CI does (python3 -I, which implies -P): it must import its siblings and, with nothing to close, write nothing."""
        import json, subprocess, tempfile
        here = os.path.dirname(os.path.abspath(__file__))
        with tempfile.TemporaryDirectory() as wt:
            os.makedirs(os.path.join(wt, "audit/2026-11-17"))
            json.dump({"items": [{"id": "P1", "status": "open", "title": "x", "next": "x", "runs": []}]},
                      open(os.path.join(wt, "audit/2026-11-17/queue.json"), "w"))
            r = subprocess.run([sys.executable, "-I", os.path.join(here, "drain.py"), wt, "--apply"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-600:])
            self.assertEqual(json.loads(r.stdout)["closes"], 0)


class NativeOwnerFeedback(unittest.TestCase):
    """Real P13 recorded data, disposable Git checkout and fixture decisions."""

    def fixture(self, missing=False):
        import copy, hashlib, json, pathlib, shutil, subprocess, tempfile
        import split as SP
        root_src = pathlib.Path(__file__).resolve().parents[1]
        source = root_src / "experiments/native_observation_replan"
        d = json.loads((source / "recorded.json").read_bytes())
        q = copy.deepcopy(d["queue"])
        parent = next(i for i in q["items"] if i["id"] == "P13")
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = pathlib.Path(td.name)
        for path in [*json.loads((source / "result.json").read_bytes())["untested"],
                     "worker/test_provenance.py", "worker/test_worker.py", "worker/test_spine.py",
                     "experiments/tool_gap_scan.py", "experiments/test_experiments.py"]:
            dst = root / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root_src / path, dst)
        folder = root / "experiments/tool_gap_scan/52327277082"
        folder.mkdir(parents=True)
        for filename in ("result.json", "verdict.json"):
            raw = (source / filename).read_bytes()
            self.assertEqual(hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest(),
                             d["blobs"][filename.split(".")[0]])
            if not (missing and filename == "result.json"):
                (folder / filename).write_bytes(raw)
        def git(*args):
            return subprocess.check_output(["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL).strip()
        git("init", "-q"); git("config", "user.email", "test@example.invalid")
        git("config", "user.name", "test"); git("add", "."); git("commit", "-qm", "pinned recorded inputs")
        git("update-ref", SP.E.RESULT_REF, git("rev-parse", "HEAD"))
        return SP, q, parent, root, d

    def run_split(self, SP, q, root, response, mutate=None, after_enqueue=None, outage=False):
        import json, tempfile
        seen, gates = [], []
        def ask(prompt):
            seen.append(prompt)
            if mutate:
                mutate()
            return json.dumps(response)
        def decide(pairs):
            gates.append(pairs)
            if outage:
                return None, "fixture outage"
            return [.99, .01] + [.95] * (len(pairs) - 2), None
        def push(wt, message):
            if after_enqueue and " proposed from " in message:
                after_enqueue()
            return True
        with tempfile.TemporaryDirectory() as out, \
                mock.patch.object(SP.Q, "sync"), mock.patch.object(SP.Q, "load", return_value=q), \
                mock.patch.object(SP.Q, "save"), mock.patch.object(SP.Q, "commit_push", side_effect=push), \
                mock.patch("sys.stdout"):
            self.assertEqual(SP.run("fixture", str(root), out, ask=ask, decide_fn=decide), 0)
            with open(os.path.join(out, "split.json")) as f:
                logs = json.load(f)
        return seen, gates, logs

    @staticmethod
    def proposal():
        return {"title": "Investigate the claimed lexical test-reference gap",
                "next": "Compare the independently observed test references to the reported gap.",
                "files": ["experiments/tool_gap_scan.py"], "test": "experiments/test_experiments.py"}

    @mock.patch.dict(os.environ, {"EXAGIUM_INVESTIGATIONS": "1"})
    def test_investigation_native_retention_and_reuse(self):
        """Fixture transport, real native scope selection, pinned git blob reads and CAS logic."""
        import copy, json
        import repo_index as RI
        SP, q, parent, root, _ = self.fixture()
        observation = SP.E.for_parents(q, {"P13"}, str(root))["K590"]
        # The fixture uses a local checkout, not the original historical revision.
        # Bind this synthetic observation to the actual fixture commit; the
        # separate historical replay checks the original source and result blobs.
        observation["reported_source"]["file_commit"] = RI.artifact_inventory(root)["commit"]
        before = copy.deepcopy([i for i in q["items"] if i["id"] != "P13"])
        with mock.patch.object(SP.E, "for_parents", return_value={"K590": observation}):
            seen, _, log = self.run_split(SP, q, root, {"subitems": []})
        self.assertIn("INDEPENDENT SCOPED INVESTIGATION", seen[0])
        first = parent["investigation_records"][0]
        self.assertEqual((first["status"], first["method"]), ("verified", "formulate"))
        self.assertTrue(any(row.get("retained") for row in log))
        self.assertEqual(parent["status"], "open")
        self.assertEqual([i for i in q["items"] if i["id"] != "P13"], before)
        # Reload stored data, derive another scope, and check retained selection.
        parent["investigation_records"] = json.loads(json.dumps(parent["investigation_records"]))
        second, reason = SP.investigate_observation(parent, [observation], RI.build(root), root)
        self.assertEqual((reason, second["method"]), ("investigated", "reuse"))
        self.assertNotEqual(first["question"]["id"], second["question"]["id"])
        with mock.patch.object(SP.Q, "sync"), mock.patch.object(SP.Q, "load", return_value=q), \
                mock.patch.object(SP.Q, "save"), mock.patch.object(SP.Q, "commit_push", return_value=True):
            self.assertTrue(SP.retain_investigation("fixture", parent, second))
            self.assertTrue(SP.retain_investigation("fixture", parent, second))
            self.assertEqual(len(parent["investigation_records"]), 2)
            old = copy.deepcopy(parent)
            parent["next"] += " changed"
            self.assertFalse(SP.retain_investigation("fixture", old, second))
        child = next(i for i in q["items"] if i["id"] == "K590")
        child["runs"][-1]["result"] += " changed"
        with mock.patch.object(SP.Q, "sync"), mock.patch.object(SP.Q, "load", return_value=q), \
                mock.patch.object(SP.Q, "save") as save:
            self.assertFalse(SP.retain_investigation("fixture", parent, second))
            save.assert_not_called()

    @mock.patch.dict(os.environ, {"EXAGIUM_INVESTIGATIONS": "1"})
    def test_investigation_removed_before_enqueue_withholds_proposal(self):
        import repo_index as RI
        SP, q, parent, root, _ = self.fixture()
        observation = SP.E.for_parents(q, {"P13"}, str(root))["K590"]
        observation["reported_source"]["file_commit"] = RI.artifact_inventory(root)["commit"]
        before = len(q["items"])
        def remove():
            parent["investigation_records"] = []
        with mock.patch.object(SP.E, "for_parents", return_value={"K590": observation}):
            seen, _, logs = self.run_split(SP, q, root, {"subitems": [self.proposal()]}, mutate=remove)
        self.assertIn("INDEPENDENT SCOPED INVESTIGATION", seen[0])
        self.assertEqual(len(q["items"]), before)
        self.assertTrue(any(row.get("gate") == "retained investigation changed before enqueue" for row in logs))

    def test_investigation_unresolved_scope_does_not_starve_other_scope(self):
        import subprocess
        import repo_index as RI
        SP, q, parent, root, _ = self.fixture()
        (root / "worker/test_aaa.py").write_text("import admission_probe\n")
        subprocess.run(["git", "-C", str(root), "add", "worker/test_aaa.py"], check=True)
        subprocess.run(["git", "-C", str(root), "commit", "-qm", "incompatible bare import"], check=True)
        observation = SP.E.for_parents(q, {"P13"}, str(root))["K590"]
        observation["reported_source"]["file_commit"] = RI.artifact_inventory(root)["commit"]
        mods = RI.build(root)
        first, _ = SP.investigate_observation(parent, [observation], mods, root)
        self.assertEqual(first["status"], "unresolved")
        self.assertEqual(first["question"]["spec"]["tests"], ["worker/test_aaa.py"])
        parent["investigation_records"] = [first]
        next_report, _ = SP.investigate_observation(parent, [observation], mods, root)
        self.assertEqual(next_report["status"], "verified")
        self.assertNotEqual(first["question"]["id"], next_report["question"]["id"])
        # Damaged records must not be used to suppress or reuse a question.
        parent["investigation_records"][0]["status"] = "verified"
        repaired, _ = SP.investigate_observation(parent, [observation], mods, root)
        self.assertEqual(repaired["question"]["id"], first["question"]["id"])
        self.assertEqual(repaired["status"], "unresolved")

    def test_cutoff_persists_through_abstention_and_retry(self):
        import copy
        for abstain in (True, False):
            SP, q, parent, root, _ = self.fixture()
            child = next(i for i in q["items"] if i["id"] == "K590")
            baseline = child["runs"][-1]["at"]
            parent["split_tried"] = baseline
            later = copy.deepcopy(child)
            later["id"] = "K999"
            ev = later["runs"][-1]
            ev.update(worker="experiment-run999999", at="2026-12-28T16:00:00Z",
                      result=ev["result"].replace("52327277082", "999999"))
            q["items"].append(later)
            feedback = SP.owner_feedback(q, parent)
            self.assertEqual([r["item"] for r in feedback["events"]], ["K999"])
            with mock.patch.object(SP.Q, "sync"), mock.patch.object(SP.Q, "load", return_value=q), \
                    mock.patch.object(SP.Q, "save"), mock.patch.object(SP.Q, "commit_push", return_value=True):
                SP.mark_tried("fixture", {"P13"}, {"P13": feedback}, {"P13"} if abstain else ())
            self.assertEqual(parent["feedback_legacy_cutoff"], baseline)
            self.assertIsNone(SP.owner_feedback(q, parent))

    def test_missing_result_cools_down_and_held_rounds_stop(self):
        SP, q, parent, root, _ = self.fixture(missing=True)
        self.run_split(SP, q, root, {"subitems": []})
        self.assertNotIn(parent, SP.candidates(q))
        self.assertNotIn("feedback_rounds", parent)
        SP, q, parent, root, _ = self.fixture()
        for _ in range(SP.HOLD_ROUNDS):
            seen, _, _ = self.run_split(SP, q, root, None)
            self.assertEqual(len(seen), 1)
            parent["owner_feedback_retry"][0]["at"] = "2025-01-01T00:00:00Z"
        self.assertEqual(self.run_split(SP, q, root, None)[0], [])

    def test_reader_default_off_and_optional_fault(self):
        for flag in ("0", "1"):
            SP, q, parent, root, _ = self.fixture()
            with mock.patch.dict(os.environ, {"EXAGIUM_INVESTIGATIONS": flag}), \
                    mock.patch.object(SP, "investigate_observation", side_effect=RuntimeError("fixture")) as reader:
                seen, _, _ = self.run_split(SP, q, root, {"subitems": []})
            self.assertEqual(reader.call_count, int(flag))
            self.assertNotIn("investigation_records", parent)
            self.assertNotIn("SCOPED INVESTIGATION", seen[0])

    def test_depth_one_historical_scope_is_unavailable(self):
        import pathlib, tempfile, repo_index as RI
        SP, q, parent, root, _ = self.fixture()
        obs = SP.E.for_parents(q, {"P13"}, str(root))["K590"]
        prior = RI.artifact_inventory(root)["commit"]
        (root / "later").write_text("later")
        subprocess.run(["git", "-C", str(root), "add", "later"], check=True)
        subprocess.run(["git", "-C", str(root), "commit", "-qm", "later"], check=True)
        with tempfile.TemporaryDirectory() as tmp:
            shallow = pathlib.Path(tmp) / "shallow"
            subprocess.run(["git", "clone", "-q", "--depth=1", root.as_uri(), str(shallow)], check=True)
            self.assertTrue((shallow / ".git/shallow").exists())
            modules = RI.build(shallow)
            for commit in (obs["reported_source"]["file_commit"], prior):
                obs["reported_source"]["file_commit"] = commit
                self.assertEqual(SP.investigate_observation(parent, [obs], modules, shallow),
                                 (None, "pinned_source_unavailable"))
            self.assertNotIn("investigation_records", parent)
            self.assertNotEqual(subprocess.run(["git", "-C", str(shallow), "cat-file", "-e", prior],
                                              capture_output=True).returncode, 0)

    def test_record_limit_preserves_existing_evidence(self):
        import investigation as I, repo_index as RI
        SP, q, parent, root, _ = self.fixture()
        obs = SP.E.for_parents(q, {"P13"}, str(root))["K590"]
        parent["investigation_records"] = [I.seal({"fixture": i}) for i in range(SP.RECORD_LIMIT)]
        self.assertEqual(SP.investigate_observation(parent, [obs], RI.build(root), root),
                         (None, "retention_capacity"))
        report = I.seal({"question": {"spec": {"evidence": {"event": obs["event"]}}}})
        with mock.patch.object(SP.Q, "sync"), mock.patch.object(SP.Q, "load", return_value=q), \
                mock.patch.object(SP.Q, "save") as save:
            self.assertFalse(SP.retain_investigation("fixture", parent, report))
            save.assert_not_called()

    def test_hold_note_does_not_replenish_rounds(self):
        SP, q, parent, root, _ = self.fixture()
        feedback = SP.owner_feedback(q, parent)
        parent["feedback_rounds"] = {"holds": SP.hold_key(feedback)}
        self.assertFalse(SP.round_available(parent, feedback))
        parent["feedback_rounds"]["count"] = SP.HOLD_ROUNDS
        held = next(i for i in q["items"] if i["id"] == "K591")
        SP.Q.event(held, "owner", "note", held["status"], held["status"], "no scope change")
        fresh = SP.owner_feedback(q, parent)
        self.assertNotEqual(feedback, fresh)
        self.assertFalse(SP.round_available(parent, fresh))

    def test_no_live_held_round_by_default(self):
        import tempfile, types
        SP, q, parent, root, _ = self.fixture()
        engine = mock.Mock(side_effect=AssertionError("no paid request"))
        with tempfile.TemporaryDirectory() as out, mock.patch.dict(os.environ, {"EXAGIUM_HELD_FEEDBACK": "0"}), \
                mock.patch.dict(sys.modules, {"engines": types.SimpleNamespace(anthropic_call=engine)}), \
                mock.patch.object(SP.Q, "sync"), mock.patch.object(SP.Q, "load", return_value=q), \
                mock.patch.object(SP.Q, "save") as save, mock.patch.object(SP.E, "remote_snapshot",
                    side_effect=AssertionError("no held-parent retrieval")), mock.patch("sys.stdout"):
            self.assertEqual(SP.run("fixture", str(root), out, decide_fn=engine), 0)
            engine.assert_not_called()
            save.assert_not_called()

    def test_history_projection_bounded(self):
        import split as SP
        rows = [(str(i), "line", None) for i in range(SP.HISTORY_ROWS + 7)]
        m = SP.formulation_inputs({"id":"P", "title":"goal"}, rows, [], "prompt")
        self.assertEqual(m["omitted_history_count"], 7)
        self.assertEqual([r["item"] for r in m["history"]], [i for i, _, _ in rows[7:]])

    def test_actual_p13_native_formulation(self):
        import copy, json
        SP, q, parent, root, d = self.fixture()
        self.assertEqual(d["owners"], ["K590"])
        before = copy.deepcopy([i for i in q["items"] if i["status"] == "waiting on the owner"])
        with mock.patch.object(SP, "owner_feedback", return_value=None):
            self.assertNotIn(parent, SP.candidates(q))
        self.assertIn(parent, SP.candidates(q))
        feedback = SP.owner_feedback(q, parent)
        self.assertEqual([ref["item"] for ref in feedback["events"]], ["K590"])
        seen, gates, _ = self.run_split(SP, q, root, {"subitems": [self.proposal()]})
        self.assertEqual(len(seen), 1)
        self.assertEqual(len(gates), 1)
        self.assertIn("OWNER-HELD SIBLINGS REMAIN UNCHANGED", seen[0])
        observed = q["items"][-1]
        self.assertEqual(observed["status"], "open")
        manifest = SP.resolve_formulation_inputs(observed, q)
        self.assertEqual(manifest["owner_feedback"], feedback)
        refs = manifest["result_path_references"]
        expected = json.loads((root / "experiments/tool_gap_scan/52327277082/result.json").read_bytes())["untested"]
        self.assertEqual([r["path"] for r in refs], expected)
        self.assertEqual(manifest["result_path_candidates"], len(expected))
        self.assertTrue(all(r["sources"][0]["event"]["item"] == "K590" for r in refs))
        self.assertIn("test import refs (matched pinned AST subset; syntactic, not coverage)", seen[0])
        self.assertEqual(before, [i for i in q["items"] if i["status"] == "waiting on the owner"])
        self.assertEqual(parent["status"], "open")
        observed["status"] = "done"
        self.assertNotIn(parent, SP.candidates(q))  # same result already offered, even after this job ends

    def test_overlap_and_closure_are_not_granted(self):
        for response in ({"achieved": True, "why": "all work done", "subitems": []},
                         {"subitems": [dict(self.proposal(), test="worker/test_worker.py")]}):
            with self.subTest(response=response):
                SP, q, parent, root, _ = self.fixture()
                n = len(q["items"])
                seen, gates, logs = self.run_split(SP, q, root, response)
                self.assertEqual(len(seen), 1)
                self.assertFalse(gates)
                self.assertEqual(len(q["items"]), n)
                self.assertEqual(parent["status"], "open")
                self.assertNotIn(parent, SP.candidates(q))

    def test_changed_hold_or_result_before_enqueue(self):
        for change in ("hold", "result"):
            with self.subTest(change=change):
                SP, q, parent, root, _ = self.fixture()
                n = len(q["items"])
                def mutate():
                    if change == "hold":
                        next(i for i in q["items"] if i["id"] == "K591")["touches"].append("experiments/")
                    else:
                        next(i for i in q["items"] if i["id"] == "K590")["runs"][-1]["result"] += " changed"
                seen, gates, logs = self.run_split(SP, q, root, {"subitems": [self.proposal()]}, mutate)
                self.assertEqual(len(seen), 1)
                self.assertEqual(len(q["items"]), n)
                self.assertTrue(any(l.get("gate") == "owner-held feedback changed before enqueue" for l in logs))

    def test_missing_observation_or_unknown_hold_scope(self):
        SP, q, parent, root, _ = self.fixture(missing=True)
        seen, gates, _ = self.run_split(SP, q, root, {"subitems": [self.proposal()]})
        self.assertEqual((seen, gates), ([], []))
        next(i for i in q["items"] if i["id"] == "K591")["touches"] = []
        self.assertNotIn(parent, SP.candidates(q))

    def test_reference_selection_is_data_conditioned_not_text_or_permission(self):
        import result_evidence as E
        inv = {"artifacts": [{"path": p} for p in ("obj/a", "obj/b", "obj/c")]}
        rec = {"status": "recorded", "event": {"item": "r"}, "commit": "c", "result_sha256": "s",
               "data": {"x": [{"unknown": "obj/a"}, "not obj/b", "../obj/c"], "obj/b": 4}}
        obs = {"r": rec, "bad": dict(rec, status="incompatible", data=["obj/c"])}
        self.assertEqual(list(E.tracked_references(obs, inv, ["r", "bad"])), ["obj/a", "obj/b"])
        self.assertEqual(E.tracked_references(obs, None, ["r"]), {})


    def test_held_scope_cannot_omit_declared_test(self):
        SP, q, parent, root, _ = self.fixture()
        held = next(i for i in q["items"] if i["id"] == "K591")
        held["touches"].remove(held["code"]["test"])
        self.assertFalse(SP.Q.covered(held))
        self.assertNotIn(parent, SP.candidates(q))
        held["code"].pop("test")
        self.assertTrue(SP.Q.covered(held))  # inadequate for proving a held code scope
        self.assertNotIn(parent, SP.candidates(q))

    def test_new_result_arriving_during_abstention_is_not_consumed(self):
        import datetime
        SP, q, parent, root, _ = self.fixture()
        old = SP.owner_feedback(q, parent)
        child = next(i for i in q["items"] if i["id"] == "K590")
        def mutate():
            result = child["runs"][-1]["result"].replace("52327277082", "9999999")
            SP.Q.event(child, "experiment-run9999999", "verdict", "scheduled", "done", result,
                       SP.Q.now() - datetime.timedelta(seconds=1))
        seen, gates, _ = self.run_split(SP, q, root, {"subitems": []}, mutate)
        self.assertEqual(len(seen), 1)
        self.assertFalse(gates)
        self.assertNotIn("owner_feedback_attempts", parent)
        self.assertIn(parent, SP.candidates(q))
        self.assertNotEqual(SP.owner_feedback(q, parent)["events"], old["events"])

    def test_new_hold_after_enqueue_before_gate(self):
        SP, q, parent, root, _ = self.fixture()
        held = next(i for i in q["items"] if i["id"] == "K591")
        def mutate():
            held["touches"].append("experiments/")
        self.run_split(SP, q, root, {"subitems": [self.proposal()]}, after_enqueue=mutate)
        job = q["items"][-1]
        self.assertEqual(job["status"], "proposed")
        self.assertIsNone(SP.gate_context(q, job))
        self.assertEqual(held["status"], "waiting on the owner")

    def test_stale_result_rejected_at_later_regate(self):
        SP, q, parent, root, _ = self.fixture()
        self.run_split(SP, q, root, {"subitems": [self.proposal()]}, outage=True)
        job = q["items"][-1]
        self.assertEqual(job["status"], "proposed")
        child = next(i for i in q["items"] if i["id"] == "K590")
        child["runs"][-1]["result"] += " modified"
        with mock.patch.object(SP.Q, "sync"), mock.patch.object(SP.Q, "load", return_value=q), \
                mock.patch.object(SP.Q, "save"), mock.patch.object(SP.Q, "commit_push", return_value=True), \
                mock.patch("sys.stdout"):
            self.assertEqual(SP.regate("fixture", mock.Mock(side_effect=AssertionError("stale gate")), []), [])
        self.assertEqual(job["status"], "proposed")

    def test_claim_rechecks_source_scope_parent_authority_and_manifest(self):
        import copy
        SP, q, parent, root, _ = self.fixture()
        self.run_split(SP, q, root, {"subitems": [self.proposal()]})
        jid = q["items"][-1]["id"]
        self.assertIn(jid, [i["id"] for i in SP.Q.ready(q, SP.Q.now())])
        mutations = (
            lambda rows: next(i for i in rows if i["id"] == "K590")["runs"][-1].update(result="changed"),
            lambda rows: next(i for i in rows if i["id"] == "K591")["touches"].append("experiments/"),
            lambda rows: next(i for i in rows if i["id"] == "P13").update(needs="the owner"),
            lambda rows: next(i for i in rows if i["id"] == "P13")["work_types"].update(held=1.0),
            lambda rows: next(i for i in rows if i["id"] == jid)["formulation_inputs"].pop("owner_feedback"),
            lambda rows: [next(i for i in rows if i["id"] == jid).pop(k) for k in ("owner_feedback", "owner_feedback_required")],
        )
        for change in mutations:
            bad = copy.deepcopy(q)
            change(bad["items"])
            self.assertNotIn(jid, [i["id"] for i in SP.Q.ready(bad, SP.Q.now())])


    def test_explicit_objective_paths_remain_first_and_budget_clips_observed_refs(self):
        SP, q, parent, root, _ = self.fixture()
        parent["touches"] = ["experiments/tool_gap_scan.py", "worker/test_provenance.py"]
        self.run_split(SP, q, root, {"subitems": [self.proposal()]})
        manifest = SP.resolve_formulation_inputs(q["items"][-1], q)
        self.assertEqual([p["path"] for p in manifest["artifacts"][:2]], parent["touches"])
        self.assertEqual(len(manifest["artifacts"]), 8)
        self.assertEqual(manifest["result_path_candidates"], 7)
        self.assertEqual(len(manifest["result_path_references"]), 6)

    def test_unusable_reply_retries_existing_cooldown_not_permanent_abstention(self):
        import datetime
        SP, q, parent, root, _ = self.fixture()
        ref = SP.owner_feedback(q, parent)["events"][0]
        seen, gates, _ = self.run_split(SP, q, root, None)
        self.assertEqual(len(seen), 1)
        self.assertFalse(gates)
        self.assertEqual(parent["owner_feedback_attempts"], [])
        self.assertEqual(parent["owner_feedback_retry"][0]["event"], ref)
        self.assertNotIn(parent, SP.candidates(q))
        parent["owner_feedback_retry"][0]["at"] = SP.Q.iso(SP.Q.now() - datetime.timedelta(days=SP.RETRY_DAYS + 1))
        self.assertIn(parent, SP.candidates(q))


    def test_legacy_attempt_is_not_assumed_unseen(self):
        SP, q, parent, root, _ = self.fixture()
        parent["split_tried"] = SP.Q.iso(SP.Q.now())
        self.assertNotIn(parent, SP.candidates(q))
        parent["owner_feedback_attempts"] = []
        self.assertNotIn(parent, SP.candidates(q))  # missing original cutoff is ambiguous
