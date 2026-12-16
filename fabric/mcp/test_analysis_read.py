import importlib.util
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_read as A
import publish_analysis_store as P

# CI runs this beside the repository's canonical graph engine. Local fixture runs
# may pass the verified engine path explicitly; no archive data is needed.
engine = Path(sys.argv.pop(1)) if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else Path(__file__).resolve().parents[2] / 'worker/graph_q.py'
spec = importlib.util.spec_from_file_location('graph_q_fixture', engine)
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.state = self.root / 'state'
        self.state.mkdir()
        self.git('init', '-q')
        self.git('config', 'user.name', 'fixture')
        self.git('config', 'user.email', 'fixture@example.invalid')
        q = self.state / G.QUEUE
        q.parent.mkdir(parents=True)
        q.write_text(json.dumps({'items': [{'id': 'A', 'status': 'open', 'title': 'waiting', 'blocked_by': ['B']},
                                           {'id': 'B', 'status': 'parked', 'title': 'old'}]}))
        f = self.state / G.REGISTER
        f.parent.mkdir(parents=True)
        f.write_text('')
        self.git('add', '.')
        self.git('commit', '-qm', 'fixture')
        self.store = self.root / 'store'
        self.store.mkdir()
        db = self.store / 'build.sqlite'
        con = sqlite3.connect(db)
        con.executescript('CREATE TABLE edges(src,rel,dst,source,recorded_at); INSERT INTO edges VALUES (\'A\',\'blocks\',\'B\',\'fixture\',NULL),(\'B\',\'informs\',\'C\',\'fixture\',NULL); CREATE TABLE skipped(path,reason); INSERT INTO skipped VALUES (\'p\',\'not scored\');')
        con.close()
        self.digest = A._hash(db)
        db.rename(self.store / (self.digest + '.sqlite'))
        self.meta = {'revision': self.digest, 'sources': dict.fromkeys(('main','pilot','proposals','router_runs','worker_runs'), 'a'*40)}
        (self.store / 'current.json').write_text(json.dumps(self.meta))

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, *args):
        return subprocess.check_output(['git', '-C', str(self.state), *args])

    def q(self, domain, name, args=None, **kwargs):
        return A.query(self.state, self.store, G, domain, name, args, **kwargs)

    def test_canonical_graph(self):
        out = self.q('graph','why',['A'])
        self.assertIn('B[parked]', ' '.join(out['rows']))
        self.assertIn('imports excluded', out['scope'])
        self.assertEqual(out['queue_commit'], self.git('rev-parse','HEAD').decode().strip())
        self.assertEqual(self.q('graph','why',['A'],expected_revision='old')['error'],'stale_revision')
        self.assertEqual(self.q('graph','why',['A'],offset=1)['error'],'revision_required')
        self.assertEqual(self.q('graph','__class__')['error'],'unknown_query_or_arity')

    def test_store_pagination(self):
        out = self.q('store','edges',limit=1)
        self.assertEqual(out['total'],2)
        self.assertEqual(out['db_sha256'],self.digest)
        nxt = self.q('store','edges',offset=1,limit=1,expected_revision=out['revision'])
        self.assertEqual(nxt['rows'][0]['dst'],'C')
        self.assertIsNone(nxt['next_offset'])
        self.assertEqual(self.q('store','edges',["' OR 1=1 --"])['total'],0)
        self.assertEqual(self.q('store','DROP TABLE edges')['error'],'unknown_query_or_arity')
        self.assertEqual(self.q('store','debt')['rows'][0]['records'],1)
        self.assertLessEqual(len(A._json(out).encode()),A.MAX_BYTES)

    def test_manifest_and_changed_db(self):
        out=self.q('store','edges')
        self.meta['sources']['main']='b'*40
        (self.store/'current.json').write_text(json.dumps(self.meta))
        self.assertEqual(self.q('store','edges',expected_revision=out['revision'])['error'],'stale_revision')
        with (self.store/(self.digest+'.sqlite')).open('ab') as f: f.write(b'changed')
        self.assertEqual(self.q('store','edges')['error'],'source_or_query_unavailable')

    def test_publication(self):
        out = self.root / "published"
        meta = P.publish_db(self.store / (self.digest + ".sqlite"), out, self.meta["sources"])
        self.assertEqual(meta["revision"], self.digest)
        self.assertEqual(A._store(out)[1], self.digest)
        self.assertEqual(P.publish_db(self.store / (self.digest + ".sqlite"), out, self.meta["sources"]), meta)

    def test_page_limits(self):
        self.assertEqual(self.q('store','edges',limit=0)['error'],'invalid_page')
        self.assertEqual(A._page({'revision':'x'},['x'*3000],0,1,1)['error'],'row_too_large')


if __name__ == '__main__':
    unittest.main()
