import unittest
import tempfile
import pathlib
import json
import base64

import synthesize_selectors as S


class SelectorTests(unittest.TestCase):
    def test_synthesis(self):
        # Primary is right on label 1 and secondary on label 0; the condition uses outputs, not truth.
        n=40
        parts={"a": (bytes([0]*20+[1]*20), (0,)*20+(1,)*20, 2),
               "b": (bytes([1]*20+[0]*20), (1,)*20+(0,)*20, 4)}
        for kind, expected in (("cascade", {0}),("pair",{1})):
            keys = S.fit(parts,"a","b",kind,list(range(n)))
            self.assertEqual(keys,expected)
            scores,cost,invoked=S.measure(parts,(kind,"a","b",keys),list(range(n)))
            self.assertEqual(sum(scores),n)
            self.assertEqual(invoked,20 if kind=="cascade" else 40)
            self.assertEqual(cost,160 if kind=="cascade" else 240)

    def test_same_marginals_different_composability(self):
        # Same cost, individual accuracy, and complementary correctness vectors;
        # only the output geometry changes. One admits a perfect selector, the
        # other exposes no observable information with which to choose a part.
        right_a=(0,)*20+(1,)*20
        right_b=(1,)*20+(0,)*20
        informative={"a":(bytes([2]*20+[0]*20),right_a,2),
                     "b":(bytes([1]*40),right_b,4)}
        uninformative={"a":(bytes([0]*40),right_a,2),
                       "b":(bytes([1]*40),right_b,4)}
        idx=list(range(40))
        truth=[1]*20+[0]*20
        for parts in (informative,uninformative):
            for out,right,_ in parts.values():
                self.assertEqual(tuple(int(o==y) for o,y in zip(out,truth)),right)
        for kind in ("cascade","pair"):
            yes=S.fit(informative,"a","b",kind,idx)
            no=S.fit(uninformative,"a","b",kind,idx)
            self.assertTrue(yes)
            self.assertFalse(no)
            self.assertEqual(sum(S.measure(informative,(kind,"a","b",yes),idx)[0]),40)
            self.assertEqual(sum(S.measure(uninformative,(kind,"a","b",no),idx)[0]),20)

    def test_no_holdout_labels_used(self):
        parts={"a":(bytes([0]*20),(0,)*10+(1,)*10,1),
               "b":(bytes([1]*20),(1,)*10+(0,)*10,2)}
        train=list(range(10))
        changed=dict(parts)
        changed["a"]=(parts["a"][0],(0,)*20,1)
        changed["b"]=(parts["b"][0],(1,)*20,2)
        self.assertEqual(S.select(parts,train),S.select(changed,train))

    def test_equivalence(self):
        for kind,values in (("cascade",{0,255}),("pair",{0,257,65535})):
            r=S.verify_native((kind,"a","b",frozenset(values)))
            self.assertEqual(r["dense"]["checked_inputs"], 256 if kind=="cascade" else 65536)
            self.assertEqual(r["sparse"]["table_bytes"],2*len(values))
        for kind in ("cascade","pair"):
            S.verify_native((kind,"a","b",frozenset()))

    def test_reject_wrong_data(self):
        b=base64.b64encode(b"\x01\x00\x00\x00\x00").decode()
        raw={"task":"t","n":1,"run_id":"r","candidates":{"a":{"output_b64":b,"items":[{"score":1}],"ir_per_item":1},
              "b":{"output_b64":b,"items":[{"score":0}],"ir_per_item":1}}}
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/"r.json";p.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError,"different score"):
                S.load(p,"t",1,"r")

    def test_null_is_not_success(self):
        row={"summary":{"quality":{"composite_folds":0,"gain":0.5,"paired_se":0,"cost_ratio":0.1},
                        "economy":{"composite_folds":0,"gain":0.5,"paired_se":0,"cost_ratio":0.1}}}
        result={k:row for k in S.SETS}
        self.assertEqual(S.rule(result)["verdict"],"fails")
        self.assertEqual(S.rule({})["verdict"],"invalid")


if __name__=="__main__":
    unittest.main()
