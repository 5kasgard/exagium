"""Verify archived arithmetic, ordered outputs, manifest, and source binding."""
import base64,gzip,hashlib,json,pathlib,sys
from confirm import seeds,GRID,PARAMS,N,sha
P=pathlib.Path(__file__).resolve().parent
def main():
 m=json.loads((P/'manifest.json').read_text())
 for f,h in m['files'].items():assert sha((P/f).read_bytes())==h,f
 raw=gzip.decompress((P/'result.json.gz').read_bytes());assert sha(raw)==m['result_sha256'];r=json.loads(raw)
 assert r['rule_commit']==m['rule_commit'] and r['rule_sha256']==m['files']['RULE.md'] and r['script_sha256']==m['files']['confirm.py']
 assert r['seeds']==seeds()==[s['seed'] for s in r['rows']]
 arms=[str(h) for h in GRID]+['calibrated'];total={h:0 for h in arms+['adaptive']}
 wins=[];oracle=0
 for row in r['rows']:
  y=base64.b64decode(row['labels_base64'],validate=True);assert len(y)==2000 and all(x in (0,1) for x in y)
  # Verify stored labels against framed key digest.
  assert sha(b''.join(b'\x01\x00\x00\x00'+bytes([z]) for z in y))==row['data_sha256']['fresh.key']
  assert row['chosen_rate']==min(GRID,key=lambda h:(-row['calibration'][str(h)],h))
  assert row['scores']['calibrated']==row['scores'][str(row['chosen_rate'])]
  for h in total:
   s=row['scores'][h];p=base64.b64decode(s['predictions_base64'],validate=True);assert len(p)==2000 and all(x in (0,1) for x in p) and sha(p)==s['prediction_sha256']
   c=[a==b for a,b in zip(p,y)];assert (sum(c),sum(c[:200]),sum(c[-1000:]))==(s['correct'],s['first200'],s['tail1000']);total[h]+=sum(c)
   if h=='adaptive':assert sha(b''.join(b'\x01\x00\x00\x00'+bytes([z]) for z in p))==row['native_output_sha256']
  oracle+=max(row['scores'][h]['correct'] for h in arms)
 best=max(arms,key=lambda h:total[h]);wins=sum(row['scores']['adaptive']['correct']>row['scores'][best]['correct'] for row in r['rows']);gain=total['adaptive']-total[best]
 assert total==r['total_correct'] and best==r['best_baseline'] and oracle==r['oracle_total_correct'] and wins==r['strict_seed_wins'] and gain/(N*2000)==r['mean_gain'] and (gain>=480 and wins>=16)==r['passed']
 if len(sys.argv)>1:
  a=pathlib.Path(sys.argv[1]);assert all(sha((a/f).read_bytes())==h for f,h in r['archive_sha256'].items())
  assert sha(pathlib.Path(sys.argv[2]).read_bytes())==r['card_sha256']
 print('verified 24 streams, 336 ordered prediction vectors, 672000 labels, all paired counts, oracle, and gate')
if __name__=='__main__':main()
