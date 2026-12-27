"""Verify artifact bytes, exact reconstruction, count arithmetic and frozen prediction identities."""
import gzip,hashlib,json,pathlib,sys,tarfile
from compact import build,TASKS,MODES,sha
P=pathlib.Path(__file__).resolve().parent
def main():
 reg=pathlib.Path(sys.argv[1]);mf=json.loads((P/'manifest.json').read_text())
 for f,h in mf['files'].items():assert sha((P/f).read_bytes())==h,f
 rw=json.loads((P/'rewrite.json').read_text());ms=json.loads((P/'measured.json').read_text());mat=json.loads((P/'materialized.json').read_text());bt=json.loads((P/'batch.json').read_text());old=json.loads((reg/'dev.json').read_text())
 assert sha((reg/'dev.json').read_bytes())==rw['source_dev_sha256']==ms['prior_dev_sha256']
 nrep=0
 with tarfile.open(P/'packed.tar.gz','r:gz') as tar:
  for t in TASKS:
   raw=gzip.decompress((reg/(t+'-model.json.gz')).read_bytes());assert sha(raw)==old['tasks'][t]['model_sha256'];m=json.loads(raw);n=ms['tasks'][t]['n']
   for v in ['uniform','gated']:
    for mode in MODES:
     r=rw['tasks'][t][v][mode];b=tar.extractfile(r['file']).read();w,s=build(m,v,mode)
     assert b==w and s==r['stats'] and sha(w)==r['sha256'] and len(w)==r['bytes']
    rows=ms['tasks'][t]['rows'][v];ph=old['tasks'][t]['rows'][v]['pred_sha256']
    for k,r in list(rows.items())+[('materialized',mat['tasks'][t][v])]:
     c=r['counts'];assert all(z[0]['Ir']==z[1]['Ir'] for z in c)
     assert (c[1][0]['Ir']-c[0][0]['Ir'])/n==r['ir_per_item'] and r['pred_sha256']==ph
     nrep+=1
    assert rows['shared_dictionary']['weights_sha256']==mat['tasks'][t][v]['weights_sha256']
   for k,r in bt['tasks'][t]['rows'].items():
    assert r['pred_sha256']==bt['tasks'][t]['pred_sha256'] and r['counts'][0]['Ir']==r['counts'][1]['Ir']==r['total_Ir']
 print(f'verified 24 packed models, {nrep} original/compact/materialized measurements, 12 synthetic batch count pairs')
if __name__=='__main__':main()
