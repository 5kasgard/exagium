"""Retrieve public pinned source files once per blob; reject changed bytes."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess

def main():
    p=argparse.ArgumentParser()
    p.add_argument("tree_metadata",type=Path)
    p.add_argument("objects",type=Path)
    a=p.parse_args()
    a.objects.mkdir(parents=True,exist_ok=True)
    blobs={}
    for head,paths in json.loads(a.tree_metadata.read_text()).items():
        for path,oid in paths.items():
            blobs[oid]=(head,path)
    def get(item):
        oid,(head,path)=item
        f=a.objects/oid
        raw=f.read_bytes() if f.exists() else subprocess.check_output(
            ["curl","-fsSL","--max-time","35",f"https://raw.githubusercontent.com/5kasgard/exagium/{head}/{path}"])
        if hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()!=oid:
            raise ValueError("source blob mismatch: "+oid)
        f.write_bytes(raw)
    # 26 unique blobs in this audit; bounded concurrency to avoid a burst.
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as e:
        list(e.map(get,blobs.items()))
    print(len(blobs),"verified source blobs")
if __name__=="__main__":
    main()
