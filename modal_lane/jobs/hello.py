"""Modal job: the lane's probe. One small CPU container (a few cents at most of the monthly credit): proves the keys,
image build and return path, and records what the container holds. Run: modal run modal_lane/jobs/hello.py -w OUT.json"""
import json

import modal

app = modal.App("forge-hello", image=modal.Image.debian_slim(python_version="3.12"))


@app.function(timeout=300)   # 5 min: a probe that runs seconds; a guess bounding cost if it hangs
def probe() -> str:
    import os, platform, sys, time
    return json.dumps({"python": sys.version.split()[0], "platform": platform.platform(), "cpus": os.cpu_count(),
                       "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


@app.local_entrypoint()
def main() -> str:
    return probe.remote()
