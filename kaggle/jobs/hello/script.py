"""Kaggle job: the lane's free probe. Run with accelerator=none (a CPU kernel: no GPU quota). It proves the whole path
(CLI install, auth, push, status, output download, record) and records what the Kaggle image holds."""
import json, platform, subprocess, sys, time


def version(mod):
    try:
        return __import__(mod).__version__
    except Exception as e:   # noqa: BLE001 - the record says what failed
        return f"unavailable: {type(e).__name__}"


if __name__ == "__main__":
    smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip() if __import__("shutil").which("nvidia-smi") else ""
    rec = {"python": sys.version.split()[0], "platform": platform.platform(), "gpus": smi or "none",
           "torch": version("torch"), "transformers": version("transformers"), "vllm": version("vllm"),
           "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open("/kaggle/working/hello.json", "w") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps(rec))
