"""Replace a secret in files before they are uploaded as artifacts or committed (queue Q83, register Z1-F010).

    SCRUB_KEY=... python3 -I router/scrub_key.py PATH...   (files or folders; .gz files are scrubbed inside)

The bench workflows upload agent transcripts (events.jsonl, stderr) to public artifacts and to the public router-runs
branch; the agent process holds the provider key in its environment, so a transcript can carry it. Every plain,
URL-quoted, base64 and JSON-escaped form of the key is replaced with [REDACTED]. This catches the key as written or
echoed; it does not stop an agent that deliberately transforms it (that needs bench-4's meter, which keeps the key out
of the agent's reach). Prints only counts, never the key. Exit 0 always: an upload must not fail because of this.
"""
import base64, gzip, json, os, sys, urllib.parse

MARK = b"[REDACTED]"


def forms(key):
    k = key.encode()
    out = {k, urllib.parse.quote(key, safe="").encode(), urllib.parse.quote_plus(key).encode(),
           json.dumps(key)[1:-1].encode(), base64.b64encode(k).rstrip(b"=")}
    return sorted((f for f in out if len(f) >= 8), key=len, reverse=True)   # longest first; short forms are not secrets


def scrub_bytes(data, fs):
    n = 0
    for f in fs:
        c = data.count(f)
        if c:
            data, n = data.replace(f, MARK), n + c
    return data, n


def scrub_file(path, fs):
    if os.path.islink(path):
        return 0
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as fh:
        data = fh.read()
    data, n = scrub_bytes(data, fs)
    if n:
        with opener(path, "wb") as fh:
            fh.write(data)
    return n


def main(paths):
    key = os.environ.get("SCRUB_KEY", "")
    if len(key) < 8:
        print("scrub_key: no key given (or under 8 characters): nothing to scrub")
        return 0
    fs, total, files = forms(key), 0, 0
    for p in paths:
        walk = [os.path.join(d, f) for d, _, names in os.walk(p) for f in names] if os.path.isdir(p) else [p]
        for f in walk:
            if os.path.isfile(f):
                try:
                    n = scrub_file(f, fs)
                except OSError as e:   # unreadable or a bad .gz: reported, the upload goes on
                    print(f"scrub_key: {os.path.basename(f)}: {type(e).__name__}")
                    continue
                total, files = total + n, files + bool(n)
    print(f"scrub_key: replaced {total} occurrence(s) in {files} file(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
