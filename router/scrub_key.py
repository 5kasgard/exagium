"""Replace a secret in files before they are uploaded as artifacts or committed (queue Q83, register Z1-F010).

    SCRUB_KEY=... python3 -I router/scrub_key.py PATH...   (files or folders; .gz files are scrubbed inside)

The bench workflows upload agent transcripts (events.jsonl, stderr) to public artifacts and to the public router-runs
branch; the agent process holds the provider key in its environment, so a transcript can carry it. Every plain,
URL-quoted, base64 and JSON-escaped form of the key is replaced with [REDACTED]. This catches the key as written or
echoed; it does not stop an agent that deliberately transforms it (that needs bench-4's meter, which keeps the key out
of the agent's reach). Prints only counts, never the key or a file name (an agent chooses names). Exit 1 if any file
could not be scrubbed: the workflow then skips the upload (review of PR #448: an unscrubbed upload must not follow a
failed scrub).
"""
import base64, gzip, json, os, sys, urllib.parse

MARK = b"[REDACTED]"


def b64_cores(k):
    """The base64 text of k that does not depend on its neighbours, for each of the 3 alignments it can start at inside
    a longer encoded stream (e.g. HTTP Basic 'user:KEY'), standard and URL-safe alphabets (review of PR #448: only
    offset 0 was caught)."""
    out = set()
    for pre in range(3):
        enc = base64.b64encode(b"\0" * pre + k).rstrip(b"=")
        lead = (pre * 8 + 5) // 6                      # characters that hold any bit of the prefix
        tail = 1 if ((pre + len(k)) * 8) % 6 else 0    # the last character also holds bits of what follows
        core = enc[lead:len(enc) - tail]
        out |= {core, core.replace(b"+", b"-").replace(b"/", b"_")}
    return out


def forms(key):
    k = key.encode()
    out = {k, urllib.parse.quote(key, safe="").encode(), urllib.parse.quote_plus(key).encode(),
           json.dumps(key)[1:-1].encode(), json.dumps(key, ensure_ascii=True)[1:-1].encode(), k.hex().encode(),
           k.hex().upper().encode()} | b64_cores(k)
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
    fs, total, files, failed = forms(key), 0, 0, 0
    for p in paths:
        walk = [os.path.join(d, f) for d, _, names in os.walk(p) for f in names] if os.path.isdir(p) else [p]
        for f in walk:
            if os.path.isfile(f):
                try:
                    n = scrub_file(f, fs)
                except (OSError, EOFError, MemoryError) as e:   # unreadable, a bad .gz or a bomb: the upload is skipped
                    print(f"scrub_key: a file could not be scrubbed: {type(e).__name__}")
                    failed += 1
                    continue
                total, files = total + n, files + bool(n)
    print(f"scrub_key: replaced {total} occurrence(s) in {files} file(s); {failed} could not be scrubbed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
