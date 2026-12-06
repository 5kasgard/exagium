"""K159: syscall names from strace -f output."""
import re

_PID = re.compile(r"^\s*\[pid\s+\d+\]\s*")
_CALL = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def syscalls(text):
    """Return the sorted set of syscall names in strace -f output."""
    names = set()
    for line in text.splitlines():
        s = _PID.sub("", line, count=1).lstrip()
        if not s or s.startswith(("<...", "+++", "---")):
            continue
        m = _CALL.match(s)
        if m:
            names.add(m.group(1))
    return sorted(names)


def allowlist(texts):
    """Return the sorted union of syscall names over several strace -f outputs."""
    names = set()
    for text in texts:
        names.update(syscalls(text))
    return sorted(names)


def allowlist_from_files(paths):
    """Return the sorted union of syscall names from strace -f output files."""
    texts = []
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as f:
            texts.append(f.read())
    return allowlist(texts)


def write_allowlist(paths, out_path):
    """Write the allowlist from several strace -f output files, one name per line."""
    names = allowlist_from_files(paths)
    with open(out_path, "w", encoding="utf-8") as f:
        for name in names:
            f.write(name + "\n")
