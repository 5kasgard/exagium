"""K172: collect the syscall allowlist from strace -f outputs."""
import glob
import os

try:  # imported as runner.allowlist
    from .strace_set import syscalls
except ImportError:  # run as a script from runner/
    from strace_set import syscalls


def main(argv):
    """argv is [script, strace_dir, out] or [strace_dir, out]; return exit status."""
    strace_dir, out = argv[-2], argv[-1]
    files = sorted(p for p in glob.glob(os.path.join(strace_dir, "*.strace"))
                   if os.path.isfile(p))
    if not files:
        return 1
    names = set()
    for path in files:
        with open(path, errors="replace") as f:
            names.update(syscalls(f.read()))
    with open(out, "w") as f:
        f.write("".join(name + "\n" for name in sorted(names)))
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main(sys.argv))
