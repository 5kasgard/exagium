"""One program for each trained model (PLAN.md, step 3): the like-for-like comparison without a generic program's overhead.

python3 transfer/own.py WEIGHTS_DIR

For every <family>-s<seed>.bin of linear, mlp* and tree* it adds the artifact <family>.own-s<seed>: the same weights, the numpy answers and the
training line, and the compiled program <family>.own-s<seed>.exe, which the meter runs. A tree becomes nested ifs; a table model is
own_table.c with its sizes fixed. All are compiled with the same flags.
"""
import glob, json, os, shutil, struct, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FLAGS = ["-O3", "-march=x86-64-v3", "-ffp-contract=off", "-std=gnu11", "-Wall"]
MAIN = r"""
int main(int argc, char **argv) {
    if (argc != 4) return 2;
    long N = atol(argv[3]), n = 0;
    uint8_t *x = NULL;
    if (N) {
        FILE *f = fopen(argv[2], "rb");
        if (!f) return 3;
        fseek(f, 0, SEEK_END); n = ftell(f); fseek(f, 0, SEEK_SET);
        x = malloc(n ? n : 1);
        if (fread(x, 1, n, f) != (size_t)n) return 3;
        fclose(f);
    }
    if (N < 0 || N > n / D) return 2;
    uint8_t *out = malloc(N ? N : 1);
    for (long i = 0; i < N; i++) out[i] = walk(x + i * D);
    fwrite(out, 1, N, stdout);
    return 0;
}
"""


def tree_code(blob):
    """C source of a tree_bytes file: one compare and one branch for each test on the way down"""
    _, d, _, n, root = struct.unpack_from("<5i", blob)
    nodes = [struct.unpack_from("<5i", blob, 20 + 20 * k) for k in range(n)]

    def walk(k):
        if k < 0:
            return f"return {~k};"
        j, lo, span, a, b = nodes[k]
        test = f"x[{j}] <= {span}" if lo == 0 else f"x[{j}] == {lo}" if span == 0 else f"(uint8_t)(x[{j}] - {lo}) <= {span}"
        return f"if ({test}) {{ {walk(a)} }} else {{ {walk(b)} }}"
    return (f"#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#define D {d}\n"
            f"static inline uint8_t walk(const uint8_t *x) {{ {walk(root)} }}\n{MAIN}")


def build(w, exe):
    """compile the program for one weights file"""
    with open(w, "rb") as f:
        blob = f.read()
    magic, d, a, b = struct.unpack_from("<4i", blob)
    if magic == 0x54524545:
        src = exe + ".c"
        with open(src, "w") as f:
            f.write(tree_code(blob))
        args = [src]
    elif magic == 0x54424C31:
        args = [f"-DD={d}", f"-DH={a}", f"-DC={b}", os.path.join(HERE, "own_table.c")]
    else:
        raise ValueError(f"{w}: no program of its own for this kind of model")
    subprocess.run(["gcc", *FLAGS, *args, "-o", exe], check=True)


def main():
    wdir = sys.argv[1]
    for w in sorted(glob.glob(os.path.join(wdir, "*-s*.bin"))):
        fam, seed = os.path.basename(w)[:-4].rsplit("-s", 1)
        if fam.endswith(".own") or not (fam == "linear" or fam.startswith(("mlp", "tree"))):
            continue
        new = os.path.join(wdir, f"{fam}.own-s{seed}")
        build(w, new + ".exe")
        shutil.copy(w, new + ".bin")
        shutil.copy(w + ".pred", new + ".bin.pred")
        with open(w[:-4] + ".json") as f, open(new + ".json", "w") as g:
            json.dump(dict(json.load(f), family=fam + ".own"), g)
        print("built", os.path.basename(new) + ".exe")


if __name__ == "__main__":
    main()
