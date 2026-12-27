```hypothesis
Family: label-pairs — an explicit pairwise-feature-interaction logistic regression ("field-crossed linear model"). Every pair of
columns (91 pairs for d=14) gets its own 256x256 float table; the score is bias + sum of 14 single-column tables + sum of 91
pair tables, trained full-batch with per-feature AdaGrad (deterministic, no RNG, no threads).
Why it should do well: Adult's signal is largely in conjunctions (e.g. education x hours, occupation x marital status x capgain),
which label-linear cannot express and label-gbdt learns only via deep trees. Pair crossings capture most of that with a
convex, well-conditioned objective. Inference is ~105 table adds per item, far cheaper than gbdt's tree walks, so even if
accuracy only matches label-gbdt (~0.86) it should win on Ir/item by roughly 10-15x; it must clearly beat label-linear (0.8524).
Failure signature: dev accuracy at or below label-linear (< 0.855) — meaning pairs add nothing beyond main effects here — or
accuracy > gbdt but cost comparable, in which case the family is not worth keeping.
```

```python
"""label-pairs: pairwise-interaction logistic regression for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seedless, single thread)
Each column byte is a bin/category index (255 = unseen). Model: z = b + sum_j T1[j][x_j] + sum_{j<k} T2[(j,k)][x_j*256+x_k],
p = sigmoid(z); binary cross-entropy, full-batch AdaGrad (fixed lr, L2). No randomness anywhere, so repeated runs are
byte-identical. Weights format: int32 magic 0x54424C32, d, C, P; float32 b; float32 T1[d][256]; float32 T2[P][65536],
with pairs enumerated in row-major j<k order."""
import json, struct, sys

import numpy as np

MAGIC = 0x54424C32
LR, EPOCHS, L2, EPS = 0.5, 400, 1e-6, 1e-8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    if C != 2:
        raise SystemExit("label-pairs supports binary tasks only")
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    pairs = [(j, k) for j in range(d) for k in range(j + 1, d)]
    P = len(pairs)
    Xi = X.astype(np.int32)
    PI = np.stack([Xi[:, j] * 256 + Xi[:, k] for j, k in pairs], axis=1)  # (n, P)
    cols = np.arange(d)[None, :]
    pr = np.arange(P)[None, :]

    W1 = np.zeros((d, 256), np.float64)
    W2 = np.zeros((P, 65536), np.float64)
    b = 0.0
    G1 = np.zeros((d, 256), np.float64)
    G2 = np.zeros((P, 65536), np.float64)
    Gb = 0.0

    for _ in range(EPOCHS):
        s1 = W1[cols, X].sum(axis=1)
        s2 = W2[pr, PI].sum(axis=1)
        z = s1 + s2 + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        r = (p - y) / n
        g1 = np.stack([np.bincount(X[:, j], weights=r, minlength=256) for j in range(d)])
        g2 = np.stack([np.bincount(PI[:, q], weights=r, minlength=65536) for q in range(P)])
        gb = r.sum()
        g1 += L2 * W1
        g2 += L2 * W2
        gb += L2 * b
        G1 += g1 * g1
        G2 += g2 * g2
        Gb += gb * gb
        W1 -= LR * g1 / np.sqrt(G1 + EPS)
        W2 -= LR * g2 / np.sqrt(G2 + EPS)
        b -= LR * gb / math_sqrt(Gb + EPS)

    out = struct.pack("<4i", MAGIC, d, C, P)
    out += struct.pack("<f", b)
    out += W1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


def math_sqrt(x):
    return x ** 0.5


if __name__ == "__main__":
    main()
```

```c
/* label-pairs: pairwise-interaction logistic regression, ./infer weights.bin in.rec N
 * Score z = b + sum_j T1[j][x_j] + sum_{j<k} T2[p][x_j*256+x_k]; output 1 if z > 0 else 0.
 * Format: int32 magic 0x54424C32, d, C, P; float32 b; float32 T1[d][256]; float32 T2[P][65536]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54424C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    long P = hd[3];
    if (d < 1 || d > 64 || C != 2 || P < 1 || P != (long)d * (d - 1) / 2 ||
        nw != 16 + 4L * (1 + (long)d * 256 + P * 65536L)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T1 = (const float *)(hd + 4) + 1;
    const float *T2 = T1 + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float z = *(const float *)(hd + 4);
        const float *t1 = T1;
        for (int j = 0; j < d; j++) z += t1[j * 256 + xi[j]];
        int p = 0;
        for (int j = 0; j < d; j++)
            for (int k2 = j + 1; k2 < d; k2++, p++)
                z += T2[((long)p << 16) + ((uint32_t)xi[j] << 8) + xi[k2]];
        out = z > 0.0f ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```