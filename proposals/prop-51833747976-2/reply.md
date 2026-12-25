```hypothesis
Family: label-delta (temporal difference tables). Instead of per-byte tables on raw samples, this
family runs logistic regression over per-position lookup tables on the FIRST and SECOND differences
of the 64 samples. Spikes produce huge isolated second differences, level shifts produce sustained
one-sided first differences, and frequency changes produce alternating/oscillating difference
patterns — all of which are far more separable in difference space than in raw sample space, and the
features are shift-invariant so the tables train cleanly from only ~370 positive examples. This is a
different representation from label-linear (raw byte tables), label-knn, and label-gbdt.
Result that would show it does not work: dev accuracy at or below label-linear (and not better
per-item cost), meaning the difference representation adds nothing over raw samples here.
```

```python
"""label-delta: per-position lookup tables over first/second differences of fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seedless full-batch Adam)
Features per record of d bytes: d1[j]=x[j+1]-x[j] in [-255,255] -> bin d1+255 (511 bins), j=0..d-2;
d2[j]=x[j+2]-2*x[j+1]+x[j] in [-510,510] -> bin d2+510 (1021 bins), j=0..d-3.
Softmax regression over concatenated table entries plus bias; positives weighted PW to counter the
~10% class imbalance. Weights format: int32 magic 0x31544C44, C, 0; float32 T1[(d-1)*511][C],
T2[(d-2)*1021][C], b[C] (row-major T1[pos][bin][c])."""
import json, struct, sys

import numpy as np

LR, L2, EPOCHS, PW = 0.02, 1e-5, 1500, 2.0
MAGIC = 0x31544C44


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8)
    X = X.reshape(-1, card["input"]["bytes"]).astype(np.int16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    p1, p2 = d - 1, d - 2
    B1, B2 = 511, 1021
    i1 = X[:, 1:] - X[:, :-1] + 255
    i2 = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2] + 510
    n = len(y)
    sw = np.where(y == 1, PW, 1.0).sum()
    w = np.where(y == 1, PW, 1.0)[:, None] / sw

    params = [np.zeros((p1 * B1, C)), np.zeros((p2 * B2, C)), np.zeros(C)]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    W1, W2, b = params
    for t in range(1, EPOCHS + 1):
        z = W1[i1].sum(axis=1) + W2[i2].sum(axis=1) + b
        z = z - z.max(axis=1, keepdims=True)
        P = np.exp(z)
        P /= P.sum(axis=1, keepdims=True)
        g = (P - y[:, None]) * w
        g1 = np.zeros_like(W1)
        g2 = np.zeros_like(W2)
        for j in range(p1):
            np.add.at(g1[j * B1:(j + 1) * B1], i1[:, j], g)
        for j in range(p2):
            np.add.at(g2[j * B2:(j + 1) * B2], i2[:, j], g)
        grads = [g1 + L2 * W1, g2 + L2 * W2, g.sum(axis=0)]
        for k in range(3):
            m[k] *= 0.9
            m[k] += 0.1 * grads[k]
            v[k] *= 0.999
            v[k] += 0.001 * grads[k] ** 2
            params[k] -= LR * m[k] / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, C, 0)
    out += params[0].astype("<f4").tobytes()
    out += params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-delta: ./infer weights.bin in.rec N
 * Scores each 64-byte record by summing per-position difference tables:
 * score[c] = b[c] + sum_j T1[j][d1_j+255][c] + sum_j T2[j][d2_j+510][c], argmax (first wins).
 * Weights format (see train.py): int32 magic 0x31544C44, C, 0; float32 T1[(d-1)*511][C],
 * T2[(d-2)*1021][C], b[C]. Only libc; no reads past buffers; weights size validated. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x31544C44

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int C = hd[1];
    if (C < 2 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    int d = 64, p1 = d - 1, p2 = d - 2, B1 = 511, B2 = 1021;
    long t1n = (long)p1 * B1, t2n = (long)p2 * B2;
    if (nw != 12 + 4L * (t1n * C + t2n * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T1 = (const float *)(hd + 3);
    const float *T2 = T1 + t1n * C;
    const float *bb = T2 + t2n * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) s[c] = bb[c];
        for (int j = 0; j < p1; j++) {
            int bin = (int)xi[j + 1] - (int)xi[j] + 255; /* always 0..510 */
            const float *t = T1 + ((long)j * B1 + bin) * C;
            for (int c = 0; c < C; c++) s[c] += t[c];
        }
        for (int j = 0; j < p2; j++) {
            int bin = (int)xi[j + 2] - 2 * (int)xi[j + 1] + (int)xi[j] + 510; /* 0..1020 */
            const float *t = T2 + ((long)j * B2 + bin) * C;
            for (int c = 0; c < C; c++) s[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        fputc(best, stdout);
    }
    return 0;
}
```