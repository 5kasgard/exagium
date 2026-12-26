```hypothesis
Family: label-delta-table — a linear "table" model over temporal-difference features instead of raw bytes.
Why: the anomalies are local temporal events. A spike is a large +diff followed by a large -diff; a level
shift is one sustained large diff; a frequency change alters the distribution of first and second
differences across the window. Raw-byte linear models must learn sinusoid phase/value patterns to find
these; diff features expose them directly with a tiny, well-conditioned feature space (one-hot over
clipped diffs at each position), so a linear model on diffs should beat linear on raw bytes, at nearly
the same inference cost (two table lookups per position, ~125 positions vs 64).
Result that would show it does not work: dev accuracy at or below label-linear's (i.e. no gain over the
raw-byte table model), which would mean the quantization noise in the diffs swamps the anomaly signal.
```

```python
"""label-delta-table: linear classifier over first- and second-difference features of fixed-size byte
windows (temporal-difference table family).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features: d1[i] = clip(x[i+1]-x[i], -255..255), d2[i] = clip(d1[i+1]-d1[i], -255..255); each diff value
maps to one of 511 table buckets. One-hot per position; multinomial logistic regression trained with
Adam (lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n))).
Weights: int32 magic 0x54444C31 ("TDL1"), d, C, 0; float32 T1[(d-1)*511*C], T2[(d-2)*511*C], b[C].
"""
import json, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
BUCK, OFF, MAGIC = 511, 255, 0x54444C31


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n1, n2 = d - 1, d - 2
    D1 = np.clip(X[:, 1:] - X[:, :-1], -OFF, OFF) + OFF          # 0..510
    D2 = np.clip(D1[:, 1:] - D1[:, :-1], -OFF, OFF) + OFF
    IDX = np.concatenate([D1, D2], axis=1)                        # (n, n1+n2) table indices
    F = IDX.shape[1]
    n = X.shape[0]
    Y = np.zeros((n, C), np.float32)
    Y[np.arange(n), y] = 1.0
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C), np.float32)
    b = np.zeros(C, np.float32)
    state = [(np.zeros_like(W), np.zeros_like(W)), (np.zeros_like(b), np.zeros_like(b))]
    t = 0
    for _ in range(min(MAX_EPOCHS, -(-SAMPLES // n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            S = W[IDX[idx]].sum(axis=1) + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            G = (P - Y[idx]) / len(idx)
            gW = np.zeros_like(W)
            np.add.at(gW, IDX[idx], G)
            gW += L2 * W
            gb = G.sum(axis=0)
            t += 1
            for pi, gr in enumerate((gW, gb)):
                p = (W, b)[pi]
                m, v = state[pi]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, C, 0)
    out += W[:n1].astype("<f4").tobytes()
    out += W[n1:].astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-delta-table: linear model on first/second differences of a fixed-size byte window.
 * ./infer weights.bin in.rec N  writes N one-byte class records.
 * Weights: int32 magic 0x54444C31, d, C, 0; float32 T1[(d-1)*511*C], T2[(d-2)*511*C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BUCK 511
#define OFF 255
#define MAGIC 0x54444C31

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static int clip255(int v) { return v < -OFF ? -OFF : (v > OFF ? OFF : v); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[3];
    if (d < 3 || C < 1 || C > 256 || nw != 16 + 4L * ((2L * d - 3) * BUCK * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    int n1 = d - 1, n2 = d - 2;
    const float *T1 = (const float *)(hd + 4), *T2 = T1 + (long)n1 * BUCK * C, *b = T2 + (long)n2 * BUCK * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * C);
    int *d1 = malloc(sizeof(int) * (n1 > 0 ? n1 : 1));
    int *d2 = malloc(sizeof(int) * (n2 > 0 ? n2 : 1));
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        const unsigned char *xi = x + pos + 4;
        pos += 4 + k;
        for (int j = 0; j < n1; j++) d1[j] = clip255((int)xi[j + 1] - (int)xi[j]) + OFF;
        for (int j = 0; j < n2; j++) d2[j] = clip255(d1[j + 1] - OFF - (d1[j] - OFF)) + OFF;
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < n1; j++) {
            const float *t = T1 + ((long)j * BUCK + d1[j]) * C;
            for (int c = 0; c < C; c++) s[c] += t[c];
        }
        for (int j = 0; j < n2; j++) {
            const float *t = T2 + ((long)j * BUCK + d2[j]) * C;
            for (int c = 0; c < C; c++) s[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```