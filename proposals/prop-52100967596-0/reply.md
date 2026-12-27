```hypothesis
Family: label-cross (feature-crossed linear model). Same exported lookup-table interface as
label-linear, but the model is a linear scorer over (a) per-column byte features and (b) ALL
91 pairwise column crosses (byte_i, byte_j) -> one weight vector per cross. Crosses are pure
table lookups at inference, so per-item cost stays ~7 table adds (≈ 14 + 91 gathers), well
under label-gbdt's 7570 Ir/item, while explicit second-order interactions (education×occupation,
hours×age, marital×relationship — the interactions boosted trees exploit on Adult) should lift
accuracy above the single-feature linear model (0.8524) and plausibly past label-gbdt (0.8664).
Trained with per-feature AdaGrad on the binned bytes, deterministic seed, fixed hyperparameters
(no tuning needed; card's tuning split unused). Failure signature: dev accuracy ≤ 0.8664, or
accuracy gains confined to noise (±0.004), showing trees' deeper interactions are needed.
```
```python
"""label-cross: linear model over per-byte features plus all pairwise byte crosses.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights format: int32 magic 0x58435231, d, P, C; int32 pairs[P][2]; float32 S[d][256][C];
float32 X[P][256][256][C]. Score = sum_j S[j][x_j] + sum_p X[p][x_i][x_j]; argmax (first wins)."""
import json, struct, sys

import numpy as np

SEED, LR, L2, EPS, BATCH, EPOCHS = 1, 0.10, 1e-6, 1e-8, 256, 25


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
    P = len(pairs)
    S = np.zeros((d, 256, C), np.float32)
    Xw = np.zeros((P, 256, 256, C), np.float32)
    G2s = np.zeros_like(S)
    G2x = np.zeros_like(Xw)
    rng = np.random.default_rng(SEED)
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            B = X[idx]
            yy = y[idx]
            score = np.zeros((len(idx), C), np.float32)
            for j in range(d):
                score += S[j][B[:, j]]
            for p, (i, j) in enumerate(pairs):
                score += Xw[p][B[:, i], B[:, j]]
            score -= score.max(axis=1, keepdims=True)
            Pr = np.exp(score)
            Pr /= Pr.sum(axis=1, keepdims=True)
            G = Pr.astype(np.float32)
            G[np.arange(len(idx)), yy] -= 1.0
            G /= len(idx)
            for j in range(d):
                bj = B[:, j]
                np.add.at(G2s[j], bj, G * G)
                g2 = G2s[j][bj]
                S[j][bj] -= LR * G / (np.sqrt(g2) + EPS) + LR * L2 * S[j][bj]
            for p, (i, j) in enumerate(pairs):
                bi, bj = B[:, i], B[:, j]
                np.add.at(G2x[p], (bi, bj), G * G)
                g2 = G2x[p][bi, bj]
                Xw[p][bi, bj] -= LR * G / (np.sqrt(g2) + EPS) + LR * L2 * Xw[p][bi, bj]
    out = struct.pack("<4i", 0x58435231, d, P, C)
    out += np.array(pairs, dtype="<i4").tobytes()
    out += S.astype("<f4").tobytes()
    out += Xw.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cross: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x58435231, d, P, C; int32 pairs[P][2]; float32 S[d][256][C];
 * float32 X[P][256][256][C]. Output: one byte per record, the argmax class (first max wins). */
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
    if (nw < 16 || hd[0] != 0x58435231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d < 1 || d > 256 || C < 1 || C > 256 || P != d * (d - 1) / 2) { fprintf(stderr, "bad header\n"); return 3; }
    long want = 16L + 8L * P + 4L * d * 256 * C + 4L * (long)P * 256 * 256 * C;
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const int32_t *pr = hd + 4;
    const float *S = (const float *)(pr + 2L * P);
    const float *Xw = S + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float acc[256];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *t = S + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        for (int p = 0; p < P; p++) {
            int a = pr[2 * p], b = pr[2 * p + 1];
            const float *t = Xw + (((long)p * 256 + xi[a]) * 256 + xi[b]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```