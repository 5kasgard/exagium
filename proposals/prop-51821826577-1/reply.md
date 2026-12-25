```hypothesis
Family: label-difflinear — multinomial logistic regression on 3*d-3 hand features per 64-byte window:
z-scored raw byte values, first differences (x[j+1]-x[j]), and second differences (x[j+2]-2x[j+1]+x[j]),
each standardized with training-split statistics, trained with Adam exactly like label-linear.
Why it should win: the three anomaly types have signatures the raw-value features of label-linear capture only
weakly after per-byte z-scoring — an injected spike is a huge second difference at one lag, a level shift is a
sustained first difference, and a frequency change shows oscillating second differences with altered amplitude.
Difference features are shift-invariant in level, so they also normalize the random phase/offset of the sinusoids.
Cost: same order as label-linear (one dot product over 189 features per item in C, no hidden layer), so if accuracy
only matches, it should still be competitive on ns/item.
Failure mode: if dev accuracy is <= label-linear's, the anomalies are better separated by raw-value tables than by
difference features, and the family is not worth keeping.
```

```python
"""label-difflinear: logistic regression on raw values + first/second differences, fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per window of d bytes: (x-mu)/sd globally, per-position standardized d1[j]=x[j+1]-x[j] (j<d-1) and
d2[j]=x[j+2]-2x[j+1]+x[j] (j<d-2); F = 3d-3 features. Softmax + Adam, lr 3e-3, L2 1e-4, batch 64,
epochs min(100, ceil(600000/n)).
Weights file: int32 magic 0x44464431 ("DFD1"), d, C, F; then float32 mu_g, sd_g, m1[d-1], s1[d-1],
m2[d-2], s2[d-2], W[F][C] row-major, b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44464431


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
    n = len(X)
    Xf = X.astype(np.float64)
    mug, sdg = Xf.mean(), Xf.std() or 1.0
    d1 = np.zeros_like(Xf)
    d1[:, :-1] = Xf[:, 1:] - Xf[:, :-1]
    d2 = np.zeros_like(Xf)
    d2[:, :-2] = Xf[:, 2:] - 2.0 * Xf[:, 1:-1] + Xf[:, :-2]
    m1 = d1[:, :d - 1].mean(0)
    s1 = d1[:, :d - 1].std(0)
    s1[s1 == 0] = 1.0
    m2 = d2[:, :d - 2].mean(0)
    s2 = d2[:, :d - 2].std(0)
    s2[s2 == 0] = 1.0
    F = 3 * d - 3
    Z = np.empty((n, F))
    Z[:, :d] = (Xf - mug) / sdg
    Z[:, d:2 * d - 1] = (d1[:, :d - 1] - m1) / s1
    Z[:, 2 * d - 1:] = (d2[:, :d - 2] - m2) / s2
    Z = Z.astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", MAGIC, d, C, F)
    out += np.float32(mug).astype("<f4").tobytes()
    out += np.float32(sdg).astype("<f4").tobytes()
    out += m1.astype("<f4").tobytes() + s1.astype("<f4").tobytes()
    out += m2.astype("<f4").tobytes() + s2.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-difflinear: ./infer weights.bin in.rec N
 * Features per d-byte record: (x-mu)/sd, per-position standardized first and second differences;
 * score[c] = b[c] + sum_f W[f][c]*feat[f]; output argmax class (first max wins), one byte per record.
 * Weights format (see train.py): int32 magic 0x44464431, d, C, F; float32 mu_g, sd_g,
 * m1[d-1], s1[d-1], m2[d-2], s2[d-2], W[F][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x44464431) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3];
    if (d < 3 || C < 1 || C > 256 || F != 3 * d - 3 ||
        nw != 16 + 4L * (2 + 2L * (d - 1) + 2L * (d - 2) + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *w = (const float *)(hd + 4);
    float mug = w[0], sdg = w[1];
    const float *m1 = w + 2, *s1 = m1 + (d - 1);
    const float *m2 = s1 + (d - 1), *s2 = m2 + (d - 2);
    const float *W = s2 + (d - 2), *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) feat[j] = ((float)xi[j] - mug) / sdg;
        for (int j = 0; j < d - 1; j++)
            feat[d + j] = ((float)(xi[j + 1] - xi[j]) - m1[j]) / s1[j];
        for (int j = 0; j < d - 2; j++)
            feat[2 * d - 1 + j] = ((float)(xi[j + 2] - 2 * xi[j + 1] + xi[j]) - m2[j]) / s2[j];
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int f = 0; f < F; f++) {
            float v = feat[f];
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) sc[c] += v * wf[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```