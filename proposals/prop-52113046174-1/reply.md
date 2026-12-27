```hypothesis
Family: label-rbfnet — an RBF-kernel prototype network. k-means (deterministic, evenly-spaced seed points,
no RNG) picks M=200 prototypes in z-scored pixel space; a softmax layer over exp(-gamma*d^2) activations is
trained full-batch with Adam (fully deterministic, no sampling). Why here: optdigits is a small dense vision
set where class boundaries are smooth manifolds in pixel space; RBF prototypes capture the curved per-digit
templates that a single linear table (0.9613) misses, and typically reach ~0.98+ — above label-gbdt's 0.9791.
Inference cost is M*d multiply-adds plus M expf calls (~200 centers x 64 dims), comparable to gbdt's 41.7k
Ir/item and far cheaper than knn. Falsification: if dev accuracy lands below ~0.975 or ns/item exceeds
gbdt's, the prototype count/spread is wrong and the family should be dropped; if it merely ties gbdt at
higher cost, it is not worth keeping.
```

```python
"""label-rbfnet: RBF prototype network for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic; no RNG at all)
k-means prototypes (evenly-spaced seed points, Lloyd iterations) in z-scored space, then softmax over
exp(-gamma * ||x-c||^2) trained full-batch with Adam. Weights: int32 magic 0x52424631, M, C, d;
float32 mu[d], sd[d], centers[M][d], alpha[M][C], bias[C]."""
import json, struct, sys

import numpy as np

M, KMEANS_IT, GAMMA = 200, 25, 0.03
EPOCHS, LR, L2 = 300, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dist2(X, Cn):
    x2 = (X * X).sum(1)[:, None]
    c2 = (Cn * Cn).sum(1)[None, :]
    d = x2 + c2 - 2.0 * (X @ Cn.T)
    return np.maximum(d, 0.0)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    # deterministic k-means: seed centers evenly spaced through the file, then Lloyd iterations
    Cn = Z[np.linspace(0, n - 1, M).astype(np.int64)].copy()
    for _ in range(KMEANS_IT):
        assign = np.argmin(dist2(Z, Cn), axis=1)
        for m in range(M):
            mask = assign == m
            if mask.any():
                Cn[m] = Z[mask].mean(0)
    Phi = np.exp(-GAMMA * dist2(Z, Cn)).astype(np.float32)
    Y = np.zeros((n, C), np.float32)
    Y[np.arange(n), y] = 1.0
    W = np.zeros((M, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    b1c, b2c, eps = 0.9, 0.999, 1e-8
    for t in range(1, EPOCHS + 1):
        S = Phi @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Phi.T @ G + L2 * W
        gb = G.sum(0)
        mW = b1c * mW + (1 - b1c) * gW
        vW = b2c * vW + (1 - b2c) * gW * gW
        mb = b1c * mb + (1 - b1c) * gb
        vb = b2c * vb + (1 - b2c) * gb * gb
        W -= LR * (mW / (1 - b1c ** t)) / (np.sqrt(vW / (1 - b2c ** t)) + eps)
        b -= LR * (mb / (1 - b1c ** t)) / (np.sqrt(vb / (1 - b2c ** t)) + eps)
    out = struct.pack("<4i", 0x52424631, M, C, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += Cn.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rbfnet inference: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x52424631, M, C, d; float32 mu[d], sd[d], centers[M][d], alpha[M][C], bias[C].
 * Per item: z-score, squared distances to M centers, phi = exp(-gamma*d2), score = bias + phi*alpha,
 * argmax (first max wins), one output byte. */
#include <math.h>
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
    if (nw < 16 || hd[0] != 0x52424631) { fprintf(stderr, "bad weights\n"); return 3; }
    long M = hd[1], C = hd[2], d = hd[3];
    if (M < 1 || C < 1 || C > 256 || d < 1 || d > 65536 ||
        nw != 16 + 4L * (2 * d + M * d + M * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *cn = sd + d;
    const float *al = cn + M * d;
    const float *bs = al + M * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * M);
    float *z = malloc(sizeof(float) * d);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((long)k != d) { fprintf(stderr, "item %ld is %u bytes, not %ld\n", i, k, d); return 3; }
        for (long j = 0; j < d; j++) z[j] = ((float)xi[j] - mu[j]) / sd[j];
        for (long m = 0; m < M; m++) {
            const float *c = cn + m * d;
            float dd = 0.0f;
            for (long j = 0; j < d; j++) { float e = z[j] - c[j]; dd += e * e; }
            phi[m] = expf(-0.03f * dd);
        }
        for (long c = 0; c < C; c++) sc[c] = bs[c];
        for (long m = 0; m < M; m++) {
            float p = phi[m];
            const float *a = al + m * C;
            for (long c = 0; c < C; c++) sc[c] += p * a[c];
        }
        unsigned char best = 0;
        for (long c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```