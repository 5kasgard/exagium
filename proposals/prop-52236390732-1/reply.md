```hypothesis
Family: label-rbf — an RBF network whose hidden units are Gaussian bumps at k-means
prototypes of the (scaled) pixel vectors, followed by a softmax layer.
Why: optdigits digits live on a low-dim manifold of 8x8 count images; a modest set of
class-mixed prototypes plus per-class readout captures the "which template is closest"
structure that kNN exploits (0.9718) but with M=150 distance evaluations instead of
2867, and the discriminatively trained readout should fix kNN's label-noise errors and
approach/beat GBDT (0.9791) at MLP-like cost (~15-25k Ir/item vs 41743).
All sums are int-exact float dots on uint8 pixels, so inference is cheap and exact.
Falsifier: if tuning-split accuracy of the RBF net stays clearly below label-gbdt's
dev accuracy (e.g. <0.975) or per-item cost exceeds ~40k Ir, the family does not pay.
```
```python
"""label-rbf: RBF network for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Pipeline: pixels scaled to [0,1]; k-means M prototypes (seeded, deterministic); gamma =
1/(2 * median nearest-neighbour squared distance); softmax readout on exp(-gamma*d^2)
features trained full-batch with Adam. Weights file: int32 magic 'RBF1', d, M, C;
float32 gamma; float32 mu[M][d]; float32 bm[M] (= -gamma*||mu||^2/2, so exp(bm+gamma*mu.x)
equals the Gaussian up to a softmax-invariant factor); float32 W2[M][C]; float32 b2[C]."""
import json, struct, sys

import numpy as np

M, SEED, EPOCHS, LR, L2 = 150, 1, 400, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, M, rng):
    n = X.shape[0]
    C = X[rng.choice(n, M, replace=False)].copy()
    for _ in range(25):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        lab = d.argmin(axis=1)
        for m in range(M):
            sel = X[lab == m]
            if len(sel):
                C[m] = sel.mean(axis=0)
            else:  # empty cluster: take the point farthest from its centre
                C[m] = X[d.min(axis=1).argmax()]
    return C


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64) / 16.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    mu = kmeans(X, M, rng)
    dist = ((X[:, None, :] - mu[None, :, :]) ** 2).sum(axis=2)
    nearest = dist.min(axis=1)
    gamma = 1.0 / (2.0 * np.median(nearest) + 1e-12)
    H = np.exp(-gamma * dist)

    W = np.zeros((M, C)); b = np.zeros(C)
    mw = np.zeros_like(W); vw = np.zeros_like(W); mb = np.zeros(C); vb = np.zeros(C)
    Y = np.eye(C)[y]
    for t in range(1, EPOCHS + 1):
        S = H @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gw = H.T @ G + L2 * W; gb = G.sum(axis=0)
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)

    bm = -0.5 * gamma * (mu ** 2).sum(axis=1)  # folded per-prototype bias
    out = struct.pack("<4i", 0x31464252, d, M, C)
    out += np.array(gamma, "<f4").tobytes()
    out += mu.astype("<f4").tobytes()
    out += bm.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbf: ./infer weights.bin in.rec N
 * weights: int32 magic 0x31464252, d, M, C; float32 gamma; float32 mu[M][d];
 * float32 bm[M]; float32 W2[M][C]; float32 b2[C].
 * h_m = expf(bm[m] + gamma * mu_m . x); score_c = b2[c] + sum_m h_m * W2[m][c];
 * output argmax class (first max wins), one byte per record. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "RBF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, Mp, C;
    memcpy(&d, wb + 4, 4); memcpy(&Mp, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (d < 1 || d > 65536 || Mp < 1 || Mp > 65536 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long need = 20 + 4L * (1 + (long)Mp * d + Mp + (long)Mp * C + C);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    float gamma; memcpy(&gamma, wb + 16, 4);
    const float *mu = (const float *)(wb + 20);
    const float *bm = mu + (long)Mp * d;
    const float *W2 = bm + Mp;
    const float *b2 = W2 + (long)Mp * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * Mp);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int m = 0; m < Mp; m++) {
            const unsigned char *v = (const unsigned char *)(mu + (long)m * d);
            /* dot of two uint8 vectors is exact in float32 */
            float dot = 0.0f;
            for (int j = 0; j < d; j++) dot += (float)v[j] * (float)xi[j];
            float a = bm[m] + gamma * dot;
            h[m] = a > -80.0f ? expf(a) : 0.0f;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int m = 0; m < Mp; m++) {
            float hm = h[m];
            if (hm == 0.0f) continue;
            const float *w = W2 + (long)m * C;
            for (int c = 0; c < C; c++) s[c] += hm * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        fputc(best, stdout);
    }
    return 0;
}
```