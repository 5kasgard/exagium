```hypothesis
Family: label-rbfkm — an RBF classifier whose Gaussian centers are K-means prototypes of the pixel vectors, with a closed-form ridge softmax head. optdigits is a low-dim (64) count-image problem where classes form dense clusters; k-NN already gets 0.9718, so a K-means-smoothed neighborhood model with a tuned kernel width should do at least as well while inference is only K distance evaluations + one K×C dot (K≤256: ~10k Ir/item, ~5x cheaper than label-gbdt's 41743). K and gamma are chosen on the tuning split (last 20% of train.in), then retrained on all of train; k-means uses a fixed seed and fixed iteration count, and the ridge solve is deterministic, so two runs give byte-identical weights. Failure mode: if tuned RBF accuracy on the tuning split stays clearly below ~0.97 (i.e., it cannot match label-knn), the smoothing assumption is wrong and the family should be dropped.
```
```python
"""label-rbfkm: RBF classifier with K-means prototypes for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Hyperparameters K (#prototypes) and gamma (kernel width) are chosen on the tuning split
(last 20% of train.in in file order), then k-means + ridge softmax are refit on all of train.
Weights: int32 magic 0x52424631, d, K, C; float32 gamma; float32 centers[K][d];
float32 W[K][C]; float32 b[C]. Prediction: h_k = exp(-gamma*||x-mu_k||^2), argmax(W^T h + b)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, struct, sys

import numpy as np

SEED, ITERS, LAM = 1, 30, 0.1
KS = [64, 128, 256]
GAMMAS = [0.25, 0.5, 1.0, 2.0, 4.0]
MAGIC = 0x52424631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, seed):
    rng = np.random.default_rng(seed)
    n = len(X)
    centers = [X[rng.integers(n)]]
    d2 = ((X - centers[0]) ** 2).sum(1)
    for _ in range(K - 1):
        s = d2.sum()
        i = rng.choice(n, p=d2 / s) if s > 0 else int(rng.integers(n))
        centers.append(X[i])
        d2 = np.minimum(d2, ((X - X[i]) ** 2).sum(1))
    Cn = np.array(centers)
    for _ in range(ITERS):
        lab = np.empty(n, np.int64)
        step = 256
        for a in range(0, n, step):
            diff = X[a:a + step, None, :] - Cn[None, :, :]
            lab[a:a + step] = (diff * diff).sum(-1).argmin(1)
        new = np.zeros_like(Cn)
        for k in range(K):
            m = lab == k
            new[k] = X[m].mean(0) if m.any() else X[rng.integers(n)]
        if np.allclose(new, Cn, atol=1e-7):
            return new
        Cn = new
    return Cn


def feats(X, Cn, gamma):
    out = np.empty((len(X), len(Cn)), np.float64)
    step = 256
    for a in range(0, len(X), step):
        diff = X[a:a + step, None, :] - Cn[None, :, :]
        out[a:a + step] = np.exp(-gamma * (diff * diff).sum(-1))
    return out


def fit(X, y, C, K, gamma, seed):
    Cn = kmeans(X, K, seed)
    H = feats(X, Cn, gamma)
    Y = np.zeros((len(y), C)); Y[np.arange(len(y)), y] = 1.0
    H1 = np.concatenate([H, np.ones((len(H), 1))], axis=1)
    A = H1.T @ H1 + LAM * np.eye(K + 1)
    Wb = np.linalg.solve(A, H1.T @ Y)
    return Cn, Wb[:K], Wb[K]


def predict(X, Cn, gamma, W, b):
    return (feats(X, Cn, gamma) @ W + b).argmax(1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64) / 16.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    ntr = n - n // 5  # tuning split = last 20% in file order
    Xa, ya, Xt, yt = X[:ntr], y[:ntr], X[ntr:], y[ntr:]
    best = (-1.0, KS[0], GAMMAS[0])
    for K in KS:
        for g in GAMMAS:
            Cn, W, b = fit(Xa, ya, C, K, g, SEED)
            acc = float((predict(Xt, Cn, g, W, b) == yt).mean())
            if acc > best[0]:
                best = (acc, K, g)
    _, K, g = best
    Cn, W, b = fit(X, y, C, K, g, SEED)
    out = struct.pack("<4if", MAGIC, d, K, C, g)
    out += Cn.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbfkm inference: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x52424631, d, K, C; float32 gamma; centers[K][d]; W[K][C]; b[C].
 * For each d-byte record: h_k = exp(-gamma*||x-mu_k||^2), output argmax_k=sum h_k*W[k][c]+b[c]. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "RBF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, K, C; float gamma;
    memcpy(&d, wb + 4, 4); memcpy(&K, wb + 8, 4); memcpy(&C, wb + 12, 4); memcpy(&gamma, wb + 16, 4);
    if (d < 1 || K < 1 || C < 1 || C > 256 ||
        nw != 20 + 4L * ((long)K * d + (long)K * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *Cn = (const float *)(wb + 20);
    const float *W = Cn + (long)K * d;
    const float *b = W + (long)K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * K), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int u = 0; u < K; u++) {
            float dd = 0.0f;
            const float *mu = Cn + (long)u * d;
            for (int j = 0; j < d; j++) { float e = xi[j] / 16.0f - mu[j]; dd += e * e; }
            h[u] = expf(-gamma * dd);
        }
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int u = 0; u < K; u++) {
            float hv = h[u];
            if (hv != 0.0f)
                for (int c = 0; c < C; c++) s[c] += hv * W[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```