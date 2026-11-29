```hypothesis
Family: label-rbf (RBF network with k-means centers + logistic regression).
Why: Optdigits pixels are ordinal and spatially structured; RBF centers capture local prototypes non-linearly.
A single hidden layer of 16 Gaussian units (k=16) adds little compute over linear but should lift accuracy toward MLP.
Failure: If dev accuracy ≤ 0.9613 (label-linear) or cost > 2× label-linear, the family does not justify itself.
```

```python
"""label-rbf: RBF network with k-means centers and logistic regression output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  int32 magic=0x52424631, d, K, C
  float32 mean[d], std[d]
  float32 centers[K*d]
  float32 gamma
  float32 W[K*C], b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 16                 # number of RBF centers (hidden units)
KMEANS_ITER = 10       # k-means iterations
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
GAMMA_SCALE = 1.0      # gamma = GAMMA_SCALE / d


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    rng = np.random.default_rng(SEED)

    # Standardize per feature (ordinal)
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xs = (Xf - mean) / std

    # K-means on standardized data
    idx = rng.choice(len(Xs), K, replace=False)
    centers = Xs[idx].copy()
    for _ in range(KMEANS_ITER):
        # Assign
        diff = Xs[:, None, :] - centers[None, :, :]          # (n, K, d)
        dist2 = np.sum(diff * diff, axis=2)                  # (n, K)
        assign = np.argmin(dist2, axis=1)
        # Update
        for k in range(K):
            mask = (assign == k)
            if np.any(mask):
                centers[k] = Xs[mask].mean(axis=0)

    # RBF features
    gamma = GAMMA_SCALE / d
    diff = Xs[:, None, :] - centers[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    Phi = np.exp(-gamma * dist2).astype(np.float32)          # (n, K)

    # Logistic regression on Phi
    n, k = Phi.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi, yy = Phi[idx], y[idx]
            g = softmax_grad(phi @ W + b, yy)
            grads = [phi.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", 0x52424631, d, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += centers.astype("<f4").tobytes()
    out += struct.pack("<f", gamma)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rbf inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixel counts). Output: one byte class index. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x52424631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float *mean = ptr; ptr += d;
    float *std  = ptr; ptr += d;
    float *centers = ptr; ptr += (long)K * d;
    float gamma = *ptr++; 
    float *W = ptr; ptr += (long)K * C;
    float *b = ptr;

    long expected = 16 + 4L * (2L*d + (long)K*d + 1 + (long)K*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_std = malloc(d * sizeof(float));
    float *phi = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) x_std[j] = (xi[j] - mean[j]) / std[j];

        for (int u = 0; u < K; u++) {
            float dist2 = 0.0f;
            const float *c = centers + (long)u * d;
            for (int j = 0; j < d; j++) {
                float diff = x_std[j] - c[j];
                dist2 += diff * diff;
            }
            phi[u] = expf(-gamma * dist2);
        }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int u = 0; u < K; u++) {
            float phiu = phi[u];
            const float *wu = W + (long)u * C;
            for (int c = 0; c < C; c++) scores[c] += phiu * wu[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```