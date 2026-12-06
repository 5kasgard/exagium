```hypothesis
Family: label-rbf (RBF network with random-subset centers). The 8x8 digit pixels exhibit local correlations; RBF kernels capture nonlinear similarity better than linear models. Centers are a fixed random subset of normalized training data (seed=1), gamma set by median distance. Logistic regression on top yields a compact model. If dev accuracy ≤ 0.9613 (label-linear), the family does not justify its extra compute.
```
```python
import json, math, struct, sys

import numpy as np

M = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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

    # Per-pixel z-scoring
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X - mu) / sd  # (n, d)

    # Deterministic random subset of training points as centers
    n = Xn.shape[0]
    idx = rng.choice(n, M, replace=False)
    centers = Xn[idx].copy()  # (M, d)

    # Gamma from median of min squared distances
    diff = Xn[:, None, :] - centers[None, :, :]  # (n, M, d)
    dist2 = np.sum(diff * diff, axis=2)          # (n, M)
    min_dist2 = np.min(dist2, axis=1)
    median_dist2 = np.median(min_dist2)
    gamma = np.float32(1.0 / (2.0 * median_dist2) if median_dist2 > 0 else 1.0)

    # Kernel matrix
    Phi = np.exp(-gamma * dist2).astype(np.float32)  # (n, M)

    # Logistic regression on Phi with Adam
    W = (rng.uniform(-1, 1, (M, C)) * math.sqrt(6.0 / M)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            phi = Phi[idx_batch]
            yy = y[idx_batch]
            S = phi @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grad_W = phi.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d, M, C; then gamma, mean[d], std[d], centers[M*d], W[M*C], b[C]
    header = struct.pack("<4i", 0x52424631, d, M, C)
    floats = [gamma]
    floats.extend(mu.tolist())
    floats.extend(sd.tolist())
    floats.extend(centers.ravel().tolist())
    floats.extend(W.ravel().tolist())
    floats.extend(b.tolist())
    float_bytes = np.array(floats, dtype=np.float32).tobytes()
    open(sys.argv[4], "wb").write(header + float_bytes)


if __name__ == "__main__":
    main()
```
```c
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52424631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], M = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = 1 + 2L * d + (long)M * d + (long)M * C + C;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *fp = (const float *)(hd + 4);
    const float gamma = fp[0];
    const float *mean = fp + 1;
    const float *std = fp + 1 + d;
    const float *centers = fp + 1 + 2 * d;
    const float *W = fp + 1 + 2 * d + (long)M * d;
    const float *b = fp + 1 + 2 * d + (long)M * d + (long)M * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * M);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int m = 0; m < M; m++) {
            float dist2 = 0.0f;
            const float *cm = centers + (long)m * d;
            for (int j = 0; j < d; j++) {
                float diff = xnorm[j] - cm[j];
                dist2 += diff * diff;
            }
            phi[m] = expf(-gamma * dist2);
        }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int m = 0; m < M; m++) {
            float phim = phi[m];
            const float *Wm = W + (long)m * C;
            for (int c = 0; c < C; c++) scores[c] += phim * Wm[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```