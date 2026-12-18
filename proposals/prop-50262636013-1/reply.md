```hypothesis
Family: label-poly2 (degree-2 polynomial logistic regression).
Why: 8x8 digit strokes create pairwise pixel correlations (e.g., two adjacent pixels on for a line). Explicit degree-2 features capture these interactions without hidden layers, offering MLP-like accuracy with a single dense matmul at inference.
Failure: If dev accuracy < 0.975 (below label-mlp16) or instructions/item > 50k (above label-gbdt), the trade-off fails.
```

```python
"""label-poly2: degree-2 polynomial logistic regression for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Exports: magic 0x504F4C32, d, nfeat, C; float32 W[nfeat][C], b[C] (pre-standardized)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, BETA1, BETA2, EPS, L2 = 1e-2, 0.9, 0.999, 1e-8, 1e-4
BATCH = 64
SAMPLES, MAX_EPOCHS = 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def poly_features(X):
    """X: (n, d) uint8 -> (n, nfeat) float32, nfeat = d + d*(d+1)/2"""
    n, d = X.shape
    nfeat = d + d * (d + 1) // 2
    F = np.empty((n, nfeat), dtype=np.float32)
    F[:, :d] = X.astype(np.float32)
    idx = d
    for i in range(d):
        xi = X[:, i].astype(np.float32)
        for j in range(i, d):
            F[:, idx] = xi * X[:, j].astype(np.float32)
            idx += 1
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    F = poly_features(X)               # (n, nfeat)
    nfeat = F.shape[1]
    mean = F.mean(axis=0)
    std = F.std(axis=0)
    std[std == 0] = 1.0
    F = (F - mean) / std                # standardized

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (nfeat, C)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            f, yy = F[idx], y[idx]
            # forward
            logits = f @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)                     # (B, C)
            # gradients
            gW = f.T @ grad + L2 * W                   # (nfeat, C)
            gb = grad.sum(axis=0)                      # (C,)
            # Adam update
            t += 1
            mW = BETA1 * mW + (1 - BETA1) * gW
            vW = BETA2 * vW + (1 - BETA2) * (gW * gW)
            mb = BETA1 * mb + (1 - BETA1) * gb
            vb = BETA2 * vb + (1 - BETA2) * (gb * gb)
            mW_hat = mW / (1 - BETA1 ** t)
            vW_hat = vW / (1 - BETA2 ** t)
            mb_hat = mb / (1 - BETA1 ** t)
            vb_hat = vb / (1 - BETA2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + EPS)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + EPS)

    # Pre-standardize weights: W' = W / std, b' = b - sum(mean * W / std)
    W_prime = W / std[:, None]
    b_prime = b - (mean[:, None] * W / std[:, None]).sum(axis=0)

    out = struct.pack("<4i", 0x504F4C32, d, nfeat, C)
    out += W_prime.astype("<f4").tobytes()
    out += b_prime.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input: d bytes (64 for optdigits). Output: 1 byte class (0..9).
 * Weights: magic 0x504F4C32, int32 d, nfeat, C; float32 W[nfeat][C], b[C] (pre-standardized). */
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
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nfeat = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64 || nfeat != d + d * (d + 1) / 2) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 16L + 4L * ((long)nfeat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = (float *)malloc(sizeof(float) * nfeat);
    float *score = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* linear features */
        for (int j = 0; j < d; j++) feat[j] = (float)xi[j];
        /* quadratic features (i <= j) */
        int idx = d;
        for (int ii = 0; ii < d; ii++) {
            float xvi = (float)xi[ii];
            for (int jj = ii; jj < d; jj++) {
                feat[idx++] = xvi * (float)xi[jj];
            }
        }

        /* scores = b + feat @ W */
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < nfeat; f++) {
            float fv = feat[f];
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) score[c] += fv * wf[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```