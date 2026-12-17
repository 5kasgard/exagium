```hypothesis
Family: label-quad (quadratic logistic regression on z-scored bytes).
Why: Anomalies (spikes, level shifts, frequency changes) create localized deviations; pairwise interactions capture shape context (e.g., spike adjacency, shift edges) that linear terms miss.
Failure: Dev accuracy not above label-linear, or inference cost >2x label-linear.
```

```python
"""label-quad: quadratic logistic regression on z-scored bytes.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    # z-scoring
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd
    Z = (X.astype(np.float64) - mu) * inv_sd  # (n, d)
    # quadratic feature indices: upper triangle of d x d
    triu_i, triu_j = np.triu_indices(d)
    n_quad = len(triu_i)
    n_feat = d + n_quad
    # initialize weights
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (n_feat, C)) * math.sqrt(6.0 / n_feat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    n = Z.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]  # (B, d)
            yy = y[idx]
            # build features: linear + quadratic
            outer = z[:, :, None] * z[:, None, :]  # (B, d, d)
            quad = outer[:, triu_i, triu_j]  # (B, n_quad)
            feat = np.hstack([z, quad]).astype(np.float32)  # (B, n_feat)
            # forward
            logits = feat @ W + b  # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient
            grad = probs
            grad[np.arange(len(yy)), yy] -= 1.0
            grad /= len(yy)
            # gradients
            gW = feat.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * (gW * gW)
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * (gb * gb)
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    # save weights
    magic = 0x51554144  # "QUAD"
    out = struct.pack("<4i", magic, d, n_feat, C)
    out += mu.astype(np.float32).tobytes()
    out += inv_sd.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    out += b.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-quad: quadratic logistic regression on z-scored bytes.
 * ./infer weights.bin in.rec N
 * Weights format: magic 0x51554144, int32 d, n_feat, C; float32 mean[d], inv_sd[d], W[n_feat][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x51554144) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_feat = hd[2], C = hd[3];
    if (d != 64 || n_feat != 2144 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2L * d + (long)n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *mean = (float *)(hd + 4);
    float *inv_sd = mean + d;
    float *W = inv_sd + d;
    float *b = W + (long)n_feat * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64];
    float scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // z-score
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) * inv_sd[j];
        }
        // linear scores
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < d; j++) {
            float zj = z[j];
            scores[0] += zj * W[j * 2];
            scores[1] += zj * W[j * 2 + 1];
        }
        // quadratic scores
        for (int i1 = 0; i1 < d; i1++) {
            float zi = z[i1];
            for (int j1 = i1; j1 < d; j1++) {
                float prod = zi * z[j1];
                long idx = 64 + (long)i1 * d - (long)i1 * (i1 - 1) / 2 + (j1 - i1);
                scores[0] += prod * W[idx * 2];
                scores[1] += prod * W[idx * 2 + 1];
            }
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```