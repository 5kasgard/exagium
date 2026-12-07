```hypothesis
Family: label-quadratic (linear model with local pairwise pixel interactions).
Why: Optdigits 8x8 images have strong spatial structure; adjacent pixels are highly correlated. Adding products of horizontal and vertical neighbor pairs (112 interactions) captures stroke continuity and curvature that a purely linear model misses, while keeping inference extremely cheap (~1760 FMAs/item vs 640 for linear). The expanded feature space (176 dims) is still tiny, so overfitting is unlikely with 2867 samples.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```

```python
"""label-quadratic: linear model on 64 ordinal pixels + 112 local pairwise products (8x8 grid).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Exports: magic 0x51554144, d=64, nfeat=176, C=10; float32 mean[64], inv_std[64], W[176*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x51554144  # "QUAD" little-endian
D = 64
# 64 linear + 56 horizontal + 56 vertical = 176
NFEAT = 176
H_PAIRS = [(r * 8 + c, r * 8 + c + 1) for r in range(8) for c in range(7)]  # 56
V_PAIRS = [(r * 8 + c, (r + 1) * 8 + c) for r in range(7) for c in range(8)]  # 56
PAIRS = H_PAIRS + V_PAIRS


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def expand(X):
    """X: (n, 64) float32 normalized -> (n, 176) with pairwise products."""
    n = X.shape[0]
    Z = np.empty((n, NFEAT), dtype=np.float32)
    Z[:, :D] = X
    col = D
    for i, j in PAIRS:
        Z[:, col] = X[:, i] * X[:, j]
        col += 1
    return Z


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # z-score per pixel
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = ((Xf - mean) / std).astype(np.float32)

    # expand features
    Z = expand(Xn)
    k = Z.shape[1]
    assert k == NFEAT

    rng = np.random.default_rng(SEED)
    # logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    inv_std = (1.0 / std).astype(np.float32)
    mean32 = mean.astype(np.float32)
    out = struct.pack("<4i", MAGIC, D, NFEAT, C)
    out += mean32.tobytes() + inv_std.tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-quadratic inference: ./infer weights.bin in.rec N
 * Input: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9.
 * Weights: magic 0x51554144, d=64, nfeat=176, C=10; float32 mean[64], inv_std[64], W[176*10], b[10]. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x51554144) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], nfeat = (int)hd[2], C = (int)hd[3];
    if (d != 64 || nfeat != 176 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t exp_bytes = 16 + (size_t)d * 4 * 2 + (size_t)nfeat * C * 4 + (size_t)C * 4;
    if (nw != (long)exp_bytes) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + d;
    const float *W = inv_std + d;
    const float *b = W + (size_t)nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[176];
    float scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // linear features: normalized pixels
        for (int j = 0; j < 64; j++) {
            feat[j] = (xi[j] - mean[j]) * inv_std[j];
        }
        // horizontal pairs (56)
        int col = 64;
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 7; c++) {
                int a = r * 8 + c;
                int b_ = r * 8 + c + 1;
                feat[col++] = feat[a] * feat[b_];
            }
        }
        // vertical pairs (56)
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 8; c++) {
                int a = r * 8 + c;
                int b_ = (r + 1) * 8 + c;
                feat[col++] = feat[a] * feat[b_];
            }
        }
        // scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < nfeat; f++) {
            float fv = feat[f];
            if (fv == 0.0f) continue;
            const float *wf = W + (size_t)f * C;
            for (int c = 0; c < C; c++) scores[c] += fv * wf[c];
        }
        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```