```hypothesis
Family: label-cnn1d (1D convolutional net with global max-pooling).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that a small 1D CNN can capture better than a linear model. A few filters (8) with kernel 5 and global max-pooling yield 8 features, then a linear head. This adds minimal parameters and inference cost (≈ 8×64×5 MACs) while modelling local structure.
Failure signal: Dev accuracy ≤ label-linear or CPU cost per item > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN with global max-pooling for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1D (8 filters, kernel 5, ReLU) → global max-pool → linear (2 classes).
Deterministic (seed 1), Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights layout (little-endian):
  magic=0x434E4E31, d, F, K, C, mean[d], std[d], W[F][K], b[F], W2[F][C], b2[C]  (all float32)."""
import json, math, struct, sys

import numpy as np

F, K = 8, 5          # filters, kernel size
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

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd           # (n, d)

    # parameters
    W = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)   # (F, K)
    b = np.zeros(F, np.float32)
    W2 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)  # (F, C)
    b2 = np.zeros(C, np.float32)
    params = [W, b, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx]                       # (B, d)
            yb = y[idx]
            B = xb.shape[0]

            # conv forward: (B, d) → (B, F, d-K+1)
            conv_out = np.zeros((B, F, d - K + 1), np.float32)
            for f in range(F):
                for t in range(d - K + 1):
                    conv_out[:, f, t] = xb[:, t:t+K] @ W[f] + b[f]
            h = np.maximum(conv_out, 0)        # ReLU
            pool = h.max(axis=2)               # (B, F)
            logits = pool @ W2 + b2            # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B            # (B, C)

            # backprop
            grad_W2 = pool.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W2.T      # (B, F)
            grad_h = grad_pool[:, :, None] * (h > 0)   # (B, F, d-K+1)
            grad_W = np.zeros_like(W)
            grad_b = np.zeros_like(b)
            for f in range(F):
                for t in range(d - K + 1):
                    grad_W[f] += xb[:, t:t+K].T @ grad_h[:, f, t]
                    grad_b[f] += grad_h[:, f, t].sum()
            grad_W += L2 * W

            grads = [grad_W, grad_b, grad_W2, grad_b2]

            # Adam update
            t = 0
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                t += 1
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", 0x434E4E31, d, F, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0/1).
 * Weights layout (little-endian):
 *   int32 magic=0x434E4E31, d, F, K, C
 *   float32 mean[d], std[d], W[F][K], b[F], W2[F][C], b2[C] */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W    = std + d;                    // [F][K]
    const float *b    = W + (long)F * K;            // [F]
    const float *W2   = b + F;                      // [F][C]
    const float *b2   = W2 + (long)F * C;           // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *conv = malloc(sizeof(float) * F * (d - K + 1));
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv1d + ReLU
        int T = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *wf = W + (long)f * K;
            for (int t = 0; t < T; t++) {
                float acc = b[f];
                for (int kk = 0; kk < K; kk++) acc += xn[t + kk] * wf[kk];
                conv[(long)f * T + t] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global max-pool
        for (int f = 0; f < F; f++) {
            float m = conv[(long)f * T];
            for (int t = 1; t < T; t++) {
                float v = conv[(long)f * T + t];
                if (v > m) m = v;
            }
            pool[f] = m;
        }

        // linear head
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int f = 0; f < F; f++) acc += pool[f] * W2[(long)f * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```