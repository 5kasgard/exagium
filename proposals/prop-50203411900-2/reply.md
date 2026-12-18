```hypothesis
Family: label-cnn1d (tiny 1D CNN with global average pooling).
Why: The anomaly signal is temporal (spike, level shift, frequency change) so local convolutional filters can detect
     short patterns that a per-position linear model misses. A tiny CNN (8 filters, kernel 3, GAP, linear) adds only
     ~180 float32 weights and ~2k FLOPs/item, far below the linear model's 16k features yet captures temporal structure.
Failure sign: If dev accuracy does not exceed label-linear by ≥0.5% (absolute) or inference cost exceeds 2× linear.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: per-position z-score → Conv1D(8 filters, kernel=3, ReLU) → GlobalAvgPool → Linear(2).
Weights exported as float32 arrays in fixed order with magic 0x434E4E31 ('CNN1')."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, last 20% of train.in)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
FILTERS = 8
KERNEL = 3
POOL_OUT = 64 - KERNEL + 1  # 62

rng = np.random.default_rng(SEED)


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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    # Per-position normalization (float32)
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, 64)

    # Initialize weights
    # Conv: (F, K)
    Wc = (rng.standard_normal((FILTERS, KERNEL)) * math.sqrt(2.0 / KERNEL)).astype(np.float32)
    bc = np.zeros(FILTERS, np.float32)
    # FC: (C, F)
    Wf = (rng.standard_normal((C, FILTERS)) * math.sqrt(2.0 / FILTERS)).astype(np.float32)
    bf = np.zeros(C, np.float32)

    params = [Wc, bc, Wf, bf]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, 64)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Forward
            # Conv: (B, F, 62)
            conv_out = np.zeros((B, FILTERS, POOL_OUT), np.float32)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    conv_out[:, f, :] += x[:, k:k+POOL_OUT] * Wc[f, k]
                conv_out[:, f, :] += bc[f]
            relu_out = np.maximum(conv_out, 0.0)
            # Global average pool: (B, F)
            pool = relu_out.mean(axis=2)
            # FC: (B, C)
            logits = pool @ Wf.T + bf
            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient on logits
            dlogits = probs
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B

            # Backward FC
            dWf = dlogits.T @ pool + L2 * Wf
            dbf = dlogits.sum(axis=0)
            dpool = dlogits @ Wf   # (B, F)

            # Backward pool (average)
            drelu = dpool[:, :, None] / POOL_OUT  # (B, F, 1) broadcast to (B, F, 62)

            # Backward ReLU
            dconv = drelu * (conv_out > 0)

            # Backward Conv
            dWc = np.zeros_like(Wc)
            dbc = np.zeros_like(bc)
            for f in range(FILTERS):
                dbc[f] = dconv[:, f, :].sum()
                for k in range(KERNEL):
                    dWc[f, k] = (dconv[:, f, :] * x[:, k:k+POOL_OUT]).sum()
            dWc += L2 * Wc

            grads = [dWc, dbc, dWf, dbf]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, F, K, C, mean[64], std[64], Wc[F*K], bc[F], Wf[C*F], bf[C]
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, FILTERS, KERNEL, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            Wc.astype("<f4").tobytes() +
            bc.astype("<f4").tobytes() +
            Wf.astype("<f4").tobytes() +
            bf.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   uint32 magic=0x434E4E31, int32 d=64, F=8, K=3, C=2
 *   float32 mean[64], std[64], Wc[F*K], bc[F], Wf[C*F], bf[C] */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L*(64+64 + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + 64;
    const float *Wc   = std + 64;
    const float *bc   = Wc + F*K;
    const float *Wf   = bc + F;
    const float *bf   = Wf + C*F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(F * 62 * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize
        float xn[64];
        for (int j = 0; j < 64; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            for (int p = 0; p < 62; p++) {
                float acc = bc[f];
                for (int kk = 0; kk < K; kk++)
                    acc += xn[p+kk] * Wc[f*K + kk];
                conv_out[f*62 + p] = acc > 0 ? acc : 0;
            }
        }

        // Global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int p = 0; p < 62; p++) sum += conv_out[f*62 + p];
            pool[f] = sum / 62.0f;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float acc = bf[c];
            for (int f = 0; f < F; f++) acc += pool[f] * Wf[c*F + f];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```