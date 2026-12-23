```hypothesis
Family: label-cnn1d (tiny 1D CNN with 4 filters, kernel 3, global max pooling, linear head).
Why: Anomalies are local (spike, level shift, frequency change) in a 64-step sinusoid; a small convolutional layer can detect these patterns better than a position-wise linear model while adding only ~800 multiply-adds per item. The model has ~150 float32 parameters, fits in cache, and trains deterministically with Adam.
Failure signal: If dev accuracy does not exceed label-linear by at least 0.5% (absolute), the extra complexity is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte windows.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> 4 filters, kernel=3, pad=1 -> ReLU -> global max pool -> linear (2 classes).
Exported weights: magic 0x434E4E31, d=64, F=4, K=3, C=2; float32 arrays in order:
  mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
F = 4          # number of filters
K = 3          # kernel size
C = 2          # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position z-scoring on training data
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((X.astype(np.float32) - mean) / std).astype(np.float32)   # (n, d)

    # Initialize parameters
    # Conv: Xavier uniform for fan_in=K, fan_out=F
    limit = math.sqrt(6.0 / (K + F))
    W_conv = rng.uniform(-limit, limit, (F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # Linear: Xavier for fan_in=F, fan_out=C
    limit2 = math.sqrt(6.0 / (F + C))
    W_lin = rng.uniform(-limit2, limit2, (F, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    # Adam state
    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = Z[idx]          # (b, d)
            yb = y[idx]         # (b,)
            bsize = x.shape[0]

            # Forward
            # Conv1d with padding=1 (output length d)
            conv_out = np.zeros((bsize, F, d), np.float32)
            for f in range(F):
                for k in range(K):
                    # input slice: x[:, k : k+d] with padding
                    # we can roll manually
                    if k == 0:
                        src = np.pad(x[:, :d-1], ((0,0),(1,0)), mode='constant')
                    elif k == 1:
                        src = x
                    else: # k==2
                        src = np.pad(x[:, 1:], ((0,0),(0,1)), mode='constant')
                    conv_out[:, f, :] += src * W_conv[f, k]
            conv_out += b_conv.reshape(1, F, 1)
            relu_out = np.maximum(conv_out, 0)

            # Global max pooling over time (axis=2)
            max_vals = relu_out.max(axis=2)          # (bsize, F)
            max_idx = relu_out.argmax(axis=2)        # (bsize, F)

            # Linear
            logits = max_vals @ W_lin + b_lin        # (bsize, C)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsize), yb] -= 1.0
            dlogits = probs / bsize                  # (bsize, C)

            # Backprop linear
            dW_lin = max_vals.T @ dlogits + L2 * W_lin
            db_lin = dlogits.sum(axis=0)
            dmax_vals = dlogits @ W_lin.T            # (bsize, F)

            # Backprop max pooling: gradient only at max index
            drelu = np.zeros_like(relu_out)
            for i in range(bsize):
                for f in range(F):
                    drelu[i, f, max_idx[i, f]] = dmax_vals[i, f]

            # Backprop ReLU
            drelu[relu_out <= 0] = 0

            # Backprop conv
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            # dx not needed for parameter update
            for f in range(F):
                for k in range(K):
                    if k == 0:
                        src = np.pad(x[:, :d-1], ((0,0),(1,0)), mode='constant')
                    elif k == 1:
                        src = x
                    else:
                        src = np.pad(x[:, 1:], ((0,0),(0,1)), mode='constant')
                    # dW_conv[f,k] = sum_{i,t} drelu[i,f,t] * src[i,t]
                    dW_conv[f, k] = np.sum(drelu[:, f, :] * src)
                db_conv[f] = np.sum(drelu[:, f, :])

            grads = [dW_conv, db_conv, dW_lin, db_lin]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights.bin
    # magic, d, F, K, C
    header = struct.pack("<5i", 0x434E4E31, d, F, K, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer.c: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, F, K, C
 *   float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C] */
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 4 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + 4L*(d + d + F*K + F + F*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + F*K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc(F * d * sizeof(float));
    float *max_vals = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        // conv1d with padding=1
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float acc = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - 1 + kk;
                    float val = (idx >= 0 && idx < d) ? norm[idx] : 0.0f;
                    acc += val * W_conv[f*K + kk];
                }
                conv_out[f*d + t] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mv = conv_out[f*d];
            for (int t = 1; t < d; t++) {
                float v = conv_out[f*d + t];
                if (v > mv) mv = v;
            }
            max_vals[f] = mv;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            for (int f = 0; f < F; f++) acc += max_vals[f] * W_lin[f*C + c];
            logits[c] = acc;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```