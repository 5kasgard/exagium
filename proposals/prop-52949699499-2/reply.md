```hypothesis
Family: label-cnn1d — a tiny 1D CNN (16 filters, kernel 5) with global average pooling and a linear head.
Why: anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear per-position model misses; convolutions capture them efficiently.
Failure mode: if 4000 training windows are too few for the extra parameters, accuracy may drop below the linear baseline.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(16 filters, kernel=5, stride=1, no padding) -> ReLU
-> GlobalAveragePool -> Dense(2) -> softmax. Trained with Adam, L2, fixed seed."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
K = 16          # number of filters
L = 5           # kernel size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
MAGIC = 0x434E4E31  # "CNN1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position z-score statistics on full training set
    rng = np.random.default_rng(SEED)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)   # (n, d)

    # Initialize weights
    # Conv: (K, L), bias (K,)
    W_conv = (rng.uniform(-1, 1, (K, L)) * math.sqrt(6.0 / L)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    # Dense: (K, C), bias (C,)
    W_dense = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    T_out = d - L + 1   # 60

    def forward_batch(xb):
        """xb: (batch, d) -> returns logits (batch, C), and intermediates for backward"""
        batch = xb.shape[0]
        # Conv + ReLU
        conv_out = np.zeros((batch, T_out, K), np.float32)
        for k in range(K):
            w = W_conv[k]
            b = b_conv[k]
            for t in range(T_out):
                conv_out[:, t, k] = xb[:, t:t+L] @ w + b
        np.maximum(conv_out, 0, out=conv_out)   # ReLU in-place
        # Global average pooling
        pooled = conv_out.mean(axis=1)          # (batch, K)
        # Dense
        logits = pooled @ W_dense + b_dense     # (batch, C)
        return logits, conv_out, pooled

    def loss_grad(logits, yb):
        """Softmax cross-entropy gradient wrt logits"""
        batch = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(batch), yb] -= 1.0
        return (probs / batch).astype(np.float32)

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, conv_out, pooled = forward_batch(xb)
            g_logits = loss_grad(logits, yb)

            # Dense gradients
            g_W_dense = pooled.T @ g_logits + L2 * W_dense
            g_b_dense = g_logits.sum(axis=0)

            # Pooling gradient: (batch, K)
            g_pooled = g_logits @ W_dense.T

            # Expand pooling gradient to conv_out shape (batch, T_out, K)
            g_conv_out = g_pooled[:, None, :] / T_out   # broadcast over time

            # ReLU gradient
            g_conv_out *= (conv_out > 0)

            # Conv gradients
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            for k in range(K):
                g_b_conv[k] = g_conv_out[:, :, k].sum()
                for l in range(L):
                    # xb[:, t+l] for each t, sum over batch and t
                    # We can vectorize over t by slicing
                    g_W_conv[k, l] = (xb[:, l:l+T_out] * g_conv_out[:, :, k]).sum()

            grads = [g_W_conv, g_b_conv, g_W_dense, g_b_dense]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Serialize weights
    # Header: magic, d, K, L, C
    header = struct.pack("<5i", MAGIC, d, K, L, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_dense.astype("<f4").tobytes() +
        b_dense.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int T_out = d - L + 1;   // 60

    // Expected size: header(20) + mean(64*4) + sd(64*4) + W_conv(K*L*4) + b_conv(K*4) + W_dense(K*C*4) + b_dense(C*4)
    long expected = 20 + (64+64+K*L+K+K*C+C)*4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += 64;
    const float *sd   = ptr; ptr += 64;
    const float *W_conv = ptr; ptr += K * L;
    const float *b_conv = ptr; ptr += K;
    const float *W_dense = ptr; ptr += K * C;
    const float *b_dense = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(T_out * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / sd[j];
        }

        // Conv + ReLU
        for (int kk = 0; kk < K; kk++) {
            const float *w = W_conv + kk * L;
            float b = b_conv[kk];
            for (int t = 0; t < T_out; t++) {
                float acc = b;
                for (int l = 0; l < L; l++) {
                    acc += xn[t + l] * w[l];
                }
                conv_out[t * K + kk] = acc > 0 ? acc : 0;
            }
        }

        // Global average pooling
        for (int kk = 0; kk < K; kk++) {
            float sum = 0;
            for (int t = 0; t < T_out; t++) {
                sum += conv_out[t * K + kk];
            }
            pooled[kk] = sum / T_out;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float acc = b_dense[c];
            for (int kk = 0; kk < K; kk++) {
                acc += pooled[kk] * W_dense[kk * C + c];
            }
            scores[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = c;
        }
        put_rec(stdout, &best, 1);
    }

    free(wb); free(x); free(xn); free(conv_out); free(pooled); free(scores);
    return 0;
}
```