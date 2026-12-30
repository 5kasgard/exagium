```hypothesis
Family: minicnn. A tiny 1D CNN (16 filters, width 5) with global max pooling and a linear head.
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a small CNN captures them better than per-byte linear models while staying extremely fast (~2000 multiply-adds/item).
Failure signal: If dev accuracy is below 0.97, the architecture lacks capacity or the features are insufficient for this task.
```

```python
"""minicnn family for anomaly detection: 1D CNN with global max pooling.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy+stdlib only.
Weights format (little-endian):
  magic 0x4D494E43, int32: d, K, F, C
  float32: mean[d], std[d]
  float32: W_conv[K][F], b_conv[K]
  float32: W_lin[K][C], b_lin[C]"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
K = 16          # number of filters
F = 5           # filter width
EPOCHS = 30
BATCH = 64
LR = 0.01
MOMENTUM = 0.9
L2 = 1e-4
SEED = 1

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
    C = card["classes"]
    assert d == 64 and C == 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position z-score normalization (compute on all training data)
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X = ((X_bytes - mu) / sd).astype(np.float32)  # (n, d)

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Conv: (K, F)
    W_conv = (rng.uniform(-1, 1, (K, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    # Linear: (K, C)
    W_lin = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    vel = [np.zeros_like(p) for p in params]

    T = n - F + 1  # number of valid conv positions per filter

    def forward(Xb):
        """Xb: (B, d) -> logits (B, C), also returns conv_out (B, K, T) and max_pos (B, K) for backprop"""
        B = Xb.shape[0]
        conv_out = np.zeros((B, K, T), np.float32)
        for k in range(K):
            for t in range(T):
                conv_out[:, k, t] = Xb[:, t:t+F] @ W_conv[k] + b_conv[k]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pooling
        max_pos = np.argmax(conv_out, axis=2)  # (B, K)
        max_vals = np.take_along_axis(conv_out, max_pos[:, :, None], axis=2).squeeze(2)  # (B, K)
        logits = max_vals @ W_lin + b_lin
        return logits, conv_out, max_pos

    def loss_grad(logits, yb):
        """Return dlogits (B, C)"""
        B = logits.shape[0]
        # Softmax
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            B = len(idx)

            # Forward
            logits, conv_out, max_pos = forward(Xb)
            dlogits = loss_grad(logits, yb)  # (B, C)

            # Backprop linear
            max_vals = np.take_along_axis(conv_out, max_pos[:, :, None], axis=2).squeeze(2)  # (B, K)
            dW_lin = max_vals.T @ dlogits + L2 * W_lin
            db_lin = dlogits.sum(axis=0)
            dmax_vals = dlogits @ W_lin.T  # (B, K)

            # Backprop max pooling: only max position gets gradient
            dconv_out = np.zeros_like(conv_out)
            for k in range(K):
                dconv_out[np.arange(B), k, max_pos[:, k]] = dmax_vals[:, k]

            # Backprop ReLU
            dconv_out[conv_out == 0] = 0

            # Backprop conv
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            for k in range(K):
                for t in range(T):
                    # dW_conv[k] += Xb[:, t:t+F].T @ dconv_out[:, k, t]
                    dW_conv[k] += Xb[:, t:t+F].T @ dconv_out[:, k, t:t+1]
                db_conv[k] = dconv_out[:, k].sum()

            dW_conv += L2 * W_conv

            grads = [dW_conv, db_conv, dW_lin, db_lin]

            # SGD with momentum
            for i, (p, g, v) in enumerate(zip(params, grads, vel)):
                v *= MOMENTUM
                v += (1 - MOMENTUM) * g
                p -= LR * v

    # Save weights
    out = struct.pack("<5i", 0x4D494E43, d, K, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* minicnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 20 || hd[0] != 0x4D494E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || C != 2 || K <= 0 || F <= 0 || F > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int T = d - F + 1;
    size_t expected = 20 + (size_t)d * 2 * 4 + (size_t)K * F * 4 + (size_t)K * 4 + (size_t)K * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *sd = mean + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + (size_t)K * F;
    const float *W_lin = b_conv + K;
    const float *b_lin = W_lin + (size_t)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * K * T);
    float *max_vals = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / sd[j];

        // Convolution + ReLU
        for (int f = 0; f < K; f++) {
            const float *w = W_conv + (size_t)f * F;
            float b = b_conv[f];
            for (int t = 0; t < T; t++) {
                float sum = b;
                for (int u = 0; u < F; u++) sum += xnorm[t + u] * w[u];
                conv_out[(size_t)f * T + t] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < K; f++) {
            float mv = conv_out[(size_t)f * T];
            for (int t = 1; t < T; t++) {
                float v = conv_out[(size_t)f * T + t];
                if (v > mv) mv = v;
            }
            max_vals[f] = mv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < K; f++) sum += max_vals[f] * W_lin[(size_t)f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```