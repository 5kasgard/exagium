```hypothesis
Family: label-cnn1d. A tiny 1D CNN (16 filters, kernel 5) with global max pooling captures local anomalies (spikes, frequency shifts) better than linear models. Deterministic Adam training on z-scored bytes. If dev accuracy doesn't beat label-linear, the inductive bias is mismatched or the model is too small.
```
```python
"""label-cnn1d: 1D CNN with global max pooling for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
F = 16          # number of filters
K = 5           # kernel size (odd)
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
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Per-position normalization (z-score)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = ((X - mu) / sd).astype(np.float32)   # (n, d)

    # Initialize parameters
    # conv weights: (F, K)
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # linear weights: (F, C)
    W_lin = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Helper: forward pass for a batch
    def forward(z):   # z: (B, d)
        B = z.shape[0]
        # Convolution with zero padding (same length)
        pad = K // 2
        # We'll compute using im2col for simplicity (small sizes)
        col = np.zeros((B, d, K), np.float32)
        for k in range(K):
            idx = np.arange(d) - pad + k
            idx_clipped = np.clip(idx, 0, d-1)
            col[:, :, k] = z[:, idx_clipped]
        # col shape (B, d, K) -> (B*d, K)
        col_flat = col.reshape(-1, K)
        # conv: (B*d, K) @ (K, F) -> (B*d, F) + b_conv
        conv_out = col_flat @ W_conv.T + b_conv   # (B*d, F)
        conv_out = conv_out.reshape(B, d, F)
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pooling over time (axis=1)
        pooled = conv_out.max(axis=1)   # (B, F)
        # Linear
        scores = pooled @ W_lin + b_lin   # (B, C)
        return scores, pooled, conv_out

    # Softmax cross-entropy gradient
    def loss_grad(scores, yy):
        # scores: (B, C), yy: (B,)
        B = scores.shape[0]
        scores = scores - scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        probs[np.arange(B), yy] -= 1.0
        return (probs / B).astype(np.float32)   # dL/dscores

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = X_norm[idx]
            yy = y[idx]
            B = len(yy)

            # Forward
            scores, pooled, conv_out = forward(z)
            # Loss gradient
            dscores = loss_grad(scores, yy)   # (B, C)

            # Backward linear
            dW_lin = pooled.T @ dscores + L2 * W_lin   # (F, C)
            db_lin = dscores.sum(axis=0)               # (C,)
            dpooled = dscores @ W_lin.T                # (B, F)

            # Backward max pooling: route gradient to max positions
            # conv_out shape (B, d, F), pooled shape (B, F)
            # For each (b, f), find argmax over d
            # We'll create a mask
            dconv_out = np.zeros_like(conv_out)
            for b in range(B):
                for f in range(F):
                    max_idx = np.argmax(conv_out[b, :, f])
                    dconv_out[b, max_idx, f] = dpooled[b, f]

            # Backward ReLU
            dconv_out[conv_out == 0] = 0.0

            # Backward convolution: dconv_out (B, d, F) -> col_flat (B*d, F)
            dcol_flat = dconv_out.reshape(-1, F)   # (B*d, F)
            # Gradient wrt W_conv: col_flat.T (K, B*d) @ dcol_flat (B*d, F) -> (K, F)
            dW_conv = dcol_flat.T @ col_flat + L2 * W_conv   # (F, K) after transpose? Wait shapes.
            # Actually col_flat is (B*d, K), W_conv is (F, K). conv_out = col_flat @ W_conv.T
            # So dW_conv = dcol_flat.T @ col_flat  -> (F, K) correct.
            db_conv = dcol_flat.sum(axis=0)   # (F,)

            grads = [dW_conv, db_conv, dW_lin, db_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights file
    # Magic: 0x434E4E31 ('CNN1' little-endian)
    magic = 0x434E4E31
    out = struct.pack("<5i", magic, d, F, K, C)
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
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN with global max pooling. Input: 64 bytes per record. Output: 1 byte class. */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K % 2 == 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int pad = K / 2;
    /* Expected size: 20 + d*4*2 + F*K*4 + F*4 + F*C*4 + C*4 */
    long expected = 20L + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* Normalize */
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mu[j]) / sd[j];
        }
        /* Convolution + ReLU */
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + (long)f * K;
            float bf = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - pad + kk;
                    float val = (idx >= 0 && idx < d) ? norm[idx] : 0.0f;
                    sum += val * wf[kk];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }
        /* Global max pooling */
        for (int f = 0; f < F; f++) {
            float mx = -INFINITY;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }
        /* Linear layer */
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_lin[(long)f * C + c];
            }
            scores[c] = sum;
        }
        /* Argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```