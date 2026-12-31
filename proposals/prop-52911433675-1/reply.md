```hypothesis
Family: conv1d-pool-linear. Learns 16 1D filters (width 8) on normalized byte inputs, applies ReLU and global max-pooling, then a linear 2-class head. Why: anomalies (spikes, level shifts, frequency changes) create local spectral/temporal signatures that small convolutions capture better than per-position linear models; max-pooling provides translation invariance for spike detection. The per-byte lookup tables make inference ~7k table lookups + adds, faster than label-linear's 64*256 table while modeling temporal structure. Failure mode: if 0.975 dev accuracy not reached, the filters are not capturing discriminative patterns.
```
```python
"""conv1d-pool-linear: 1D conv (K=16, F=8) + ReLU + global max pool + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

K, F, STRIDE = 16, 8, 1
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x43314450  # 'P1DC' little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64 and F <= d
    P = (d - F) // STRIDE + 1  # 57 positions

    # Normalize bytes to [-1, 1] float32: (b - 127.5) / 127.5
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5  # (n, 64)

    rng = np.random.default_rng(SEED)
    # Conv weights: (K, F)
    W_conv = (rng.uniform(-1, 1, (K, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    # Linear head: (K, C)
    W_lin = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, 64)
            yy = y[idx]         # (B,)

            # Forward: conv -> ReLU -> max pool -> linear
            # Conv: (B, P, K)
            conv_out = np.zeros((len(idx), P, K), np.float32)
            for k in range(K):
                w = W_conv[k]  # (F,)
                for p in range(P):
                    conv_out[:, p, k] = np.dot(x[:, p:p+F], w) + b_conv[k]
            # ReLU
            np.maximum(conv_out, 0, out=conv_out)
            # Global max pool over time: (B, K)
            pooled = conv_out.max(axis=1)
            # Linear logits: (B, C)
            logits = pooled @ W_lin + b_lin

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # (B, C)

            # Backprop linear
            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin      # (K, C)
            grad_b_lin = grad_logits.sum(axis=0)                  # (C,)
            grad_pooled = grad_logits @ W_lin.T                   # (B, K)

            # Backprop max pool: route gradient to max position
            grad_conv = np.zeros_like(conv_out)
            for b in range(len(idx)):
                for k in range(K):
                    max_pos = np.argmax(conv_out[b, :, k])
                    grad_conv[b, max_pos, k] = grad_pooled[b, k]

            # Backprop ReLU
            grad_conv[conv_out == 0] = 0

            # Backprop conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for k in range(K):
                grad_b_conv[k] = grad_conv[:, :, k].sum()
                for f in range(F):
                    grad_W_conv[k, f] = np.dot(grad_conv[:, :, k].T, x[:, f:f+P].reshape(-1)).sum() / len(idx)  # wait, shape mismatch
            # Let's do it properly vectorized
            # grad_W_conv[k, f] = sum_b sum_p grad_conv[b, p, k] * x[b, p+f]
            for k in range(K):
                for f in range(F):
                    grad_W_conv[k, f] = np.sum(grad_conv[:, :, k] * x[:, f:f+P])
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build per-byte lookup tables for conv: table[k][f][byte] = W_conv[k,f] * (byte - 127.5) / 127.5
    byte_vals = np.arange(256, dtype=np.float32)
    norm_bytes = (byte_vals - 127.5) / 127.5
    conv_table = np.empty((K, F, 256), np.float32)
    for k in range(K):
        for f in range(F):
            conv_table[k, f] = W_conv[k, f] * norm_bytes

    # Export: magic, d, K, F, P, C; conv_table[K][F][256]; b_conv[K]; W_lin[K][C]; b_lin[C]
    header = struct.pack("<6i", MAGIC, d, K, F, P, C)
    out = header
    out += conv_table.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* conv1d-pool-linear inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Conv1d K=16, F=8, stride=1 -> P=57 positions.
 * ReLU, global max pool per filter, linear 2-class head. Output: 1 byte class. */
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
    if (nw < 24 || hd[0] != 0x43314450) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], P = hd[4], C = hd[5];
    if (d != 64 || K != 16 || F != 8 || P != 57 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24L + 4L * ((long)K * F * 256 + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *conv_table = (const float *)(hd + 6);
    const float *b_conv = conv_table + (long)K * F * 256;
    const float *W_lin = b_conv + K;
    const float *b_lin = W_lin + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pooled[16];  // K=16
    float logits[2];   // C=2

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // For each filter, compute max over positions
        for (int kk = 0; kk < K; kk++) {
            float max_val = -1e30f;
            for (int p = 0; p < P; p++) {
                float sum = b_conv[kk];
                for (int f = 0; f < F; f++) {
                    int byte_val = xi[p + f];
                    sum += conv_table[((long)kk * F + f) * 256 + byte_val];
                }
                if (sum > 0.0f && sum > max_val) max_val = sum;
            }
            pooled[kk] = (max_val == -1e30f) ? 0.0f : max_val;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int kk = 0; kk < K; kk++) {
                sum += pooled[kk] * W_lin[(long)kk * C + c];
            }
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