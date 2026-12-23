```hypothesis
Family: label-conv1d (1D convolution + global average pooling + linear).
Why: Anomalies (spikes, level shifts, frequency changes) are local or spectral patterns in a 64-sample sinusoid. A small 1D convolution (kernel 5, 16 filters) learns matched filters for these patterns; global pooling gives translation invariance; the linear head classifies. It has ~260 parameters (vs ~16k for label-linear's per-position tables), so it should be faster and more accurate.
Failure signal: dev accuracy ≤ label-linear (≈0.95) or inference cost ≥ label-linear.
```

```python
"""label-conv1d: 1D convolution (kernel 5, 16 filters) + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: magic 0x434F4E56, d, K, C1, C; float32 mean[d], inv_std[d], W_conv[C1][K], b_conv[C1], W_lin[C1][C], b_lin[C]."""
import json, math, struct, sys
import numpy as np

K, C1, SEED = 5, 16, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd
    Xn = (X.astype(np.float32) - mu) * inv_sd  # (n, d)

    rng = np.random.default_rng(SEED)
    # conv weights: (C1, K)
    W_conv = (rng.uniform(-1, 1, (C1, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(C1, np.float32)
    # linear: (C1, C)
    W_lin = (rng.uniform(-1, 1, (C1, C)) * math.sqrt(6.0 / C1)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb):
        # Xb: (B, d) normalized
        # conv valid: (B, d-K+1, C1)
        B = Xb.shape[0]
        T = d - K + 1
        conv_out = np.zeros((B, T, C1), np.float32)
        for c in range(C1):
            for t in range(T):
                conv_out[:, t, c] = (Xb[:, t:t+K] * W_conv[c]).sum(axis=1)
        conv_out += b_conv
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        pool = conv_out.mean(axis=1)  # (B, C1)
        logits = pool @ W_lin + b_lin  # (B, C)
        return conv_out, pool, logits

    def backward(Xb, conv_out, pool, logits, yb):
        B = Xb.shape[0]
        # softmax grad
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        # linear grads
        g_W_lin = pool.T @ probs + L2 * W_lin
        g_b_lin = probs.sum(axis=0)
        # pool grad
        g_pool = probs @ W_lin.T  # (B, C1)
        # ReLU grad
        g_conv = g_pool[:, None, :] / (d - K + 1)  # (B, 1, C1)
        g_conv = g_conv * (conv_out > 0)  # (B, T, C1)
        # conv weight grads
        g_W_conv = np.zeros_like(W_conv)
        g_b_conv = np.zeros_like(b_conv)
        for c in range(C1):
            for t in range(K):
                g_W_conv[c, t] = (g_conv[:, t, c][:, None] * Xb[:, t:t+1]).sum(axis=0)  # wait, shape mismatch
        # Let's do it efficiently with einsum-like loops (small sizes)
        for b in range(B):
            for c in range(C1):
                g_b_conv[c] += g_conv[b, :, c].sum()
                for t in range(T):
                    g_W_conv[c] += g_conv[b, t, c] * Xb[b, t:t+K]
        g_W_conv += L2 * W_conv
        return [g_W_conv, g_b_conv, g_W_lin, g_b_lin]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = Xn[idx], y[idx]
            conv_out, pool, logits = forward(Xb)
            grads = backward(Xb, conv_out, pool, logits, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    magic = 0x434F4E56  # "CONV"
    hdr = struct.pack("<5i", magic, d, K, C1, C)
    body = (mu.astype("<f4").tobytes() + inv_sd.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() + b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C1 = hd[3], C = hd[4];
    int T = d - K + 1;
    long expected = 20L + 4L * (2L * d + (long)C1 * K + C1 + (long)C1 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *mu = (const float *)(hd + 5);
    const float *inv_sd = mu + d;
    const float *W_conv = inv_sd + d;
    const float *b_conv = W_conv + (long)C1 * K;
    const float *W_lin = b_conv + C1;
    const float *b_lin = W_lin + (long)C1 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(T * C1 * sizeof(float));
    float *pool = malloc(C1 * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) * inv_sd[j];
        // conv + ReLU
        for (int c = 0; c < C1; c++) {
            const float *wc = W_conv + (long)c * K;
            float bc = b_conv[c];
            for (int t = 0; t < T; t++) {
                float sum = bc;
                for (int kk = 0; kk < K; kk++) sum += xn[t + kk] * wc[kk];
                conv_out[t * C1 + c] = sum > 0 ? sum : 0;
            }
        }
        // global average pool
        for (int c = 0; c < C1; c++) {
            float sum = 0;
            for (int t = 0; t < T; t++) sum += conv_out[t * C1 + c];
            pool[c] = sum / T;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int u = 0; u < C1; u++) sum += pool[u] * W_lin[(long)u * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```