```hypothesis
Family: label-conv1d — a single-layer 1D CNN (kernel=5, 16 filters, ReLU, global max-pool, linear) on per-position z-scored bytes.  
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; 1D conv shares weights across time to detect them with few parameters. Per-position z-scoring (like label-linear) preserves relative shape while normalizing amplitude.  
Failure signal: dev accuracy ≤ label-linear (≈90%) or inference > 2× label-linear cycles.
```
```python
"""label-conv1d: 1D CNN for fixed-size byte sequences (anomaly detection).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only.
Architecture: per-position z-score → Conv1d(1→K, kernel=5, pad=2) → ReLU → GlobalMaxPool → Linear(K→C).
Exports: magic, d, K, ksz, C; mean[d], std[d]; W_conv[K,ksz], b_conv[K]; W_lin[K,C], b_lin[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

K = 16          # number of filters
KSZ = 5         # kernel size (odd)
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
    assert d == 64 and KSZ % 2 == 1

    rng = np.random.default_rng(SEED)

    # Per-position z-scoring (ordinal only per card)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd)[:, :, None]  # (n, d, 1)

    # Init weights
    # Conv: (K, KSZ) for in_channels=1
    W_conv = (rng.uniform(-1, 1, (K, KSZ)) * math.sqrt(6.0 / KSZ)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    # Linear: (K, C)
    W_lin = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    pad = KSZ // 2
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    def forward(z):  # z: (B, d, 1)
        B = z.shape[0]
        # Conv1d with padding (replicate edges for simplicity)
        zp = np.pad(z, ((0, 0), (pad, pad), (0, 0)), mode='edge')  # (B, d+2*pad, 1)
        # Im2col: (B, d, KSZ)
        col = np.lib.stride_tricks.sliding_window_view(zp, KSZ, axis=1).squeeze(-1)  # (B, d, KSZ)
        # Conv: (B, d, K)
        conv_out = np.einsum('bdk,kk->bd', col, W_conv) + b_conv  # (B, d, K)
        # ReLU
        relu = np.maximum(conv_out, 0)
        # Global max pool over time: (B, K)
        pooled = relu.max(axis=1)
        # Linear
        logits = pooled @ W_lin + b_lin  # (B, C)
        return logits, pooled, relu, col

    def softmax_grad(logits, yy):
        # logits: (B, C), yy: (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yy] -= 1.0
        return (probs / B).astype(np.float32)

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Xn[idx], y[idx]
            logits, pooled, relu, col = forward(z)
            g_logits = softmax_grad(logits, yy)  # (B, C)

            # Linear grads
            g_W_lin = pooled.T @ g_logits + L2 * W_lin  # (K, C)
            g_b_lin = g_logits.sum(axis=0)              # (C,)

            # Backprop through pool: max pool gradient routes to max position
            g_pooled = g_logits @ W_lin.T               # (B, K)
            # Relu grad
            g_relu = g_pooled[:, None, :] * (relu > 0)  # (B, d, K)
            # Conv grads
            # g_col: (B, d, KSZ) = g_relu @ W_conv.T
            g_col = np.einsum('bdk,kk->bdk', g_relu, W_conv)  # (B, d, KSZ)
            g_W_conv = np.einsum('bdk,bdk->kk', col, g_relu) + L2 * W_conv  # (K, KSZ)
            g_b_conv = g_relu.sum(axis=(0, 1))       # (K,)

            grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434F4E31  # 'CON1'
    out = struct.pack("<5i", magic, d, K, KSZ, C)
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
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes (64). Output: 1 byte class (0/1).
 * Weight format (LE): magic(0x434F4E31), d, K, KSZ, C;
 * mean[d], std[d] (float32); W_conv[K][KSZ], b_conv[K]; W_lin[K][C], b_lin[C]. */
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
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], KSZ = hd[3], C = hd[3]; /* hd[3] is KSZ, hd[4] is C */
    C = hd[4];
    if (d != 64 || KSZ != 5 || K != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int pad = KSZ / 2;
    long expected = 20L + (long)d * 2 * 4 + (long)K * KSZ * 4 + (long)K * 4 + (long)K * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)K * KSZ;
    const float *W_lin = b_conv + K;
    const float *b_lin = W_lin + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inp = malloc(sizeof(float) * (d + 2 * pad));
    float *conv_out = malloc(sizeof(float) * d * K);
    float *pooled = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize + pad (replicate edges)
        for (int j = 0; j < d; j++) {
            inp[pad + j] = (xi[j] - mean[j]) / std[j];
        }
        for (int j = 0; j < pad; j++) {
            inp[j] = inp[pad];
            inp[pad + d + j] = inp[pad + d - 1];
        }

        // Conv1d + ReLU
        for (int fi = 0; fi < K; fi++) {
            float maxv = -1e30f;
            const float *w = W_conv + (long)fi * KSZ;
            for (int j = 0; j < d; j++) {
                float sum = b_conv[fi];
                for (int m = 0; m < KSZ; m++) {
                    sum += inp[j + m] * w[m];
                }
                float v = sum > 0 ? sum : 0;
                conv_out[(long)j * K + fi] = v;
                if (v > maxv) maxv = v;
            }
            pooled[fi] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int fi = 0; fi < K; fi++) {
                sum += pooled[fi] * W_lin[(long)fi * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```