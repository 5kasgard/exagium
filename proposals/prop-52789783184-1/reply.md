```hypothesis
Family: label-cnn1d (1D CNN with shared temporal weights).
Why: Anomalies (spikes ±8σ, level shifts +6σ, frequency changes) are local temporal patterns. 1D convolutions with weight sharing detect these translation-invariantly, while the linear baseline uses per-position features that cannot share statistical strength across time. Two small conv layers (kernel 7,3) give receptive field 9, enough for spike/edge/frequency signatures.
Failure signal: Dev accuracy ≤ label-linear baseline, or CPU cost >2× label-linear.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (anomaly detection).
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: shared byte embedding (256×4) → Conv1D(16, k=7, pad=3, ReLU)
→ Conv1D(16, k=3, pad=1, ReLU) → GlobalMaxPool → Dense(2).
Deterministic (seed 1), Adam lr=3e-3, L2=1e-4, batch=64, epochs=100.
Weights: magic=0x434E4E31, d, C_in, K1, K2, ks1, ks2, C; then float32 arrays."""
import json, math, struct, sys
from numpy.lib.stride_tricks import sliding_window_view

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
C_IN, K1, K2, KS1, KS2 = 4, 16, 16, 7, 3
MAGIC = 0x434E4E31  # "CNN1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def pad1d(x, k):
    """x: (B, L, C), pad last dim symmetrically for kernel k."""
    p = k // 2
    return np.pad(x, ((0,0), (p,p), (0,0)), mode='constant')

def conv1d(x, w, b):
    """x: (B, L, C_in), w: (K, C_in, ks), b: (K,) -> (B, L, K)"""
    B, L, C_in = x.shape
    K, _, ks = w.shape
    x_pad = pad1d(x, ks)
    # sliding_window_view: (B, L, ks, C_in) -> (B, L, ks*C_in)
    windows = sliding_window_view(x_pad, (ks, C_in), axis=(1,2)).reshape(B, L, -1)
    # w: (K, ks*C_in)
    w_flat = w.reshape(K, -1)
    return windows @ w_flat.T + b  # (B, L, K)

def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) -> grad wrt logits: (B, C)"""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return (probs / B).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    emb = (rng.normal(0, math.sqrt(2.0 / 256), (256, C_IN))).astype(np.float32)
    w1 = (rng.normal(0, math.sqrt(2.0 / (C_IN * KS1)), (K1, C_IN, KS1))).astype(np.float32)
    b1 = np.zeros(K1, np.float32)
    w2 = (rng.normal(0, math.sqrt(2.0 / (K1 * KS2)), (K2, K1, KS2))).astype(np.float32)
    b2 = np.zeros(K2, np.float32)
    w3 = (rng.normal(0, math.sqrt(2.0 / K2), (K2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, w1, b1, w2, b2, w3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_b = X_bytes[idx]  # (B, 64)
            yy = y[idx]
            B = len(idx)

            # Forward
            x_emb = emb[x_b]  # (B, 64, C_in)
            h1 = conv1d(x_emb, w1, b1)
            np.maximum(h1, 0, out=h1)  # ReLU
            h2 = conv1d(h1, w2, b2)
            np.maximum(h2, 0, out=h2)  # ReLU
            pool = h2.max(axis=1)  # (B, K2)
            logits = pool @ w3 + b3  # (B, C)

            # Backward
            g_logits = softmax_cross_entropy_grad(logits, yy)  # (B, C)
            g_w3 = pool.T @ g_logits + L2 * w3
            g_b3 = g_logits.sum(axis=0)
            g_pool = g_logits @ w3.T  # (B, K2)

            # GlobalMaxPool backward: scatter to max positions
            g_h2 = np.zeros_like(h2)
            max_idx = h2.argmax(axis=1)  # (B, K2)
            for b in range(B):
                for k in range(K2):
                    g_h2[b, max_idx[b, k], k] = g_pool[b, k]

            # ReLU backward
            g_h2[h2 <= 0] = 0

            # Conv2 backward
            # g_w2: (K2, K1, KS2), g_b2: (K2,), g_h1: (B, 64, K1)
            g_w2 = np.zeros_like(w2)
            g_b2 = g_h2.sum(axis=(0,1))
            g_h1 = np.zeros((B, 64, K1), np.float32)
            h1_pad = pad1d(h1, KS2)
            for b in range(B):
                for l in range(64):
                    window = h1_pad[b, l:l+KS2]  # (KS2, K1)
                    g_h1[b, l] = g_h2[b, l] @ w2.reshape(K2, -1) @ window.reshape(-1, K1).T  # wrong
            # Use im2col for efficiency
            # g_w2 = sum over B,L of g_h2[b,l] * window
            # g_h1 via conv transpose
            # Simpler: use sliding_window_view again
            h1_pad_all = pad1d(h1, KS2)
            windows = sliding_window_view(h1_pad_all, (KS2, K1), axis=(1,2)).reshape(B, 64, -1)  # (B, 64, KS2*K1)
            g_w2_flat = g_h2.reshape(-1, K2).T @ windows.reshape(-1, KS2*K1)  # (K2, KS2*K1)
            g_w2 = g_w2_flat.reshape(K2, K1, KS2) + L2 * w2
            # g_h1: conv transpose
            w2_flat = w2.reshape(K2, -1)  # (K2, KS2*K1)
            g_h1_pad = g_h2.reshape(-1, K2) @ w2_flat  # (B*64, KS2*K1)
            g_h1_pad = g_h1_pad.reshape(B, 64, KS2, K1)
            # accumulate into g_h1
            g_h1 = np.zeros((B, 64+KS2-1, K1), np.float32)
            for k in range(KS2):
                g_h1[:, k:k+64] += g_h1_pad[:, :, k]
            g_h1 = g_h1[:, KS2//2:KS2//2+64]

            # ReLU backward for h1
            g_h1[h1 <= 0] = 0

            # Conv1 backward
            x_emb_pad = pad1d(x_emb, KS1)
            windows1 = sliding_window_view(x_emb_pad, (KS1, C_IN), axis=(1,2)).reshape(B, 64, -1)  # (B, 64, KS1*C_IN)
            g_w1_flat = g_h1.reshape(-1, K1).T @ windows1.reshape(-1, KS1*C_IN)
            g_w1 = g_w1_flat.reshape(K1, C_IN, KS1) + L2 * w1
            g_b1 = g_h1.sum(axis=(0,1))
            # g_emb: (B*64, KS1*C_IN) @ w1_flat.T
            w1_flat = w1.reshape(K1, -1)
            g_x_emb_pad = g_h1.reshape(-1, K1) @ w1_flat  # (B*64, KS1*C_IN)
            g_x_emb_pad = g_x_emb_pad.reshape(B, 64, KS1, C_IN)
            g_x_emb = np.zeros((B, 64+KS1-1, C_IN), np.float32)
            for k in range(KS1):
                g_x_emb[:, k:k+64] += g_x_emb_pad[:, :, k]
            g_x_emb = g_x_emb[:, KS1//2:KS1//2+64]
            # Embedding gradient: scatter-add
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, x_b.reshape(-1), g_x_emb.reshape(-1, C_IN))
            g_emb += L2 * emb

            grads = [g_emb, g_w1, g_b1, g_w2, g_b2, g_w3, g_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    header = struct.pack("<8i", MAGIC, d, C_IN, K1, K2, KS1, KS2, C)
    body = (emb.tobytes() + w1.tobytes() + b1.tobytes() +
            w2.tobytes() + b2.tobytes() + w3.tobytes() + b3.tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN: Emb(256x4) -> Conv1D(16,k=7,pad=3,ReLU) -> Conv1D(16,k=3,pad=1,ReLU)
 * -> GlobalMaxPool -> Dense(2). Output: argmax class (1 byte per record). */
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

#define MAX(a,b) ((a)>(b)?(a):(b))

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 32 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C_in = hd[2], K1 = hd[3], K2 = hd[4], ks1 = hd[5], ks2 = hd[6], C = hd[7];
    if (d != 64 || C_in != 4 || K1 != 16 || K2 != 16 || ks1 != 7 || ks2 != 3 || C != 2) {
        fprintf(stderr, "unexpected architecture dims\n"); return 3;
    }
    long expected = 32 + 4L*(256*C_in + K1*C_in*ks1 + K1 + K2*K1*ks2 + K2 + K2*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 8);
    const float *emb = p; p += 256 * C_in;
    const float *w1 = p; p += K1 * C_in * ks1;
    const float *b1 = p; p += K1;
    const float *w2 = p; p += K2 * K1 * ks2;
    const float *b2 = p; p += K2;
    const float *w3 = p; p += K2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *emb_buf = malloc(64 * C_in * sizeof(float));
    float *h1 = malloc(64 * K1 * sizeof(float));
    float *h2 = malloc(64 * K2 * sizeof(float));
    float *pool = malloc(K2 * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < 64; t++) {
            const float *e = emb + xi[t] * C_in;
            float *dst = emb_buf + t * C_in;
            for (int c = 0; c < C_in; c++) dst[c] = e[c];
        }

        // Conv1: 64 x C_in -> 64 x K1, kernel 7, pad 3
        for (int t = 0; t < 64; t++) {
            for (int f = 0; f < K1; f++) {
                float sum = b1[f];
                for (int kt = 0; kt < ks1; kt++) {
                    int src_t = t - 3 + kt;
                    if (src_t >= 0 && src_t < 64) {
                        const float *w = w1 + f * C_in * ks1 + kt * C_in;
                        const float *in = emb_buf + src_t * C_in;
                        for (int c = 0; c < C_in; c++) sum += in[c] * w[c];
                    }
                }
                h1[t * K1 + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Conv2: 64 x K1 -> 64 x K2, kernel 3, pad 1
        for (int t = 0; t < 64; t++) {
            for (int f = 0; f < K2; f++) {
                float sum = b2[f];
                for (int kt = 0; kt < ks2; kt++) {
                    int src_t = t - 1 + kt;
                    if (src_t >= 0 && src_t < 64) {
                        const float *w = w2 + f * K1 * ks2 + kt * K1;
                        const float *in = h1 + src_t * K1;
                        for (int c = 0; c < K1; c++) sum += in[c] * w[c];
                    }
                }
                h2[t * K2 + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // GlobalMaxPool over time
        for (int f = 0; f < K2; f++) {
            float mx = h2[f];
            for (int t = 1; t < 64; t++) {
                float v = h2[t * K2 + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // Dense: K2 -> 2
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int f = 0; f < K2; f++) sum += pool[f] * w3[f * C + c];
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