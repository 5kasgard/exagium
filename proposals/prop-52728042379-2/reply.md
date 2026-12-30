```hypothesis
Family: label-conv1d (shared byte embedding + 1D conv + global max pooling + linear).
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a translation‑invariant convolution with a shared embedding captures them regardless of position. The model is tiny (~10k parameters) so inference is fast, yet expressive enough to beat the linear baseline (0.9695). If dev accuracy ≤ 0.97, the approach fails.
```

```python
"""label-conv1d: shared embedding, 1D conv (kernel=3, 16 filters), ReLU, global max‑pool, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Architecture constants
E = 8          # embedding dimension
F = 16         # number of conv filters
K = 3          # kernel size (odd)
C = 2          # classes
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
PAD = K // 2   # padding to keep length 64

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # --- Initialization ---
    # Embedding: 256 x E
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / E)).astype(np.float32)
    # Conv weight: F x (E*K)  (flattened)
    fan_in = E * K
    conv_w = (rng.uniform(-1, 1, (F, fan_in)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # Linear weight: F x C
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(x_batch):
        """x_batch: (B, d) uint8 -> logits (B, C)"""
        B = x_batch.shape[0]
        # Embedding lookup: (B, d, E)
        x_emb = emb[x_batch]                     # (B, 64, E)
        # Pad time dimension
        x_pad = np.pad(x_emb, ((0,0), (PAD, PAD), (0,0)), mode='constant')  # (B, 66, E)
        # Sliding windows: (B, 64, E, K) -> (B*64, E*K)
        windows = sliding_window_view(x_pad, window_shape=(K,), axis=1)      # (B, 64, E, K)
        windows_flat = windows.reshape(B * d, -1)                            # (B*64, E*K)
        # Conv: (B*64, E*K) @ (E*K, F) -> (B*64, F)
        conv_out = windows_flat @ conv_w.T + conv_b                          # (B*64, F)
        conv_out = np.maximum(conv_out, 0, dtype=np.float32)                 # ReLU
        # Global max pooling over time: (B, 64, F) -> max over axis=1 -> (B, F)
        pooled = conv_out.reshape(B, d, F).max(axis=1)                       # (B, F)
        # Linear
        logits = pooled @ lin_w + lin_b                                      # (B, C)
        return logits, windows_flat, conv_out.reshape(B, d, F), pooled

    def loss_grad(logits, y_batch):
        """Softmax cross‑entropy gradient w.r.t logits: (B, C)"""
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return (probs / B).astype(np.float32)   # dL/dlogits

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]

            # Forward
            logits, windows_flat, conv_out_btf, pooled = forward_batch(xb)
            # Loss gradient
            g_logits = loss_grad(logits, yb)                     # (B, C)
            # Linear gradients
            g_lin_w = pooled.T @ g_logits + L2 * lin_w           # (F, C)
            g_lin_b = g_logits.sum(axis=0)                       # (C)
            g_pooled = g_logits @ lin_w.T                        # (B, F)

            # Max‑pool gradient: route to the max positions
            # conv_out_btf: (B, 64, F), pooled: (B, F) -> max over 64
            # We need argmax per batch and filter
            max_pos = conv_out_btf.argmax(axis=1)                # (B, F)
            g_conv_out = np.zeros_like(conv_out_btf)             # (B, 64, F)
            for b in range(B):
                for f in range(F):
                    g_conv_out[b, max_pos[b, f], f] = g_pooled[b, f]
            # ReLU mask
            g_conv_out *= (conv_out_btf > 0).astype(np.float32)
            g_conv_out_flat = g_conv_out.reshape(B * d, F)       # (B*64, F)

            # Conv weight gradients
            g_conv_w = g_conv_out_flat.T @ windows_flat + L2 * conv_w   # (F, E*K)
            g_conv_b = g_conv_out_flat.sum(axis=0)                    # (F)

            # Embedding gradients: need to accumulate from windows_flat
            # windows_flat: (B*64, E*K) came from x_emb padded windows.
            # We'll compute gradient w.r.t x_emb (B, 66, E) then accumulate to emb.
            # g_windows_flat = g_conv_out_flat @ conv_w   (B*64, E*K)
            g_windows_flat = g_conv_out_flat @ conv_w                # (B*64, E*K)
            g_windows = g_windows_flat.reshape(B, d, E, K)           # (B, 64, E, K)
            # Now scatter into padded embedding gradient (B, 66, E)
            g_x_pad = np.zeros((B, d + 2*PAD, E), dtype=np.float32)
            # For each kernel offset
            for k_off in range(K):
                g_x_pad[:, k_off:k_off+d, :] += g_windows[:, :, :, k_off]
            # Remove padding
            g_x_emb = g_x_pad[:, PAD:PAD+d, :]                       # (B, 64, E)
            # Accumulate to embedding table
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, xb.ravel(), g_x_emb.reshape(-1, E))

            # Adam update
            grads = [g_emb, g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # --- Export weights ---
    # Magic: 0x434F4E56 ("CONV")
    # Header: d, E, F, K, C (all int32)
    header = struct.pack("<5i", 0x434F4E56, d, E, F, K, C)
    # Arrays in order: emb (256*E), conv_w (F*E*K), conv_b (F), lin_w (F*C), lin_b (C)
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], E = (int)hd[2], F = (int)hd[3], K = (int)hd[4], C = (int)hd[5];
    if (d != 64 || E != 8 || F != 16 || K != 3 || C != 2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    size_t expected = 24
        + 256 * E * 4
        + F * E * K * 4
        + F * 4
        + F * C * 4
        + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + F * E * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    /* Buffers */
    float x_emb[64 * 8];           // embedded sequence (64 x E)
    float conv_out[16];            // per-filter output at one position (F)
    float pooled[16];              // global max per filter (F)
    float scores[2];               // class scores

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Embedding lookup */
        for (int t = 0; t < 64; t++) {
            const float *e = emb + xi[t] * E;
            for (int j = 0; j < E; j++) x_emb[t * E + j] = e[j];
        }

        /* Global max pooling over conv outputs */
        for (int f = 0; f < F; f++) pooled[f] = -INFINITY;

        for (int t = 0; t < 64; t++) {
            /* Convolution at position t with kernel size 3, padding 1 */
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int k_off = 0; k_off < 3; k_off++) {
                    int src = t + k_off - 1;   // because padding=1
                    if (src >= 0 && src < 64) {
                        const float *w = conv_w + f * (E * 3) + k_off * E;
                        const float *in = x_emb + src * E;
                        for (int j = 0; j < E; j++) sum += in[j] * w[j];
                    }
                }
                conv_out[f] = sum > 0.0f ? sum : 0.0f;   // ReLU
                if (conv_out[f] > pooled[f]) pooled[f] = conv_out[f];
            }
        }

        /* Linear layer */
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[f * C + c];
            scores[c] = sum;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```