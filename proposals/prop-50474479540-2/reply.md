```hypothesis
Family: label-conv1d. A 1D convolution over per-byte embeddings captures local temporal patterns (spikes, level shifts, frequency changes) that a linear model misses, while staying tiny (≈10 KB) and fast (≈50 k instructions/item). If dev accuracy does not exceed label-linear by ≥0.5 pp, the hypothesis is falsified.
```

```python
"""label-conv1d: 1D convolution over per-byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: embedding (256×E) → conv1d (F filters, width K) → ReLU → global average pool → linear (C=2).
Exported as float32: magic, d, E, F, K, C; embed[256][E]; Wconv[F][K][E]; bconv[F]; Wfc[F][C]; bfc[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, no tuning split used)
E = 8          # embedding dimension
F = 16         # number of conv filters
K = 3          # kernel width
C = 2          # classes
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
MAX_EPOCHS = 50
SAMPLES = 600000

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    Wconv = (rng.uniform(-1, 1, (F, K, E)) * math.sqrt(6.0 / (K * E))).astype(np.float32)
    bconv = np.zeros(F, np.float32)
    Wfc = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    bfc = np.zeros(C, np.float32)

    params = [embed, Wconv, bconv, Wfc, bfc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute one-hot for labels
    y_onehot = np.eye(C, dtype=np.float32)[y]

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y_onehot[idx]   # (B, C)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, d, E)
            emb = embed[xb]
            # im2col: (B, d-K+1, K*E)
            col = np.lib.stride_tricks.sliding_window_view(emb, (K, E), axis=(1,2)).reshape(B, d-K+1, K*E)
            # Conv: (B, T, F) where T = d-K+1
            conv_out = col @ Wconv.reshape(K*E, F).T + bconv  # (B, T, F)
            relu_out = np.maximum(conv_out, 0)
            # Global average pool over time
            pool = relu_out.mean(axis=1)  # (B, F)
            # FC
            logits = pool @ Wfc + bfc  # (B, C)
            # Softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t logits
            dlogits = (probs - yb) / B  # (B, C)

            # Backprop
            # FC
            dWfc = pool.T @ dlogits + L2 * Wfc
            dbfc = dlogits.sum(axis=0)
            dpool = dlogits @ Wfc.T  # (B, F)

            # Pool (average)
            drelu = np.repeat(dpool[:, np.newaxis, :], d-K+1, axis=1) / (d-K+1)  # (B, T, F)

            # ReLU
            drelu[conv_out <= 0] = 0

            # Conv
            dWconv = np.zeros_like(Wconv)
            dbconv = drelu.sum(axis=(0,1))
            # dcol = drelu @ Wconv_reshaped  (B, T, K*E)
            dcol = drelu @ Wconv.reshape(F, K*E)  # (B, T, K*E)
            # Reshape dcol to (B, T, K, E)
            dcol = dcol.reshape(B, d-K+1, K, E)
            # Accumulate gradients for Wconv and embed
            # Wconv gradient: sum over batch and time of col[b,t] * drelu[b,t] for each filter
            # We can do: dWconv[f] = sum_{b,t} col[b,t].reshape(K,E) * drelu[b,t,f]
            for f in range(F):
                # (B, T, K*E) * (B, T, 1) -> sum over b,t
                dWconv[f] = (col * drelu[:,:,f:f+1]).sum(axis=(0,1)).reshape(K, E)
            dWconv += L2 * Wconv

            # Embedding gradient: scatter dcol back to emb positions
            demb = np.zeros_like(emb)
            for k in range(K):
                demb[:, k:k+d-K+1, :] += dcol[:, :, k, :]
            # Now accumulate demb into embed gradient per byte value
            dembed = np.zeros_like(embed)
            np.add.at(dembed, xb, demb)
            dembed += L2 * embed

            grads = [dembed, dWconv, dbconv, dWfc, dbfc]
            t += 1
            # Adam update
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x434E5631 ("CNV1" little-endian)
    header = struct.pack("<6i", 0x434E5631, d, E, F, K, C)
    body = (
        embed.astype("<f4").tobytes() +
        Wconv.astype("<f4").tobytes() +
        bconv.astype("<f4").tobytes() +
        Wfc.astype("<f4").tobytes() +
        bfc.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 24L + 4L * (256L*E + (long)F*K*E + F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *Wconv = embed + 256L * E;
    const float *bconv = Wconv + (long)F * K * E;
    const float *Wfc = bconv + F;
    const float *bfc = Wfc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_buf = malloc(sizeof(float) * d * E);
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = embed + (long)xi[t] * E;
            memcpy(emb_buf + t * E, e, E * sizeof(float));
        }

        // Conv1d + ReLU
        int T = d - K + 1;
        for (int t = 0; t < T; t++) {
            for (int f = 0; f < F; f++) {
                float sum = bconv[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = Wconv + ((long)f * K + kk) * E;
                    const float *in = emb_buf + (t + kk) * E;
                    for (int e = 0; e < E; e++) sum += in[e] * w[e];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < T; t++) sum += conv_out[t * F + f];
            pool[f] = sum / T;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = bfc[c];
            for (int f = 0; f < F; f++) sum += pool[f] * Wfc[(long)f * C + c];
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