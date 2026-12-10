```hypothesis
The label-cnn family uses a tiny 1D convolutional network over learned character embeddings to capture local n‑gram patterns and compose them hierarchically. This should beat Kneser‑Ney (dev 0.5157) by learning distributed representations and non‑linear feature combinations while staying extremely fast at inference. If dev accuracy does not exceed 0.5157, the hypothesis fails.
```

```python
"""label-cnn: tiny 1D CNN over character embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: embed(256→32) → conv1d(32→64, k=3, pad=1) → ReLU → global avg pool → linear(64→65).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=10.
Weights format: magic 0x434E4E31, d, E, H, K, C; then float32 arrays:
emb[256*E], conv_w[H*E*K], conv_b[H], lin_w[H*C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

EMB_DIM = 32
HIDDEN = 64
KERNEL_SIZE = 3
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 10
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]          # 16
    rng = np.random.default_rng(SEED)

    # Parameters
    emb = rng.normal(0, 0.01, (256, EMB_DIM)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0 / (EMB_DIM * KERNEL_SIZE)), (HIDDEN, EMB_DIM, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(HIDDEN, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]          # (B, 16)
            y_batch = y[idx]          # (B,)
            B = len(idx)

            # ---- Forward ----
            # Embedding lookup: (B, 16, E)
            x_emb = emb[x_batch]

            # Pad and create windows for convolution: (B, 16, 3, E)
            x_pad = np.pad(x_emb, ((0,0), (1,1), (0,0)), mode='constant')
            windows = np.stack([x_pad[:, i:i+KERNEL_SIZE] for i in range(d)], axis=1)   # (B, 16, 3, E)
            windows_flat = windows.reshape(B * d, -1)                                   # (B*16, 3*E)

            conv_w_flat = conv_w.reshape(HIDDEN, -1)                                    # (H, 3*E)
            conv_out_flat = windows_flat @ conv_w_flat.T + conv_b                       # (B*16, H)
            conv_out = np.maximum(conv_out_flat, 0)                                     # ReLU
            conv_out_reshaped = conv_out.reshape(B, d, HIDDEN)                          # (B, 16, H)

            pooled = conv_out_reshaped.mean(axis=1)                                     # (B, H)
            logits = pooled @ lin_w + lin_b                                             # (B, C)

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            dlogits = probs / B                                                         # (B, C)

            # ---- Backward ----
            # Linear layer
            dlin_w = pooled.T @ dlogits + L2 * lin_w
            dlin_b = dlogits.sum(axis=0)
            dpooled = dlogits @ lin_w.T                                                 # (B, H)

            # Global average pooling
            dconv_out_reshaped = dpooled[:, None, :] / d                                # (B, 1, H) -> broadcast
            dconv_out_flat = dconv_out_reshaped.reshape(B * d, HIDDEN)                  # (B*16, H)
            dconv_out_flat_prelu = dconv_out_flat * (conv_out_flat > 0)                 # ReLU grad

            # Convolution weights
            dconv_w_flat = dconv_out_flat_prelu.T @ windows_flat + L2 * conv_w_flat
            dconv_b = dconv_out_flat_prelu.sum(axis=0)
            dwindows_flat = dconv_out_flat_prelu @ conv_w_flat                          # (B*16, 3*E)
            dwindows = dwindows_flat.reshape(B, d, KERNEL_SIZE, EMB_DIM)                # (B, 16, 3, E)

            # Embedding gradients (scatter-add from windows)
            dx_emb = np.zeros_like(x_emb)                                               # (B, 16, E)
            for k in range(KERNEL_SIZE):
                pos = np.arange(d) + k - 1
                mask = (pos >= 0) & (pos < d)
                dx_emb[:, pos[mask]] += dwindows[:, mask, k, :]

            demb = np.zeros_like(emb)
            np.add.at(demb, x_batch.ravel(), dx_emb.reshape(-1, EMB_DIM))

            # ---- Adam update ----
            grads = [demb, dconv_w_flat.reshape(HIDDEN, EMB_DIM, KERNEL_SIZE), dconv_b, dlin_w, dlin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # ---- Save weights ----
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, d, EMB_DIM, HIDDEN, KERNEL_SIZE, C)
    blob = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + blob)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, E, H, K, C
 *   float32 emb[256*E], conv_w[H*E*K], conv_b[H], lin_w[H*C], lin_b[C] */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || K != 3 || C != 65 || E != 32 || H != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24L + 4L * (256L * E + (long)H * E * K + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)H * E * K;
    const float *lin_w = conv_b + H;
    const float *lin_b = lin_w + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * H * sizeof(float));
    float *pooled = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int p = 0; p < d; p++) {
            const float *e = emb + (long)xi[p] * E;
            memcpy(x_emb + p * E, e, E * sizeof(float));
        }

        // Conv1D with padding=1, kernel=3
        for (int p = 0; p < d; p++) {
            for (int h = 0; h < H; h++) {
                float sum = conv_b[h];
                for (int kk = 0; kk < K; kk++) {
                    int src = p + kk - 1;
                    if (src >= 0 && src < d) {
                        const float *w = conv_w + ((long)h * E * K + kk * E);
                        const float *xe = x_emb + src * E;
                        for (int e = 0; e < E; e++) sum += xe[e] * w[e];
                    }
                }
                conv_out[p * H + h] = sum > 0 ? sum : 0;  // ReLU
            }
        }

        // Global average pooling
        memset(pooled, 0, H * sizeof(float));
        for (int p = 0; p < d; p++) {
            for (int h = 0; h < H; h++) pooled[h] += conv_out[p * H + h];
        }
        for (int h = 0; h < H; h++) pooled[h] /= d;

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int h = 0; h < H; h++) sum += pooled[h] * lin_w[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```