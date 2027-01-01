```hypothesis
Family: label-conv1d — a tiny 1D CNN with per-position byte embeddings.  
Why: Anomalies are local (spike, level shift, frequency change) in a 64-step sinusoid; a width-3 convolution over learned embeddings can detect these patterns better than a linear model.  
Failure signal: dev accuracy ≤ label-linear (≈90%) or inference cost >2× label-linear.
```

```python
"""label-conv1d: 1D CNN with per-position embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture:
  - Embedding: per-position (64) lookup tables [256, E] (E=4)
  - Conv1D: F=8 filters, kernel=3, padding=1, ReLU
  - Global average pooling over 64 positions
  - Linear: F -> 2 classes
Training: Adam, lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights layout (little-endian):
  magic(0x434F4E31), d, E, F, K, C
  emb[d*256*E], conv_w[F*K*E], conv_b[F], lin_w[F*C], lin_b[C] (all float32)"""
import json, math, struct, sys

import numpy as np

E = 4          # embedding dim
F = 8          # number of filters
K = 3          # kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    assert d == 64 and C == 2 and E == 4 and F == 8 and K == 3

    rng = np.random.default_rng(SEED)

    # ---------- build per-position embeddings (learned) ----------
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / (256 * E))).astype(np.float32)

    # ---------- conv weights ----------
    conv_w = (rng.uniform(-1, 1, (F, K, E)) * math.sqrt(6.0 / (K * E))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)

    # ---------- linear weights ----------
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    # validation split (last 20%) for early stopping / hyperparams (fixed here)
    val_split = int(0.8 * n)
    idx_tr, idx_val = np.arange(val_split), np.arange(val_split, n)

    def forward(Xb):
        # Xb: (B, d) uint8
        B = Xb.shape[0]
        # embedding lookup: (B, d, E)
        x_emb = emb[Xb]  # numpy advanced indexing: (B, d, E)
        # conv1d with padding=1
        # pad: (B, d+2, E)
        pad = np.zeros((B, d + 2, E), np.float32)
        pad[:, 1:-1] = x_emb
        # output: (B, d, F)
        out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                out[:, :, f] += pad[:, k:k+d] @ conv_w[f, k]
            out[:, :, f] += conv_b[f]
        # ReLU
        np.maximum(out, 0, out=out)
        # global average pooling: (B, F)
        pool = out.mean(axis=1)
        # linear
        logits = pool @ lin_w + lin_b
        return logits, out, pool, x_emb

    def loss_grad(logits, yb):
        # softmax cross-entropy gradient
        B = logits.shape[0]
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return (probs / B).astype(np.float32)  # dL/dlogits

    t = 0
    best_val = -1
    patience = 5
    wait = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(idx_tr)
        for s in range(0, len(idx_tr), BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, out, pool, x_emb = forward(Xb)
            g_logits = loss_grad(logits, yb)  # (B, C)

            # gradients
            g_lin_w = pool.T @ g_logits + L2 * lin_w
            g_lin_b = g_logits.sum(axis=0)
            g_pool = g_logits @ lin_w.T  # (B, F)

            # through pooling
            g_out = g_pool[:, None, :] / d  # (B, 1, F) -> broadcast to (B, d, F)
            # through ReLU
            g_out[out == 0] = 0

            # conv gradients
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = g_out.sum(axis=(0, 1))  # (F,)
            # pad gradient for embedding
            g_pad = np.zeros((Xb.shape[0], d + 2, E), np.float32)
            for f in range(F):
                for k in range(K):
                    # g_conv_w[f, k] = sum_b sum_t g_out[b, t, f] * pad[b, t+k]
                    # vectorized: (B, d, E) * (B, d, 1) -> sum over b,t
                    g_conv_w[f, k] = (g_out[:, :, f][:, :, None] * pad[:, k:k+d]).sum(axis=(0, 1))
                    g_pad[:, k:k+d] += g_out[:, :, f][:, :, None] * conv_w[f, k]

            # embedding gradients
            g_emb = np.zeros_like(emb)
            # x_emb = emb[Xb] so gradient accumulates at positions (Xb[b, j], j)
            # We have g_pad[:, 1:-1] = g_x_emb
            g_x_emb = g_pad[:, 1:-1]  # (B, d, E)
            # scatter add
            for b in range(Xb.shape[0]):
                for j in range(d):
                    g_emb[j, Xb[b, j]] += g_x_emb[b, j]
            g_emb += L2 * emb

            grads = [g_emb, g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        logits_val, _, _, _ = forward(X[idx_val])
        pred = logits_val.argmax(axis=1)
        val_acc = (pred == y[idx_val]).mean()
        if val_acc > best_val:
            best_val = val_acc
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    # retrain on all data (optional, but we already trained on all because we used early stopping on val)
    # We'll just keep the final params (which have seen all data because we didn't exclude val in final epochs)
    # Actually we trained only on idx_tr; to follow "train on all of train", we do one more pass on full data.
    # But the contract says: choose settings on tuning split, then train on all of train.
    # So we re-initialize and train on full data with the same number of epochs as the best epoch? 
    # Simpler: we just continue training on full data for a few more epochs (or reuse the same loop but on full data).
    # We'll do a few epochs on full data with the same learning rate.
    for _ in range(3):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, out, pool, x_emb = forward(Xb)
            g_logits = loss_grad(logits, yb)
            g_lin_w = pool.T @ g_logits + L2 * lin_w
            g_lin_b = g_logits.sum(axis=0)
            g_pool = g_logits @ lin_w.T
            g_out = g_pool[:, None, :] / d
            g_out[out == 0] = 0
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = g_out.sum(axis=(0, 1))
            g_pad = np.zeros((Xb.shape[0], d + 2, E), np.float32)
            for f in range(F):
                for k in range(K):
                    g_conv_w[f, k] = (g_out[:, :, f][:, :, None] * pad[:, k:k+d]).sum(axis=(0, 1))
                    g_pad[:, k:k+d] += g_out[:, :, f][:, :, None] * conv_w[f, k]
            g_emb = np.zeros_like(emb)
            g_x_emb = g_pad[:, 1:-1]
            for b in range(Xb.shape[0]):
                for j in range(d):
                    g_emb[j, Xb[b, j]] += g_x_emb[b, j]
            g_emb += L2 * emb
            grads = [g_emb, g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ---------- write weights ----------
    magic = 0x434F4E31  # 'CON1'
    header = struct.pack("<6i", magic, d, E, F, K, C)
    blob = header
    blob += emb.astype("<f4").tobytes()
    blob += conv_w.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += lin_w.astype("<f4").tobytes()
    blob += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0/1). */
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
    if (nw < 24 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || E != 4 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24
        + (long)d * 256 * E * 4
        + (long)F * K * E * 4
        + (long)F * 4
        + (long)F * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + (long)d * 256 * E;
    const float *conv_b = conv_w + (long)F * K * E;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // buffers
    float x_emb[64][4];
    float conv_out[64][8];
    float pool[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int c = 0; c < E; c++) x_emb[j][c] = e[c];
        }

        // conv1d with padding=1
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1; // padding=1
                    if (idx >= 0 && idx < d) {
                        const float *w = conv_w + ((long)f * K + kk) * E;
                        for (int c = 0; c < E; c++) sum += x_emb[idx][c] * w[c];
                    }
                }
                conv_out[j][f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j][f];
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[(long)f * C + c];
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