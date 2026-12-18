```hypothesis
Family: label-cnn1d. A 1D CNN with shared byte embeddings, a single convolutional layer (kernel 3, 16 filters), global average pooling, and a linear classifier. This exploits local translation invariance to detect spikes, level shifts, and frequency changes in sinusoidal windows, which are local or global patterns. The model has ~2.5K parameters, so it trains fast and infers with ~25k FLOPs per item, comparable to label-linear but with non-linear feature extraction. If dev accuracy does not exceed label-linear by >1%, the CNN's inductive bias is insufficient for this task.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on last 20% of train.in)
E = 8          # embedding dimension
F = 16         # number of filters
K = 3          # kernel size
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Split: last 20% for validation (file order)
    val_start = int(0.8 * n)
    X_train, y_train = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]

    # Initialize parameters
    scale_emb = math.sqrt(6.0 / 256)
    emb = (rng.uniform(-1, 1, (256, E)) * scale_emb).astype(np.float32)

    scale_conv = math.sqrt(6.0 / (K * E))
    conv_w = (rng.uniform(-1, 1, (F, K, E)) * scale_conv).astype(np.float32)
    conv_b = np.zeros(F, np.float32)

    scale_fc = math.sqrt(6.0 / F)
    fc_w = (rng.uniform(-1, 1, (C, F)) * scale_fc).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_batch, training=True):
        # X_batch: (B, 64) uint8
        B = X_batch.shape[0]
        # Embedding lookup
        emb_seq = emb[X_batch]  # (B, 64, E)
        # Conv1d with padding=1 (zero pad)
        conv_out = np.zeros((B, 64, F), np.float32)
        for f in range(F):
            for k in range(K):
                pos = k - 1  # -1, 0, 1
                if pos == -1:
                    # pad left: use zeros for first position
                    src = np.zeros_like(emb_seq[:, 0:1, :])
                    dst = conv_out[:, 0:1, f]
                elif pos == 0:
                    src = emb_seq
                    dst = conv_out[:, :, f]
                else:  # pos == 1
                    src = emb_seq
                    dst = conv_out[:, :-1, f]
                    src = src[:, 1:, :]
                # dst += src @ conv_w[f, k].T
                dst += src @ conv_w[f, k].T
        conv_out += conv_b
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling
        pooled = relu_out.mean(axis=1)  # (B, F)
        # Linear
        logits = pooled @ fc_w.T + fc_b  # (B, C)
        return logits, pooled, relu_out, emb_seq

    def loss_and_grad(logits, y_batch):
        B = logits.shape[0]
        # Softmax cross-entropy
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # Gradient of loss w.r.t logits
        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B
        return loss, dlogits

    def backward(dlogits, pooled, relu_out, emb_seq, X_batch):
        B = X_batch.shape[0]
        # fc_w, fc_b
        dfc_w = dlogits.T @ pooled  # (C, F)
        dfc_b = dlogits.sum(axis=0)
        # pooled
        dpooled = dlogits @ fc_w  # (B, F)
        # relu_out (global avg pool)
        drelu = dpooled[:, None, :] / 64.0  # (B, 1, F) broadcast to (B, 64, F)
        drelu = drelu * (relu_out > 0)  # ReLU grad
        # conv_w, conv_b
        dconv_w = np.zeros_like(conv_w)
        dconv_b = drelu.sum(axis=(0,1))
        demb_seq = np.zeros_like(emb_seq)
        for f in range(F):
            for k in range(K):
                pos = k - 1
                if pos == -1:
                    # contribution to first position only
                    src = np.zeros_like(emb_seq[:, 0:1, :])
                    dst_grad = drelu[:, 0:1, f]
                elif pos == 0:
                    src = emb_seq
                    dst_grad = drelu[:, :, f]
                else:  # pos == 1
                    src = emb_seq[:, 1:, :]
                    dst_grad = drelu[:, :-1, f]
                # dconv_w[f, k] += src.T @ dst_grad
                dconv_w[f, k] += src.T @ dst_grad
                # demb_seq
                if pos == -1:
                    demb_seq[:, 0:1, :] += dst_grad[:, :, None] * conv_w[f, k]
                elif pos == 0:
                    demb_seq += dst_grad[:, :, None] * conv_w[f, k]
                else:
                    demb_seq[:, 1:, :] += dst_grad[:, :, None] * conv_w[f, k]
        # Embedding gradient: scatter add
        demb = np.zeros_like(emb)
        np.add.at(demb, X_batch, demb_seq.reshape(-1, E))
        # L2 regularization gradients
        dfc_w += L2 * fc_w
        dconv_w += L2 * conv_w
        demb += L2 * emb
        return [demb, dconv_w, dconv_b, dfc_w, dfc_b]

    # Training loop on train split
    n_train = X_train.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            logits, pooled, relu_out, emb_seq = forward(Xb)
            loss, dlogits = loss_and_grad(logits, yb)
            grads = backward(dlogits, pooled, relu_out, emb_seq, Xb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Retrain on full dataset (same hyperparameters, fresh initialization? We'll continue from current params for simplicity, but contract says train on all of train. We'll reinitialize and train on full.)
    # Reinitialize
    emb = (rng.uniform(-1, 1, (256, E)) * scale_emb).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, K, E)) * scale_conv).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (C, F)) * scale_fc).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [emb, conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n_full = X.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, pooled, relu_out, emb_seq = forward(Xb)
            loss, dlogits = loss_and_grad(logits, yb)
            grads = backward(dlogits, pooled, relu_out, emb_seq, Xb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    # Magic: 0x434E4E31 (CNN1)
    # d, E, F, K, C as int32
    # Then floats: emb (256*E), conv_w (F*K*E), conv_b (F), fc_w (C*F), fc_b (C)
    out = struct.pack("<6i", 0x434E4E31, d, E, F, K, C)
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || K != 3 || C != 2 || E <= 0 || F <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 24
        + 256 * E * 4
        + F * K * E * 4
        + F * 4
        + C * F * 4
        + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += 256 * E;
    const float *conv_w = p; p += F * K * E;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += C * F;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *emb_seq = malloc(64 * E * sizeof(float));
    float *conv_out = malloc(64 * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < 64; t++) {
            const float *e = emb + xi[t] * E;
            memcpy(emb_seq + t * E, e, E * sizeof(float));
        }

        // Conv1d with padding=1 (zero)
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < 64; t++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < 3; kk++) {
                    int pos_in = t - 1 + kk;
                    if (pos_in >= 0 && pos_in < 64) {
                        const float *w = conv_w + (f * 3 + kk) * E;
                        const float *e = emb_seq + pos_in * E;
                        for (int c = 0; c < E; c++) acc += e[c] * w[c];
                    }
                }
                conv_out[t * F + f] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < 64; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / 64.0f;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * fc_w[c * F + f];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```