```hypothesis
Family: character-level CNN with embeddings, 1D convolution (kernel=3), ReLU, global max pooling, and linear output.
Why: The 16-byte context is short; CNNs capture local n-gram features with weight sharing across positions, outperforming fixed n-grams by learning distributed representations and non-linear combinations.
Failure: If dev accuracy is below 0.5157 (label-kn) or CPU cost per item exceeds label-gbdt's 131k Ir/item.
```

```python
"""Character-level CNN for next-byte prediction: embed(256->E), conv1d(K=3, F filters), ReLU, global max pool, linear(C).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only. Trains on all data after validating hyperparams on last 20%."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 32          # embedding dim
F = 64          # conv filters
K = 3           # kernel size (odd)
BATCH = 64
EPOCHS = 20
LR = 1e-3
L2 = 1e-4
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
    d = card["input"]["bytes"]
    assert d == 16

    rng = np.random.default_rng(SEED)

    # Split: last 20% for validation (file order)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(Xb, training=True):
        B = Xb.shape[0]
        # Embedding lookup
        x_emb = emb[Xb]                     # (B, 16, E)
        # Pad for same convolution
        pad = K // 2
        x_pad = np.pad(x_emb, ((0,0),(pad,pad),(0,0)), mode='constant')
        # Im2col via stride_tricks
        from numpy.lib.stride_tricks import as_strided
        strides = x_pad.strides
        windows = as_strided(x_pad, shape=(B, 16, K, E), strides=(strides[0], strides[1], strides[1], strides[2]))
        # Convolution
        conv_out = np.einsum('bike,fek->bif', windows, conv_w) + conv_b  # (B, 16, F)
        relu_out = np.maximum(conv_out, 0)
        # Global max pooling
        pool_out = np.max(relu_out, axis=1)   # (B, F)
        pool_argmax = np.argmax(relu_out, axis=1)  # (B, F)
        # Linear
        logits = pool_out @ fc_w.T + fc_b     # (B, C)
        return logits, (x_emb, windows, conv_out, relu_out, pool_out, pool_argmax)

    def loss_and_grad(Xb, yb):
        B = Xb.shape[0]
        logits, cache = forward(Xb)
        # Softmax cross-entropy
        max_logits = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        log_probs = np.log(probs + 1e-12)
        loss = -np.mean(log_probs[np.arange(B), yb])
        # L2 regularization
        loss += 0.5 * L2 * (np.sum(conv_w**2) + np.sum(fc_w**2))
        # Gradient on logits
        dlogits = probs
        dlogits[np.arange(B), yb] -= 1.0
        dlogits /= B
        # Linear grad
        _, _, _, _, pool_out, _ = cache
        dfc_w = dlogits.T @ pool_out + L2 * fc_w
        dfc_b = np.sum(dlogits, axis=0)
        dpool = dlogits @ fc_w                # (B, F)
        # Max pooling grad
        _, _, _, relu_out, _, pool_argmax = cache
        drelu = np.zeros_like(relu_out)
        drelu[np.arange(B)[:,None], pool_argmax, np.arange(F)] = dpool
        # ReLU grad
        _, _, conv_out, _, _, _ = cache
        drelu[conv_out <= 0] = 0
        # Convolution grad
        _, windows, _, _, _, _ = cache
        dconv_w = np.einsum('bif,bike->fek', drelu, windows) + L2 * conv_w
        dconv_b = np.sum(drelu, axis=(0,1))
        dwindows = np.einsum('bif,fek->bike', drelu, conv_w)  # (B, 16, K, E)
        # Embedding grad (col2im via loop over K)
        B, _, _, E_ = dwindows.shape
        dx_pad = np.zeros((B, 16 + 2*pad, E_), dtype=np.float32)
        for k in range(K):
            dx_pad[:, k:k+16, :] += dwindows[:, :, k, :]
        dx_emb = dx_pad[:, pad:pad+16, :]
        demb = np.zeros_like(emb)
        np.add.at(demb, Xb.ravel(), dx_emb.reshape(-1, E))
        return loss, [demb, dconv_w, dconv_b, dfc_w, dfc_b]

    def evaluate(Xe, ye):
        correct = 0
        for s in range(0, len(Xe), BATCH):
            Xb, yb = Xe[s:s+BATCH], ye[s:s+BATCH]
            logits, _ = forward(Xb, training=False)
            pred = np.argmax(logits, axis=1)
            correct += np.sum(pred == yb)
        return correct / len(Xe)

    # Train on training split, monitor validation
    print(f"Train size: {len(X_tr)}, Val size: {len(X_va)}", file=sys.stderr)
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_tr))
        epoch_loss = 0.0
        nb = 0
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            loss, grads = loss_and_grad(Xb, yb)
            epoch_loss += loss
            nb += 1
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        val_acc = evaluate(X_va, y_va)
        print(f"Epoch {epoch+1}: loss={epoch_loss/nb:.4f}, val_acc={val_acc:.4f}", file=sys.stderr)

    # Retrain on all data
    print("Retraining on all data...", file=sys.stderr)
    # Re-initialize for fresh training on all data (could also continue, but contract says train on all)
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [emb, conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        nb = 0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(Xb, yb)
            epoch_loss += loss
            nb += 1
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        print(f"Epoch {epoch+1}: loss={epoch_loss/nb:.4f}", file=sys.stderr)

    # Save weights
    # Format: magic, version, E, F, K, C, then float32 arrays in order:
    # emb (256*E), conv_w (F*E*K), conv_b (F), fc_w (C*F), fc_b (C)
    magic = 0x434E4E31  # "CNN1"
    version = 1
    header = struct.pack("<6i", magic, version, E, F, K, C)
    blob = header
    blob += emb.astype("<f4").tobytes()
    blob += conv_w.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += fc_w.astype("<f4").tobytes()
    blob += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* Character-level CNN inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, version=1, E, F, K, C
 *   float32 emb[256][E]
 *   float32 conv_w[F][E][K]
 *   float32 conv_b[F]
 *   float32 fc_w[C][F]
 *   float32 fc_b[C] */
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
    if (nw < 24 || hd[0] != 0x434E4E31 || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    int E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (E <= 0 || F <= 0 || K != 3 || C != 65) { fprintf(stderr, "bad hyperparams\n"); return 3; }
    int d = 16;
    int pad = K / 2;
    long expected = 24
        + 4L * (256L * E
        + (long)F * E * K
        + F
        + (long)C * F
        + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(sizeof(float) * 16 * E);
    float *x_pad = malloc(sizeof(float) * (16 + 2*pad) * E);
    float *conv_out = malloc(sizeof(float) * 16 * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int p = 0; p < 16; p++) {
            const float *e = emb + (long)xi[p] * E;
            memcpy(x_emb + p * E, e, E * sizeof(float));
        }
        // Pad
        memset(x_pad, 0, (16 + 2*pad) * E * sizeof(float));
        memcpy(x_pad + pad * E, x_emb, 16 * E * sizeof(float));

        // Convolution + ReLU
        for (int p = 0; p < 16; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *win = x_pad + (p + kk) * E;
                    const float *w = conv_w + ((long)f * E + 0) * K + kk;
                    for (int e = 0; e < E; e++) {
                        sum += win[e] * w[e * K];
                    }
                }
                conv_out[p * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int p = 1; p < 16; p++) {
                float v = conv_out[p * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            const float *w = fc_w + (long)c * F;
            for (int f = 0; f < F; f++) sum += pool_out[f] * w[f];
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