```hypothesis
Family "anomcnn": per-position byte embeddings (64×256×4), one 1D convolution (8 filters, kernel 3), ReLU, global average pooling, linear to 2 classes. Captures local temporal anomalies (spikes, frequency shifts) better than linear models. Fails if dev accuracy ≤ label-linear or inference cost > 10000 instructions/item.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
E = 4          # embedding dim per position
F = 8          # conv filters
K = 3          # kernel size (odd)
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
PATIENCE = 15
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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split: last 20% for validation (tuning split)
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_tr, y_tr = X_bytes[train_idx], y[train_idx]
    X_val, y_val = X_bytes[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, math.sqrt(2.0 / (256 + E)), (d, 256, E))).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / (F + C)), (F, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X, training=True):
        B = X.shape[0]
        # Embedding lookup: (B, d, E)
        emb_out = emb[X]  # advanced indexing
        # Pad for convolution (padding=1 on both sides)
        emb_pad = np.pad(emb_out, ((0,0),(1,1),(0,0)), mode='constant')
        # Conv: (B, d, F)
        conv_out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += emb_pad[:, k:k+d, :] @ conv_w[f, :, k]
            conv_out[:, :, f] += conv_b[f]
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling
        pooled = relu_out.mean(axis=1)  # (B, F)
        # Linear
        logits = pooled @ lin_w + lin_b  # (B, C)
        return logits, (emb_out, emb_pad, conv_out, relu_out, pooled)

    def loss_and_grad(X, y):
        B = X.shape[0]
        logits, cache = forward(X)
        emb_out, emb_pad, conv_out, relu_out, pooled = cache

        # Softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()

        # Gradient wrt logits
        dlogits = probs.copy()
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= B

        # Linear gradients
        dlin_w = pooled.T @ dlogits
        dlin_b = dlogits.sum(axis=0)
        dpooled = dlogits @ lin_w.T  # (B, F)

        # Pooling gradient
        drelu = dpooled[:, None, :] / d  # (B, d, F)

        # ReLU gradient
        drelu[conv_out <= 0] = 0

        # Conv gradients
        dconv_b = drelu.sum(axis=(0,1))
        dconv_w = np.zeros_like(conv_w)
        demb_pad = np.zeros_like(emb_pad)
        for k in range(K):
            # Xk: (B, E, d)
            Xk = emb_pad[:, k:k+d, :].transpose(0,2,1)
            # drelu: (B, d, F)
            # grad_k: (F, E) = sum_b Xk[b] @ drelu[b]
            grad_k = np.sum(Xk @ drelu, axis=0).T
            dconv_w[:, :, k] = grad_k
            # Propagate to emb_pad
            demb_pad[:, k:k+d, :] += drelu @ conv_w[:, :, k].T

        # Remove padding
        demb = demb_pad[:, 1:-1, :]

        # Embedding gradients
        demb_emb = np.zeros_like(emb)
        for j in range(d):
            # One-hot for position j
            idx = X[:, j]
            # Accumulate
            for e in range(E):
                np.add.at(demb_emb[j, :, e], idx, demb[:, j, e])

        # L2 regularization
        loss += 0.5 * L2 * (np.sum(emb**2) + np.sum(conv_w**2) + np.sum(lin_w**2))
        demb_emb += L2 * emb
        dconv_w += L2 * conv_w
        dlin_w += L2 * lin_w

        return loss, [demb_emb, dconv_w, dconv_b, dlin_w, dlin_b]

    def evaluate(X, y):
        logits, _ = forward(X)
        pred = logits.argmax(axis=1)
        return (pred == y).mean()

    # Training on train split with validation
    best_val = -1
    best_epoch = 0
    best_params = None
    n_tr = X_tr.shape[0]

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(n_tr)
        epoch_loss = 0.0
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            loss, grads = loss_and_grad(Xb, yb)
            epoch_loss += loss * len(idx)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        epoch_loss /= n_tr
        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        if epoch - best_epoch >= PATIENCE:
            break

    # Retrain on full data for best_epoch epochs
    params = [rng.normal(0, math.sqrt(2.0 / (256 + E)), (d, 256, E)).astype(np.float32),
              rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K)).astype(np.float32),
              np.zeros(F, np.float32),
              rng.normal(0, math.sqrt(2.0 / (F + C)), (F, C)).astype(np.float32),
              np.zeros(C, np.float32)]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n_full = X_bytes.shape[0]
    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_bytes[idx], y[idx]
            _, grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    emb, conv_w, conv_b, lin_w, lin_b = params

    # Write weights.bin
    # Magic: 0x434E4E31 ("CNN1")
    # Header: magic, d, E, F, K, C (6 int32)
    header = struct.pack("<6i", 0x434E4E31, d, E, F, K, C)
    # Data order: emb (d*256*E), conv_w (F*E*K), conv_b (F), lin_w (F*C), lin_b (C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (C < 1 || C > 256 || K % 2 == 0 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 24L
        + 4L * d * 256 * E
        + 4L * F * E * K
        + 4L * F
        + 4L * F * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + (long)d * 256 * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Allocate buffers
    float *emb_buf = malloc(sizeof(float) * d * E);
    float *conv_buf = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int e_idx = 0; e_idx < E; e_idx++)
                emb_buf[j * E + e_idx] = e[e_idx];
        }

        // Convolution with padding=1 (zeros)
        int pad = K / 2;
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int src = j + kk - pad;
                    if (src >= 0 && src < d) {
                        const float *w = conv_w + ((long)f * E + 0) * K + kk; // stride: F x E x K
                        const float *in = emb_buf + src * E;
                        for (int e = 0; e < E; e++)
                            sum += in[e] * w[e * K];
                    }
                }
                conv_buf[j * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++)
                sum += conv_buf[j * F + f];
            pooled[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++)
                sum += pooled[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_buf); free(conv_buf); free(pooled); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```