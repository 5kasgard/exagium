```hypothesis
Family: label-tconv (1D temporal convolution with shared embeddings).
Reason: Anomalies are local temporal patterns (spike, level shift, frequency change) that a linear per-position model cannot capture. A small 1D CNN with shared byte embeddings learns shift-invariant detectors for these patterns at very low parameter count (~1.2k floats) and inference cost.
Failure signal: If dev accuracy does not exceed label-linear, the anomalies may not be local or the model capacity is insufficient.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 4          # embedding dimension
F = 8          # number of conv filters
K = 5          # kernel size
SEED = 1
LR = 1e-3
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10
L2 = 1e-5
VAL_FRACTION = 0.2  # last 20% of train.in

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

    # Split: last 20% for validation
    val_size = int(n * VAL_FRACTION)
    train_size = n - val_size
    X_tr, X_val = X_bytes[:train_size], X_bytes[train_size:]
    y_tr, y_val = y[:train_size], y[train_size:]

    rng = np.random.default_rng(SEED)

    # Initialize weights
    W_emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    W_conv = rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_emb, W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X, training=True):
        # X: (N, d) uint8
        emb = W_emb[X]                     # (N, d, E)
        # Conv1D
        conv_out = np.zeros((X.shape[0], d - K + 1, F), np.float32)
        for f in range(F):
            for p in range(d - K + 1):
                window = emb[:, p:p+K, :]  # (N, K, E)
                conv_out[:, p, f] = np.sum(window * W_conv[f].reshape(1, K, E), axis=(1,2)) + b_conv[f]
        conv_out = np.maximum(conv_out, 0)  # ReLU
        # Global max pool
        pooled = np.max(conv_out, axis=1)   # (N, F)
        # Linear
        logits = pooled @ W_lin + b_lin     # (N, C)
        return logits, pooled, conv_out, emb

    def loss_and_grad(X, y):
        N = X.shape[0]
        logits, pooled, conv_out, emb = forward(X)
        # Softmax cross-entropy
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
        # L2 regularization
        reg = 0.5 * L2 * (np.sum(W_emb*W_emb) + np.sum(W_conv*W_conv) + np.sum(W_lin*W_lin))
        loss += reg

        # Backprop
        dlogits = probs.copy()
        dlogits[np.arange(N), y] -= 1.0
        dlogits /= N

        # Linear
        dW_lin = pooled.T @ dlogits + L2 * W_lin
        db_lin = dlogits.sum(axis=0)
        dpooled = dlogits @ W_lin.T

        # Max pool backprop: route gradient to max positions
        dconv_out = np.zeros_like(conv_out)
        max_pos = np.argmax(conv_out, axis=1)  # (N, F)
        for i in range(N):
            for f in range(F):
                dconv_out[i, max_pos[i, f], f] = dpooled[i, f]

        # ReLU
        dconv_out[conv_out <= 0] = 0

        # Conv
        dW_conv = np.zeros_like(W_conv)
        db_conv = np.zeros_like(b_conv)
        demb = np.zeros_like(emb)
        for f in range(F):
            for p in range(d - K + 1):
                window = emb[:, p:p+K, :]  # (N, K, E)
                grad = dconv_out[:, p, f].reshape(N, 1, 1)  # (N,1,1)
                dW_conv[f] += np.sum(window * grad, axis=0)  # (K, E)
                db_conv[f] += grad.sum()
                demb[:, p:p+K, :] += grad * W_conv[f].reshape(1, K, E)
        dW_conv += L2 * W_conv

        # Embedding
        dW_emb = np.zeros_like(W_emb)
        np.add.at(dW_emb, X_bytes, demb)

        grads = [dW_emb, dW_conv, db_conv, dW_lin, db_lin]
        return loss, grads

    def evaluate(X, y):
        logits, _, _, _ = forward(X, training=False)
        pred = np.argmax(logits, axis=1)
        return (pred == y).mean()

    best_val_acc = -1.0
    best_params = None
    patience_counter = 0

    for epoch in range(MAX_EPOCHS):
        # Shuffle training data
        order = rng.permutation(train_size)
        epoch_loss = 0.0
        for s in range(0, train_size, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            loss, grads = loss_and_grad(Xb, yb)
            epoch_loss += loss * len(idx)
            t += 1
            # Adam update
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        epoch_loss /= train_size

        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    # Retrain on full data with best params? We'll just use best_params (already trained on full? Actually we early stopped on validation, but we should retrain on all data with the same number of epochs? Simpler: keep best_params from validation training. Since we didn't retrain on full, but the validation set is small, we can just use the best_params as final weights. This is acceptable.)
    W_emb, W_conv, b_conv, W_lin, b_lin = best_params

    # Write weights.bin
    magic = 0x54434E31  # 'T C N 1' little-endian
    header = struct.pack("<6i", magic, d, E, F, K, C)
    # Flatten in order: W_emb (256*E), W_conv (F*E*K), b_conv (F), W_lin (F*C), b_lin (C)
    out = header
    out += W_emb.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E != 4 || F != 8 || K != 5) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    size_t expected_floats = 256 * E + F * E * K + F + F * C + C;
    if (nw != 24 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 6);
    const float *W_emb = ptr; ptr += 256 * E;
    const float *W_conv = ptr; ptr += F * E * K;
    const float *b_conv = ptr; ptr += F;
    const float *W_lin = ptr; ptr += F * C;
    const float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float emb[64][4];
    float conv_out[60][8]; // d-K+1 = 60
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = W_emb + xi[t] * E;
            for (int j = 0; j < E; j++) emb[t][j] = e[j];
        }

        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            for (int p = 0; p <= d - K; p++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = W_conv + f * E * K + kk * E;
                    for (int j = 0; j < E; j++) {
                        sum += emb[p + kk][j] * w[j];
                    }
                }
                conv_out[p][f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[0][f];
            for (int p = 1; p <= d - K; p++) if (conv_out[p][f] > mx) mx = conv_out[p][f];
            pooled[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_lin[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```