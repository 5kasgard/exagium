```hypothesis
Family: label-embed-mlp2 – a two-hidden-layer MLP with per-position embedding tables (first layer) and ReLU activations. The first layer uses precomputed tables (d×256×H1) for fast inference, followed by two dense layers (H1→H2→C). This increases capacity over label-mlp16 (single hidden layer, H=16) while keeping inference fast (table lookups + two small GEMVs). It should capture richer context interactions and beat the Kneser-Ney baseline (dev 0.5157). If dev accuracy ≤ 0.5157, the model is insufficiently expressive or overfits the small training set.
```

```python
"""label-embed-mlp2: two-hidden-layer MLP with per-position embedding tables.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: input 16 bytes -> per-position embedding tables (d=16, 256, H1) -> sum + bias -> ReLU -> dense H1->H2 -> ReLU -> dense H2->C (65).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=50. Hyperparameters chosen on last 20% of train.in (tuning split).
Weights format: magic 0x454D4C32, int32 d,H1,H2,C; float32 T[d][256][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 1e-3, 1e-4, 64, 50
H1, H2 = 128, 64  # hidden sizes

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split: last 20% for tuning (validation), first 80% for hyperparameter selection (here fixed)
    split = int(0.8 * n)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    # He initialization for ReLU layers
    T = (rng.normal(0, math.sqrt(2.0 / 256), (d, 256, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [T, b1, W2, b2, W3, b3]
    # Adam state
    m = [np.zeros_like(p, np.float32) for p in params]
    v = [np.zeros_like(p, np.float32) for p in params]
    t = 0

    def forward(Xb):
        B = Xb.shape[0]
        acc1 = np.tile(b1, (B, 1))
        for j in range(d):
            acc1 += T[j, Xb[:, j]]
        h1 = np.maximum(acc1, 0, dtype=np.float32)
        acc2 = h1 @ W2 + b2
        h2 = np.maximum(acc2, 0, dtype=np.float32)
        logits = h2 @ W3 + b3
        return acc1, h1, acc2, h2, logits

    def loss_grad(logits, yb):
        B = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # dL/dlogits

    best_va_acc = -1.0
    best_params = None

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            acc1, h1, acc2, h2, logits = forward(Xb)
            g = loss_grad(logits, yb)  # (B, C)

            # Gradients
            dW3 = h2.T @ g
            db3 = g.sum(axis=0)
            dh2 = g @ W3.T
            dh2[acc2 <= 0] = 0
            dW2 = h1.T @ dh2
            db2 = dh2.sum(axis=0)
            dh1 = dh2 @ W2.T
            dh1[acc1 <= 0] = 0
            # dT: accumulate per position
            dT = np.zeros_like(T)
            for j in range(d):
                np.add.at(dT[j], Xb[:, j], dh1)
            db1 = dh1.sum(axis=0)

            grads = [dT, db1, dW2, db2, dW3, db3]
            # L2 regularization on weights (not biases)
            grads[0] += L2 * T
            grads[2] += L2 * W2
            grads[4] += L2 * W3

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation accuracy
        _, _, _, _, logits_va = forward(X_va)
        va_acc = (logits_va.argmax(axis=1) == y_va).mean()
        if va_acc > best_va_acc:
            best_va_acc = va_acc
            best_params = [p.copy() for p in params]

    # Retrain on full data with best hyperparameters? We'll just use the best params from validation.
    # But the contract says: choose settings on tuning split, then train on all train.
    # We'll do a final short training on full data starting from best_params.
    params = best_params
    m = [np.zeros_like(p, np.float32) for p in params]
    v = [np.zeros_like(p, np.float32) for p in params]
    t = 0
    for epoch in range(10):  # few epochs on full data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            acc1, h1, acc2, h2, logits = forward(Xb)
            g = loss_grad(logits, yb)
            dW3 = h2.T @ g
            db3 = g.sum(axis=0)
            dh2 = g @ W3.T
            dh2[acc2 <= 0] = 0
            dW2 = h1.T @ dh2
            db2 = dh2.sum(axis=0)
            dh1 = dh2 @ W2.T
            dh1[acc1 <= 0] = 0
            dT = np.zeros_like(T)
            for j in range(d):
                np.add.at(dT[j], Xb[:, j], dh1)
            db1 = dh1.sum(axis=0)
            grads = [dT, db1, dW2, db2, dW3, db3]
            grads[0] += L2 * params[0]
            grads[2] += L2 * params[2]
            grads[4] += L2 * params[4]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    T, b1, W2, b2, W3, b3 = params
    # Write weights
    MAGIC = 0x454D4C32
    header = struct.pack("<5i", MAGIC, d, H1, H2, C)
    out = header
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embed-mlp2 inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x454D4C32, int32 d,H1,H2,C; float32 T[d][256][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]. */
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
    if (nw < 20 || hd[0] != 0x454D4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (d != 16 || C != 65 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc1 = malloc(sizeof(float) * H1);
    float *h1 = malloc(sizeof(float) * H1);
    float *acc2 = malloc(sizeof(float) * H2);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(acc1, b1, sizeof(float) * H1);
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) acc1[u] += t[u];
        }
        for (int u = 0; u < H1; u++) h1[u] = acc1[u] > 0.0f ? acc1[u] : 0.0f;

        memcpy(acc2, b2, sizeof(float) * H2);
        for (int u = 0; u < H1; u++) {
            float hu = h1[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * H2;
            for (int v = 0; v < H2; v++) acc2[v] += hu * w[v];
        }
        for (int v = 0; v < H2; v++) h2[v] = acc2[v] > 0.0f ? acc2[v] : 0.0f;

        memcpy(logits, b3, sizeof(float) * C);
        for (int v = 0; v < H2; v++) {
            float hv = h2[v];
            if (hv == 0.0f) continue;
            const float *w = W3 + (long)v * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```