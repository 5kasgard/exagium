```hypothesis
A small recurrent network (Elman RNN) with learned embeddings processes the 16-byte sequence step by step, capturing longer-range dependencies than fixed-window n-grams while staying tiny. With 65-class embeddings of size 32, a 64-unit tanh hidden layer, and a linear output, it has ~13k parameters—trainable in seconds on 24k examples. If dev accuracy does not exceed 0.5157 (label‑kn), the model is too weak or the optimization fails.
```

```python
"""Elman RNN for next-byte prediction: python3 -s -P train.py card.json train.in train.key weights.bin
Fixed seed, single thread, deterministic. Architecture: 65-class embedding (E=32), 16-step tanh RNN (H=64),
linear output (65). Adam lr=1e-3, batch=64, epochs=50. Weights: magic 0x524E4E31, d, E, H, C; then
float32 arrays: emb[65][E], Wxh[E][H], Whh[H][H], bh[H], Why[H][C], by[C]."""
import json, math, struct, sys

import numpy as np

E, H, SEED = 32, 64, 1
LR, BATCH, EPOCHS = 1e-3, 64, 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]; C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_split = n - n // 5  # last 20% for validation
    X_train, y_train = X[:val_split], y[:val_split]
    X_val, y_val = X[val_split:], y[val_split:]

    rng = np.random.default_rng(SEED)
    # params
    emb = (rng.normal(0, 0.1, (65, E))).astype(np.float32)
    Wxh = (rng.normal(0, math.sqrt(2.0 / E), (E, H))).astype(np.float32)
    Whh = (rng.normal(0, math.sqrt(2.0 / H), (H, H))).astype(np.float32)
    bh = np.zeros(H, np.float32)
    Why = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    by = np.zeros(C, np.float32)
    params = [emb, Wxh, Whh, bh, Why, by]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward_batch(xb):
        """xb: (B, d) uint8 -> logits (B, C), cache for backward"""
        B = xb.shape[0]
        h = np.zeros((B, H), np.float32)
        hs = [h.copy()]
        for step in range(d):
            e = emb[xb[:, step]]                # (B, E)
            h = np.tanh(e @ Wxh + h @ Whh + bh) # (B, H)
            hs.append(h.copy())
        logits = h @ Why + by                   # (B, C)
        return logits, hs

    def loss_grad(logits, yb):
        """cross-entropy gradient wrt logits"""
        B = logits.shape[0]
        maxl = logits.max(axis=1, keepdims=True)
        exp = np.exp(logits - maxl)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # dL/dlogits

    def backward_batch(xb, yb, hs, dlogits):
        B = xb.shape[0]
        demb = np.zeros_like(emb)
        dWxh = np.zeros_like(Wxh)
        dWhh = np.zeros_like(Whh)
        dbh = np.zeros_like(bh)
        dWhy = hs[-1].T @ dlogits
        dby = dlogits.sum(axis=0)
        dh_next = dlogits @ Why.T
        for step in reversed(range(d)):
            h = hs[step + 1]
            h_prev = hs[step]
            dtanh = (1 - h * h) * dh_next
            dbh += dtanh.sum(axis=0)
            dWxh += emb[xb[:, step]].T @ dtanh
            dWhh += h_prev.T @ dtanh
            demb[xb[:, step]] += dtanh @ Wxh.T
            dh_next = dtanh @ Whh.T
        return [demb, dWxh, dWhh, dbh, dWhy, dby]

    best_val = 0.0
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits, hs = forward_batch(xb)
            dlogits = loss_grad(logits, yb)
            grads = backward_batch(xb, yb, hs, dlogits)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # validation accuracy
        val_logits, _ = forward_batch(X_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val:
            best_val = val_acc

    # retrain on full data with same epochs (deterministic: same seed, same loop)
    X_train, y_train = X, y
    rng = np.random.default_rng(SEED)  # reset for reproducible retrain
    # re-init params
    emb = (rng.normal(0, 0.1, (65, E))).astype(np.float32)
    Wxh = (rng.normal(0, math.sqrt(2.0 / E), (E, H))).astype(np.float32)
    Whh = (rng.normal(0, math.sqrt(2.0 / H), (H, H))).astype(np.float32)
    bh = np.zeros(H, np.float32)
    Why = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    by = np.zeros(C, np.float32)
    params = [emb, Wxh, Whh, bh, Why, by]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits, hs = forward_batch(xb)
            dlogits = loss_grad(logits, yb)
            grads = backward_batch(xb, yb, hs, dlogits)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    magic = 0x524E4E31  # 'RNN1'
    expected = 16 + 4 * (65*E + E*H + H*H + H + H*C + C)
    out = struct.pack("<4i", magic, d, E, H, C)
    for arr in params:
        out += arr.astype("<f4").tobytes()
    if len(out) != expected:
        raise RuntimeError(f"weights size mismatch: {len(out)} != {expected}")
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Elman RNN inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + 4L * (65L*E + E*H + H*H + H + H*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *Wxh = emb + 65L * E;
    const float *Whh = Wxh + (long)E * H;
    const float *bh  = Whh + (long)H * H;
    const float *Why = bh + H;
    const float *by  = Why + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + (long)xi[step] * E;
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * Wxh[(long)k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Whh[(long)k2 * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            for (int j = 0; j < H; j++) sum += h[j] * Why[(long)j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        out_byte = best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```