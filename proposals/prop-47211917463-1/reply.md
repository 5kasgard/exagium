```hypothesis
Family: label-rnn, a tiny Elman RNN with character embeddings unrolled for the fixed 16‑byte context.
Why it should beat Kneser‑Ney (0.5157): the RNN learns distributed representations of characters and composes them sequentially, capturing long‑range dependencies and generalizing across similar contexts better than count‑based smoothing. The fixed context length makes unrolling exact and inference fast.
Failure signal: dev accuracy below 0.50 would show the model does not improve on the n‑gram baseline.
```

```python
"""label-rnn: tiny Elman RNN with embeddings for next-byte prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on the tuning split, last 20% of train.in)
EMBED_DIM = 32
HIDDEN_DIM = 64
LR = 1e-3
BATCH = 64
EPOCHS = 30
L2 = 1e-5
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    V = 256                             # byte vocabulary

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Tuning split: last 20% in file order
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune,  y_tune  = X[split:],  y[split:]
    n_train = X_train.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    E, H = EMBED_DIM, HIDDEN_DIM
    emb = (rng.uniform(-1, 1, (V, E)) * math.sqrt(6.0 / V)).astype(np.float32)
    W_xh = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_h  = np.zeros(H, np.float32)
    W_hy = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_y  = np.zeros(C, np.float32)

    params = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward_batch(Xb):
        """Xb: (B, d) uint8 -> logits (B, C), hidden states (B, d+1, H) for backward"""
        B = Xb.shape[0]
        h = np.zeros((B, H), np.float32)
        hs = np.zeros((B, d+1, H), np.float32)  # hs[:,0] = 0
        for step in range(d):
            x = Xb[:, step]                     # (B,)
            e = emb[x]                          # (B, E)
            # h = tanh(e @ W_xh + h @ W_hh + b_h)
            h = np.tanh(e @ W_xh + h @ W_hh + b_h)
            hs[:, step+1] = h
        logits = h @ W_hy + b_y
        return logits, hs

    def loss_and_grad(Xb, yb):
        B = Xb.shape[0]
        logits, hs = forward_batch(Xb)
        # Softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
        # Gradients
        dlogits = probs
        dlogits[np.arange(B), yb] -= 1.0
        dlogits /= B

        # Output layer gradients
        h_last = hs[:, -1]                      # (B, H)
        dW_hy = h_last.T @ dlogits              # (H, C)
        db_y  = dlogits.sum(axis=0)             # (C,)

        # Backprop through time
        dh_next = dlogits @ W_hy.T               # (B, H)
        dW_xh = np.zeros_like(W_xh)
        dW_hh = np.zeros_like(W_hh)
        db_h  = np.zeros_like(b_h)
        demb  = np.zeros_like(emb)

        for step in reversed(range(d)):
            h = hs[:, step+1]                   # (B, H)
            h_prev = hs[:, step]                # (B, H)
            x = Xb[:, step]                     # (B,)
            e = emb[x]                          # (B, E)
            # tanh derivative
            dtanh = (1 - h * h) * dh_next       # (B, H)
            # Gradients for this step
            dW_xh += e.T @ dtanh
            dW_hh += h_prev.T @ dtanh
            db_h  += dtanh.sum(axis=0)
            demb[x] += dtanh @ W_xh.T           # (B, E) accumulated via advanced indexing
            # Propagate to previous hidden
            dh_next = dtanh @ W_hh.T

        # L2 regularization
        loss += 0.5 * L2 * sum((p*p).sum() for p in params)
        dW_xh += L2 * W_xh
        dW_hh += L2 * W_hh
        db_h  += L2 * b_h
        dW_hy += L2 * W_hy
        db_y  += L2 * b_y
        demb  += L2 * emb

        grads = [demb, dW_xh, dW_hh, db_h, dW_hy, db_y]
        return loss, grads

    def evaluate(Xe, ye):
        correct = 0
        for s in range(0, len(ye), BATCH):
            Xb = Xe[s:s+BATCH]
            yb = ye[s:s+BATCH]
            logits, _ = forward_batch(Xb)
            pred = logits.argmax(axis=1)
            correct += (pred == yb).sum()
        return correct / len(ye)

    best_tune_acc = 0.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            loss, grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        tune_acc = evaluate(X_tune, y_tune)
        if tune_acc > best_tune_acc:
            best_tune_acc = tune_acc
            best_params = [p.copy() for p in params]
        # print(f"epoch {epoch+1}: loss={loss:.4f}, tune_acc={tune_acc:.4f}", file=sys.stderr)

    # Retrain on full data for the same number of epochs (using best_params as initialization)
    # Actually we just train on full data for EPOCHS epochs starting from best_params.
    params = best_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    emb, W_xh, W_hh, b_h, W_hy, b_y = params

    # Save weights
    magic = 0x524E4E31  # 'RNN1'
    header = struct.pack("<6i", magic, d, V, C, E, H)
    blob = header
    blob += emb.astype("<f4").tobytes()
    blob += W_xh.astype("<f4").tobytes()
    blob += W_hh.astype("<f4").tobytes()
    blob += b_h.astype("<f4").tobytes()
    blob += W_hy.astype("<f4").tobytes()
    blob += b_y.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index 0..64). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 24 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], V = hd[2], C = hd[3], E = hd[4], H = hd[5];
    if (d != 16 || V != 256 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected size: header(24) + emb(V*E) + W_xh(E*H) + W_hh(H*H) + b_h(H) + W_hy(H*C) + b_y(C)
    long expected = 24L + 4L * ((long)V * E + (long)E * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(wb + 24);
    const float *W_xh = emb + (long)V * E;
    const float *W_hh = W_xh + (long)E * H;
    const float *b_h  = W_hh + (long)H * H;
    const float *W_hy = b_h  + H;
    const float *b_y  = W_hy + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)malloc(sizeof(float) * H);
    float *tmp = (float *)malloc(sizeof(float) * H);
    float *scores = (float *)malloc(sizeof(float) * C);
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // h = 0
        for (int j = 0; j < H; j++) h[j] = 0.0f;

        for (int step = 0; step < d; step++) {
            const float *e = emb + (long)xi[step] * E;
            // tmp = b_h
            for (int j = 0; j < H; j++) tmp[j] = b_h[j];
            // tmp += e @ W_xh
            for (int j = 0; j < E; j++) {
                float w = e[j];
                const float *wcol = W_xh + (long)j * H;
                for (int l = 0; l < H; l++) tmp[l] += w * wcol[l];
            }
            // tmp += h @ W_hh
            for (int j = 0; j < H; j++) {
                float w = h[j];
                const float *wcol = W_hh + (long)j * H;
                for (int l = 0; l < H; l++) tmp[l] += w * wcol[l];
            }
            // h = tanh(tmp)
            for (int j = 0; j < H; j++) h[j] = tanhf(tmp[j]);
        }

        // scores = b_y
        for (int c = 0; c < C; c++) scores[c] = b_y[c];
        // scores += h @ W_hy
        for (int j = 0; j < H; j++) {
            float w = h[j];
            const float *wcol = W_hy + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += w * wcol[c];
        }

        // argmax
        int best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        out_byte = (unsigned char)best;
        put_rec(stdout, &out_byte, 1);
    }

    free(h); free(tmp); free(scores);
    free(wb); if (x) free(x);
    return 0;
}
```