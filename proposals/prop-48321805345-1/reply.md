```hypothesis
Propose a character-level LSTM family (label-lstm) that processes the 16-byte context sequentially. A single LSTM layer (128 hidden units) with 64-dim embeddings captures long-range dependencies better than fixed-order n-grams. Trained with Adam on the full 16-step sequence, it should surpass the 0.5157 dev accuracy of interpolated Kneser-Ney while keeping inference cost ~200k instructions/item. Failure: dev accuracy < 0.50.
```

```python
"""label-lstm: character-level LSTM for next-byte prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: embedding (256xE) -> LSTM (E, H) -> linear (H, C=65).
Hyperparameters tuned on last 20% of train.in (tuning split), then retrained on all.
Weights format: magic 0x4C53544D, d=16, E, H, C; then float32 arrays:
emb[256*E], Wx[E*4H], Wh[H*4H], b[4H], Wout[H*C], bout[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning
E_CHOICES = [64]
H_CHOICES = [128]
LR_CHOICES = [1e-3]
EPOCHS = 15
BATCH = 64
SEED = 1
L2 = 1e-5

def load_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def lstm_forward(x, h, c, Wx, Wh, b):
    # x: (B, E), h: (B, H), c: (B, H)
    gates = x @ Wx + h @ Wh + b  # (B, 4H)
    i = sigmoid(gates[:, :H])
    f = sigmoid(gates[:, H:2*H])
    g = np.tanh(gates[:, 2*H:3*H])
    o = sigmoid(gates[:, 3*H:])
    c_new = f * c + i * g
    h_new = o * np.tanh(c_new)
    return h_new, c_new, (i, f, g, o, c, c_new)

def lstm_backward(dh_next, dc_next, cache, x, h_prev, Wx, Wh):
    i, f, g, o, c_prev, c = cache
    tanh_c = np.tanh(c)
    do = dh_next * tanh_c * o * (1 - o)
    dc = dh_next * o * (1 - tanh_c**2) + dc_next
    di = dc * g * i * (1 - i)
    df = dc * c_prev * f * (1 - f)
    dg = dc * i * (1 - g**2)
    dgates = np.concatenate([di, df, dg, do], axis=1)  # (B, 4H)
    dWx = x.T @ dgates
    dWh = h_prev.T @ dgates
    db = dgates.sum(axis=0)
    dx = dgates @ Wx.T
    dh_prev = dgates @ Wh.T
    dc_prev = dc * f
    return dx, dh_prev, dc_prev, dWx, dWh, db

def train_lstm(X, y, d, E, H, C, lr, epochs, batch, seed):
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    # Parameters
    emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    Wx = rng.normal(0, math.sqrt(2.0/(E+H)), (E, 4*H)).astype(np.float32)
    Wh = rng.normal(0, math.sqrt(2.0/(E+H)), (H, 4*H)).astype(np.float32)
    b = np.zeros(4*H, np.float32)
    Wout = rng.normal(0, math.sqrt(2.0/H), (H, C)).astype(np.float32)
    bout = np.zeros(C, np.float32)
    params = [emb, Wx, Wh, b, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb = X[idx]  # (B, d)
            yb = y[idx]  # (B,)
            B = xb.shape[0]
            # Forward
            h = np.zeros((B, H), np.float32)
            c = np.zeros((B, H), np.float32)
            caches = []
            x_embs = []
            for step in range(d):
                x_emb = emb[xb[:, step]]  # (B, E)
                x_embs.append(x_emb)
                h, c, cache = lstm_forward(x_emb, h, c, Wx, Wh, b)
                caches.append((cache, h.copy(), c.copy()))
            # Output
            logits = h @ Wout + bout  # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Loss
            probs[np.arange(B), yb] -= 1.0
            probs /= B
            # Backward output
            dWout = h.T @ probs
            dbout = probs.sum(axis=0)
            dh = probs @ Wout.T
            dc = np.zeros((B, H), np.float32)
            # Backward through time
            dWx = np.zeros_like(Wx)
            dWh = np.zeros_like(Wh)
            db = np.zeros_like(b)
            demb = np.zeros_like(emb)
            for step in reversed(range(d)):
                cache, h_prev, c_prev = caches[step]
                x_emb = x_embs[step]
                if step == 0:
                    h_prev_step = np.zeros((B, H), np.float32)
                else:
                    h_prev_step = caches[step-1][1]
                dx, dh, dc, dWx_step, dWh_step, db_step = lstm_backward(dh, dc, cache[0], x_emb, h_prev_step, Wx, Wh)
                dWx += dWx_step
                dWh += dWh_step
                db += db_step
                demb[xb[:, step]] += dx
            # L2 regularization
            for p, dp in zip(params, [demb, dWx, dWh, db, dWout, dbout]):
                dp += L2 * p
            # Adam update
            t += 1
            for i, (p, dp) in enumerate(zip(params, [demb, dWx, dWh, db, dWout, dbout])):
                m[i] = beta1 * m[i] + (1 - beta1) * dp
                v[i] = beta2 * v[i] + (1 - beta2) * (dp * dp)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return params

def evaluate_lstm(X, y, params, d, E, H, C):
    emb, Wx, Wh, b, Wout, bout = params
    n = X.shape[0]
    correct = 0
    batch = 256
    for s in range(0, n, batch):
        xb = X[s:s+batch]
        yb = y[s:s+batch]
        B = xb.shape[0]
        h = np.zeros((B, H), np.float32)
        c = np.zeros((B, H), np.float32)
        for step in range(d):
            x_emb = emb[xb[:, step]]
            h, c, _ = lstm_forward(x_emb, h, c, Wx, Wh, b)
        logits = h @ Wout + bout
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n

def save_weights(path, params, d, E, H, C):
    emb, Wx, Wh, b, Wout, bout = params
    magic = 0x4C53544D  # 'LSTM'
    total_floats = 256*E + E*4*H + H*4*H + 4*H + H*C + C
    header = struct.pack("<5i", magic, d, E, H, C)
    body = (emb.astype("<f4").tobytes() +
            Wx.astype("<f4").tobytes() +
            Wh.astype("<f4").tobytes() +
            b.astype("<f4").tobytes() +
            Wout.astype("<f4").tobytes() +
            bout.astype("<f4").tobytes())
    assert len(body) == 4 * total_floats
    open(path, "wb").write(header + body)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(load_records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in load_records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    best_acc = -1.0
    best_params = None
    best_weights = None
    for E in E_CHOICES:
        for H in H_CHOICES:
            for lr in LR_CHOICES:
                weights = train_lstm(X_train, y_train, d, E, H, C, lr, EPOCHS, BATCH, SEED)
                acc = evaluate_lstm(X_tune, y_tune, weights, d, E, H, C)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (E, H, lr)
                    best_weights = weights
    # Retrain on full data
    final_weights = train_lstm(X, y, d, best_params[0], best_params[1], C, best_params[2], EPOCHS, BATCH, SEED)
    save_weights(sys.argv[4], final_weights, d, best_params[0], best_params[1], C)

if __name__ == "__main__":
    main()
```

```c
/* label-lstm inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x4C53544D, d, E, H, C; then float32 arrays:
 * emb[256*E], Wx[E*4H], Wh[H*4H], b[4H], Wout[H*C], bout[C]. */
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

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4C53544D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long total_floats = 256L*E + (long)E*4*H + (long)H*4*H + 4L*H + (long)H*C + C;
    if (nw != 20 + 4 * total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256*E;
    const float *Wx = p; p += (long)E*4*H;
    const float *Wh = p; p += (long)H*4*H;
    const float *b = p; p += 4*H;
    const float *Wout = p; p += (long)H*C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *c = calloc(H, sizeof(float));
    float *gates = malloc(4*H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *dh = malloc(H * sizeof(float));
    float *dc = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        memset(c, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            unsigned char byte = xi[step];
            const float *emb_row = emb + (long)byte * E;
            memcpy(x_emb, emb_row, E * sizeof(float));
            // gates = x_emb * Wx + h * Wh + b
            for (int j = 0; j < 4*H; j++) gates[j] = b[j];
            for (int e = 0; e < E; e++) {
                float xe = x_emb[e];
                const float *Wx_col = Wx + (long)e * 4*H;
                for (int j = 0; j < 4*H; j++) gates[j] += xe * Wx_col[j];
            }
            for (int u = 0; u < H; u++) {
                float hu = h[u];
                const float *Wh_col = Wh + (long)u * 4*H;
                for (int j = 0; j < 4*H; j++) gates[j] += hu * Wh_col[j];
            }
            // LSTM update
            for (int u = 0; u < H; u++) {
                float i_g = sigmoid(gates[u]);
                float f_g = sigmoid(gates[H + u]);
                float g_g = tanhf(gates[2*H + u]);
                float o_g = sigmoid(gates[3*H + u]);
                c[u] = f_g * c[u] + i_g * g_g;
                h[u] = o_g * tanhf(c[u]);
            }
        }
        // Output layer
        for (int cl = 0; cl < C; cl++) logits[cl] = bout[cl];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            const float *Wout_col = Wout + (long)u * C;
            for (int cl = 0; cl < C; cl++) logits[cl] += hu * Wout_col[cl];
        }
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```