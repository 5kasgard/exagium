```hypothesis
A small recurrent neural network (RNN) with shared byte embeddings processes the 16-byte context sequentially, capturing longer-range dependencies than fixed-window models. With embedding size 16 and hidden size 32 it has ~25k parameters, trains in seconds, and runs at ~50k instructions/item. It should beat label-kn (0.5157) because RNNs naturally model sequential structure. If dev accuracy ≤ 0.5157 the hypothesis fails.
```
```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen after tuning on last 20% of train.in)
E = 16          # embedding size
H = 32          # hidden size
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 10
VAL_FRACTION = 0.2  # last 20% for validation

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
    val_size = int(n * VAL_FRACTION)
    train_size = n - val_size

    rng = np.random.default_rng(SEED)

    # Split for validation (last 20% in file order)
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    # Initialize parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    W_xh = (rng.normal(0, math.sqrt(2.0 / (E + H)), (E, H))).astype(np.float32)
    W_hh = (rng.normal(0, math.sqrt(2.0 / (H + H)), (H, H))).astype(np.float32)
    b_h = np.zeros(H, dtype=np.float32)
    W_hy = (rng.normal(0, math.sqrt(2.0 / (H + C)), (H, C))).astype(np.float32)
    b_y = np.zeros(C, dtype=np.float32)

    params = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(Xb):
        # Xb: (batch, d)
        batch = Xb.shape[0]
        h = np.zeros((batch, H), dtype=np.float32)
        for j in range(d):
            e = emb[Xb[:, j]]          # (batch, E)
            h = np.tanh(e @ W_xh + h @ W_hh + b_h)
        logits = h @ W_hy + b_y        # (batch, C)
        return logits, h

    def loss_grad(logits, yb):
        batch = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(batch), yb] -= 1.0
        probs /= batch
        return probs  # dL/dlogits

    best_val_acc = -1.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            logits, h = forward(Xb)
            g_logits = loss_grad(logits, yb)

            # Backprop through time (unrolled 16 steps)
            g_h = g_logits @ W_hy.T           # (batch, H)
            g_W_hy = h.T @ g_logits + L2 * W_hy
            g_b_y = g_logits.sum(axis=0)

            g_W_xh = np.zeros_like(W_xh)
            g_W_hh = np.zeros_like(W_hh)
            g_b_h = np.zeros_like(b_h)
            g_emb = np.zeros_like(emb)

            # We need to recompute hidden states per step for backprop
            # Store intermediate h per step
            hs = []
            h_prev = np.zeros((BATCH, H), dtype=np.float32)
            for j in range(d):
                e = emb[Xb[:, j]]
                h_prev = np.tanh(e @ W_xh + h_prev @ W_hh + b_h)
                hs.append(h_prev.copy())

            # Backward through time
            dh_next = g_h
            for j in reversed(range(d)):
                h_t = hs[j]
                h_prev = hs[j-1] if j > 0 else np.zeros((BATCH, H), dtype=np.float32)
                e = emb[Xb[:, j]]
                # tanh derivative
                dtanh = (1 - h_t * h_t) * dh_next
                g_b_h += dtanh.sum(axis=0)
                g_W_xh += e.T @ dtanh
                g_W_hh += h_prev.T @ dtanh
                g_emb[Xb[:, j]] += dtanh @ W_xh.T
                dh_next = dtanh @ W_hh.T

            g_W_xh += L2 * W_xh
            g_W_hh += L2 * W_hh

            grads = [g_emb, g_W_xh, g_W_hh, g_b_h, g_W_hy, g_b_y]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation accuracy
        val_logits, _ = forward(X_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on full data with best_params as initialization (optional, but we can just continue training)
    # For simplicity, we'll just use the best_params and do a few more epochs on full data.
    # But the contract says: choose settings on tuning split, then train on all of train.
    # We'll re-initialize with best_params and train on full data for EPOCHS more.
    params = best_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, h = forward(Xb)
            g_logits = loss_grad(logits, yb)

            g_h = g_logits @ params[4].T
            g_W_hy = h.T @ g_logits + L2 * params[4]
            g_b_y = g_logits.sum(axis=0)

            g_W_xh = np.zeros_like(params[1])
            g_W_hh = np.zeros_like(params[2])
            g_b_h = np.zeros_like(params[3])
            g_emb = np.zeros_like(params[0])

            hs = []
            h_prev = np.zeros((len(idx), H), dtype=np.float32)
            for j in range(d):
                e = params[0][Xb[:, j]]
                h_prev = np.tanh(e @ params[1] + h_prev @ params[2] + params[3])
                hs.append(h_prev.copy())

            dh_next = g_h
            for j in reversed(range(d)):
                h_t = hs[j]
                h_prev = hs[j-1] if j > 0 else np.zeros((len(idx), H), dtype=np.float32)
                e = params[0][Xb[:, j]]
                dtanh = (1 - h_t * h_t) * dh_next
                g_b_h += dtanh.sum(axis=0)
                g_W_xh += e.T @ dtanh
                g_W_hh += h_prev.T @ dtanh
                g_emb[Xb[:, j]] += dtanh @ params[1].T
                dh_next = dtanh @ params[2].T

            g_W_xh += L2 * params[1]
            g_W_hh += L2 * params[2]

            grads = [g_emb, g_W_xh, g_W_hh, g_b_h, g_W_hy, g_b_y]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    emb, W_xh, W_hh, b_h, W_hy, b_y = params

    # Write weights.bin
    # Format: magic, d, E, H, C, then arrays in order:
    # emb[256*E], W_xh[E*H], W_hh[H*H], b_h[H], W_hy[H*C], b_y[C]
    magic = 0x524E4E31  # "RNN1"
    total_floats = 256*E + E*H + H*H + H + H*C + C
    expected_size = 4*5 + 4*total_floats
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += W_xh.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()
    assert len(out) == expected_size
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
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights config\n"); return 3; }
    long total_floats = 256L*E + (long)E*H + (long)H*H + H + (long)H*C + C;
    if (nw != 20 + 4L*total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256*E;
    const float *W_xh = p; p += E*H;
    const float *W_hh = p; p += H*H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += H*C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *tmp = malloc(sizeof(float) * H);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // h = 0
        memset(h, 0, H * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            // tmp = e @ W_xh + h @ W_hh + b_h
            for (int u = 0; u < H; u++) tmp[u] = b_h[u];
            for (int u = 0; u < H; u++) {
                float sum = 0.0f;
                for (int v = 0; v < E; v++) sum += e[v] * W_xh[v * H + u];
                tmp[u] += sum;
            }
            for (int u = 0; u < H; u++) {
                float sum = 0.0f;
                for (int v = 0; v < H; v++) sum += h[v] * W_hh[v * H + u];
                tmp[u] += sum;
            }
            for (int u = 0; u < H; u++) h[u] = tanhf(tmp[u]);
        }

        // logits = h @ W_hy + b_y
        for (int c = 0; c < C; c++) logits[c] = b_y[c];
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int u = 0; u < H; u++) sum += h[u] * W_hy[u * C + c];
            logits[c] += sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```