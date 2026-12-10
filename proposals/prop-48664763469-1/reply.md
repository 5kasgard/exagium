```hypothesis
Family: label-rnn (simple Elman RNN with byte embeddings). 
Why: Character-level language modeling benefits from sequential processing and parameter sharing across positions. A small RNN (embedding 32, hidden 64) captures n-gram statistics of all lengths up to 16 with far fewer parameters than a full n-gram table, and can generalize better on the tiny 24k training set. The model is fast at inference (only 16 steps of two small matrix-vector multiplies) and should match or beat the 0.5157 accuracy of modified Kneser-Ney while using fewer CPU instructions per item.
Failure indication: If dev accuracy remains below 0.45, the RNN capacity or training regimen is insufficient for this data size.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
LR = 3e-3
L2 = 1e-4
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

# hyperparameter grid for tuning split
GRID = [
    {"E": 32, "H": 32, "lr": 1e-3},
    {"E": 32, "H": 32, "lr": 3e-3},
    {"E": 32, "H": 64, "lr": 1e-3},
    {"E": 32, "H": 64, "lr": 3e-3},
    {"E": 32, "H": 128, "lr": 1e-3},
    {"E": 32, "H": 128, "lr": 3e-3},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(E, H, C, rng):
    # emb: 256 x E
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # W_xh: E x H
    W_xh = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
    # W_hh: H x H
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    # W_hy: H x C
    W_hy = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_y = np.zeros(C, np.float32)
    return [emb, W_xh, W_hh, b_h, W_hy, b_y]

def forward_backward(batch_X, batch_y, params, L2):
    emb, W_xh, W_hh, b_h, W_hy, b_y = params
    B, T = batch_X.shape  # T=16
    H = W_xh.shape[1]
    C = W_hy.shape[1]
    # forward
    h = np.zeros((B, H), np.float32)
    hs = np.zeros((B, T, H), np.float32)
    for t in range(T):
        x = emb[batch_X[:, t]]          # (B, E)
        h = np.tanh(x @ W_xh + h @ W_hh + b_h)
        hs[:, t] = h
    logits = h @ W_hy + b_y              # (B, C)
    # cross-entropy
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(B), batch_y]).mean()
    # backward
    dlogits = probs.copy()
    dlogits[np.arange(B), batch_y] -= 1.0
    dlogits /= B
    # output layer grads
    grad_W_hy = hs[:, -1].T @ dlogits
    grad_b_y = dlogits.sum(axis=0)
    dh = dlogits @ W_hy.T                # (B, H)
    # RNN grads
    grad_W_xh = np.zeros_like(W_xh)
    grad_W_hh = np.zeros_like(W_hh)
    grad_b_h = np.zeros_like(b_h)
    grad_emb = np.zeros_like(emb)
    for t in reversed(range(T)):
        h_t = hs[:, t]
        dh_t = dh * (1.0 - h_t * h_t)    # derivative of tanh
        x_t = emb[batch_X[:, t]]         # (B, E)
        grad_W_xh += x_t.T @ dh_t
        if t > 0:
            h_prev = hs[:, t-1]
            grad_W_hh += h_prev.T @ dh_t
        grad_b_h += dh_t.sum(axis=0)
        # embedding gradient
        d_emb_t = dh_t @ W_xh.T          # (B, E)
        np.add.at(grad_emb, batch_X[:, t], d_emb_t)
        # propagate to previous h
        dh = dh_t @ W_hh.T
    # L2 regularization
    grad_W_xh += L2 * W_xh
    grad_W_hh += L2 * W_hh
    grad_W_hy += L2 * W_hy
    grads = [grad_emb, grad_W_xh, grad_W_hh, grad_b_h, grad_W_hy, grad_b_y]
    return loss, grads

def train_epoch(X, y, params, state, lr, t, batch_size, L2):
    n = X.shape[0]
    order = np.random.permutation(n)
    total_loss = 0.0
    for s in range(0, n, batch_size):
        idx = order[s:s+batch_size]
        batch_X, batch_y = X[idx], y[idx]
        loss, grads = forward_backward(batch_X, batch_y, params, L2)
        total_loss += loss * len(idx)
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= BETA1; m += (1 - BETA1) * gr
            v *= BETA2; v += (1 - BETA2) * gr * gr
            t += 1
            m_hat = m / (1 - BETA1 ** t)
            v_hat = v / (1 - BETA2 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + EPS)
    return total_loss / n, t

def evaluate(X, y, params, batch_size=1024):
    n = X.shape[0]
    correct = 0
    for s in range(0, n, batch_size):
        batch_X, batch_y = X[s:s+batch_size], y[s:s+batch_size]
        emb, W_xh, W_hh, b_h, W_hy, b_y = params
        B, T = batch_X.shape
        H = W_xh.shape[1]
        h = np.zeros((B, H), np.float32)
        for t in range(T):
            x = emb[batch_X[:, t]]
            h = np.tanh(x @ W_xh + h @ W_hh + b_h)
        logits = h @ W_hy + b_y
        preds = logits.argmax(axis=1)
        correct += (preds == batch_y).sum()
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    # load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    # grid search on tuning split
    best_acc = -1.0
    best_cfg = None
    best_params = None
    for cfg in GRID:
        E, H, lr = cfg["E"], cfg["H"], cfg["lr"]
        rng = np.random.default_rng(SEED)
        params = init_params(E, H, C, rng)
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        epochs = min(10, math.ceil(SAMPLES / split))
        for _ in range(epochs):
            _, t = train_epoch(X_train, y_train, params, state, lr, t, BATCH, L2)
        acc = evaluate(X_val, y_val, params)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = [p.copy() for p in params]
    # retrain on all data with best config
    E, H, lr = best_cfg["E"], best_cfg["H"], best_cfg["lr"]
    rng = np.random.default_rng(SEED)
    params = init_params(E, H, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        _, t = train_epoch(X, y, params, state, lr, t, BATCH, L2)
    # save weights
    emb, W_xh, W_hh, b_h, W_hy, b_y = params
    magic = 0x524E4E01  # 'RNN1'
    header = struct.pack("<5i", magic, E, H, C, d)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W_xh.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], d = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (256L * E + (long)E * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W_xh = emb + 256L * E;
    const float *W_hh = W_xh + (long)E * H;
    const float *b_h = W_hh + (long)H * H;
    const float *W_hy = b_h + H;
    const float *b_y = W_hy + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *tmp = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, sizeof(float) * H);
        for (int t = 0; t < d; t++) {
            const float *emb_row = emb + (long)xi[t] * E;
            memset(tmp, 0, sizeof(float) * H);
            // emb_row (1xE) * W_xh (ExH)
            for (int e = 0; e < E; e++) {
                float val = emb_row[e];
                if (val == 0.0f) continue;
                for (int j = 0; j < H; j++) tmp[j] += val * W_xh[(long)e * H + j];
            }
            // h (1xH) * W_hh (HxH)
            for (int u = 0; u < H; u++) {
                float val = h[u];
                if (val == 0.0f) continue;
                for (int j = 0; j < H; j++) tmp[j] += val * W_hh[(long)u * H + j];
            }
            // add bias and tanh
            for (int j = 0; j < H; j++) h[j] = tanhf(tmp[j] + b_h[j]);
        }
        // logits = h * W_hy + b_y
        memcpy(logits, b_y, sizeof(float) * C);
        for (int u = 0; u < H; u++) {
            float val = h[u];
            if (val == 0.0f) continue;
            for (int c = 0; c < C; c++) logits[c] += val * W_hy[(long)u * C + c];
        }
        best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```