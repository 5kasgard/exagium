```hypothesis
Family: label-emb-mlp (per-feature embeddings + one ReLU layer).  
Why: Adult has 8 categorical and 6 ordinal features. One-hot (label-linear) ignores category similarity; embeddings compress 256 values into D=8 dense vectors, capture ordinality via learned geometry, and the ReLU layer models interactions. This should exceed label-linear's 0.8524 while staying far cheaper than GBDT.  
Failure signal: dev accuracy ≤ 0.8524 or instructions/item ≥ 2000.
```

```python
"""label-emb-mlp: per-feature 256×D embeddings + optional ReLU layer (D=8, H=16 default).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Hyperparameters chosen on last 20% of train.in."""
import json, math, struct, sys

import numpy as np

# Fixed hyper-parameter grid (searched on tuning split)
GRID = [
    {"D": 4, "H": 0, "lr": 1e-3, "l2": 1e-4},
    {"D": 4, "H": 16, "lr": 1e-3, "l2": 1e-4},
    {"D": 8, "H": 0, "lr": 1e-3, "l2": 1e-4},
    {"D": 8, "H": 16, "lr": 1e-3, "l2": 1e-4},
    {"D": 8, "H": 16, "lr": 3e-3, "l2": 1e-4},
    {"D": 8, "H": 32, "lr": 1e-3, "l2": 1e-4},
]
SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()


def train_eval(X_tr, y_tr, X_va, y_va, cfg, rng):
    n, d = X_tr.shape
    D, H, lr, l2 = cfg["D"], cfg["H"], cfg["lr"], cfg["l2"]
    C = 2
    W = d * D

    # Embeddings: (d, 256, D)
    emb = (rng.uniform(-1, 1, (d, 256, D)) * math.sqrt(6.0 / D)).astype(np.float32)
    if H:
        W1 = (rng.uniform(-1, 1, (W, H)) * math.sqrt(6.0 / W)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        Wlin = np.zeros((W, C), np.float32)
        blin = np.zeros(C, np.float32)
        params = [emb, Wlin, blin]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X, params):
        emb, *rest = params
        # X: (batch, d) uint8
        idx = X + np.arange(d, dtype=np.uint8) * 256  # (batch, d)
        batch_emb = emb.reshape(d * 256, D)[idx]      # (batch, d, D)
        flat = batch_emb.reshape(X.shape[0], W)       # (batch, W)
        if H:
            W1, b1, W2, b2 = rest
            a = flat @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
        else:
            Wlin, blin = rest
            logits = flat @ Wlin + blin
        return logits, flat if not H else (flat, a, h)

    def backward(logits, y, flat, params, H_flag):
        # logits: (batch, C), y: (batch,)
        batch = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(batch), y] -= 1.0
        grad_logits = probs / batch
        emb, *rest = params
        if H_flag:
            W1, b1, W2, b2 = rest
            flat, a, h = flat
            # grad h
            grad_h = grad_logits @ W2.T
            grad_h[a <= 0] = 0.0
            grad_W2 = h.T @ grad_logits + l2 * W2
            grad_b2 = grad_logits.sum(0)
            grad_W1 = flat.T @ grad_h + l2 * W1
            grad_b1 = grad_h.sum(0)
            grad_flat = grad_h @ W1.T
        else:
            Wlin, blin = rest
            grad_Wlin = flat.T @ grad_logits + l2 * Wlin
            grad_blin = grad_logits.sum(0)
            grad_flat = grad_logits @ Wlin.T
        # grad embeddings
        grad_emb = np.zeros_like(emb)
        # grad_flat: (batch, W) -> reshape to (batch, d, D)
        grad_emb_flat = grad_flat.reshape(batch, d, D)
        # scatter-add into grad_emb using idx
        np.add.at(grad_emb.reshape(d * 256, D), idx.ravel(), grad_emb_flat.reshape(-1, D))
        grad_emb += l2 * emb
        if H_flag:
            return [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
        else:
            return [grad_emb, grad_Wlin, grad_blin]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = forward(Xb, params)
            grads = backward(logits, yb, cache, params, H)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Evaluate on validation
    logits_va, _ = forward(X_va, params)
    pred = logits_va.argmax(axis=1)
    return accuracy(y_va, pred), params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]

    # Split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_params = -1, None, None
    for cfg in GRID:
        acc, params = train_eval(X_tr, y_tr, X_va, y_va, cfg, rng)
        if acc > best_acc:
            best_acc, best_cfg, best_params = acc, cfg, params

    # Retrain on all data with best config
    rng = np.random.default_rng(SEED)
    _, best_params = train_eval(X, y, X[:1], y[:1], best_cfg, rng)  # dummy eval, returns trained params

    # Pack weights
    D, H = best_cfg["D"], best_cfg["H"]
    W = d * D
    emb = best_params[0]
    magic = 0x31424D45  # "EMB1" little-endian
    head = struct.pack("<5i", magic, d, D, H, C)
    out = head + emb.astype("<f4").tobytes()
    if H:
        W1, b1, W2, b2 = best_params[1:]
        out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    else:
        Wlin, blin = best_params[1:]
        out += Wlin.astype("<f4").tobytes() + blin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb-mlp infer: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || hd[0] != 0x31424D45) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (C != 2 || d != 14 || D <= 0 || D > 64 || H < 0 || H > 64) { fprintf(stderr, "bad header\n"); return 3; }
    int W = d * D;
    size_t emb_sz = (size_t)d * 256 * D;
    size_t expect = 20 + 4 * emb_sz + (H ? 4 * ((size_t)W * H + H + (size_t)H * C + C) : 4 * ((size_t)W * C + C));
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + emb_sz, *b1 = W1 + (size_t)W * H, *W2 = b1 + H, *b2 = W2 + (size_t)H * C;
    const float *Wlin = emb + emb_sz, *blin = Wlin + (size_t)W * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * W);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((size_t)j * 256 + xi[j]) * D;
            memcpy(flat + j * D, src, sizeof(float) * D);
        }

        if (H) {
            // hidden = ReLU(flat @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int w = 0; w < W; w++) sum += flat[w] * W1[(size_t)w * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // logits = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
                logits[c] = sum;
            }
        } else {
            // logits = flat @ Wlin + blin
            for (int c = 0; c < C; c++) {
                float sum = blin[c];
                for (int w = 0; w < W; w++) sum += flat[w] * Wlin[(size_t)w * C + c];
                logits[c] = sum;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```