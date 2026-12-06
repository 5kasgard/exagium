```hypothesis
We propose "label-embed": per-feature embeddings (dim D) for all 14 columns (ordinal quantile bins and categorical indices) followed by one ReLU hidden layer (size H). This captures non-linear interactions and category similarities better than linear, while inference is a few matrix multiplies – faster than GBDT. If dev accuracy ≤ 0.8524 (label-linear) or instructions/item ≥ label-mlp16 (2325), the model fails.
```

```python
"""label-embed: per-feature embeddings + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid to search on the tuning split (last 20% of train.in)
GRID = [
    {"D": 4,  "H": 16, "lr": 3e-3, "epochs": 50, "batch": 64},
    {"D": 8,  "H": 32, "lr": 3e-3, "epochs": 50, "batch": 64},
    {"D": 16, "H": 64, "lr": 1e-3, "epochs": 40, "batch": 128},
]
SEED = 1
L2 = 1e-4
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_eval(X_tr, y_tr, X_va, y_va, d, C, cfg, rng):
    D, H, lr, epochs, batch = cfg["D"], cfg["H"], cfg["lr"], cfg["epochs"], cfg["batch"]
    # Embeddings: (d, 256, D)
    E = (rng.uniform(-1, 1, (d, 256, D)) * math.sqrt(6.0 / D)).astype(np.float32)
    # Layer 1: (d*D, H)
    W1 = (rng.uniform(-1, 1, (d * D, H)) * math.sqrt(6.0 / (d * D))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Layer 2: (H, C)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [E, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X_tr.shape[0]
    steps_per_epoch = math.ceil(n / batch)
    total_steps = min(epochs * steps_per_epoch, math.ceil(SAMPLES / n) * steps_per_epoch)

    for _ in range(total_steps):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X_tr[idx]          # (b, d)
            yb = y_tr[idx]          # (b,)
            bsz = xb.shape[0]

            # Embedding lookup: (b, d, D)
            emb = E[xb]             # uses advanced indexing, shape (b, d, D)
            flat = emb.reshape(bsz, d * D)  # (b, d*D)

            # Forward
            h_pre = flat @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_logits = probs / bsz

            # Backprop
            grad_h = grad_logits @ W2.T
            grad_h_pre = grad_h * (h_pre > 0)
            grad_flat = grad_h_pre @ W1.T

            # Gradients for params
            grad_E = np.zeros_like(E)
            # scatter-add grad_flat into grad_E per feature
            # grad_flat is (b, d*D) -> reshape to (b, d, D)
            grad_emb = grad_flat.reshape(bsz, d, D)
            # For each feature j, we need to add grad_emb[:, j, :] to grad_E[j, xb[:, j], :]
            # We'll do a loop over features (d=14, small)
            for j in range(d):
                np.add.at(grad_E[j], xb[:, j], grad_emb[:, j, :])
            grad_E += L2 * E

            grad_W1 = flat.T @ grad_h_pre + L2 * W1
            grad_b1 = grad_h_pre.sum(axis=0)
            grad_W2 = h.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)

            grads = [grad_E, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Evaluate on validation
    emb_va = E[X_va].reshape(X_va.shape[0], d * D)
    h_va = np.maximum(emb_va @ W1 + b1, 0)
    logits_va = h_va @ W2 + b2
    preds = logits_va.argmax(axis=1)
    acc = (preds == y_va).mean()
    return acc, params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    # Split: last 20% for tuning
    n = X.shape[0]
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_cfg = None
    best_params = None

    for cfg in GRID:
        # Use a deterministic seed per config
        cfg_rng = np.random.default_rng(SEED + hash(str(cfg)) % 2**32)
        acc, params = train_eval(X_tr, y_tr, X_va, y_va, d, C, cfg, cfg_rng)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params

    # Retrain on full data with best config
    full_rng = np.random.default_rng(SEED)
    _, final_params = train_eval(X, y, X[:1], y[:1], d, C, best_cfg, full_rng)  # dummy val, not used
    E, W1, b1, W2, b2 = final_params

    # Pack weights: magic, d, D, H, C; then E (d*256*D), W1 (d*D*H), b1 (H), W2 (H*C), b2 (C)
    D, H = best_cfg["D"], best_cfg["H"]
    magic = 0x454D4244  # 'EMBD' little-endian
    header = struct.pack("<5i", magic, d, D, H, C)
    # Ensure little-endian float32
    out = header
    out += E.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes. Output: one byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (C != 2 || d != 14 || D <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected weight size: header(20) + E(d*256*D) + W1(d*D*H) + b1(H) + W2(H*C) + b2(C) all float32
    long expected = 20 + 4L * ((long)d * 256 * D + (long)d * D * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E = p; p += (long)d * 256 * D;
    const float *W1 = p; p += (long)d * D * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * D);
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = E + ((long)j * 256 + xi[j]) * D;
            memcpy(emb_concat + (long)j * D, e, D * sizeof(float));
        }

        // Layer 1: hidden = ReLU(emb_concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int idx = 0; idx < d * D; idx++) sum += emb_concat[idx] * W1[(long)idx * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Layer 2: scores = hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            scores[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```