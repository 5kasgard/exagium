```hypothesis
Family: label-embed (per-position character embeddings summed, then linear classifier).
Why: The 16-byte context consists of characters from a 64+1 alphabet. A full linear model on one-hot features has ~16*65*65 ≈ 67k parameters. Factorizing into per-position embeddings (16*256*D) plus a D×65 output layer reduces parameters (e.g., D=8 → ~33k) and shares statistical strength across positions, improving generalization on this small dataset. The model is still a simple feedforward network, so inference cost stays low (≈16*D adds + D*65 multiply-adds). If validation accuracy does not exceed label-linear (0.3375), the factorization is too restrictive for this task.
```

```python
"""label-embed: per-position embeddings summed, then linear layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all data.
Weights format: magic 0x454D4245, d, D, C; float32 embeddings[d][256][D], W_out[D][C], b_out[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
GRID = [
    {"D": 4, "lr": 1e-2, "l2": 1e-4, "batch": 64, "epochs": 50},
    {"D": 4, "lr": 3e-3, "l2": 1e-4, "batch": 64, "epochs": 50},
    {"D": 8, "lr": 1e-2, "l2": 1e-4, "batch": 64, "epochs": 50},
    {"D": 8, "lr": 3e-3, "l2": 1e-4, "batch": 64, "epochs": 50},
    {"D": 8, "lr": 1e-3, "l2": 1e-3, "batch": 64, "epochs": 50},
    {"D": 16, "lr": 3e-3, "l2": 1e-4, "batch": 64, "epochs": 50},
    {"D": 16, "lr": 1e-3, "l2": 1e-3, "batch": 64, "epochs": 50},
    {"D": 32, "lr": 1e-3, "l2": 1e-3, "batch": 64, "epochs": 50},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_eval(X_train, y_train, X_val, y_val, d, C, hp, rng):
    D = hp["D"]
    lr = hp["lr"]
    l2 = hp["l2"]
    batch = hp["batch"]
    epochs = hp["epochs"]
    n_train = X_train.shape[0]
    # Initialize parameters
    emb = rng.normal(0, 1.0 / math.sqrt(D), size=(d, 256, D)).astype(np.float32)
    W = rng.normal(0, 1.0 / math.sqrt(D), size=(D, C)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [emb, W, b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    best_val_acc = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, batch):
            idx = order[s:s + batch]
            xb = X_train[idx]
            yb = y_train[idx]
            bsz = len(yb)
            # Forward
            h = np.zeros((bsz, D), np.float32)
            for j in range(d):
                h += emb[j, xb[:, j]]
            logits = h @ W + b
            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient
            grad_logits = probs
            grad_logits[np.arange(bsz), yb] -= 1.0
            grad_logits /= bsz
            # Gradients
            grad_W = h.T @ grad_logits + l2 * W
            grad_b = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W.T
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                # grad_emb[j, xb[:, j]] += grad_h  (scatter add)
                np.add.at(grad_emb[j], xb[:, j], grad_h)
            grad_emb += l2 * emb
            grads = [grad_emb, grad_W, grad_b]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
        # Validation accuracy
        h_val = np.zeros((X_val.shape[0], D), np.float32)
        for j in range(d):
            h_val += emb[j, X_val[:, j]]
        logits_val = h_val @ W + b
        pred = logits_val.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_val_acc, best_params

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = n // 5
    X_train, y_train = X[:-val_size], y[:-val_size]
    X_val, y_val = X[-val_size:], y[-val_size:]
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_hp = None
    best_params = None
    for hp in GRID:
        # Reset seed for each config to keep deterministic initialization
        rng_config = np.random.default_rng(SEED)
        val_acc, params = train_eval(X_train, y_train, X_val, y_val, d, C, hp, rng_config)
        if val_acc > best_acc:
            best_acc = val_acc
            best_hp = hp
            best_params = params
    # Retrain on full data with best hyperparameters
    rng_full = np.random.default_rng(SEED)
    # We'll just continue training from best_params? Simpler: train from scratch on full data with same hp.
    # But we already have best_params trained on train split only. We'll do a few more epochs on full data.
    # However, to keep it simple and deterministic, we'll train from scratch on full data with best_hp.
    # We'll reuse train_eval with full data as both train and val (no early stopping).
    # We'll just run the same number of epochs on full data.
    full_params = train_eval(X, y, X, y, d, C, best_hp, rng_full)[1]
    emb, W, b = full_params
    # Write weights.bin
    magic = 0x454D4245  # "EMBE"
    out = struct.pack("<4i", magic, d, best_hp["D"], C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output record: 1 byte (class index).
 * Weights format: magic 0x454D4245, int32 d, D, C; float32 emb[d][256][D], W_out[D][C], b_out[C]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x454D4245) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C < 1 || C > 256 || D < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * D;
    const float *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int u = 0; u < D; u++) h[u] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            for (int u = 0; u < D; u++) h[u] += e[u];
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int u = 0; u < D; u++) {
            float hu = h[u];
            const float *wu = W + (long)u * C;
            for (int c = 0; c < C; c++) scores[c] += hu * wu[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```