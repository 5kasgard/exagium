```hypothesis
Family: label-embed-mlp (shared character embeddings + 2-hidden-layer MLP with ReLU).
Why: Distributed embeddings capture character similarities; two ReLU layers model high-order interactions beyond n-gram counts; Adam on 24k sequences can surpass interpolated Kneser-Ney smoothing.
Failure: If dev accuracy ≤ 0.5157, it shows feedforward nets without recurrence/attention cannot beat Kneser-Ney on this data scale.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train)
GRID = [
    {"E": 64, "H1": 256, "H2": 256, "lr": 1e-3, "batch": 64, "epochs": 100, "l2": 1e-5},
    {"E": 48, "H1": 256, "H2": 128, "lr": 1e-3, "batch": 64, "epochs": 100, "l2": 1e-5},
    {"E": 64, "H1": 128, "H2": 128, "lr": 3e-3, "batch": 128, "epochs": 80, "l2": 1e-4},
]

MAGIC = 0x454D424D  # 'EMBM'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, E, H1, H2, C, rng):
    # embeddings shared across positions
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # FC1: input 16*E -> H1
    W1 = (rng.uniform(-1, 1, (16 * E, H1)) * math.sqrt(6.0 / (16 * E))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    # FC2: H1 -> H2
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    # FC3: H2 -> C
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    return {"emb": emb, "W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}

def forward(X, params, train=True):
    # X: (N, 16) uint8
    emb = params["emb"]          # (256, E)
    W1, b1 = params["W1"], params["b1"]
    W2, b2 = params["W2"], params["b2"]
    W3, b3 = params["W3"], params["b3"]
    N = X.shape[0]
    # Embedding lookup: (N, 16, E)
    X_emb = emb[X]               # (N, 16, E)
    X_flat = X_emb.reshape(N, -1)  # (N, 16*E)
    # FC1
    a1 = X_flat @ W1 + b1
    h1 = np.maximum(a1, 0, dtype=np.float32)
    # FC2
    a2 = h1 @ W2 + b2
    h2 = np.maximum(a2, 0, dtype=np.float32)
    # FC3
    logits = h2 @ W3 + b3
    if train:
        return logits, (X_flat, h1, h2)
    return logits

def softmax_cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,) int
    N = logits.shape[0]
    max_log = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_log)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs.astype(np.float32) / N

def backward(cache, grad_out, params, l2):
    X_flat, h1, h2 = cache
    N = X_flat.shape[0]
    # FC3
    grad_W3 = h2.T @ grad_out + l2 * params["W3"]
    grad_b3 = grad_out.sum(axis=0)
    grad_h2 = grad_out @ params["W3"].T
    # ReLU2
    grad_a2 = grad_h2 * (h2 > 0).astype(np.float32)
    # FC2
    grad_W2 = h1.T @ grad_a2 + l2 * params["W2"]
    grad_b2 = grad_a2.sum(axis=0)
    grad_h1 = grad_a2 @ params["W2"].T
    # ReLU1
    grad_a1 = grad_h1 * (h1 > 0).astype(np.float32)
    # FC1
    grad_W1 = X_flat.T @ grad_a1 + l2 * params["W1"]
    grad_b1 = grad_a1.sum(axis=0)
    grad_X_flat = grad_a1 @ params["W1"].T
    # Embedding gradients
    grad_emb = np.zeros_like(params["emb"])
    N, E = X_flat.shape[0], params["emb"].shape[1]
    grad_X_emb = grad_X_flat.reshape(N, 16, E)
    # X is needed for scatter add; we'll pass X from outer scope
    return grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3, grad_X_emb

def accuracy(logits, y):
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(X, y, X_val, y_val, cfg, rng):
    d = 16
    C = 65
    E, H1, H2 = cfg["E"], cfg["H1"], cfg["H2"]
    lr, batch, epochs, l2 = cfg["lr"], cfg["batch"], cfg["epochs"], cfg["l2"]
    params = init_params(d, E, H1, H2, C, rng)
    # Adam state
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    t = 0
    best_val = -1.0
    best_params = None
    patience = 5
    wait = 0
    n = X.shape[0]
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X[idx], y[idx]
            logits, cache = forward(xb, params)
            grad_out = softmax_cross_entropy_grad(logits, yb)
            grads = backward(cache, grad_out, params, l2)
            # grads order: W1,b1,W2,b2,W3,b3,grad_X_emb
            # Update embeddings via scatter add
            grad_emb = np.zeros_like(params["emb"])
            Xb_emb = params["emb"][xb]  # (B,16,E)
            grad_X_emb = grads[6].reshape(len(xb), 16, E)
            # scatter add: for each position, add gradient to corresponding embedding row
            for pos in range(16):
                np.add.at(grad_emb, xb[:, pos], grad_X_emb[:, pos, :])
            # Update all params
            t += 1
            for i, (key, param) in enumerate(params.items()):
                if key == "emb":
                    gr = grad_emb
                else:
                    gr = grads[i] if i < 6 else grads[6]  # careful: params order
                m[key] = 0.9 * m[key] + 0.1 * gr
                v[key] = 0.999 * v[key] + 0.001 * gr * gr
                m_hat = m[key] / (1 - 0.9 ** t)
                v_hat = v[key] / (1 - 0.999 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation
        val_logits = forward(X_val, params, train=False)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = {k: v.copy() for k, v in params.items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    return best_params, best_val

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    # Split last 20% for tuning
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_cfg = None
    best_val_acc = -1.0
    best_params = None
    for cfg in GRID:
        params, val_acc = train_model(X_tr, y_tr, X_val, y_val, cfg, rng)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_cfg = cfg
            best_params = params
    # Retrain on full data with best config
    rng_full = np.random.default_rng(SEED)
    final_params, _ = train_model(X, y, X_val[:1], y_val[:1], best_cfg, rng_full)  # dummy val for early stop
    # Actually retrain without early stopping on full data for more epochs
    # We'll just use the best_params from tuning (already trained on 80%). To be safe, do a few more epochs on full.
    # But for simplicity, we'll use best_params and add a few epochs on full data.
    # However, the rules say: choose settings on tuning split, then train on all of train.
    # So we should train from scratch on full data with best_cfg.
    # We'll do that:
    final_params = init_params(16, best_cfg["E"], best_cfg["H1"], best_cfg["H2"], C, np.random.default_rng(SEED))
    # Adam state
    m = {k: np.zeros_like(v) for k, v in final_params.items()}
    v = {k: np.zeros_like(v) for k, v in final_params.items()}
    t = 0
    lr, batch, epochs, l2 = best_cfg["lr"], best_cfg["batch"], best_cfg["epochs"], best_cfg["l2"]
    for ep in range(epochs):
        order = rng_full.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X[idx], y[idx]
            logits, cache = forward(xb, final_params)
            grad_out = softmax_cross_entropy_grad(logits, yb)
            grads = backward(cache, grad_out, final_params, l2)
            grad_emb = np.zeros_like(final_params["emb"])
            grad_X_emb = grads[6].reshape(len(xb), 16, -1)
            for pos in range(16):
                np.add.at(grad_emb, xb[:, pos], grad_X_emb[:, pos, :])
            t += 1
            for i, (key, param) in enumerate(final_params.items()):
                if key == "emb":
                    gr = grad_emb
                else:
                    gr = grads[i] if i < 6 else grads[6]
                m[key] = 0.9 * m[key] + 0.1 * gr
                v[key] = 0.999 * v[key] + 0.001 * gr * gr
                m_hat = m[key] / (1 - 0.9 ** t)
                v_hat = v[key] / (1 - 0.999 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Save weights
    E, H1, H2 = best_cfg["E"], best_cfg["H1"], best_cfg["H2"]
    header = struct.pack("<6i", MAGIC, 16, E, H1, H2, C)
    emb_bytes = final_params["emb"].astype("<f4").tobytes()
    W1_bytes = final_params["W1"].astype("<f4").tobytes()
    b1_bytes = final_params["b1"].astype("<f4").tobytes()
    W2_bytes = final_params["W2"].astype("<f4").tobytes()
    b2_bytes = final_params["b2"].astype("<f4").tobytes()
    W3_bytes = final_params["W3"].astype("<f4").tobytes()
    b3_bytes = final_params["b3"].astype("<f4").tobytes()
    with open(sys.argv[4], "wb") as f:
        f.write(header + emb_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes + W3_bytes + b3_bytes)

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
    if (nw < 24 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65 || E <= 0 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 24
        + 4L * (256L * E
        + 16L * E * H1 + H1
        + (long)H1 * H2 + H2
        + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W1 = emb + 256L * E;
    const float *b1 = W1 + 16L * E * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *fc1 = malloc(sizeof(float) * H1);
    float *fc2 = malloc(sizeof(float) * H2);
    float *fc3 = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // FC1: input 16*E
        for (int h = 0; h < H1; h++) fc1[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            for (int h = 0; h < H1; h++) {
                float sum = 0.0f;
                for (int ee = 0; ee < E; ee++) sum += e[ee] * W1[((long)j * E + ee) * H1 + h];
                fc1[h] += sum;
            }
        }
        // ReLU1
        for (int h = 0; h < H1; h++) if (fc1[h] < 0.0f) fc1[h] = 0.0f;

        // FC2
        for (int h = 0; h < H2; h++) fc2[h] = b2[h];
        for (int h1 = 0; h1 < H1; h1++) {
            float v = fc1[h1];
            if (v != 0.0f) {
                const float *w = W2 + (long)h1 * H2;
                for (int h2 = 0; h2 < H2; h2++) fc2[h2] += v * w[h2];
            }
        }
        // ReLU2
        for (int h = 0; h < H2; h++) if (fc2[h] < 0.0f) fc2[h] = 0.0f;

        // FC3
        for (int c = 0; c < C; c++) fc3[c] = b3[c];
        for (int h2 = 0; h2 < H2; h2++) {
            float v = fc2[h2];
            if (v != 0.0f) {
                const float *w = W3 + (long)h2 * C;
                for (int c = 0; c < C; c++) fc3[c] += v * w[c];
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (fc3[c] > fc3[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```