```hypothesis
A shallow neural network with per-position byte embeddings (16×256×E) followed by one ReLU hidden layer (H units) and a linear output layer (65 classes) will capture high-order character statistics more effectively than n-gram backoff while remaining fast at inference. The embedding layer compresses the 16 one-hot positions into a dense representation, allowing the hidden layer to model interactions across positions. Training with Adam on the full 24k sequences (80/20 split for LR/epoch tuning) should exceed 0.52 dev accuracy at ~20k Ir/item. Failure would be dev accuracy ≤ 0.515 or inference cost > 50k Ir/item.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    {"E": 32, "H": 128, "lr": 3e-3, "L2": 1e-4, "epochs_search": 15, "epochs_full": 50},
    {"E": 64, "H": 128, "lr": 3e-3, "L2": 1e-4, "epochs_search": 15, "epochs_full": 50},
    {"E": 32, "H": 256, "lr": 3e-3, "L2": 1e-4, "epochs_search": 15, "epochs_full": 50},
]
BATCH = 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)  # (B, C)

def forward(X, params, E, H, C, d=16):
    # X: (B, d) uint8
    B = X.shape[0]
    # Embedding lookup: (B, d, E) -> (B, d*E)
    emb = np.concatenate([params["emb"][j][X[:, j]] for j in range(d)], axis=1).astype(np.float32)
    # Hidden layer
    h = emb @ params["W1"] + params["b1"]          # (B, H)
    h_relu = np.maximum(h, 0)
    # Output layer
    logits = h_relu @ params["W2"] + params["b2"]  # (B, C)
    return emb, h, h_relu, logits

def backward(emb, h, h_relu, grad_logits, params, X, E, H, C, d=16, L2=0.0):
    B = X.shape[0]
    # Output layer grads
    grad_W2 = h_relu.T @ grad_logits + L2 * params["W2"]
    grad_b2 = grad_logits.sum(axis=0)
    # Hidden layer grads
    grad_h_relu = grad_logits @ params["W2"].T
    grad_h = grad_h_relu * (h > 0)
    grad_W1 = emb.T @ grad_h + L2 * params["W1"]
    grad_b1 = grad_h.sum(axis=0)
    # Embedding grads: accumulate per position
    grad_emb = np.zeros((d, 256, E), dtype=np.float32)
    grad_emb_flat = grad_h @ params["W1"].T  # (B, d*E)
    for j in range(d):
        start = j * E
        end = (j + 1) * E
        g = grad_emb_flat[:, start:end]  # (B, E)
        np.add.at(grad_emb[j], X[:, j], g)
    return {"emb": grad_emb, "W1": grad_W1, "b1": grad_b1, "W2": grad_W2, "b2": grad_b2}

def init_params(E, H, C, d=16, rng=None):
    if rng is None:
        rng = np.random.default_rng(SEED)
    params = {}
    # Embeddings: list of d arrays (256, E)
    params["emb"] = [rng.normal(0, 0.01, (256, E)).astype(np.float32) for _ in range(d)]
    # Hidden layer
    params["W1"] = rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H)).astype(np.float32)
    params["b1"] = np.zeros(H, dtype=np.float32)
    # Output layer
    params["W2"] = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    params["b2"] = np.zeros(C, dtype=np.float32)
    return params

def adam_update(params, grads, state, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    for key in params:
        if key == "emb":
            for j in range(len(params["emb"])):
                m, v = state["emb"][j]
                gr = grads["emb"][j]
                m = beta1 * m + (1 - beta1) * gr
                v = beta2 * v + (1 - beta2) * (gr * gr)
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                params["emb"][j] -= lr * m_hat / (np.sqrt(v_hat) + eps)
                state["emb"][j] = (m, v)
        else:
            m, v = state[key]
            gr = grads[key]
            m = beta1 * m + (1 - beta1) * gr
            v = beta2 * v + (1 - beta2) * (gr * gr)
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            params[key] -= lr * m_hat / (np.sqrt(v_hat) + eps)
            state[key] = (m, v)

def init_adam_state(params):
    state = {}
    state["emb"] = [(np.zeros_like(e), np.zeros_like(e)) for e in params["emb"]]
    for key in ["W1", "b1", "W2", "b2"]:
        state[key] = (np.zeros_like(params[key]), np.zeros_like(params[key]))
    return state

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_model(X, y, X_val, y_val, cfg, rng):
    d = X.shape[1]
    C = int(y.max()) + 1
    E, H = cfg["E"], cfg["H"]
    lr, L2 = cfg["lr"], cfg["L2"]
    params = init_params(E, H, C, d, rng)
    state = init_adam_state(params)
    n = X.shape[0]
    t = 0
    best_val_acc = -1.0
    best_params = None
    for epoch in range(cfg["epochs_search"]):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            emb, h, h_relu, logits = forward(xb, params, E, H, C, d)
            grad_logits = softmax_cross_entropy_grad(logits, yb)
            grads = backward(emb, h, h_relu, grad_logits, params, xb, E, H, C, d, L2)
            t += 1
            adam_update(params, grads, state, t, lr)
        # Validation
        _, _, _, logits_val = forward(X_val, params, E, H, C, d)
        val_acc = accuracy(logits_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = {k: (v.copy() if k != "emb" else [e.copy() for e in v]) for k, v in params.items()}
    return best_params, best_val_acc

def save_weights(params, d, E, H, C, path):
    # Magic: 0x454D424D ('EMBM' little-endian)
    magic = 0x454D424D
    with open(path, "wb") as f:
        f.write(struct.pack("<5i", magic, d, E, H, C))
        # Embeddings: d * 256 * E floats
        for j in range(d):
            f.write(params["emb"][j].astype("<f4").tobytes())
        f.write(params["W1"].astype("<f4").tobytes())
        f.write(params["b1"].astype("<f4").tobytes())
        f.write(params["W2"].astype("<f4").tobytes())
        f.write(params["b2"].astype("<f4").tobytes())

def main():
    card = json.load(open(sys.argv[1]))
    train_in, train_key, weights_out = sys.argv[2], sys.argv[3], sys.argv[4]
    X = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_cfg = None
    best_val_acc = -1.0
    best_params = None
    for cfg in GRID:
        print(f"Trying cfg: {cfg}", file=sys.stderr)
        params, val_acc = train_model(X_tr, y_tr, X_val, y_val, cfg, rng)
        print(f"  val_acc={val_acc:.4f}", file=sys.stderr)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_cfg = cfg
            best_params = params
    print(f"Best cfg: {best_cfg}, val_acc={best_val_acc:.4f}", file=sys.stderr)
    # Retrain on full data
    cfg_full = best_cfg.copy()
    cfg_full["epochs_search"] = cfg_full["epochs_full"]
    final_params, _ = train_model(X, y, X_val, y_val, cfg_full, rng)
    save_weights(final_params, d, best_cfg["E"], best_cfg["H"], C, weights_out)
    print("Done", file=sys.stderr)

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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t emb_bytes = (size_t)d * 256 * E * sizeof(float);
    size_t w1_bytes = (size_t)d * E * H * sizeof(float);
    size_t b1_bytes = (size_t)H * sizeof(float);
    size_t w2_bytes = (size_t)H * C * sizeof(float);
    size_t b2_bytes = (size_t)C * sizeof(float);
    size_t expected = 20 + emb_bytes + w1_bytes + b1_bytes + w2_bytes + b2_bytes;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *p = (float *)(wb + 20);
    float *emb = p; p += d * 256 * E;
    float *W1 = p; p += d * E * H;
    float *b1 = p; p += H;
    float *W2 = p; p += H * C;
    float *b2 = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding concat into h (reuse h as hidden pre-activation)
        for (int u = 0; u < H; u++) h[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *e = emb + (j * 256 + xi[j]) * E;
            for (int u = 0; u < H; u++) {
                float sum = 0.0f;
                for (int v = 0; v < E; v++) sum += e[v] * W1[(j * E + v) * H + u];
                h[u] += sum;
            }
        }
        // ReLU
        for (int u = 0; u < H; u++) if (h[u] < 0.0f) h[u] = 0.0f;
        // Output layer
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            if (hu == 0.0f) continue;
            for (int c = 0; c < C; c++) logits[c] += hu * W2[u * C + c];
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```