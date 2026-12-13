```hypothesis
A feedforward neural language model (NPLM) with learned character embeddings and one hidden ReLU layer captures sequential dependencies better than n-grams and one-hot linear models. By representing each of the 16 context bytes as a dense vector (embedding dim 32) and passing the concatenated vector through a hidden layer (size 128), the model generalizes across similar contexts and outperforms Kneser-Ney smoothing. Expected dev accuracy >0.52 with inference cost ~10k instructions/item. Failure if accuracy remains below 0.45 or inference cost exceeds label-gbdt.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train.in)
CONFIGS = [
    {"E": 16, "H": 64, "lr": 0.01, "epochs": 5},
    {"E": 16, "H": 128, "lr": 0.01, "epochs": 5},
    {"E": 32, "H": 64, "lr": 0.01, "epochs": 5},
    {"E": 32, "H": 128, "lr": 0.01, "epochs": 5},
    {"E": 32, "H": 128, "lr": 0.005, "epochs": 5},
]
BATCH = 64
FINAL_EPOCHS = 20
L2 = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(V, d, E, H, rng):
    # Embedding: V x E
    Emb = rng.normal(0, 0.1, (V, E)).astype(np.float32)
    # Input to hidden: (d*E) x H
    W1 = rng.normal(0, np.sqrt(2.0 / (d * E)), (d * E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Hidden to output: H x V
    W2 = rng.normal(0, np.sqrt(2.0 / H), (H, V)).astype(np.float32)
    b2 = np.zeros(V, np.float32)
    return [Emb, W1, b1, W2, b2]

def forward(X, params):
    # X: (N, d) uint8
    Emb, W1, b1, W2, b2 = params
    N, d = X.shape
    E = Emb.shape[1]
    H = W1.shape[1]
    # Embedding lookup
    emb = Emb[X]  # (N, d, E)
    emb_flat = emb.reshape(N, d * E)
    # Hidden layer
    hidden_pre = emb_flat @ W1 + b1
    hidden = np.maximum(hidden_pre, 0, dtype=np.float32)
    # Output
    logits = hidden @ W2 + b2
    return logits, hidden, hidden_pre, emb_flat

def loss_and_grad(X, y, params, l2):
    N = X.shape[0]
    logits, hidden, hidden_pre, emb_flat = forward(X, params)
    # Softmax cross-entropy
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    # Gradients
    dlogits = probs
    dlogits[np.arange(N), y] -= 1
    dlogits /= N
    # Output layer
    Emb, W1, b1, W2, b2 = params
    dW2 = hidden.T @ dlogits + l2 * W2
    db2 = dlogits.sum(axis=0)
    # Hidden layer
    dhidden = dlogits @ W2.T
    dhidden[hidden_pre <= 0] = 0
    dW1 = emb_flat.T @ dhidden + l2 * W1
    db1 = dhidden.sum(axis=0)
    # Embedding layer
    demb_flat = dhidden @ W1.T  # (N, d*E)
    demb = demb_flat.reshape(N, X.shape[1], Emb.shape[1])
    # Accumulate embedding gradients
    dEmb = np.zeros_like(Emb)
    np.add.at(dEmb, X.ravel(), demb.reshape(-1, Emb.shape[1]))
    dEmb += l2 * Emb
    grads = [dEmb, dW1, db1, dW2, db2]
    return loss, grads

def accuracy(X, y, params):
    logits, _, _, _ = forward(X, params)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def train_model(X_tr, y_tr, X_val, y_val, config, rng):
    V = 65
    d = X_tr.shape[1]
    params = init_params(V, d, config["E"], config["H"], rng)
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n = len(X_tr)
    for epoch in range(config["epochs"]):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            loss, grads = loss_and_grad(Xb, yb, params, L2)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= config["lr"] * m_hat / (np.sqrt(v_hat) + eps)
    val_acc = accuracy(X_val, y_val, params)
    return params, val_acc

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    V = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    val_size = n // 5
    tr_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_config = None
    for cfg in CONFIGS:
        # Use a deterministic sub-seed for each config
        sub_rng = np.random.default_rng(SEED + hash(str(cfg)) % 2**32)
        params, val_acc = train_model(X_tr, y_tr, X_val, y_val, cfg, sub_rng)
        if val_acc > best_acc:
            best_acc = val_acc
            best_params = params
            best_config = cfg
    # Retrain on full data with best config
    final_rng = np.random.default_rng(SEED + 12345)
    final_params, _ = train_model(X, y, X_val[:1], y_val[:1], {**best_config, "epochs": FINAL_EPOCHS}, final_rng)

    # Pack weights.bin
    Emb, W1, b1, W2, b2 = final_params
    E, H = Emb.shape[1], W1.shape[1]
    magic = 0x4E504C4D  # 'NPLM'
    header = struct.pack("<5i", magic, d, V, E, H)
    out = header
    out += Emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x4E504C4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], V = hd[2], E = hd[3], H = hd[4];
    long expected = 20L
        + 4L * V * E
        + 4L * d * E * H
        + 4L * H
        + 4L * H * V
        + 4L * V;
    if (V < 1 || V > 256 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *Emb = (const float *)(hd + 5);
    const float *W1 = Emb + (long)V * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * V;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_flat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * V);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = Emb + (long)xi[j] * E;
            memcpy(emb_flat + j * E, e, sizeof(float) * E);
        }
        // Hidden layer: ReLU(emb_flat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * E; k++) sum += emb_flat[k] * W1[(long)k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // Output layer
        for (int v = 0; v < V; v++) {
            float sum = b2[v];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * V + v];
            logits[v] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int v = 1; v < V; v++) if (logits[v] > logits[best]) best = (unsigned char)v;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```