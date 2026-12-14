```hypothesis
Family: label-nplm (Neural Probabilistic Language Model). Uses per-position character embeddings (size E) concatenated and passed through one ReLU hidden layer (size H) to predict next character. Captures pairwise and higher-order interactions between context characters better than linear models or n-grams. Trained with Adam, L2 regularization, and hyperparameters chosen on the tuning split. If dev accuracy does not exceed 0.52 (beating label-kn's 0.5157) or inference cost exceeds label-kn, the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

# Base seed for determinism
BASE_SEED = 1
# Hyperparameter grid for tuning split (last 20% of train.in)
CONFIGS = [
    {"E": 8, "H": 64, "lr": 1e-3, "L2": 1e-4, "epochs": 10},
    {"E": 16, "H": 128, "lr": 1e-3, "L2": 1e-4, "epochs": 10},
    {"E": 16, "H": 256, "lr": 5e-4, "L2": 1e-4, "epochs": 10},
    {"E": 32, "H": 128, "lr": 1e-3, "L2": 1e-4, "epochs": 10},
]
FINAL_EPOCHS = 30
BATCH = 64
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x4E4C504D  # 'MPLN' in little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_mapping(class_chars):
    mapping = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        mapping[ord(ch)] = idx
    return mapping

def init_params(d, C, E, H, rng):
    # embeddings: (d, C, E)
    emb = rng.normal(0, 1.0 / math.sqrt(E), size=(d, C, E)).astype(np.float32)
    # W1: (d*E, H) He init for ReLU
    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), size=(d * E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: (H, C) Xavier init
    W2 = rng.normal(0, math.sqrt(2.0 / (H + C)), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return [emb, W1, b1, W2, b2]

def forward(params, X_batch):
    emb, W1, b1, W2, b2 = params
    B, d = X_batch.shape
    C, E = emb.shape[1], emb.shape[2]
    H = W1.shape[1]
    # Gather embeddings: (B, d, E)
    X_emb = emb[np.arange(d), X_batch.T].transpose(1, 0, 2)  # (B, d, E)
    X_flat = X_emb.reshape(B, d * E)
    hidden = X_flat @ W1 + b1
    hidden_relu = np.maximum(hidden, 0)
    logits = hidden_relu @ W2 + b2
    return logits, hidden_relu, X_flat

def loss_and_grad(params, X_batch, y_batch, L2):
    emb, W1, b1, W2, b2 = params
    B, d = X_batch.shape
    C, E = emb.shape[1], emb.shape[2]
    H = W1.shape[1]
    logits, hidden_relu, X_flat = forward(params, X_batch)
    # Softmax cross-entropy gradient
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y_batch] -= 1.0
    dlogits = probs / B
    # Output layer grads
    dW2 = hidden_relu.T @ dlogits + L2 * W2
    db2 = dlogits.sum(axis=0)
    # Hidden layer grads
    dhidden = dlogits @ W2.T
    dhidden[hidden_relu == 0] = 0.0
    # First layer grads
    dW1 = X_flat.T @ dhidden + L2 * W1
    db1 = dhidden.sum(axis=0)
    # Embedding grads
    dX_flat = dhidden @ W1.T  # (B, d*E)
    dX_emb = dX_flat.reshape(B, d, E)
    demb = np.zeros_like(emb)
    for j in range(d):
        idx = X_batch[:, j]
        # scatter add
        for b in range(B):
            demb[j, idx[b]] += dX_emb[b, j]
    demb += L2 * emb
    return [demb, dW1, db1, dW2, db2]

def adam_update(params, grads, state, t, lr):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= BETA1; m += (1 - BETA1) * g
        v *= BETA2; v += (1 - BETA2) * g * g
        m_hat = m / (1 - BETA1 ** t)
        v_hat = v / (1 - BETA2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + EPS)

def evaluate(params, X, y):
    B = 1024
    correct = 0
    for i in range(0, len(X), B):
        logits, _, _ = forward(params, X[i:i+B])
        pred = logits.argmax(axis=1)
        correct += (pred == y[i:i+B]).sum()
    return correct / len(X)

def train_model(X_train, y_train, X_val, y_val, config, seed):
    d = X_train.shape[1]
    C = 65
    E, H, lr, L2, epochs = config["E"], config["H"], config["lr"], config["L2"], config["epochs"]
    rng = np.random.default_rng(seed)
    params = init_params(d, C, E, H, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = len(X_train)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            grads = loss_and_grad(params, Xb, yb, L2)
            t += 1
            adam_update(params, grads, state, t, lr)
    val_acc = evaluate(params, X_val, y_val)
    return params, val_acc

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    class_chars = card["class_chars"]
    mapping = build_mapping(class_chars)

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)

    # Map bytes to class indices
    X = mapping[X_bytes]
    y = mapping[y_bytes]
    # Sanity: no unknown
    assert (X != 255).all() and (y != 255).all()

    N = len(X)
    split = int(0.8 * N)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Grid search on tuning split
    best_val_acc = -1.0
    best_params = None
    best_config = None
    for i, cfg in enumerate(CONFIGS):
        params, val_acc = train_model(X_train, y_train, X_val, y_val, cfg, BASE_SEED + i)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = params
            best_config = cfg

    # Retrain on full data with best config
    final_seed = BASE_SEED + 1000
    rng = np.random.default_rng(final_seed)
    E, H, lr, L2 = best_config["E"], best_config["H"], best_config["lr"], best_config["L2"]
    params = init_params(d, C, E, H, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(FINAL_EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            grads = loss_and_grad(params, Xb, yb, L2)
            t += 1
            adam_update(params, grads, state, t, lr)

    emb, W1, b1, W2, b2 = best_params if best_params is not None else params
    # Write weights file
    # Header: magic, d, E, H, C (5 int32)
    header = struct.pack("<5i", MAGIC, d, E, H, C)
    # Mapping: 256 uint8
    mapping_bytes = mapping.tobytes()
    # Float arrays in order: emb (d*C*E), W1 (d*E*H), b1 (H), W2 (H*C), b2 (C)
    emb_flat = emb.astype("<f4").tobytes()
    W1_flat = W1.astype("<f4").tobytes()
    b1_flat = b1.astype("<f4").tobytes()
    W2_flat = W2.astype("<f4").tobytes()
    b2_flat = b2.astype("<f4").tobytes()
    out = header + mapping_bytes + emb_flat + W1_flat + b1_flat + W2_flat + b2_flat
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)w;
    if (hd[0] != 0x4E4C504D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    // Expected size: header(20) + mapping(256) + floats
    long expected = 20 + 256 + 4L * ((long)d * C * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    unsigned char *mapping = w + 20;
    float *emb = (float *)(w + 20 + 256);
    float *W1 = emb + (long)d * C * E;
    float *b1 = W1 + (long)d * E * H;
    float *W2 = b1 + H;
    float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // hidden = b1
        memcpy(hidden, b1, H * sizeof(float));
        // Accumulate embeddings * W1
        for (int j = 0; j < d; j++) {
            unsigned char byte = xi[j];
            unsigned char cls = mapping[byte];
            if (cls == 255) cls = 0; // fallback
            const float *e = emb + ((long)j * C + cls) * E;
            for (int kk = 0; kk < E; kk++) {
                float ek = e[kk];
                const float *w1_row = W1 + ((long)j * E + kk) * H;
                for (int h = 0; h < H; h++) hidden[h] += ek * w1_row[h];
            }
        }
        // ReLU
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;
        // Output layer
        memcpy(scores, b2, C * sizeof(float));
        for (int h = 0; h < H; h++) {
            float hh = hidden[h];
            const float *w2_row = W2 + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += hh * w2_row[c];
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```